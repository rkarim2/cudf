/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "string_sort_config.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/detail/device_scalar.hpp>
#include <cudf/detail/iterator.cuh>
#include <cudf/detail/utilities/cuda.cuh>
#include <cudf/detail/utilities/cuda_memcpy.hpp>
#include <cudf/detail/utilities/grid_1d.cuh>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <cuda/pipeline>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>

// CUDA's block pipeline state is intentionally initialized cooperatively in shared memory.
#pragma nv_diag_suppress static_var_with_dynamic_init

namespace cudf::detail {
namespace segmented_string_sort {

constexpr size_type comparison_chunk_size   = 512;
constexpr size_type radix_prefix_bytes      = sizeof(std::uint64_t);
constexpr size_type maximum_string_size     = std::numeric_limits<size_type>::max();
constexpr size_type invalid_index           = -1;
constexpr size_type shuffle_block_size      = 256;
constexpr size_type strings_per_shuffle_cta = 2048;
constexpr size_type shuffle_copy_bytes      = 2048;
constexpr size_type shuffle_pipeline_stages = 2;

__device__ constexpr std::uint64_t byte_swap(std::uint64_t value)
{
  value = ((value & 0x00ff00ff00ff00ffULL) << 8) | ((value & 0xff00ff00ff00ff00ULL) >> 8);
  value = ((value & 0x0000ffff0000ffffULL) << 16) | ((value & 0xffff0000ffff0000ULL) >> 16);
  return (value << 32) | (value >> 32);
}

struct finish_counts {
  size_type segments{};
  size_type warp_segments{};
  size_type rows{};
  size_type chunks{};
  size_type merge_chunks{};
  size_type max_length{};
};

struct refinement_counts {
  size_type candidate_starts{};
  size_type candidate_ends{};
  size_type continuing_runs{};
  size_type continuing_rows{};
  size_type completed_runs{};
  size_type duplicate_rows{};
  size_type completed_rows{};
  size_type finish_runs{};
  size_type finish_rows{};
  size_type minimum_prefix{maximum_string_size};
  size_type maximum_prefix{};
};

struct remaining_bounds {
  size_type minimum{maximum_string_size};
  size_type maximum{};
};

struct endpoint_offset {
  size_type stride;
  size_type offset;

  __host__ __device__ size_type operator()(size_type segment) const
  {
    return segment * stride + offset;
  }
};

struct combine_remaining_bounds {
  __host__ __device__ remaining_bounds operator()(remaining_bounds lhs, remaining_bounds rhs) const
  {
    return {lhs.minimum < rhs.minimum ? lhs.minimum : rhs.minimum,
            lhs.maximum > rhs.maximum ? lhs.maximum : rhs.maximum};
  }
};

struct remaining_length {
  std::uint8_t const* byte_counts;

  __device__ remaining_bounds operator()(size_type row) const
  {
    auto const remaining = static_cast<size_type>(byte_counts[row]);
    return {remaining, remaining};
  }
};

__device__ inline bool strings_equal_after(column_device_view strings,
                                           size_type lhs,
                                           size_type rhs,
                                           size_type known_prefix_bytes);

__device__ inline size_type find_run_slot(size_type position,
                                          size_type const* run_begins,
                                          size_type const* run_ends,
                                          size_type num_runs)
{
  auto low  = size_type{0};
  auto high = num_runs;
  while (low < high) {
    auto const middle = low + (high - low) / 2;
    if (run_ends[middle] <= position) {
      low = middle + 1;
    } else {
      high = middle;
    }
  }
  return low < num_runs && run_begins[low] <= position ? low : invalid_index;
}

__device__ inline bool find_containing_run(size_type position,
                                           size_type const* run_begins,
                                           size_type const* run_ends,
                                           size_type num_runs,
                                           size_type size,
                                           size_type& begin,
                                           size_type& end)
{
  if (num_runs == 0) {
    begin = 0;
    end   = size;
    return position < size;
  }
  auto const low = find_run_slot(position, run_begins, run_ends, num_runs);
  if (low == invalid_index) { return false; }
  begin = run_begins[low];
  end   = run_ends[low];
  return true;
}

CUDF_KERNEL void reduce_run_remaining_lengths(remaining_length get_remaining,
                                              size_type const* indices,
                                              size_type size,
                                              size_type const* begins,
                                              size_type const* ends,
                                              size_type run_count,
                                              remaining_bounds* bounds)
{
  constexpr size_type tile_items = 1024;
  auto const tile_begin          = static_cast<size_type>(blockIdx.x) * tile_items;
  auto const tile_end            = tile_begin + min(size - tile_begin, tile_items);
  __shared__ size_type tile_run;
  if (threadIdx.x == 0) {
    auto const slot = find_run_slot(tile_begin, begins, ends, run_count);
    tile_run        = slot != invalid_index && ends[slot] >= tile_end ? slot : invalid_index;
  }
  __syncthreads();
  if (tile_run != invalid_index) {
    remaining_bounds local;
    for (auto position = int64_t{tile_begin} + threadIdx.x; position < tile_end;
         position += blockDim.x) {
      local = combine_remaining_bounds{}(local, get_remaining(indices[position]));
    }
    using block_reduce = cub::BlockReduce<remaining_bounds, 256>;
    __shared__ typename block_reduce::TempStorage scratch;
    auto const reduced = block_reduce(scratch).Reduce(local, combine_remaining_bounds{});
    if (threadIdx.x == 0) {
      atomicMin(&bounds[tile_run].minimum, reduced.minimum);
      atomicMax(&bounds[tile_run].maximum, reduced.maximum);
    }
  } else {
    // Only tiles crossing run boundaries need per-row atomics. Large runs otherwise contribute
    // one pair of bounds per tile, avoiding both serial walks and a contended atomic per row.
    for (auto position = int64_t{tile_begin} + threadIdx.x; position < tile_end;
         position += blockDim.x) {
      auto const slot = find_run_slot(static_cast<size_type>(position), begins, ends, run_count);
      if (slot == invalid_index) { continue; }
      auto const remaining = get_remaining(indices[position]);
      atomicMin(&bounds[slot].minimum, remaining.minimum);
      atomicMax(&bounds[slot].maximum, remaining.maximum);
    }
  }
}

CUDF_KERNEL void mark_tied_run_endpoints(std::uint64_t const* sorted_keys,
                                         size_type size,
                                         size_type const* previous_begins,
                                         size_type const* previous_ends,
                                         size_type previous_run_count,
                                         size_type* candidate_begins,
                                         size_type* candidate_ends,
                                         refinement_counts* counts)
{
  auto const position = cudf::detail::grid_1d::global_thread_id();
  if (position >= size) { return; }

  auto segment_begin = size_type{};
  auto segment_end   = size_type{};
  if (!find_containing_run(position,
                           previous_begins,
                           previous_ends,
                           previous_run_count,
                           size,
                           segment_begin,
                           segment_end)) {
    return;
  }

  auto const begins_tie =
    position + 1 < segment_end && sorted_keys[position] == sorted_keys[position + 1] &&
    (position == segment_begin || sorted_keys[position - 1] != sorted_keys[position]);
  auto const ends_tie =
    position > segment_begin && sorted_keys[position - 1] == sorted_keys[position] &&
    (position + 1 == segment_end || sorted_keys[position] != sorted_keys[position + 1]);
  if (begins_tie) {
    auto const slot        = atomicAdd(&counts->candidate_starts, size_type{1});
    candidate_begins[slot] = position;
  }
  if (ends_tie) {
    auto const slot      = atomicAdd(&counts->candidate_ends, size_type{1});
    candidate_ends[slot] = position + 1;
  }
}

template <bool eliminate_exact_duplicates>
CUDF_KERNEL void classify_tied_runs(remaining_bounds const* bounds,
                                    column_device_view strings,
                                    size_type const* indices,
                                    size_type const* candidate_begins,
                                    size_type const* candidate_ends,
                                    size_type candidate_count,
                                    size_type byte_offset,
                                    size_type radix_run_min,
                                    bool last_pass,
                                    bool trace,
                                    size_type* continuing_begins,
                                    size_type* continuing_ends,
                                    size_type* final_begins,
                                    size_type* final_ends,
                                    size_type* final_prefix_bytes,
                                    refinement_counts* refinement,
                                    finish_counts* finish)
{
  auto const run = static_cast<size_type>(blockIdx.x);
  if (run >= candidate_count) { return; }
  auto const begin = candidate_begins[run];
  auto const end   = candidate_ends[run];

  auto const minimum_bytes = bounds[run].minimum;
  auto const maximum_bytes = bounds[run].maximum;
  using block_reduce       = cub::BlockReduce<size_type, 256>;
  __shared__ typename block_reduce::TempStorage reduction_storage;

  auto const full_chunk    = minimum_bytes >= radix_prefix_bytes;
  auto const proven_prefix = full_chunk ? byte_offset + radix_prefix_bytes : byte_offset;
  if (trace && threadIdx.x == 0) {
    atomicMin(&refinement->minimum_prefix, proven_prefix);
    atomicMax(&refinement->maximum_prefix, proven_prefix);
  }
  if (maximum_bytes <= radix_prefix_bytes && minimum_bytes == maximum_bytes) {
    if (threadIdx.x == 0) {
      atomicAdd(&refinement->completed_runs, size_type{1});
      if (trace) { atomicAdd(&refinement->completed_rows, end - begin); }
    }
    return;
  }

  if (full_chunk && !last_pass && end - begin >= radix_run_min) {
    if (threadIdx.x != 0) { return; }
    auto const slot         = atomicAdd(&refinement->continuing_runs, size_type{1});
    continuing_begins[slot] = begin;
    continuing_ends[slot]   = end;
    atomicAdd(&refinement->continuing_rows, end - begin);
    return;
  }

  if constexpr (eliminate_exact_duplicates) {
    // Only terminal unresolved runs pay for exact verification. Comparing after the proven prefix
    // avoids rereading radix bytes without confusing a short value with a zero-padded longer one.
    auto mismatch = size_type{0};
    for (auto position = begin + static_cast<size_type>(threadIdx.x); position < end;
         position += static_cast<size_type>(blockDim.x)) {
      mismatch |= !strings_equal_after(strings, indices[begin], indices[position], proven_prefix);
    }
    __syncthreads();
    mismatch = block_reduce(reduction_storage).Reduce(mismatch, cuda::maximum<>{});
    if (threadIdx.x != 0) { return; }
    if (mismatch == 0) {
      atomicAdd(&refinement->completed_runs, size_type{1});
      atomicAdd(&refinement->duplicate_rows, end - begin);
      if (trace) { atomicAdd(&refinement->completed_rows, end - begin); }
      return;
    }
  } else {
    if (threadIdx.x != 0) { return; }
  }

  auto const slot          = atomicAdd(&finish->segments, size_type{1});
  auto const len           = end - begin;
  final_begins[slot]       = begin;
  final_ends[slot]         = end;
  final_prefix_bytes[slot] = proven_prefix;
  atomicAdd(&finish->rows, len);
  if (len <= warp_size) {
    atomicAdd(&finish->warp_segments, size_type{1});
  } else {
    auto const seg_chunks = (len + comparison_chunk_size - 1) / comparison_chunk_size;
    atomicAdd(&finish->chunks, seg_chunks);
    if (seg_chunks > 1) { atomicAdd(&finish->merge_chunks, seg_chunks); }
  }
  atomicMax(&finish->max_length, len);
  if (trace) {
    atomicAdd(&refinement->finish_runs, size_type{1});
    atomicAdd(&refinement->finish_rows, len);
  }
}

__device__ inline bool strings_equal_after(column_device_view strings,
                                           size_type lhs,
                                           size_type rhs,
                                           size_type known_prefix_bytes)
{
  auto const left  = strings.element<string_view>(lhs);
  auto const right = strings.element<string_view>(rhs);
  if (left.size_bytes() != right.size_bytes()) { return false; }
  for (auto byte = known_prefix_bytes; byte < left.size_bytes(); ++byte) {
    if (left.data()[byte] != right.data()[byte]) { return false; }
  }
  return true;
}

template <typename Offset>
CUDF_KERNEL __launch_bounds__(shuffle_block_size) void make_first_keys(Offset const* offsets,
                                                                       char const* chars,
                                                                       size_type size,
                                                                       std::uint64_t* keys,
                                                                       std::uint8_t* byte_counts)
{
  __shared__ __align__(16) Offset shared_offsets[strings_per_shuffle_cta + 1];
  __shared__ __align__(16) char shared_chars[shuffle_copy_bytes * shuffle_pipeline_stages];
  __shared__
    cuda::pipeline_shared_state<cuda::thread_scope::thread_scope_block, shuffle_pipeline_stages>
      pipeline_state;

  auto const block       = cooperative_groups::this_thread_block();
  auto pipeline          = cuda::make_pipeline(block, &pipeline_state);
  auto const block_begin = static_cast<size_type>(blockIdx.x) * strings_per_shuffle_cta;
  auto const block_size  = min(strings_per_shuffle_cta, size - block_begin);
  for (auto index = static_cast<size_type>(threadIdx.x); index <= block_size;
       index += static_cast<size_type>(blockDim.x)) {
    shared_offsets[index] = offsets[block_begin + index];
  }
  block.sync();

  auto const chars_begin = static_cast<Offset>(shared_offsets[0] & ~Offset{15});
  auto const chars_end   = shared_offsets[block_size];
  // A large-offset column can span more than INT32_MAX bytes within one CTA even when each
  // individual string fits size_type. Keep window arithmetic in the offsets' representation.
  auto const char_count = chars_end - chars_begin;
  auto const iterations = max(size_type{1},
                              static_cast<size_type>(char_count / shuffle_copy_bytes +
                                                     (char_count % shuffle_copy_bytes != 0)));
  auto next_copy        = size_type{0};

  auto issue_copy = [&](size_type stage) {
    auto const copied = Offset{next_copy} * shuffle_copy_bytes;
    auto const bytes =
      static_cast<size_type>(min(Offset{shuffle_copy_bytes}, max(Offset{0}, char_count - copied)));
    pipeline.producer_acquire();
    if (bytes == shuffle_copy_bytes) {
      // An explicit alignment proof enables the source's sixteen-byte vector copies for full
      // stages. Tail copies cannot make the same guarantee.
      cuda::memcpy_async(block,
                         reinterpret_cast<int4*>(shared_chars + stage * shuffle_copy_bytes),
                         reinterpret_cast<int4 const*>(chars + chars_begin + copied),
                         cuda::aligned_size_t<16>{static_cast<std::size_t>(bytes)},
                         pipeline);
    } else {
      cuda::memcpy_async(block,
                         shared_chars + stage * shuffle_copy_bytes,
                         chars + chars_begin + copied,
                         static_cast<std::size_t>(bytes),
                         pipeline);
    }
    pipeline.producer_commit();
    ++next_copy;
  };
  issue_copy(0);

  auto local_row  = static_cast<size_type>(threadIdx.x);
  auto byte       = size_type{0};
  auto key        = std::uint64_t{0};
  auto skip_empty = [&] {
    while (local_row < block_size && shared_offsets[local_row] == shared_offsets[local_row + 1]) {
      keys[block_begin + local_row]        = 0;
      byte_counts[block_begin + local_row] = 0;
      local_row += static_cast<size_type>(blockDim.x);
    }
  };
  skip_empty();

  for (auto iteration = size_type{0}; iteration < iterations; ++iteration) {
    auto const current_stage = iteration % shuffle_pipeline_stages;
    if (next_copy < iterations) { issue_copy(next_copy % shuffle_pipeline_stages); }
    pipeline.consumer_wait();
    auto const window_begin = Offset{iteration} * shuffle_copy_bytes;
    auto const window_end =
      window_begin + min(Offset{shuffle_copy_bytes}, char_count - window_begin);

    while (local_row < block_size) {
      auto const row_begin = shared_offsets[local_row] - chars_begin;
      auto const row_size =
        static_cast<size_type>(shared_offsets[local_row + 1] - shared_offsets[local_row]);
      auto const key_size = min(size_type{8}, row_size);
      if (row_begin + byte >= window_end) { break; }
      if (byte == 0 && key_size == radix_prefix_bytes && row_begin + key_size <= window_end) {
        auto const aligned_begin = row_begin & ~(radix_prefix_bytes - 1);
        auto const shift         = static_cast<unsigned int>((row_begin - aligned_begin) * 8);
        if (window_end - aligned_begin >= radix_prefix_bytes * (shift == 0 ? 1 : 2)) {
          auto const* words = reinterpret_cast<std::uint64_t const*>(
            shared_chars + current_stage * shuffle_copy_bytes + aligned_begin - window_begin);
          auto word = words[0] >> shift;
          if (shift != 0) { word |= words[1] << (64 - shift); }
          key  = byte_swap(word);
          byte = key_size;
        }
      }
      while (byte < key_size && row_begin + byte < window_end) {
        key = (key << 8) |
              static_cast<unsigned char>(
                shared_chars[current_stage * shuffle_copy_bytes + row_begin + byte - window_begin]);
        ++byte;
      }
      if (byte != key_size) { break; }
      keys[block_begin + local_row] = key << (8 * (8 - key_size));
      byte_counts[block_begin + local_row] =
        static_cast<std::uint8_t>(min(row_size, radix_prefix_bytes + 1));
      local_row += static_cast<size_type>(blockDim.x);
      byte = 0;
      key  = 0;
      skip_empty();
    }
    pipeline.consumer_release();
  }
}

template <typename Offset>
__device__ inline std::uint64_t load_prefix_word(char const* chars,
                                                 Offset start,
                                                 size_type rem_bytes,
                                                 Offset chars_limit)
{
  auto const key_size = min(radix_prefix_bytes, rem_bytes);
  if (key_size == 0) { return 0; }
  if (key_size == radix_prefix_bytes) {
    auto const aligned_start = start & ~Offset{radix_prefix_bytes - 1};
    auto const shift         = static_cast<unsigned int>((start - aligned_start) * 8);
    auto const* words        = reinterpret_cast<std::uint64_t const*>(chars + aligned_start);
    auto native_word         = words[0] >> shift;
    if (shift != 0) {
      // Reading a complete aligned word is safe only inside the chars allocation; a final
      // misaligned string may require tail-byte loads instead of overreading past chars_limit.
      if (chars_limit - aligned_start >= Offset{2 * radix_prefix_bytes}) {
        native_word |= words[1] << (64 - shift);
      } else {
        auto const loaded = radix_prefix_bytes - static_cast<size_type>(shift / 8);
        for (auto byte = loaded; byte < radix_prefix_bytes; ++byte) {
          native_word |= std::uint64_t{static_cast<unsigned char>(chars[start + byte])}
                         << (8 * byte);
        }
      }
    }
    return byte_swap(native_word);
  }
  std::uint64_t key = 0;
  for (size_type byte = 0; byte < key_size; ++byte) {
    key = (key << 8) | static_cast<unsigned char>(chars[start + byte]);
  }
  return key << (8 * (radix_prefix_bytes - key_size));
}

template <typename Offset>
CUDF_KERNEL void make_subsequent_keys(Offset const* offsets,
                                      char const* chars,
                                      size_type strings_offset,
                                      size_type const* indices,
                                      size_type const* run_begins,
                                      size_type const* run_ends,
                                      size_type num_runs,
                                      std::uint64_t* keys,
                                      std::uint8_t* byte_counts,
                                      size_type size,
                                      size_type byte_offset)
{
  auto const block_begin = static_cast<size_type>(blockIdx.x) * strings_per_shuffle_cta;
  auto const block_rows  = min(strings_per_shuffle_cta, size - block_begin);
  auto const block_end   = block_begin + block_rows;
  auto const lane        = static_cast<size_type>(threadIdx.x);
  auto const threads     = static_cast<size_type>(blockDim.x);
  __shared__ size_type first_run;
  __shared__ size_type last_run;
  __shared__ __align__(16) size_type block_indices[strings_per_shuffle_cta];
  if (lane == 0) {
    auto low  = size_type{0};
    auto high = num_runs;
    while (low < high) {
      auto const middle = low + (high - low) / 2;
      if (run_ends[middle] <= block_begin) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    first_run = low;
    high      = num_runs;
    while (low < high) {
      auto const middle = low + (high - low) / 2;
      if (run_begins[middle] < block_end) {
        low = middle + 1;
      } else {
        high = middle;
      }
    }
    last_run = low;
  }
  __syncthreads();
  if (num_runs > 0 && first_run == last_run) { return; }

  // The source amortizes each CTA over 2,048 rows. Shared index staging and a block-local run
  // interval avoid launching a CTA per 256 rows and searching every run for every input row.
  if (block_rows == strings_per_shuffle_cta) {
    auto const* input_vectors = reinterpret_cast<int4 const*>(indices + block_begin);
    auto* shared_vectors      = reinterpret_cast<int4*>(block_indices);
    for (auto index = lane; index < strings_per_shuffle_cta / 4; index += threads) {
      shared_vectors[index] = input_vectors[index];
    }
  } else {
    for (auto index = lane; index < block_rows; index += threads) {
      block_indices[index] = indices[block_begin + index];
    }
  }
  __syncthreads();

  auto const chars_limit = offsets[strings_offset + size];
  for (auto local_row = lane; local_row < block_rows; local_row += threads) {
    auto const position = block_begin + local_row;
    if (num_runs > 0 && find_run_slot(position,
                                      run_begins + first_run,
                                      run_ends + first_run,
                                      last_run - first_run) == invalid_index) {
      continue;
    }
    auto const row       = block_indices[local_row];
    auto const row_begin = offsets[strings_offset + row];
    auto const row_end   = offsets[strings_offset + row + 1];
    auto const remaining = static_cast<size_type>(
      row_end - row_begin > byte_offset ? row_end - row_begin - byte_offset : Offset{0});
    byte_counts[row] = static_cast<std::uint8_t>(min(radix_prefix_bytes + 1, remaining));
    keys[position]   = load_prefix_word(chars, row_begin + byte_offset, remaining, chars_limit);
  }
}

struct valid_row_predicate {
  __device__ bool operator()(size_type row) const { return not strings.is_null(row); }
  column_device_view strings;
};

struct null_row_predicate {
  __device__ bool operator()(size_type row) const { return strings.is_null(row); }
  column_device_view strings;
};

struct comparison_value {
  std::uint64_t sfx_key;
  size_type row;
  size_type bytes;
};

template <typename Offset>
__device__ comparison_value load_comparison_value(size_type row,
                                                  size_type known_prefix_bytes,
                                                  Offset chars_limit,
                                                  Offset const* offsets,
                                                  char const* chars)
{
  if (row == invalid_index) { return {0, row, 0}; }
  auto const begin = offsets[row];
  auto const bytes = static_cast<size_type>(offsets[row + 1] - begin) - known_prefix_bytes;
  return {load_prefix_word(chars, begin + known_prefix_bytes, bytes, chars_limit), row, bytes};
}

template <bool ascending, typename Offset>
__device__ inline bool tail_string_less(size_type lhs_row,
                                        Offset lhs_begin,
                                        size_type lhs_bytes,
                                        size_type rhs_row,
                                        Offset rhs_begin,
                                        size_type rhs_bytes,
                                        size_type known_prefix_bytes,
                                        char const* chars)
{
  if (lhs_bytes <= radix_prefix_bytes || rhs_bytes <= radix_prefix_bytes) {
    if (lhs_bytes != rhs_bytes) { return ascending ? lhs_bytes < rhs_bytes : rhs_bytes < lhs_bytes; }
    return lhs_row < rhs_row;
  }
  auto const skip   = known_prefix_bytes + radix_prefix_bytes;
  auto const l_tail = lhs_bytes - radix_prefix_bytes;
  auto const r_tail = rhs_bytes - radix_prefix_bytes;
  auto const common = min(l_tail, r_tail);
  auto const cmp    = string_view{chars + lhs_begin + skip, common}.compare(
    string_view{chars + rhs_begin + skip, common});
  if (cmp != 0) { return ascending ? cmp < 0 : cmp > 0; }
  if (l_tail != r_tail) { return ascending ? l_tail < r_tail : r_tail < l_tail; }
  return lhs_row < rhs_row;
}

template <bool ascending, typename Offset>
__device__ bool suffix_tie_less(size_type lhs_row,
                                size_type rhs_row,
                                size_type known_prefix_bytes,
                                Offset const* offsets,
                                char const* chars)
{
  auto const lhs_begin = offsets[lhs_row];
  auto const rhs_begin = offsets[rhs_row];
  auto const lhs_bytes = static_cast<size_type>(offsets[lhs_row + 1] - lhs_begin) - known_prefix_bytes;
  auto const rhs_bytes = static_cast<size_type>(offsets[rhs_row + 1] - rhs_begin) - known_prefix_bytes;
  return tail_string_less<ascending>(
    lhs_row, lhs_begin, lhs_bytes, rhs_row, rhs_begin, rhs_bytes, known_prefix_bytes, chars);
}

template <bool ascending, typename Offset>
__device__ bool stable_valid_string_less(comparison_value lhs,
                                         comparison_value rhs,
                                         size_type known_prefix_bytes,
                                         Offset const* offsets,
                                         char const* chars)
{
  if (lhs.sfx_key != rhs.sfx_key) {
    return ascending ? lhs.sfx_key < rhs.sfx_key : lhs.sfx_key > rhs.sfx_key;
  }
  if (lhs.bytes <= radix_prefix_bytes || rhs.bytes <= radix_prefix_bytes) {
    if (lhs.bytes != rhs.bytes) { return ascending ? lhs.bytes < rhs.bytes : rhs.bytes < lhs.bytes; }
    return lhs.row < rhs.row;
  }
  return tail_string_less<ascending>(lhs.row,
                                     offsets[lhs.row],
                                     lhs.bytes,
                                     rhs.row,
                                     offsets[rhs.row],
                                     rhs.bytes,
                                     known_prefix_bytes,
                                     chars);
}

template <bool ascending, typename Offset>
__device__ bool stable_string_less(comparison_value lhs,
                                   comparison_value rhs,
                                   size_type known_prefix_bytes,
                                   Offset const* offsets,
                                   char const* chars)
{
  if (lhs.row == invalid_index) { return false; }
  if (rhs.row == invalid_index) { return true; }
  return stable_valid_string_less<ascending>(lhs, rhs, known_prefix_bytes, offsets, chars);
}

struct alignas(16) finish_chunk_descriptor {
  size_type seg_begin;
  size_type seg_end;
  size_type chunk_idx;
  size_type prefix_bytes;
};

__host__ __device__ constexpr size_type merge_passes_for_chunks(size_type chunk_count)
{
  size_type passes = 0;
  for (size_type width = 1; width < chunk_count; width <<= 1) {
    ++passes;
  }
  return passes;
}

CUDF_KERNEL void expand_finish_chunks(size_type const* final_begins,
                                      size_type const* final_ends,
                                      size_type const* final_prefix_bytes,
                                      size_type num_segments,
                                      size_type* chunk_cursor,
                                      size_type* merge_cursor,
                                      finish_chunk_descriptor* chunks,
                                      finish_chunk_descriptor* merge_chunks)
{
  auto const segment = cudf::detail::grid_1d::global_thread_id();
  if (segment >= num_segments) { return; }
  auto const seg_begin = final_begins[segment];
  auto const seg_end   = final_ends[segment];
  auto const seg_len   = seg_end - seg_begin;
  if (seg_len <= warp_size) { return; }
  auto const prefix      = final_prefix_bytes[segment];
  auto const chunk_count = (seg_len + comparison_chunk_size - 1) / comparison_chunk_size;
  auto const base_slot   = atomicAdd(chunk_cursor, chunk_count);
  auto const merge_base  =
    (merge_chunks != chunks && chunk_count > 1) ? atomicAdd(merge_cursor, chunk_count) : base_slot;
  for (size_type c = 0; c < chunk_count; ++c) {
    auto const desc       = finish_chunk_descriptor{seg_begin, seg_end, c, prefix};
    chunks[base_slot + c] = desc;
    if (merge_chunks != chunks && chunk_count > 1) { merge_chunks[merge_base + c] = desc; }
  }
}

template <bool ascending, typename Offset>
__device__ inline comparison_value bitonic_step_warp(comparison_value my_val,
                                                     size_type sequence,
                                                     size_type stride,
                                                     size_type sort_limit,
                                                     size_type lane,
                                                     size_type known_prefix_bytes,
                                                     Offset const* offsets,
                                                     char const* chars)
{
  comparison_value const peer_val{__shfl_xor_sync(0xffffffffu, my_val.sfx_key, stride),
                                  __shfl_xor_sync(0xffffffffu, my_val.row, stride),
                                  __shfl_xor_sync(0xffffffffu, my_val.bytes, stride)};
  if (lane < sort_limit) {
    bool const want_min  = ((lane & sequence) == 0) == ((lane & stride) == 0);
    bool const take_peer = want_min ? stable_string_less<ascending>(
                                        peer_val, my_val, known_prefix_bytes, offsets, chars)
                                    : stable_string_less<ascending>(
                                        my_val, peer_val, known_prefix_bytes, offsets, chars);
    if (take_peer) { my_val = peer_val; }
  }
  return my_val;
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(256) void bitonic_sort_warp_segments(
  size_type* indices,
  size_type const* final_begins,
  size_type const* final_ends,
  size_type const* final_prefix_bytes,
  size_type num_segments,
  size_type col_size,
  Offset const* offsets,
  char const* chars)
{
  auto const seg =
    static_cast<size_type>(blockIdx.x * (blockDim.x / warp_size) + threadIdx.x / warp_size);
  if (seg >= num_segments) { return; }
  auto const begin  = final_begins[seg];
  auto const length = final_ends[seg] - begin;
  if (length > warp_size) { return; }

  auto const lane               = static_cast<size_type>(threadIdx.x & (warp_size - 1));
  auto const known_prefix_bytes = final_prefix_bytes[seg];
  auto const chars_limit        = offsets[col_size];
  auto my_val                   = load_comparison_value(
    lane < length ? indices[begin + lane] : invalid_index,
    known_prefix_bytes,
    chars_limit,
    offsets,
    chars);
  for (size_type sequence = 2; (sequence >> 1) < length; sequence <<= 1) {
    for (size_type stride = sequence >> 1; stride > 0; stride >>= 1) {
      my_val = bitonic_step_warp<ascending>(
        my_val, sequence, stride, warp_size, lane, known_prefix_bytes, offsets, chars);
    }
  }
  if (lane < length) { indices[begin + lane] = my_val.row; }
}

template <bool ascending, typename Offset>
__device__ comparison_value bitonic_sort_cta(comparison_value my_val,
                                             comparison_value* smem_vals,
                                             size_type length,
                                             size_type lane,
                                             size_type known_prefix_bytes,
                                             Offset const* offsets,
                                             char const* chars)
{
  auto sort_size = comparison_chunk_size;
  if (length < comparison_chunk_size) {
    sort_size = length - 1;
    sort_size |= sort_size >> 1;
    sort_size |= sort_size >> 2;
    sort_size |= sort_size >> 4;
    sort_size |= sort_size >> 8;
    sort_size |= sort_size >> 16;
    ++sort_size;
  }
  for (size_type sequence = 2; sequence <= sort_size; sequence <<= 1) {
    for (size_type stride = sequence >> 1; stride >= warp_size; stride >>= 1) {
      smem_vals[lane] = my_val;
      __syncthreads();
      if (lane < sort_size) {
        auto const peer_val = smem_vals[lane ^ stride];
        bool const want_min = ((lane & sequence) == 0) == ((lane & stride) == 0);
        bool const take_peer =
          want_min ? stable_string_less<ascending>(
                       peer_val, my_val, known_prefix_bytes, offsets, chars)
                   : stable_string_less<ascending>(
                       my_val, peer_val, known_prefix_bytes, offsets, chars);
        if (take_peer) { my_val = peer_val; }
      }
      __syncthreads();
    }
    for (size_type stride = min(sequence >> 1, warp_size >> 1); stride > 0; stride >>= 1) {
      my_val = bitonic_step_warp<ascending>(
        my_val, sequence, stride, sort_size, lane, known_prefix_bytes, offsets, chars);
    }
  }
  return my_val;
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(comparison_chunk_size, 2) void bitonic_sort_single_chunks(
  size_type* indices,
  size_type const* final_begins,
  size_type const* final_ends,
  size_type const* final_prefix_bytes,
  size_type col_size,
  Offset const* offsets,
  char const* chars)
{
  __shared__ comparison_value values[comparison_chunk_size];
  auto const seg                = static_cast<size_type>(blockIdx.x);
  auto const lane               = static_cast<size_type>(threadIdx.x);
  auto const begin              = final_begins[seg];
  auto const length             = final_ends[seg] - begin;
  auto const known_prefix_bytes = final_prefix_bytes[seg];
  auto const chars_limit        = offsets[col_size];
  auto my_val                   = load_comparison_value(
    lane < length ? indices[begin + lane] : invalid_index,
    known_prefix_bytes,
    chars_limit,
    offsets,
    chars);
  my_val = bitonic_sort_cta<ascending>(
    my_val, values, length, lane, known_prefix_bytes, offsets, chars);
  if (lane < length) { indices[begin + lane] = my_val.row; }
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(comparison_chunk_size, 2) void bitonic_sort_finish_chunks(
  size_type* primary_indices,
  size_type* alternate_indices,
  std::uint64_t* primary_keys,
  std::uint64_t* alternate_keys,
  finish_chunk_descriptor const* chunks,
  size_type col_size,
  Offset const* offsets,
  char const* chars)
{
  __shared__ comparison_value values[comparison_chunk_size];
  auto const desc        = chunks[blockIdx.x];
  auto const lane        = static_cast<size_type>(threadIdx.x);
  auto const seg_len     = desc.seg_end - desc.seg_begin;
  auto const chunk_count = (seg_len + comparison_chunk_size - 1) / comparison_chunk_size;
  auto const begin       = desc.seg_begin + desc.chunk_idx * comparison_chunk_size;
  auto const length      = min(comparison_chunk_size, desc.seg_end - begin);
  auto const chars_limit = offsets[col_size];
  auto my_val            = load_comparison_value(
    lane < length ? primary_indices[begin + lane] : invalid_index,
    desc.prefix_bytes,
    chars_limit,
    offsets,
    chars);
  my_val = bitonic_sort_cta<ascending>(
    my_val, values, length, lane, desc.prefix_bytes, offsets, chars);
  if (lane < length) {
    auto const num_passes = merge_passes_for_chunks(chunk_count);
    auto* dst_rows        = (num_passes & 1) ? alternate_indices : primary_indices;
    dst_rows[begin + lane] = my_val.row;
    if (num_passes > 0) {
      auto* dst_keys         = (num_passes & 1) ? alternate_keys : primary_keys;
      dst_keys[begin + lane] = my_val.sfx_key;
    }
  }
}

template <bool ascending, typename Offset>
__device__ inline bool key_row_less(std::uint64_t lhs_key,
                                    size_type lhs_row,
                                    std::uint64_t rhs_key,
                                    size_type rhs_row,
                                    size_type prefix_bytes,
                                    Offset const* offsets,
                                    char const* chars)
{
  if (lhs_key != rhs_key) { return ascending ? lhs_key < rhs_key : lhs_key > rhs_key; }
  return suffix_tie_less<ascending>(lhs_row, rhs_row, prefix_bytes, offsets, chars);
}

template <bool ascending, typename Offset>
__device__ size_type merge_path_keys(std::uint64_t const* left_keys,
                                     size_type const* left_rows,
                                     size_type left_count,
                                     std::uint64_t const* right_keys,
                                     size_type const* right_rows,
                                     size_type right_count,
                                     size_type diag,
                                     size_type prefix_bytes,
                                     Offset const* offsets,
                                     char const* chars)
{
  auto low  = diag < right_count ? size_type{0} : diag - right_count;
  auto high = min(diag, left_count);
  while (low < high) {
    auto const mid   = low + (high - low) / 2;
    auto const r_idx = diag - 1 - mid;
    if (key_row_less<ascending>(right_keys[r_idx],
                                right_rows[r_idx],
                                left_keys[mid],
                                left_rows[mid],
                                prefix_bytes,
                                offsets,
                                chars)) {
      high = mid;
    } else {
      low = mid + 1;
    }
  }
  return low;
}

template <bool ascending, typename Offset>
__device__ size_type warp_merge_path_keys(std::uint64_t const* left_keys,
                                          size_type const* left_rows,
                                          size_type left_count,
                                          std::uint64_t const* right_keys,
                                          size_type const* right_rows,
                                          size_type right_count,
                                          size_type diag,
                                          size_type prefix_bytes,
                                          size_type wlane,
                                          Offset const* offsets,
                                          char const* chars)
{
  auto low  = diag < right_count ? size_type{0} : diag - right_count;
  auto high = min(diag, left_count);
  while (high - low > warp_size) {
    auto const span  = high - low;
    auto const probe = low + static_cast<size_type>((std::int64_t{span} * (wlane + 1)) / 33);
    auto const r_idx = diag - 1 - probe;
    bool const r_lt_l = key_row_less<ascending>(right_keys[r_idx],
                                                right_rows[r_idx],
                                                left_keys[probe],
                                                left_rows[probe],
                                                prefix_bytes,
                                                offsets,
                                                chars);
    auto const mask       = __ballot_sync(0xffffffffu, r_lt_l);
    auto const first_true = mask == 0 ? warp_size : static_cast<size_type>(__ffs(mask) - 1);
    high                  = first_true < warp_size
                              ? low + static_cast<size_type>((std::int64_t{span} * (first_true + 1)) / 33)
                              : high;
    low                   = first_true > 0
                              ? low + static_cast<size_type>((std::int64_t{span} * first_true) / 33) + 1
                              : low;
  }
  if (low < high) {
    auto const span = high - low;
    bool r_lt_l     = true;
    if (wlane < span) {
      auto const probe = low + wlane;
      auto const r_idx = diag - 1 - probe;
      r_lt_l           = key_row_less<ascending>(right_keys[r_idx],
                                       right_rows[r_idx],
                                       left_keys[probe],
                                       left_rows[probe],
                                       prefix_bytes,
                                       offsets,
                                       chars);
    }
    auto const mask = __ballot_sync(0xffffffffu, r_lt_l);
    low += mask == 0 ? warp_size : static_cast<size_type>(__ffs(mask) - 1);
  }
  return low;
}

template <bool ascending, typename Offset>
CUDF_KERNEL __launch_bounds__(comparison_chunk_size, 2) void merge_finish_tiles(
  size_type* primary_indices,
  size_type* alternate_indices,
  std::uint64_t* primary_keys,
  std::uint64_t* alternate_keys,
  finish_chunk_descriptor const* merge_chunks,
  size_type pass,
  Offset const* offsets,
  char const* chars)
{
  __shared__ std::uint64_t smem_keys[comparison_chunk_size];
  __shared__ size_type smem_rows[comparison_chunk_size];
  __shared__ size_type a_bounds[2];

  auto const desc         = merge_chunks[blockIdx.x];
  auto const seg_len      = desc.seg_end - desc.seg_begin;
  auto const chunk_count  = (seg_len + comparison_chunk_size - 1) / comparison_chunk_size;
  auto const total_passes = merge_passes_for_chunks(chunk_count);
  if (pass >= total_passes) { return; }

  auto const lane        = static_cast<size_type>(threadIdx.x);
  auto const rem_passes  = total_passes - pass;
  auto const* src_rows   = (rem_passes & 1) ? alternate_indices : primary_indices;
  auto* dst_rows         = (rem_passes & 1) ? primary_indices : alternate_indices;
  auto const* src_keys   = (rem_passes & 1) ? alternate_keys : primary_keys;
  auto* dst_keys         = (rem_passes & 1) ? primary_keys : alternate_keys;
  auto const tile_offset = desc.chunk_idx * comparison_chunk_size;
  auto const tile_len    = min(comparison_chunk_size, seg_len - tile_offset);
  auto const run_width   = std::int64_t{comparison_chunk_size} << pass;
  auto const pair_width  = 2 * run_width;
  auto const pair_offset =
    static_cast<size_type>((std::int64_t{tile_offset} / pair_width) * pair_width);
  auto const left_begin = desc.seg_begin + pair_offset;
  auto const middle =
    static_cast<size_type>(min(std::int64_t{desc.seg_end}, std::int64_t{left_begin} + run_width));
  auto const right_end =
    static_cast<size_type>(min(std::int64_t{desc.seg_end}, std::int64_t{left_begin} + pair_width));

  if (middle >= right_end) {
    if (lane < tile_len) {
      auto const pos = desc.seg_begin + tile_offset + lane;
      dst_rows[pos]  = src_rows[pos];
      if (rem_passes > 1) { dst_keys[pos] = src_keys[pos]; }
    }
    return;
  }

  auto const n_left  = middle - left_begin;
  auto const n_right = right_end - middle;
  auto const diag0   = tile_offset - pair_offset;
  auto const diag1   = diag0 + tile_len;
  if (lane < 2 * warp_size) {
    auto const wid   = lane / warp_size;
    auto const wlane = lane & (warp_size - 1);
    auto const bound = warp_merge_path_keys<ascending>(src_keys + left_begin,
                                                       src_rows + left_begin,
                                                       n_left,
                                                       src_keys + middle,
                                                       src_rows + middle,
                                                       n_right,
                                                       wid == 0 ? diag0 : diag1,
                                                       desc.prefix_bytes,
                                                       wlane,
                                                       offsets,
                                                       chars);
    if (wlane == 0) { a_bounds[wid] = bound; }
  }
  __syncthreads();

  auto const a0       = a_bounds[0];
  auto const a1       = a_bounds[1];
  auto const b0       = diag0 - a0;
  auto const local_na = a1 - a0;
  auto const local_nb = tile_len - local_na;
  if (lane < tile_len) {
    auto const gpos =
      lane < local_na ? (left_begin + a0 + lane) : (middle + b0 + (lane - local_na));
    smem_keys[lane] = src_keys[gpos];
    smem_rows[lane] = src_rows[gpos];
  }
  __syncthreads();

  if (lane < tile_len) {
    auto const local_a = merge_path_keys<ascending>(smem_keys,
                                                    smem_rows,
                                                    local_na,
                                                    smem_keys + local_na,
                                                    smem_rows + local_na,
                                                    local_nb,
                                                    lane,
                                                    desc.prefix_bytes,
                                                    offsets,
                                                    chars);
    auto const local_b = lane - local_a;
    bool const take_b  = (local_a >= local_na) ||
                        (local_b < local_nb &&
                         key_row_less<ascending>(smem_keys[local_na + local_b],
                                                 smem_rows[local_na + local_b],
                                                 smem_keys[local_a],
                                                 smem_rows[local_a],
                                                 desc.prefix_bytes,
                                                 offsets,
                                                 chars));
    auto const chosen_idx = take_b ? (local_na + local_b) : local_a;
    auto const out_pos    = desc.seg_begin + tile_offset + lane;
    dst_rows[out_pos]     = smem_rows[chosen_idx];
    if (rem_passes > 1) { dst_keys[out_pos] = smem_keys[chosen_idx]; }
  }
}

inline void segmented_key_sort(cub::DoubleBuffer<std::uint64_t>& keys,
                               cub::DoubleBuffer<size_type>& values,
                               size_type size,
                               size_type num_segments,
                               size_type const* segment_begins,
                               size_type const* segment_ends,
                               bool ascending,
                               rmm::device_buffer& temp_storage,
                               cuda::stream_ref stream)
{
  std::size_t temp_storage_bytes = 0;
  auto invoke                    = [&](void* temp_storage) {
    if (ascending) {
      return cub::DeviceSegmentedSort::StableSortPairs(temp_storage,
                                                       temp_storage_bytes,
                                                       keys,
                                                       values,
                                                       size,
                                                       num_segments,
                                                       segment_begins,
                                                       segment_ends,
                                                       stream.get());
    }
    return cub::DeviceSegmentedSort::StableSortPairsDescending(temp_storage,
                                                               temp_storage_bytes,
                                                               keys,
                                                               values,
                                                               size,
                                                               num_segments,
                                                               segment_begins,
                                                               segment_ends,
                                                               stream.get());
  };
  CUDF_CUDA_TRY(invoke(nullptr));
  if (temp_storage_bytes > temp_storage.size()) {
    temp_storage =
      rmm::device_buffer(temp_storage_bytes, stream, cudf::get_current_device_resource_ref());
  }
  CUDF_CUDA_TRY(invoke(temp_storage.data()));
}

inline void global_radix_sort(cub::DoubleBuffer<std::uint64_t>& keys,
                              cub::DoubleBuffer<size_type>& values,
                              size_type size,
                              bool ascending,
                              rmm::device_buffer& temp_storage,
                              cuda::stream_ref stream)
{
  std::size_t temp_storage_bytes = 0;
  auto invoke                    = [&](void* storage) {
    if (ascending) {
      return cub::DeviceRadixSort::SortPairs(
        storage, temp_storage_bytes, keys, values, size, 0, 64, stream.get());
    }
    return cub::DeviceRadixSort::SortPairsDescending(
      storage, temp_storage_bytes, keys, values, size, 0, 64, stream.get());
  };
  CUDF_CUDA_TRY(invoke(nullptr));
  if (temp_storage_bytes > temp_storage.size()) {
    temp_storage =
      rmm::device_buffer(temp_storage_bytes, stream, cudf::get_current_device_resource_ref());
  }
  CUDF_CUDA_TRY(invoke(temp_storage.data()));
}

/**
 * @brief Sort string row indices using iterative big-endian prefix refinement.
 *
 * Global/segmented 8-byte prefix sorting and tied-run refinement narrow active prefixes, followed
 * by warp-register / CTA bitonic sorting with cached 8-byte suffix keys and iterative Merge-Path
 * tile merging for multi-chunk segments.
 */
template <typename Comparator>
void sorted_order(column_view const& input,
                  mutable_column_view& output,
                  bool ascending,
                  null_order null_precedence,
                  Comparator comparator,
                  segmented_string_sort_config const& tuning,
                  cuda::stream_ref stream)
{
  auto const size         = input.size();
  auto const temp_mr      = cudf::get_current_device_resource_ref();
  auto const strings_view = strings_column_view{input};
  auto const offsets      = strings_view.offsets();
  auto const chars        = strings_view.chars_begin(stream);
  auto const exec         = rmm::exec_policy_nosync(stream, temp_mr);
  auto const valid_size   = size - input.null_count();
  auto const null_size    = size - valid_size;
  auto indices_a          = rmm::device_uvector<size_type>(valid_size, stream, temp_mr);
  auto indices_b          = rmm::device_uvector<size_type>(valid_size, stream, temp_mr);
  auto null_indices       = rmm::device_uvector<size_type>(null_size, stream, temp_mr);
  auto const rows         = cuda::counting_iterator<size_type>{0};
  if (null_size == 0) {
    thrust::sequence(exec, indices_a.begin(), indices_a.end(), 0);
  } else {
    thrust::copy_if(
      exec, rows, rows + size, indices_a.begin(), valid_row_predicate{comparator.d_column});
    thrust::copy_if(
      exec, rows, rows + size, null_indices.begin(), null_row_predicate{comparator.d_column});
  }

  auto const maximum_radix_passes = static_cast<size_type>(tuning.lexic_precision);
  auto synchronization_points     = size_type{0};
  auto trace_readbacks            = size_type{0};
  auto const radix_run_min        = static_cast<size_type>(tuning.radix_run_min);
  if (tuning.trace) {
    std::fprintf(stderr,
                 "segmented-string-sort bytes=%d precision=%d radix-run-min=%d "
                 "exact-duplicates=%d valid=%d nulls=%d\n",
                 radix_prefix_bytes,
                 maximum_radix_passes,
                 tuning.radix_run_min,
                 tuning.eliminate_exact_duplicates,
                 valid_size,
                 null_size);
  }

  // Extraction already knows each length. A clipped byte-count sidecar avoids random offset
  // gathers after sorting; nine distinguishes a full nonterminal chunk from terminal lengths
  // zero through eight. The unused tail of the key allocation survives radix and bounds reuse.
  auto const sidecar_words =
    (static_cast<std::size_t>(size) + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t);
  auto keys_in = rmm::device_uvector<std::uint64_t>(
    static_cast<std::size_t>(valid_size) + sidecar_words, stream, temp_mr);
  auto keys_out     = rmm::device_uvector<std::uint64_t>(valid_size, stream, temp_mr);
  auto* byte_counts = reinterpret_cast<std::uint8_t*>(keys_in.data() + valid_size);

  // Continuing runs contain at least radix_run_min rows; cutoff runs never enter these arrays.
  // Reserve one slot for the virtual first-pass run even on smaller inputs.
  auto const maximum_continuing_runs = std::max(size_type{1}, valid_size / radix_run_min);
  auto begins_a = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto ends_a   = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto begins_b = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);
  auto ends_b   = rmm::device_uvector<size_type>(maximum_continuing_runs, stream, temp_mr);

  auto const endpoint_capacity = valid_size / 2;
  auto run_endpoints = rmm::device_uvector<size_type>(2 * endpoint_capacity, stream, temp_mr);
  auto* run_begins   = run_endpoints.data();
  auto* run_ends     = endpoint_capacity > 0 ? run_begins + endpoint_capacity : run_begins;

  // Every recorded final segment contains at least two rows, so half the row count is a tight
  // upper bound.
  auto const maximum_finish_items = valid_size / 2;
  auto final_begins       = rmm::device_uvector<size_type>(maximum_finish_items, stream, temp_mr);
  auto final_ends         = rmm::device_uvector<size_type>(maximum_finish_items, stream, temp_mr);
  auto final_prefix_bytes = rmm::device_uvector<size_type>(maximum_finish_items, stream, temp_mr);
  auto counts = cudf::detail::device_scalar<finish_counts>(finish_counts{}, stream, temp_mr);
  auto refinement =
    cudf::detail::device_scalar<refinement_counts>(refinement_counts{}, stream, temp_mr);

  thrust::fill_n(exec, begins_a.begin(), 1, size_type{0});
  thrust::fill_n(exec, ends_a.begin(), 1, valid_size);

  auto* current_indices        = indices_a.data();
  auto* other_indices          = indices_b.data();
  auto* current_begins         = begins_a.data();
  auto* current_ends           = ends_a.data();
  auto* next_begins            = begins_b.data();
  auto* next_ends              = ends_b.data();
  auto const config            = cudf::detail::grid_1d{valid_size, 256};
  auto const first_pass_config = cudf::detail::grid_1d{
    valid_size, shuffle_block_size, strings_per_shuffle_cta / shuffle_block_size};
  auto cub_temp_storage = rmm::device_buffer{};
  size_type num_segments{1};
  // This counts algorithm-visible workspace allocations rather than upstream pool growth. It makes
  // stage-to-stage buffer lifetime changes observable without replacing the caller's memory
  // resource.
  auto allocation_count = size_type{14 + (null_indices.size() > 0 ? 1 : 0)};
  auto active_rows      = valid_size;

  for (size_type pass = 0; pass < maximum_radix_passes && num_segments > 0; ++pass) {
    auto const launch_keys = [&]<typename Offset>() {
      auto const* typed_offsets = offsets.head<Offset>() + input.offset();
      if (pass == 0 && null_size == 0) {
        make_first_keys<Offset>
          <<<first_pass_config.num_blocks,
             first_pass_config.num_threads_per_block,
             0,
             stream.get()>>>(typed_offsets, chars, valid_size, keys_in.data(), byte_counts);
      } else {
        make_subsequent_keys<Offset><<<first_pass_config.num_blocks,
                                       first_pass_config.num_threads_per_block,
                                       0,
                                       stream.get()>>>(offsets.head<Offset>(),
                                                       chars,
                                                       input.offset(),
                                                       current_indices,
                                                       current_begins,
                                                       current_ends,
                                                       pass == 0 ? size_type{0} : num_segments,
                                                       keys_in.data(),
                                                       byte_counts,
                                                       valid_size,
                                                       pass * radix_prefix_bytes);
      }
    };
    if (offsets.type().id() == type_id::INT64) {
      launch_keys.template operator()<int64_t>();
    } else {
      launch_keys.template operator()<size_type>();
    }
    CUDF_CUDA_TRY(cudaGetLastError());
    auto const cub_storage_bytes_before = cub_temp_storage.size();
    // Reusing both pairs lets CUB avoid row-sized fixed-output scratch. Only valid_size keys are
    // exposed, so the original-row byte-count sidecar at the tail of keys_in remains untouched.
    auto key_buffers   = cub::DoubleBuffer<std::uint64_t>{keys_in.data(), keys_out.data()};
    auto value_buffers = cub::DoubleBuffer<size_type>{current_indices, other_indices};
    if (pass == 0) {
      global_radix_sort(
        key_buffers, value_buffers, valid_size, ascending, cub_temp_storage, stream);
    } else {
      CUDF_CUDA_TRY(cudf::detail::memcpy_async(
        other_indices, current_indices, sizeof(size_type) * valid_size, stream));
      // The source lets CUB choose its result buffer, avoiding fixed-output copies and row-sized
      // scratch. Both index buffers contain inactive rows because CUB only touches active runs.
      segmented_key_sort(key_buffers,
                         value_buffers,
                         valid_size,
                         num_segments,
                         current_begins,
                         current_ends,
                         ascending,
                         cub_temp_storage,
                         stream);
    }
    auto* sorted_keys = key_buffers.Current();
    if (value_buffers.Current() != current_indices) { std::swap(current_indices, other_indices); }
    if (cub_temp_storage.size() > cub_storage_bytes_before) { ++allocation_count; }
    auto const radix_scratch_capacity = cub_temp_storage.size();

    refinement.set_value_async(refinement_counts{}, stream);
    auto const previous_run_count = pass == 0 ? size_type{0} : num_segments;
    mark_tied_run_endpoints<<<config.num_blocks, config.num_threads_per_block, 0, stream.get()>>>(
      sorted_keys,
      valid_size,
      current_begins,
      current_ends,
      previous_run_count,
      run_begins,
      run_ends,
      refinement.data());
    CUDF_CUDA_TRY(cudaGetLastError());

    auto observed = refinement.value(stream);
    ++synchronization_points;
    CUDF_EXPECTS(observed.candidate_starts == observed.candidate_ends,
                 "Segmented string sort produced mismatched run endpoints");
    auto const candidate_count = observed.candidate_starts;
    if (candidate_count > 0) {
      auto* ordered_begins = run_begins;
      auto* ordered_ends   = run_ends;
      if (candidate_count > 1) {
        // Disjoint runs have the same begin/end order. Batching their independent endpoint sorts
        // matches the source pipeline and avoids two separate sorting workspaces and launches.
        // Prefix keys are dead after endpoint detection, so a key buffer holds the output.
        ordered_begins    = reinterpret_cast<size_type*>(keys_out.data());
        ordered_ends      = ordered_begins + endpoint_capacity;
        auto const begins = cudf::detail::make_counting_transform_iterator(
          size_type{0}, endpoint_offset{endpoint_capacity, 0});
        auto const ends = cudf::detail::make_counting_transform_iterator(
          size_type{0}, endpoint_offset{endpoint_capacity, candidate_count});
        std::size_t endpoint_sort_bytes = 0;
        auto const sort_endpoints       = [&](void* storage) {
          return cub::DeviceSegmentedSort::SortKeys(storage,
                                                    endpoint_sort_bytes,
                                                    run_endpoints.data(),
                                                    ordered_begins,
                                                    2 * endpoint_capacity,
                                                    2,
                                                    begins,
                                                    ends,
                                                    stream.get());
        };
        CUDF_CUDA_TRY(sort_endpoints(nullptr));
        if (endpoint_sort_bytes > cub_temp_storage.size()) {
          cub_temp_storage = rmm::device_buffer(endpoint_sort_bytes, stream, temp_mr);
          ++allocation_count;
        }
        CUDF_CUDA_TRY(sort_endpoints(cub_temp_storage.data()));
      }
      // A run can span the entire column. Tiling distributes its length proof across blocks instead
      // of making one classification block walk millions of rows. Prefix keys are dead
      // until the next extraction, so their storage holds these two-word bounds without allocation.
      static_assert(sizeof(remaining_bounds) == sizeof(std::uint64_t));
      auto* bounds = reinterpret_cast<remaining_bounds*>(keys_in.data());
      thrust::fill_n(exec, bounds, candidate_count, remaining_bounds{});
      auto const bounds_config = cudf::detail::grid_1d{valid_size, 256, 4};
      reduce_run_remaining_lengths<<<bounds_config.num_blocks,
                                     bounds_config.num_threads_per_block,
                                     0,
                                     stream.get()>>>(remaining_length{byte_counts},
                                                     current_indices,
                                                     valid_size,
                                                     ordered_begins,
                                                     ordered_ends,
                                                     candidate_count,
                                                     bounds);
      auto const last_pass             = pass + 1 == maximum_radix_passes;
      auto const launch_classification = [&]<bool eliminate_duplicates>() {
        classify_tied_runs<eliminate_duplicates>
          <<<candidate_count, 256, 0, stream.get()>>>(bounds,
                                                      comparator.d_column,
                                                      current_indices,
                                                      ordered_begins,
                                                      ordered_ends,
                                                      candidate_count,
                                                      pass * radix_prefix_bytes,
                                                      radix_run_min,
                                                      last_pass,
                                                      tuning.trace,
                                                      next_begins,
                                                      next_ends,
                                                      final_begins.data(),
                                                      final_ends.data(),
                                                      final_prefix_bytes.data(),
                                                      refinement.data(),
                                                      counts.data());
      };
      if (tuning.eliminate_exact_duplicates) {
        launch_classification.template operator()<true>();
      } else {
        launch_classification.template operator()<false>();
      }
      CUDF_CUDA_TRY(cudaGetLastError());
    }

    // No next-pass count is needed after the final pass or when no tied run was found.
    // Trace alone may request classification counters that ordinary sorting never reads back.
    if (candidate_count > 0 && (pass + 1 < maximum_radix_passes || tuning.trace)) {
      observed = refinement.value(stream);
      ++synchronization_points;
      if (pass + 1 == maximum_radix_passes && tuning.trace) { ++trace_readbacks; }
    }
    num_segments = observed.continuing_runs;
    if (num_segments > 0) {
      thrust::sort_by_key(exec, next_begins, next_begins + num_segments, next_ends);
    }
    if (tuning.trace) {
      auto const singleton_rows =
        active_rows - observed.continuing_rows - observed.finish_rows - observed.completed_rows;
      std::fprintf(stderr,
                   "segmented-string-sort pass=%d active-rows=%d tied-runs=%d "
                   "continuing-runs=%d continuing-rows=%d completed-runs=%d completed-rows=%d "
                   "singleton-runs=%d "
                   "finish-runs=%d finish-rows=%d prefix-min=%d prefix-max=%d duplicate-rows=%d "
                   "allocations=%d sync-points=%d trace-readbacks=%d "
                   "radix-scratch-capacity=%zu scratch-capacity=%zu\n",
                   pass,
                   active_rows,
                   candidate_count,
                   observed.continuing_runs,
                   observed.continuing_rows,
                   observed.completed_runs + singleton_rows,
                   observed.completed_rows + singleton_rows,
                   singleton_rows,
                   observed.finish_runs,
                   observed.finish_rows,
                   candidate_count > 0 ? observed.minimum_prefix : 0,
                   observed.maximum_prefix,
                   observed.duplicate_rows,
                   allocation_count,
                   synchronization_points,
                   trace_readbacks,
                   radix_scratch_capacity,
                   cub_temp_storage.size());
    }

    std::swap(current_begins, next_begins);
    std::swap(current_ends, next_ends);
    active_rows = observed.continuing_rows;
  }

  // Transfer the finish launch metadata together after refinement.
  auto const finish = counts.value(stream);
  ++synchronization_points;
  auto const total_chunks = finish.chunks;
  if (finish.segments > 0) {
    auto chunk_descriptors = rmm::device_uvector<finish_chunk_descriptor>(
      (total_chunks > 0 && (finish.merge_chunks > 0 || finish.warp_segments > 0)) ? total_chunks
                                                                                  : 0,
      stream,
      temp_mr);
    if (chunk_descriptors.size() > 0) { ++allocation_count; }
    auto merge_descriptors = rmm::device_uvector<finish_chunk_descriptor>(
      (finish.merge_chunks > 0 && finish.merge_chunks < total_chunks) ? finish.merge_chunks : 0,
      stream,
      temp_mr);
    if (merge_descriptors.size() > 0) { ++allocation_count; }
    auto* merge_desc_ptr =
      merge_descriptors.size() > 0 ? merge_descriptors.data() : chunk_descriptors.data();

    if (chunk_descriptors.size() > 0) {
      // Reuse run_endpoints[0..1] as atomic cursors for chunk & merge descriptor emission.
      CUDF_CUDA_TRY(cudaMemsetAsync(run_endpoints.data(), 0, 2 * sizeof(size_type), stream.get()));
      auto const chunk_config = cudf::detail::grid_1d{finish.segments, 256};
      expand_finish_chunks<<<chunk_config.num_blocks,
                             chunk_config.num_threads_per_block,
                             0,
                             stream.get()>>>(final_begins.data(),
                                             final_ends.data(),
                                             final_prefix_bytes.data(),
                                             finish.segments,
                                             run_endpoints.data(),
                                             run_endpoints.data() + 1,
                                             chunk_descriptors.data(),
                                             merge_desc_ptr);
    }

    auto const max_chunks =
      (finish.max_length + comparison_chunk_size - 1) / comparison_chunk_size;
    auto const num_merge_passes =
      finish.merge_chunks > 0 ? merge_passes_for_chunks(max_chunks) : size_type{0};

    auto const launch_all_finish = [&]<bool sort_ascending, typename Offset>() {
      auto const* typed_offsets = offsets.head<Offset>() + input.offset();
      if (finish.warp_segments > 0) {
        constexpr size_type warps_per_block = 256 / warp_size;
        auto const num_warp_blocks =
          (finish.segments + warps_per_block - 1) / warps_per_block;
        bitonic_sort_warp_segments<sort_ascending>
          <<<num_warp_blocks, 256, 0, stream.get()>>>(current_indices,
                                                      final_begins.data(),
                                                      final_ends.data(),
                                                      final_prefix_bytes.data(),
                                                      finish.segments,
                                                      size,
                                                      typed_offsets,
                                                      chars);
      }
      if (total_chunks > 0) {
        if (chunk_descriptors.size() == 0) {
          bitonic_sort_single_chunks<sort_ascending>
            <<<finish.segments, comparison_chunk_size, 0, stream.get()>>>(current_indices,
                                                                          final_begins.data(),
                                                                          final_ends.data(),
                                                                          final_prefix_bytes.data(),
                                                                          size,
                                                                          typed_offsets,
                                                                          chars);
        } else {
          bitonic_sort_finish_chunks<sort_ascending>
            <<<total_chunks, comparison_chunk_size, 0, stream.get()>>>(current_indices,
                                                                       other_indices,
                                                                       keys_in.data(),
                                                                       keys_out.data(),
                                                                       chunk_descriptors.data(),
                                                                       size,
                                                                       typed_offsets,
                                                                       chars);
          for (size_type pass = 0; pass < num_merge_passes; ++pass) {
            merge_finish_tiles<sort_ascending>
              <<<finish.merge_chunks, comparison_chunk_size, 0, stream.get()>>>(current_indices,
                                                                                other_indices,
                                                                                keys_in.data(),
                                                                                keys_out.data(),
                                                                                merge_desc_ptr,
                                                                                pass,
                                                                                typed_offsets,
                                                                                chars);
          }
        }
      }
    };
    auto const dispatch_offset = [&]<typename Offset>() {
      if (ascending) {
        launch_all_finish.template operator()<true, Offset>();
      } else {
        launch_all_finish.template operator()<false, Offset>();
      }
    };
    if (offsets.type().id() == type_id::INT64) {
      dispatch_offset.template operator()<int64_t>();
    } else {
      dispatch_offset.template operator()<size_type>();
    }
    CUDF_CUDA_TRY(cudaGetLastError());
  }

  if (tuning.trace) {
    std::fprintf(stderr,
                 "segmented-string-sort finish-segments=%d finish-rows=%d chunks=%d "
                 "allocations=%d sync-points=%d trace-readbacks=%d\n",
                 finish.segments,
                 finish.rows,
                 total_chunks,
                 allocation_count,
                 synchronization_points,
                 trace_readbacks);
  }

  {
    auto const nulls_first  = ascending == (null_precedence == null_order::BEFORE);
    auto const valid_offset = nulls_first ? null_size : size_type{0};
    auto const null_offset  = nulls_first ? size_type{0} : valid_size;
    CUDF_CUDA_TRY(cudf::detail::memcpy_async(output.begin<size_type>() + valid_offset,
                                             current_indices,
                                             sizeof(size_type) * valid_size,
                                             stream));
    if (null_size > 0) {
      CUDF_CUDA_TRY(cudf::detail::memcpy_async(output.begin<size_type>() + null_offset,
                                               null_indices.data(),
                                               sizeof(size_type) * null_size,
                                               stream));
    }
  }
}

}  // namespace segmented_string_sort
}  // namespace cudf::detail
