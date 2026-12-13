#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <cstdint>
#include <initializer_list>

namespace {
constexpr int Threads = 256, Bins = 2048, Shards = 32;

// Shared11-bit reduction: descending block scan finds the containing bucket.
__global__ void coarse_cutoff(const int32_t* hist, const int32_t* lengths,
    int32_t* state, int n, int target) {
  int b = blockIdx.x, t = threadIdx.x;
  state += b * 4;
  int length = max(0, min(n, lengths[b]));
  if (length <= target) {
    if (t == 0) { state[0] = -1; state[1] = length; state[2] = 0; state[3] = 0; }
    return;
  }
  __shared__ int32_t bins[Bins];
  using Scan = cub::BlockScan<int, Threads>;
  __shared__ Scan::TempStorage scratch;
  for (int bin = t; bin < Bins; bin += Threads) {
    int count = 0;
    #pragma unroll
    for (int shard = 0; shard < Shards; ++shard) count += hist[(b * Shards + shard) * Bins + bin];
    bins[bin] = count;
  }
  __syncthreads();
  int high = Bins - 1 - t * 8, total = 0;
  #pragma unroll
  for (int j = 0; j < 8; ++j) total += bins[high - j];
  int before = 0;
  Scan(scratch).ExclusiveSum(total, before);
  if (before < target && before + total >= target) {
    for (int bin = high; bin >= high - 7; --bin) {
      if (before + bins[bin] >= target) {
        state[0] = bin; state[1] = before; state[2] = 0; state[3] = 0;
        break;
      }
      before += bins[bin];
    }
  }
}

// Eight last-bit counts per CTA permit a precise cutoff AND stable tie scan.
__global__ void minor_counts(const uint16_t* prefixes, const int32_t* lengths,
    const int32_t* state, int32_t* counts, int n, int blocks) {
  int b = blockIdx.y, t = threadIdx.x, id = blockIdx.x * Threads + t;
  int length = max(0, min(n, lengths[b]));
  __shared__ int32_t local[8];
  if (t < 8) local[t] = 0;
  __syncthreads();
  int cutoff = state[b * 4];
  bool valid = cutoff >= 0 && id < length;
  unsigned prefix = valid ? prefixes[b * n + id] : 0;
  valid = valid && (prefix >> 3) == static_cast<unsigned>(cutoff);
  unsigned mask = __ballot_sync(0xffffffffu, valid);
  if (valid) {
    unsigned peers = __match_any_sync(mask, prefix & 7u);
    if ((t & 31) == __ffs(peers) - 1) atomicAdd(local + (prefix & 7u), __popc(peers));
  }
  __syncthreads();
  if (t < 8) counts[(b * blocks + blockIdx.x) * 8 + t] = local[t];
}

__global__ void fine_cutoff_and_tie_offsets(const int32_t* counts,
    int32_t* state, int32_t* offsets, int blocks, int target) {
  int b = blockIdx.x, t = threadIdx.x, lane = t & 31, bin = t / 32;
  state += b * 4;
  counts += b * blocks * 8; offsets += b * blocks;
  __shared__ int32_t bins[8], selected_bin;
  using Scan = cub::BlockScan<int, Threads>;
  __shared__ Scan::TempStorage scratch;
  int sum = 0;
  for (int i = lane; i < blocks; i += 32) sum += counts[i * 8 + bin];
  for (int off = 16; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
  if (lane == 0) bins[bin] = sum;
  __syncthreads();
  if (t == 0) {
    selected_bin = 0;
    if (state[0] >= 0) {
      int remaining = target - state[1], greater = 0;
      for (int sub = 7; sub >= 0; --sub) {
        if (greater + bins[sub] >= remaining) {
          selected_bin = sub;
          state[0] = state[0] * 8 + sub;
          state[1] += greater;
          state[2] = target - state[1];
          break;
        }
        greater += bins[sub];
      }
    }
    state[3] = 0;  // Each replay starts a fresh counter for all above-cutoff IDs.
  }
  __syncthreads();
  int chunk = (blocks + Threads - 1) / Threads, first = t * chunk;
  int total = 0;
  for (int i = first; i < first + chunk && i < blocks; ++i) total += counts[i * 8 + selected_bin];
  int before = 0;
  Scan(scratch).ExclusiveSum(total, before);
  for (int i = first; i < first + chunk && i < blocks; ++i) {
    offsets[i] = before;
    before += counts[i * 8 + selected_bin];
  }
}

__global__ void compact_ids(const uint16_t* prefixes, const int32_t* lengths,
    int32_t* state, const int32_t* tie_offsets, int32_t* ids, int n, int blocks, int target) {
  int b = blockIdx.y, t = threadIdx.x, id = blockIdx.x * Threads + t;
  state += b * 4; ids += b * target;
  int length = max(0, min(n, lengths[b]));
  if (length <= target) {
    if (id < target) ids[id] = id < length ? id : -1;
    return;
  }
  bool valid = id < length;
  int prefix = valid ? prefixes[b * n + id] : 0;
  bool above = valid && prefix > state[0], equal = valid && prefix == state[0];
  using Word = unsigned long long;
  using Scan = cub::BlockScan<Word, Threads>;
  __shared__ Scan::TempStorage scratch;
  __shared__ int above_base;
  Word flags = static_cast<Word>(above) | (static_cast<Word>(equal) << 32), before, total;
  Scan(scratch).ExclusiveSum(flags, before, total);
  if (t == 0) {
    int above_total = static_cast<unsigned>(total);
    above_base = above_total ? atomicAdd(state + 3, above_total) : 0;
  }
  __syncthreads();
  int above_position = above_base + static_cast<unsigned>(before);
  int tie_position = tie_offsets[b * blocks + blockIdx.x] + static_cast<unsigned>(before >> 32);
  if (above && above_position < state[1]) ids[above_position] = id;
  if (equal && tie_position < state[2]) ids[state[1] + tie_position] = id;
}

// Copy original FP8 pages and create the final SGLang candidate-to-slot table.
__global__ void gather_kernel(const uint8_t* source, const int32_t* pages,
    const int32_t* ids, const int32_t* lengths, const int32_t* slots,
    uint8_t* packed, int32_t* candidate_slots, int capacity, int n,
    int count, int64_t slot_stride) {
  int b = blockIdx.y, index = blockIdx.x * 64 + threadIdx.x / 4, part = threadIdx.x & 3;
  if (index >= count) return;
  int logical = ids[b * count + index], length = max(0, min(n, lengths[b]));
  bool valid = logical >= 0 && logical < length;
  int64_t physical = valid ? int64_t(pages[b * (n / 64) + logical / 64]) * 64 + logical % 64 : -1;
  valid = valid && physical >= 0 && physical < capacity;
  const uint8_t* src = valid ? source + (physical / 64) * 8448 + (physical % 64) * 128 : source;
  uint8_t* dst = packed + int64_t(b * (count / 64) + index / 64) * 8448;
  uint4 zero = make_uint4(0, 0, 0, 0);
  *reinterpret_cast<uint4*>(dst + (index % 64) * 128 + part * 32) = valid ? *reinterpret_cast<const uint4*>(src + part * 32) : zero;
  *reinterpret_cast<uint4*>(dst + (index % 64) * 128 + part * 32 + 16) = valid ? *reinterpret_cast<const uint4*>(src + part * 32 + 16) : zero;
  if (part == 0) {
    reinterpret_cast<uint32_t*>(dst + 8192)[index % 64] = valid ?
        reinterpret_cast<const uint32_t*>(source + (physical / 64) * 8448 + 8192)[physical % 64] : 0;
    candidate_slots[b * count + index] = valid ? slots[b * slot_stride + logical] : -1;
  }
}

void check_buffers(std::initializer_list<at::Tensor> tensors, const at::Tensor& reference) {
  for (const auto& t : tensors)
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device() == reference.device(), "same-device contiguous CUDA buffers required");
}
}  // namespace

void select_candidates(at::Tensor prefixes, at::Tensor histogram, at::Tensor lengths,
    at::Tensor state, at::Tensor counts, at::Tensor offsets, at::Tensor ids) {
  check_buffers({prefixes, histogram, lengths, state, counts, offsets, ids}, prefixes);
  TORCH_CHECK(prefixes.scalar_type() == at::ScalarType::UInt16, "uint16 prefixes required");
  for (const auto& t : {histogram, lengths, state, counts, offsets, ids})
    TORCH_CHECK(t.scalar_type() == at::kInt, "int32 candidate buffers required");
  TORCH_CHECK(prefixes.dim() == 2 && prefixes.size(0) >= 1 && prefixes.size(0) <= 32, "prefix shape");
  int b = prefixes.size(0), n = prefixes.size(1), blocks = (n + Threads - 1) / Threads;
  TORCH_CHECK(n >= 1 && n <= 1048576 && lengths.sizes() == at::IntArrayRef({b}), "lengths shape");
  TORCH_CHECK(histogram.sizes() == at::IntArrayRef({b, Shards, Bins}) && state.sizes() == at::IntArrayRef({b, 4}), "histogram/state shape");
  TORCH_CHECK(counts.sizes() == at::IntArrayRef({b, blocks, 8}) && offsets.sizes() == at::IntArrayRef({b, blocks}), "cutoff scratch shape");
  TORCH_CHECK(ids.dim() == 2 && ids.size(0) == b && ids.size(1) >= 1 && ids.size(1) <= n, "candidate shape");
  int target = ids.size(1);
  c10::cuda::CUDAGuard guard(prefixes.device()); auto stream = at::cuda::getCurrentCUDAStream();
  coarse_cutoff<<<b, Threads, 0, stream>>>(histogram.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(), state.data_ptr<int32_t>(), n, target);
  minor_counts<<<dim3(blocks, b), Threads, 0, stream>>>(prefixes.data_ptr<uint16_t>(), lengths.data_ptr<int32_t>(), state.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), n, blocks);
  fine_cutoff_and_tie_offsets<<<b, Threads, 0, stream>>>(counts.data_ptr<int32_t>(), state.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), blocks, target);
  compact_ids<<<dim3(blocks, b), Threads, 0, stream>>>(prefixes.data_ptr<uint16_t>(), lengths.data_ptr<int32_t>(), state.data_ptr<int32_t>(), offsets.data_ptr<int32_t>(), ids.data_ptr<int32_t>(), n, blocks, target);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather_candidates(at::Tensor source, at::Tensor pages, at::Tensor ids,
    at::Tensor lengths, at::Tensor slot_table, at::Tensor packed, at::Tensor candidate_slots) {
  check_buffers({source, pages, ids, lengths, packed, candidate_slots}, source);
  TORCH_CHECK(slot_table.is_cuda() && slot_table.device() == source.device() && slot_table.dim() == 2 && slot_table.stride(1) == 1, "slot-table CUDA rows must be contiguous");
  TORCH_CHECK(source.scalar_type() == at::kByte && packed.scalar_type() == at::kByte, "uint8 native pages");
  for (const auto& t : {pages, ids, lengths, slot_table, candidate_slots}) TORCH_CHECK(t.scalar_type() == at::kInt, "int32 native mapping");
  TORCH_CHECK(source.dim() == 2 && source.size(1) == 8448 && source.size(0) >= 1 && source.size(0) <= 524288, "native source shape");
  TORCH_CHECK(pages.dim() == 2 && pages.size(0) >= 1 && pages.size(0) <= 32, "page table shape");
  TORCH_CHECK(pages.size(1) >= 32 && pages.size(1) <= 16384, "native logical capacity");
  int b = pages.size(0), n = pages.size(1) * 64, capacity = source.size(0) * 64;
  TORCH_CHECK(n >= 2048 && n <= capacity && ids.dim() == 2 && ids.size(0) == b && lengths.sizes() == at::IntArrayRef({b}), "native gather metadata");
  int count = ids.size(1);
  TORCH_CHECK(count >= 2048 && count <= n && count % 64 == 0 && slot_table.sizes() == at::IntArrayRef({b, n}), "native candidate shape");
  TORCH_CHECK(packed.sizes() == at::IntArrayRef({b * count / 64, 8448}) && candidate_slots.sizes() == ids.sizes(), "native candidate output shape");
  TORCH_CHECK((reinterpret_cast<std::uintptr_t>(source.data_ptr()) & 15u) == 0 && (reinterpret_cast<std::uintptr_t>(packed.data_ptr()) & 15u) == 0, "native pages require16-byte alignment");
  c10::cuda::CUDAGuard guard(source.device()); auto stream = at::cuda::getCurrentCUDAStream();
  gather_kernel<<<dim3((count + 63) / 64, b), Threads, 0, stream>>>(source.data_ptr<uint8_t>(), pages.data_ptr<int32_t>(), ids.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(), slot_table.data_ptr<int32_t>(), packed.data_ptr<uint8_t>(), candidate_slots.data_ptr<int32_t>(), capacity, n, count, slot_table.stride(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
