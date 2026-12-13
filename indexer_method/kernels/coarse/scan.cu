#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <climits>
#include <type_traits>
#include <initializer_list>

namespace {
constexpr int Keys=128, Dim=128, Shards=32, Bins=2048;
// Four packed3-bit codes become four unsigned INT8 lanes.
__device__ __forceinline__ uint32_t expand_key12(uint32_t v) {
  return (v&7u)|(((v>>3)&7u)<<8)|(((v>>6)&7u)<<16)|(((v>>9)&7u)<<24);
}
// Four signed4-bit integers to four sign-extended bytes,once per query tile.
__device__ __forceinline__ uint32_t expand_query_half(uint32_t v) {
  v&=0xffffu;v=(v|(v<<8))&0x00ff00ffu;v=(v|(v<<4))&0x0f0f0f0fu;
  uint32_t sign=v&0x08080808u;
  return v|(sign<<1)|(sign<<2)|(sign<<3)|(sign<<4);
}
__device__ __forceinline__ uint32_t ordered_bits(float v) {
  uint32_t bits=__float_as_uint(v);
  return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

#include "scan.cuh"
} // namespace

void scan(at::Tensor keys, at::Tensor factors, at::Tensor packed, at::Tensor meta, at::Tensor weights,
          at::Tensor pages, at::Tensor lengths, at::Tensor scores,
          at::Tensor prefixes, at::Tensor histogram, at::Tensor dots, at::Tensor terms,
          int64_t anchors_per_cta, bool capture_debug, bool capture_scores) {
  for(const auto& t:{keys,factors,packed,meta,weights,pages,lengths,scores,prefixes,histogram,dots,terms})
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device()==keys.device(),"same-device contiguous CUDA buffers required");
  TORCH_CHECK(anchors_per_cta==8,"Q8 only");
  TORCH_CHECK(keys.scalar_type()==at::kByte && factors.scalar_type()==at::kFloat &&
    packed.scalar_type()==at::kInt && meta.scalar_type()==at::kFloat && weights.scalar_type()==at::kFloat && pages.scalar_type()==at::kInt &&
    lengths.scalar_type()==at::kInt && scores.scalar_type()==at::kFloat &&
    prefixes.scalar_type()==at::ScalarType::UInt16 && histogram.scalar_type()==at::kInt &&
    dots.scalar_type()==at::kInt && terms.scalar_type()==at::kFloat,"scan dtypes");
  TORCH_CHECK(keys.dim()==2 && keys.size(1)==48 && keys.size(0)>0 &&
    keys.size(0)<=33554432 && keys.size(0)%64==0,"physical packed key shape");
  TORCH_CHECK(pages.dim()==2 && pages.size(0)==1 && pages.size(1)>=1 &&
    pages.size(1)<=16384 && pages.size(1)*64<=keys.size(0),"one explicit common page row required");
  int b=lengths.numel(),n=pages.size(1)*64,capacity=keys.size(0);
  int vectors=packed.dim()==3 ? packed.size(1) : 0;
  TORCH_CHECK(vectors==16,"G8 vectors only");
  TORCH_CHECK(lengths.dim()==1 && b>=1 && b<=32,"anchor count");
  TORCH_CHECK(packed.sizes()==at::IntArrayRef({b,vectors,16}) &&
    meta.sizes()==at::IntArrayRef({b,vectors,2}) && weights.sizes()==at::IntArrayRef({b,64}) && factors.sizes()==at::IntArrayRef({capacity}),"input shapes");
  TORCH_CHECK(prefixes.sizes()==at::IntArrayRef({b,n}) &&
    histogram.sizes()==at::IntArrayRef({b,Shards,Bins}),"workspace shapes");
  TORCH_CHECK(scores.sizes()==at::IntArrayRef({b,n}) ||
    (!capture_scores && scores.sizes()==at::IntArrayRef({0})),"score workspace shape");
  TORCH_CHECK(dots.sizes()==at::IntArrayRef({b,n,vectors}) ||
    (!capture_debug && dots.sizes()==at::IntArrayRef({0})),"dot workspace shape");
  TORCH_CHECK(terms.sizes()==at::IntArrayRef({b,n,vectors}) ||
    (!capture_debug && terms.sizes()==at::IntArrayRef({0})),"term workspace shape");
  TORCH_CHECK((reinterpret_cast<std::uintptr_t>(keys.data_ptr())&15u)==0,"16-byte key alignment");
  c10::cuda::CUDAGuard guard(keys.device());auto stream=at::cuda::getCurrentCUDAStream();
  C10_CUDA_CHECK(cudaMemsetAsync(histogram.data_ptr(),0,histogram.numel()*sizeof(int32_t),stream));
  auto launch=[&](auto qtag,auto dtag,auto stag,auto vtag,auto ftag) {
    constexpr int q=decltype(qtag)::value,v=decltype(vtag)::value;
    constexpr bool full=decltype(ftag)::value;
    constexpr bool d=decltype(dtag)::value,s=decltype(stag)::value;
    scan_kernel<v,d,s><<<dim3((n+Keys-1)/Keys,(b+q-1)/q),256,0,stream>>>(
      keys.data_ptr<uint8_t>(),factors.data_ptr<float>(),packed.data_ptr<int32_t>(),
      meta.data_ptr<float>(),weights.data_ptr<float>(),pages.data_ptr<int32_t>(),lengths.data_ptr<int32_t>(),
      s ? scores.data_ptr<float>() : nullptr,prefixes.data_ptr<uint16_t>(),histogram.data_ptr<int32_t>(),
      d ? dots.data_ptr<int32_t>() : nullptr,d ? terms.data_ptr<float>() : nullptr,capacity,n,b);
  };
  auto dispatch=[&](auto q,auto v,auto full) {
    if(capture_debug) {
      if(capture_scores)launch(q,std::true_type{},std::true_type{},v,full);
      else launch(q,std::true_type{},std::false_type{},v,full);
    }
    else if(capture_scores)launch(q,std::false_type{},std::true_type{},v,full);
    else launch(q,std::false_type{},std::false_type{},v,full);
  };
  auto select=[&](auto q) {
    if(vectors==64)dispatch(q,std::integral_constant<int,64>{},std::true_type{});
    else dispatch(q,std::integral_constant<int,16>{},std::false_type{});
  };
  select(std::integral_constant<int,8>{});
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
