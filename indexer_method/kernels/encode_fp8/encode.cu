#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
__device__ float fp8(uint8_t raw) {
  int e=(raw>>3)&15,m=raw&7;
  float x=e ? ldexpf(1.f+m*.125f,e-7) : ldexpf(float(m),-9);
  if((raw&127)==127)x=CUDART_NAN_F;
  return raw&128 ? -x : x;
}
__device__ float sum_warp(float x) {
  for(int offset=16;offset;offset>>=1)x+=__shfl_down_sync(0xffffffffu,x,offset);
  return __shfl_sync(0xffffffffu,x,0);
}
template<int Grid>
__global__ void encode(const uint8_t* raw,const float* scales,const int64_t* slots,
    uint8_t* packed,float* factors,int32_t* status,int64_t capacity,int64_t rows) {
  int t=threadIdx.x,lane=t%32,warp=t/32;
  int row=blockIdx.x*4+warp; if(row>=rows)return;
  int64_t slot=slots[row];
  if(slot==0){if(lane==0)status[row]=0;return;}
  if(slot<0||slot>=capacity){if(lane==0)status[row]=8;return;}
  float values[4],largest=0.f;
  int invalid=0;
  #pragma unroll
  for(int j=0;j<4;++j) {
    values[j]=fp8(raw[int64_t(row)*128+lane+j*32])*scales[row];
    invalid|=!isfinite(values[j]);largest=fmaxf(largest,fabsf(values[j]));
  }
  invalid=__any_sync(0xffffffffu,invalid);
  if(invalid){if(lane==0)status[row]=1;return;}
  for(int offset=16;offset;offset>>=1)largest=fmaxf(largest,__shfl_down_sync(0xffffffffu,largest,offset));
  largest=__shfl_sync(0xffffffffu,largest,0);
  if(largest==0.f) {
    for(int byte=lane;byte<48;byte+=32)packed[slot*48+byte]=0;
    if(lane==0){factors[slot]=0.f;status[row]=0;}return;
  }
  float magnitude[4];
  #pragma unroll
  for(int j=0;j<4;++j)magnitude[j]=fabs(float(values[j]))/float(largest);
  constexpr float Start=11.*float(.15f),Step=(11.-Start)/Grid;
  float best_numerator2=-1.,best_denominator=1.;int selected=0;
  __shared__ uint8_t all_codes[4][128];
  uint8_t* codes=all_codes[warp];
  #pragma unroll
  for(int i=0;i<Grid;++i) {
    float threshold=Start+Step*i,numerator=0.,denominator=0.;
    #pragma unroll
    for(int j=0;j<4;++j) {
      int code=min(3,int(magnitude[j]*threshold));
      float level=code+.5f;
      numerator+=level*magnitude[j];denominator+=level*level;
    }
    numerator=sum_warp(numerator);denominator=sum_warp(denominator);
    float numerator2=numerator*numerator;
    if(numerator2*best_denominator>best_numerator2*denominator){best_numerator2=numerator2;best_denominator=denominator;selected=i;}
  }
  {
    float threshold=Start+Step*selected,dot=0.,norm2=0.;
    #pragma unroll
    for(int j=0;j<4;++j) {
      int extended=min(3,int(magnitude[j]*threshold));
      unsigned code=values[j]>0.f ? 4+extended : 3-extended;
      codes[lane+j*32]=uint8_t(code);
      dot+=float(values[j])*(float(code)-3.5f);norm2+=float(values[j])*float(values[j]);
    }
    dot=sum_warp(dot);norm2=sum_warp(norm2);
    if(lane==0){float factor=float(norm2/dot);factors[slot]=factor;status[row]=isfinite(factor)?0:16;}
  }
  __syncwarp();
  for(int byte=lane;byte<48;byte+=32) {
    int bit=byte*8,index=bit/3,shift=bit%3;
    unsigned word=unsigned(codes[index])|(unsigned(codes[index+1])<<3)|(unsigned(codes[index+2])<<6);
    if(shift==2)word|=unsigned(codes[index+3])<<9;
    packed[slot*48+byte]=uint8_t(word>>shift);
  }
}
}

void grid_encode_fused(at::Tensor raw,at::Tensor scales,at::Tensor slots,at::Tensor packed,at::Tensor factors,at::Tensor status,int64_t grid){
 for(auto t:{raw,scales,slots,packed,factors,status})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==raw.device(),"contiguous same-device CUDA buffers");
 TORCH_CHECK(raw.scalar_type()==at::kByte&&raw.dim()==2&&raw.size(1)==128,"native FP8 K bytes");
 int64_t rows=raw.size(0);TORCH_CHECK(scales.scalar_type()==at::kFloat&&scales.sizes()==at::IntArrayRef({rows}),"scales");TORCH_CHECK(rows>0&&rows<=1048576,"rows");
 TORCH_CHECK(slots.scalar_type()==at::kLong&&slots.sizes()==at::IntArrayRef({rows})&&status.scalar_type()==at::kInt&&status.sizes()==slots.sizes(),"slot/status");
 TORCH_CHECK(packed.scalar_type()==at::kByte&&packed.dim()==2&&packed.size(1)==48&&factors.scalar_type()==at::kFloat&&factors.sizes()==at::IntArrayRef({packed.size(0)}),"packed/factor");
 c10::cuda::CUDAGuard guard(raw.device());auto stream=at::cuda::getCurrentCUDAStream();
 #define RUN(G) encode<G><<<(rows+3)/4,128,0,stream>>>(raw.data_ptr<uint8_t>(),scales.data_ptr<float>(),slots.data_ptr<int64_t>(),packed.data_ptr<uint8_t>(),factors.data_ptr<float>(),status.data_ptr<int32_t>(),packed.size(0),rows)
 if(grid==8){RUN(8);}else if(grid==16){RUN(16);}else TORCH_CHECK(false,"grid8/16");
 #undef RUN
 C10_CUDA_KERNEL_LAUNCH_CHECK();
}
