#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>
namespace {
__device__ float fp8(uint8_t raw){
 int e=(raw>>3)&15,m=raw&7;float x=e?ldexpf(1.f+m*.125f,e-7):ldexpf(float(m),-9);
 if(e==15 && m==7)x=CUDART_NAN_F;return raw&128?-x:x;
}
__global__ void merge_kernel(const uint8_t* q,const float* weights,const int64_t* indices,float* out,const int32_t* order,int heads){
 int b=blockIdx.x,v=blockIdx.y,d=threadIdx.x,g=v%8;int64_t row=indices[b];float value=0.f;
 for(int h=0;h<heads/8;++h){int head=order[g*(heads/8)+h];
  float gate=fmaxf(__fmul_rn(weights[row*heads+head],v<8?1.f:-1.f),0.f);
  value=__fadd_rn(value,__fmul_rn(fp8(q[(row*heads+head)*128+d]),gate));
 }
 out[(b*16+v)*128+d]=value;
}
__global__ void pack_kernel(const float* u,const float* bias,const int32_t* lengths,const int64_t* indices,
 int32_t* packed,int32_t* tiled,float* meta,float* bias64,int32_t* ends,int batch){
 int b=blockIdx.x,v=blockIdx.y,d=threadIdx.x,lane=d%32,warp=d/32;
 __shared__ float maxima[4],step;__shared__ int sums[4];
 float value=u[(b*16+v)*128+d],maximum=fabsf(value);
 for(int off=16;off;off>>=1)maximum=fmaxf(maximum,__shfl_down_sync(0xffffffffu,maximum,off));
 if(lane==0)maxima[warp]=maximum;
 __syncthreads();
 if(d==0){step=__fdiv_rn(fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3])),7.f);meta[(b*16+v)*2]=step;bias64[b*64+v]=bias[b*16+v];if(v==0)ends[b]=lengths[indices[b]];}
 __syncthreads();
 int code=step>0.f?max(-7,min(7,__float2int_rn(__fdiv_rn(value,step)))):0;
 uint32_t word=uint32_t(code)&15u;
 word|=__shfl_down_sync(0xffffffffu,word,1)<<4;
 word|=__shfl_down_sync(0xffffffffu,word,2)<<8;
 word|=__shfl_down_sync(0xffffffffu,word,4)<<16;
 if((d&7)==0){int x=d/8;packed[(b*16+v)*16+x]=int32_t(word);
  int offset=((((b*2+v/8)*4+x/4)*2+(x%4)/2)*16+(v%8)*2+x%2);tiled[offset]=int32_t(word);}
 int total=code;for(int off=16;off;off>>=1)total+=__shfl_down_sync(0xffffffffu,total,off);
 if(lane==0)sums[warp]=total;
 __syncthreads();if(d==0)meta[(b*16+v)*2+1]=float(sums[0]+sums[1]+sums[2]+sums[3]);
}
}
void merge(at::Tensor q,at::Tensor weights,at::Tensor indices,at::Tensor order,at::Tensor out){
 for(const auto&t:{q,weights,indices,order,out})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==q.device(),"contiguous same-device buffers");
 int b=indices.numel(),h=q.size(1);TORCH_CHECK(order.scalar_type()==at::kInt && order.sizes()==at::IntArrayRef({h}),"head permutation shape");TORCH_CHECK(q.scalar_type()==at::kByte&&q.dim()==3&&(h==32||h==64)&&q.size(2)==128,"FP8 query shape");
 TORCH_CHECK(weights.scalar_type()==at::kFloat&&weights.sizes()==at::IntArrayRef({q.size(0),h}),"weights shape");
 TORCH_CHECK(indices.scalar_type()==at::kLong&&indices.dim()==1&&b>=1&&b<=32,"indices shape");
 TORCH_CHECK(out.scalar_type()==at::kFloat&&out.sizes()==at::IntArrayRef({b,16,128}),"merged shape");
 c10::cuda::CUDAGuard guard(q.device());auto stream=at::cuda::getCurrentCUDAStream();
 merge_kernel<<<dim3(b,16),128,0,stream>>>(q.data_ptr<uint8_t>(),weights.data_ptr<float>(),indices.data_ptr<int64_t>(),out.data_ptr<float>(),order.data_ptr<int32_t>(),h);C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void pack(at::Tensor u,at::Tensor bias,at::Tensor lengths,at::Tensor indices,at::Tensor packed,at::Tensor tiled,at::Tensor meta,at::Tensor bias64,at::Tensor ends,at::Tensor unused){
 for(const auto&t:{u,bias,lengths,indices,packed,tiled,meta,bias64,ends})TORCH_CHECK(t.is_cuda()&&t.is_contiguous()&&t.device()==u.device(),"contiguous same-device buffers");
 int b=indices.numel();
 TORCH_CHECK(u.scalar_type()==at::kFloat&&u.sizes()==at::IntArrayRef({b,16,128})&&bias.scalar_type()==at::kFloat&&bias.sizes()==at::IntArrayRef({b,16}),"Q and bias shapes");
 TORCH_CHECK(indices.scalar_type()==at::kLong&&lengths.scalar_type()==at::kInt&&ends.scalar_type()==at::kInt&&ends.numel()==b,"length/index dtypes");
 TORCH_CHECK(packed.scalar_type()==at::kInt&&tiled.scalar_type()==at::kInt&&packed.sizes()==at::IntArrayRef({b,16,16})&&tiled.sizes()==packed.sizes(),"packed shapes");
 TORCH_CHECK(meta.scalar_type()==at::kFloat&&meta.sizes()==at::IntArrayRef({b,16,2})&&bias64.scalar_type()==at::kFloat&&bias64.sizes()==at::IntArrayRef({b,64}),"metadata shapes");
 c10::cuda::CUDAGuard guard(u.device());auto stream=at::cuda::getCurrentCUDAStream();
 pack_kernel<<<dim3(b,16),128,0,stream>>>(u.data_ptr<float>(),bias.data_ptr<float>(),lengths.data_ptr<int32_t>(),indices.data_ptr<int64_t>(),packed.data_ptr<int32_t>(),tiled.data_ptr<int32_t>(),meta.data_ptr<float>(),bias64.data_ptr<float>(),ends.data_ptr<int32_t>(),b);C10_CUDA_KERNEL_LAUNCH_CHECK();
}
