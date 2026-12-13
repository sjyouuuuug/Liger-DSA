// Private B1 SM100 scorer. Does not replace the installed DeepGEMM library.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <new>
#include <vector>
#include "paged_hist.cuh"

using at::Tensor;
struct alignas(64) Maps {
  CUtensorMap q, kv, scales, weights;
  uintptr_t pointers[3];
  int64_t pages, device;
};

static void inputs(const Tensor& q,const Tensor& cache,const Tensor& weights) {
  TORCH_CHECK(q.is_cuda() && cache.device()==q.device() && weights.device()==q.device());
  TORCH_CHECK(q.scalar_type()==at::kByte && cache.scalar_type()==at::kByte && weights.scalar_type()==at::kFloat);
  TORCH_CHECK(q.is_contiguous() && cache.is_contiguous() && weights.is_contiguous());
  TORCH_CHECK(q.dim()==3 && q.size(0)==1 && q.size(1)==HEADS && q.size(2)==128,"B1 only");
  TORCH_CHECK(cache.dim()==2 && cache.size(0)>0 && cache.size(1)==8448);
  TORCH_CHECK(weights.dim()==2 && weights.size(0)==1 && weights.size(1)==HEADS);
}

static CUtensorMap encode(void* address,CUtensorMapDataType dtype,int rank,
                         const std::vector<cuuint64_t>& dims,const std::vector<cuuint64_t>& strides,
                         const std::vector<cuuint32_t>& box,bool swizzle) {
  using Encode=decltype(&cuTensorMapEncodeTiled);
  static void* driver=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
  TORCH_CHECK(driver,"Cannot load CUDA driver");
  static Encode fn=reinterpret_cast<Encode>(dlsym(driver,"cuTensorMapEncodeTiled"));
  TORCH_CHECK(fn,"Driver lacks tensor map encoder");
  std::vector<cuuint32_t> elements(rank,1);
  CUtensorMap result{};
  auto code=fn(&result,dtype,rank,address,dims.data(),strides.data(),box.data(),elements.data(),
              CU_TENSOR_MAP_INTERLEAVE_NONE,swizzle?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_NONE,
              CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(code==CUDA_SUCCESS,"Tensor map encoding failed: ",int(code));
  return result;
}

Tensor bind(Tensor q,Tensor cache,Tensor weights) {
  inputs(q,cache,weights);c10::cuda::CUDAGuard guard(q.device());
  auto storage=at::empty({int64_t(sizeof(Maps))},at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  TORCH_CHECK(reinterpret_cast<uintptr_t>(storage.data_ptr())%64==0);
  auto* maps=new(storage.data_ptr()) Maps{};
  maps->q=encode(q.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_UINT8,2,{128,HEADS},{128},{128,HEADS},true);
  // Within a physical page,128-byte key rows precede64 FP32 scales.
  maps->kv=encode(cache.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_UINT8,3,
                  {128,64,cuuint64_t(cache.size(0))},{128,8448},{128,64,1},true);
  maps->scales=encode(cache.data_ptr<uint8_t>()+8192,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,
                      {64,cuuint64_t(cache.size(0))},{8448},{64,1},false);
  maps->weights=encode(weights.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_FLOAT32,2,{HEADS,1},{HEADS*4},{HEADS,1},false);
  const Tensor* tensors[3]={&q,&cache,&weights};
  for(int i=0;i<3;i++)maps->pointers[i]=reinterpret_cast<uintptr_t>(tensors[i]->data_ptr());
  maps->pages=cache.size(0);maps->device=q.get_device();
  return storage;
}

template<bool Histogram>
static std::vector<int64_t> operate(const Maps* maps,const Tensor* lengths,const Tensor* pages,
                                   const Tensor* schedule,const Tensor* output,const Tensor* histogram) {
  // Fixed B1 SM100 tuning; native dot/reduction code is preserved. GPU tuning pending.
  auto kernel=deep_gemm::sm100_fp8_paged_mqa_logits_hist<Histogram,1,HEADS,128,64,true,false,3,3,256,128,256,float>;
  constexpr int dynamic_shared=3*(HEADS*128)+3*(256*128)+3*(256*4)+3*(HEADS*4)+(3*2+3*2+2*2)*8+4, threads=384;
  int device;C10_CUDA_CHECK(cudaGetDevice(&device));
  static thread_local int initialized=-1;
  if(initialized!=device) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic_shared));
    initialized=device;
  }
  if(!maps) {
    cudaFuncAttributes attr{};C10_CUDA_CHECK(cudaFuncGetAttributes(&attr,kernel));
    int blocks;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,threads,dynamic_shared));
    return {threads,dynamic_shared,int64_t(attr.sharedSizeBytes),attr.numRegs,int64_t(attr.localSizeBytes),blocks};
  }
  int sms=at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  kernel<<<sms,threads,dynamic_shared,at::cuda::getCurrentCUDAStream()>>>(1,output->stride(0),pages->stride(0),
      reinterpret_cast<uint32_t*>(lengths->data_ptr()),output->data_ptr<float>(),histogram->data_ptr<int32_t>(),
      reinterpret_cast<uint32_t*>(pages->data_ptr()),nullptr,reinterpret_cast<uint32_t*>(schedule->data_ptr()),
      maps->q,maps->kv,maps->scales,maps->weights);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {};
}

void launch(Tensor storage,Tensor q,Tensor cache,Tensor weights,Tensor lengths,Tensor pages,
            Tensor schedule,Tensor output,Tensor histogram,bool fused) {
  inputs(q,cache,weights);c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(storage.device().is_cpu() && storage.scalar_type()==at::kByte &&
              storage.is_contiguous() && storage.numel()==sizeof(Maps));
  const auto* maps=reinterpret_cast<const Maps*>(storage.data_ptr());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(maps)%64==0 && maps->device==q.get_device() && maps->pages==cache.size(0));
  const Tensor* tensors[3]={&q,&cache,&weights};
  for(int i=0;i<3;i++)TORCH_CHECK(maps->pointers[i]==reinterpret_cast<uintptr_t>(tensors[i]->data_ptr()),"Stale descriptor");
  for(const auto* t:{&lengths,&pages,&schedule,&histogram}) {
    TORCH_CHECK(t->device()==q.device() && t->scalar_type()==at::kInt && t->is_contiguous());
  }
  int sms=at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  TORCH_CHECK(lengths.dim()==1 && lengths.numel()==1 && pages.dim()==2 && pages.size(0)==1);
  TORCH_CHECK(schedule.dim()==2 && schedule.size(0)==sms+1 && schedule.size(1)==2);
  TORCH_CHECK(histogram.dim()==3 && histogram.size(0)==1 && histogram.size(1)==sms && histogram.size(2)==(1<<HIST_BITS));
  TORCH_CHECK(output.device()==q.device() && output.scalar_type()==at::kFloat && output.is_contiguous() &&
              output.dim()==2 && output.size(0)==1 && output.size(1)%256==0 && output.size(1)>=pages.size(1)*64);
  if(fused)operate<true>(maps,&lengths,&pages,&schedule,&output,&histogram);
  else operate<false>(maps,&lengths,&pages,&schedule,&output,&histogram);
}

std::vector<int64_t> resources(bool fused) {
  return fused?operate<true>(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr):
               operate<false>(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr);
}
