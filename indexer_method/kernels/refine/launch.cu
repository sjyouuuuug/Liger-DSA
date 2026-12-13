// Compile the installed native arithmetic with isolated shape/pipeline settings.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <array>
#include <new>
#include <vector>
#include <deep_gemm/impls/sm90_fp8_mqa_logits.cuh>

using at::Tensor;
struct alignas(128) Maps {
  CUtensorMap q, k, s, w;
  uintptr_t pointers[4];
  int64_t rows, keys, device, mode;
};

static void check_inputs(const Tensor& q, const Tensor& k, const Tensor& s, const Tensor& w) {
  TORCH_CHECK(q.is_cuda() && k.device()==q.device() && s.device()==q.device() && w.device()==q.device());
  TORCH_CHECK(q.scalar_type()==at::kByte && k.scalar_type()==at::kByte &&
              s.scalar_type()==at::kFloat && w.scalar_type()==at::kFloat);
  TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && s.is_contiguous() && w.is_contiguous());
  TORCH_CHECK(q.dim()==3 && q.size(0)>0 && q.size(1)==HEADS && q.size(2)==128);
  TORCH_CHECK(k.dim()==2 && k.size(0)>0 && k.size(0)%4==0 && k.size(1)==128);
  TORCH_CHECK(s.dim()==1 && s.size(0)==k.size(0) && w.dim()==2 && w.size(0)==q.size(0) && w.size(1)==HEADS);
}

static CUtensorMap encode(void* address, CUtensorMapDataType dtype,
                         uint64_t inner, uint64_t outer, uint64_t stride,
                         uint32_t box_inner, uint32_t box_outer, bool swizzle) {
  using Encode=decltype(&cuTensorMapEncodeTiled);
  static void* driver=dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
  TORCH_CHECK(driver, "Cannot load CUDA driver");
  static Encode fn=reinterpret_cast<Encode>(dlsym(driver,"cuTensorMapEncodeTiled"));
  TORCH_CHECK(fn, "Driver lacks cuTensorMapEncodeTiled");
  CUtensorMap map{};
  cuuint64_t dims[2]={inner,outer}, strides[1]={stride};
  cuuint32_t box[2]={box_inner,box_outer}, elem[2]={1,1};
  CUresult code=fn(&map,dtype,2,address,dims,strides,box,elem,CU_TENSOR_MAP_INTERLEAVE_NONE,
                  swizzle?CU_TENSOR_MAP_SWIZZLE_128B:CU_TENSOR_MAP_SWIZZLE_NONE,
                  CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(code==CUDA_SUCCESS,"TMA encode failed: ",int(code)," dims=",inner,",",outer,
              " box=",box_inner,",",box_outer," stride=",stride);
  return map;
}

static std::array<int,4> config(int mode) {
  switch(mode) {
    case 0:return {2,256,3,3};
    case 1:return {2,256,2,2};
    case 2:return {4,128,2,4};
    case 3:return {2,128,2,3};
    case 4:return {1,128,2,3};
    case 5:return {4,256,2,2};
    default:TORCH_CHECK(false,"Invalid mode");
  }
}

Tensor bind_maps(Tensor q, Tensor k, Tensor s, Tensor w, int mode) {
  check_inputs(q,k,s,w); c10::cuda::CUDAGuard guard(q.device());
  auto cfg=config(mode); int bq=cfg[0],bk=cfg[1];
  auto backing=at::empty({int64_t(sizeof(Maps))+127},at::TensorOptions().dtype(at::kByte).device(at::kCPU));
  int64_t offset=(128-reinterpret_cast<uintptr_t>(backing.data_ptr())%128)%128;
  auto storage=backing.slice(0,offset,offset+sizeof(Maps));
  TORCH_CHECK(reinterpret_cast<uintptr_t>(storage.data_ptr())%128==0);
  auto* maps=new(storage.data_ptr()) Maps{};
  maps->q=encode(q.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_UINT8,128,q.size(0)*HEADS,128,128,bq*HEADS,true);
  maps->k=encode(k.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_UINT8,128,k.size(0),128,128,bk,true);
  maps->s=encode(s.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_FLOAT32,k.size(0),1,k.size(0)*4,bk,1,false);
  maps->w=encode(w.data_ptr(),CU_TENSOR_MAP_DATA_TYPE_FLOAT32,HEADS,q.size(0),HEADS*4,HEADS,bq,false);
  const Tensor* ts[4]={&q,&k,&s,&w};
  for(int i=0;i<4;i++) maps->pointers[i]=reinterpret_cast<uintptr_t>(ts[i]->data_ptr());
  maps->rows=q.size(0);maps->keys=k.size(0);maps->device=q.get_device();maps->mode=mode;
  return storage;
}


template<int BQ,int BK,int QS,int KS>
static std::vector<int64_t> operate(const Maps* maps,const Tensor* starts,const Tensor* ends,const Tensor* output) {
  auto kernel=deep_gemm::sm90_fp8_mqa_logits<HEADS,128,false,BQ,BK,QS,KS,NUM_SMS,128,BK*2,float>;
  constexpr int shared=BQ*HEADS*128*QS+BK*128*KS+BQ*HEADS*4*QS+BK*4*KS+
                      2*(QS+KS)*sizeof(cutlass::arch::ClusterTransactionBarrier);
  int device;C10_CUDA_CHECK(cudaGetDevice(&device));
  static thread_local int initialized_device=-1;
  if(initialized_device!=device) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));
    initialized_device=device;
  }
  if(!maps) {
    cudaFuncAttributes a{};C10_CUDA_CHECK(cudaFuncGetAttributes(&a,kernel));
    int blocks;C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,kernel,128+BK*2,shared));
    return {BQ,BK,QS,KS,128+BK*2,shared,a.numRegs,int64_t(a.localSizeBytes),blocks};
  }
  TORCH_CHECK(at::cuda::getCurrentDeviceProperties()->multiProcessorCount==NUM_SMS,"SM count mismatch");
  int grid=std::min<int>((maps->rows+BQ-1)/BQ,NUM_SMS);
  kernel<<<grid,128+BK*2,shared,at::cuda::getCurrentCUDAStream()>>>(maps->rows,maps->keys,maps->keys,output->stride(0),
      reinterpret_cast<uint32_t*>(starts->data_ptr()),reinterpret_cast<uint32_t*>(ends->data_ptr()),output->data_ptr<float>(),
      maps->q,maps->k,maps->s,maps->w);
  C10_CUDA_KERNEL_LAUNCH_CHECK();return {};
}
static std::vector<int64_t> dispatch(int mode,const Maps* m,const Tensor* s,const Tensor* e,const Tensor* o) {
  switch(mode) {
    case 0:return operate<2,256,3,3>(m,s,e,o);
    case 1:return operate<2,256,2,2>(m,s,e,o);
    #if HEADS == 32
    case 2:return operate<4,128,2,4>(m,s,e,o);
    #endif
    case 3:return operate<2,128,2,3>(m,s,e,o);
    case 4:return operate<1,128,2,3>(m,s,e,o);
    #if HEADS == 32
    case 5:return operate<4,256,2,2>(m,s,e,o);
    #endif
    default:TORCH_CHECK(false,"Invalid mode");
  }
}
void launch_maps(Tensor storage,Tensor q,Tensor k,Tensor s,Tensor w,Tensor starts,Tensor ends,Tensor output,int mode) {
  check_inputs(q,k,s,w);c10::cuda::CUDAGuard guard(q.device());
  TORCH_CHECK(storage.device().is_cpu()&&storage.scalar_type()==at::kByte&&storage.is_contiguous()&&storage.numel()==sizeof(Maps));
  const auto* maps=reinterpret_cast<const Maps*>(storage.data_ptr());
  TORCH_CHECK(reinterpret_cast<uintptr_t>(maps)%128==0&&maps->mode==mode&&maps->device==q.get_device()&&maps->rows==q.size(0)&&maps->keys==k.size(0));
  const Tensor* ts[4]={&q,&k,&s,&w};
  for(int i=0;i<4;i++)TORCH_CHECK(maps->pointers[i]==reinterpret_cast<uintptr_t>(ts[i]->data_ptr()),"Stale TMA binding");
  TORCH_CHECK(starts.device()==q.device()&&ends.device()==q.device()&&output.device()==q.device());
  TORCH_CHECK(starts.scalar_type()==at::kInt&&ends.scalar_type()==at::kInt&&output.scalar_type()==at::kFloat);
  TORCH_CHECK(starts.is_contiguous()&&ends.is_contiguous()&&starts.numel()==q.size(0)&&ends.numel()==q.size(0));
  auto cfg=config(mode);int bq=cfg[0],bk=cfg[1];
  TORCH_CHECK(output.dim()==2&&output.is_contiguous()&&output.size(0)>=(q.size(0)+bq-1)/bq*bq&&output.size(1)>=k.size(0)+bk);
  dispatch(mode,maps,&starts,&ends,&output);
}
std::vector<int64_t> resources(int mode) {return dispatch(mode,nullptr,nullptr,nullptr,nullptr);}
