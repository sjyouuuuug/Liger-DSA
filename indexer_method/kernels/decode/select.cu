// Consume existing FP8 score-worker histograms to assign disjoint output ranges.
// Approximate10-bit ranking; deterministic schedule-local boundary order.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cub/block/block_scan.cuh>

namespace {
constexpr int K=2048, Radix=(1<<HIST_BITS), MaxShards=256;
struct PairAdd {__device__ int2 operator()(int2 a,int2 b)const{return make_int2(a.x+b.x,a.y+b.y);}};
__device__ int bucket(float value) {
  uint16_t bits=__half_as_ushort(__float2half_rn(value));
  uint16_t ordered=(bits&0x8000u)?uint16_t(~bits):uint16_t(bits|0x8000u);
  return int(ordered>>(16-HIST_BITS));
}
template<int Width>
__device__ int group_sum(int value) {
  #pragma unroll
  for(int offset=Width/2;offset;offset/=2)
    value+=__shfl_down_sync(0xffffffffu,value,offset,Width);
  return value;
}
// Exact search of monotone suffix counts, retaining v1 boundary ordering.
// 16 coarse bins followed by 64 fine bins, rather than all 1024 bins.
__global__ __launch_bounds__(256) void cutoff_offsets(const int*hist,const int*length,int shards,int*meta,int2*offsets) {
  using PairScan=cub::BlockScan<int2,256>;
  __shared__ typename PairScan::TempStorage pair_temp;
  __shared__ int coarse,cut;
  int t=threadIdx.x;
  if(length[0]<=K){if(t==0){meta[0]=0;meta[1]=0;}return;}
  if(t==0){coarse=0;cut=0;}
  __syncthreads();
  constexpr int CoarseWidth=256/(Radix/64);
  int group=t/CoarseWidth,lane=t%CoarseWidth,count=0;
  for(int shard=lane;shard<shards;shard+=CoarseWidth)count+=hist[shard*Radix+group*64];
  count=group_sum<CoarseWidth>(count);
  if(lane==0&&count>=K)atomicMax(&coarse,group);
  __syncthreads();
  group=t/4;lane=t%4;count=0;
  int bin=coarse*64+group;
  for(int shard=lane;shard<shards;shard+=4)count+=hist[shard*Radix+bin];
  count=group_sum<4>(count);
  if(lane==0&&count>=K)atomicMax(&cut,bin);
  __syncthreads();
  int high=t<shards&&cut<Radix-1?hist[t*Radix+cut+1]:0;
  int edge=t<shards?hist[t*Radix+cut]-high:0;
  int2 before;
  PairScan(pair_temp).ExclusiveScan(make_int2(high,edge),before,make_int2(0,0),PairAdd());
  if(t<shards)offsets[t]=before;
  if(t==0)meta[0]=cut;
  if(t==255)meta[1]=before.x+high;
}
template<int Items>
__global__ void collect(const float*score,const int*length,const int*table,
    const int*schedule,const int*meta,const int2*offsets,int*output) {
  int n=length[0],t=threadIdx.x;
  if(n<=K){if(blockIdx.x==0)for(int j=t;j<K;j+=256)output[j]=j<n?table[j]:-1;return;}
  const int2 start=reinterpret_cast<const int2*>(schedule)[blockIdx.x];
  const int2 stop=reinterpret_cast<const int2*>(schedule)[blockIdx.x+1];
  int begin=start.x==0?min(n,start.y*256):n;
  int end=stop.x==0?min(n,stop.y*256):n;
  using Scan=cub::BlockScan<int2,256>;
  __shared__ typename Scan::TempStorage temp;
  int bins[Items],high=0,edge=0,cut=meta[0];
  #pragma unroll
  for(int j=0;j<Items;++j) {
    int id=begin+t+j*256;
    bins[j]=id<end?bucket(score[id]):-1;
    high+=bins[j]>cut;edge+=bins[j]==cut;
  }
  int2 before;
  Scan(temp).ExclusiveScan(make_int2(high,edge),before,make_int2(0,0),PairAdd());
  int2 base=offsets[blockIdx.x];int h=0,e=0,total_high=meta[1];
  #pragma unroll
  for(int j=0;j<Items;++j) {
    int id=begin+t+j*256;
    if(bins[j]>cut)output[base.x+before.x+h++]=table[id];
    if(bins[j]==cut) {
      int at=total_high+base.y+before.y+e++;
      if(at<K)output[at]=table[id];
    }
  }
}
}

void select_suffix(at::Tensor score,at::Tensor length,at::Tensor table,at::Tensor hist,
         at::Tensor schedule,at::Tensor meta,at::Tensor offsets,at::Tensor output) {
  TORCH_CHECK(score.is_cuda()&&score.scalar_type()==at::kFloat&&score.dim()==2&&score.size(0)==1&&score.stride(1)==1);
  c10::cuda::CUDAGuard guard(score.device());
  for(const auto*t:{&length,&table,&hist,&schedule,&meta,&offsets,&output})
    TORCH_CHECK(t->device()==score.device()&&t->scalar_type()==at::kInt&&t->is_contiguous());
  int shards=hist.size(1),width=score.size(1);
  TORCH_CHECK(width>0&&width<=262144&&length.numel()==1&&table.sizes()==score.sizes());
  TORCH_CHECK(hist.dim()==3&&hist.size(0)==1&&hist.size(2)==Radix&&shards>=32&&shards<=MaxShards);
  TORCH_CHECK(schedule.sizes()==at::IntArrayRef({shards+1,2})&&offsets.sizes()==at::IntArrayRef({shards,2}));
  TORCH_CHECK(meta.numel()==2&&output.sizes()==at::IntArrayRef({1,K}));
  auto stream=at::cuda::getCurrentCUDAStream();
  cutoff_offsets<<<1,256,0,stream>>>(hist.data_ptr<int>(),length.data_ptr<int>(),shards,meta.data_ptr<int>(),reinterpret_cast<int2*>(offsets.data_ptr<int>()));
  int max_segments=((width+255)/256+shards-1)/shards;
  TORCH_CHECK(max_segments<=16,"B1 native schedule geometry only");
  if(max_segments<=4)collect<4><<<shards,256,0,stream>>>(score.data_ptr<float>(),length.data_ptr<int>(),table.data_ptr<int>(),schedule.data_ptr<int>(),meta.data_ptr<int>(),reinterpret_cast<int2*>(offsets.data_ptr<int>()),output.data_ptr<int>());
  else if(max_segments<=8)collect<8><<<shards,256,0,stream>>>(score.data_ptr<float>(),length.data_ptr<int>(),table.data_ptr<int>(),schedule.data_ptr<int>(),meta.data_ptr<int>(),reinterpret_cast<int2*>(offsets.data_ptr<int>()),output.data_ptr<int>());
  else collect<16><<<shards,256,0,stream>>>(score.data_ptr<float>(),length.data_ptr<int>(),table.data_ptr<int>(),schedule.data_ptr<int>(),meta.data_ptr<int>(),reinterpret_cast<int2*>(offsets.data_ptr<int>()),output.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
