// Query MMA B fragments are unpacked once into warp-private registers.
// Keys, integer MMA, head terms and canonical FP32 tree are unchanged.
template<int Vectors,bool CaptureDebug,bool CaptureScores>
__global__ void scan_kernel(const uint8_t* packed_keys,const float* factors,
    const int32_t* packed,const float* meta,const float* weights,const int32_t* pages,
    const int32_t* lengths,float* scores,uint16_t* prefixes,int32_t* histogram,
    int32_t* captured,float* terms,int capacity,int n,int batch) {
  constexpr int Q=8,TileHeads=8;
  const int t=threadIdx.x,warp=t/32,lane=t%32,group=lane/4,sub=lane%4;
  const int first=blockIdx.x*Keys,first_b=blockIdx.y*Q,b=first_b+warp;
  __shared__ __align__(32) uint32_t keys[Keys*36];
  __shared__ float key_factors[Keys];
  int max_length=0;
  #pragma unroll
  for(int q=0;q<Q;++q)if(first_b+q<batch)
    max_length=max(max_length,max(0,min(n,lengths[first_b+q])));
  const int local_key=t/2,chunk=t%2,logical=first+local_key;
  uint64_t words[4]={0ull,0ull,0ull,0ull};
  if(logical<max_length) {
    int64_t slot=int64_t(pages[logical/64])*64+logical%64;
    if(slot>=0&&slot<capacity) {
      const uint64_t* source=reinterpret_cast<const uint64_t*>(packed_keys+slot*48+chunk*24);
      #pragma unroll
      for(int j=0;j<3;++j)words[j]=source[j];
    }
  }
  #pragma unroll
  for(int j=0;j<16;++j) {
    int bit=j*12,word=bit/64,shift=bit%64;
    uint64_t value=words[word]>>shift;
    if(shift>52)value|=words[word+1]<<(64-shift);
    keys[local_key*36+chunk*16+j]=expand_key12(uint32_t(value));
  }
  if(t<Keys) {
    int id=first+t;int64_t physical=id<max_length?int64_t(pages[id/64])*64+id%64:-1;
    key_factors[t]=(physical>=0 && physical<capacity)?factors[physical]:0.f;
  }
  // The common per-key factor must be applied before adding the ReLU bias.
  __syncthreads();
  float total0[2]={0.f,0.f},total1[2]={0.f,0.f};
  #pragma unroll
  for(int base=0;base<Vectors;base+=TileHeads) {
    if(b<batch) {
      // Q4 words are tiled by MMA K32/operand/lane-pair. A warp's
      // sixteen distinct words are contiguous, retaining packed Q4 precision.
      uint32_t query0[4],query1[4];
      #pragma unroll
      for(int kk=0;kk<4;++kk) {
        int offset=(((b*2+base/8)*4+kk)*2)*16+lane/2;
        uint32_t lo=uint32_t(packed[offset]),hi=uint32_t(packed[offset+16]);
        query0[kk]=expand_query_half(lo>>(16*(sub&1)));
        query1[kk]=expand_query_half(hi>>(16*(sub&1)));
      }
      const int h=base+sub*2;
      int sum0=int(meta[(b*Vectors+h)*2+1]),sum1=int(meta[(b*Vectors+h+1)*2+1]);
      float step0=.5f*meta[(b*Vectors+h)*2],step1=.5f*meta[(b*Vectors+h+1)*2];
      float bias0=weights[b*64+h],bias1=weights[b*64+h+1];
      float gate0,gate1;
      if constexpr(Vectors==64) {
        gate0=weights[b*64+h];gate1=weights[b*64+h+1];
      } else {gate0=h<8?1.f:-1.f;gate1=h+1<8?1.f:-1.f;}
      #pragma unroll
      for(int tile=0;tile<Keys;tile+=16) {
        int row=tile+group,c0=0,c1=0,c2=0,c3=0;
        #pragma unroll
        for(int k=0;k<Dim;k+=32) {
          int word=k/4+sub;
          uint32_t a0=keys[row*36+word],a1=keys[(row+8)*36+word];
          uint32_t a2=keys[row*36+word+4],a3=keys[(row+8)*36+word+4];
          uint32_t b0=query0[k/32],b1=query1[k/32];
          asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c0),"+r"(c1),"+r"(c2),"+r"(c3)
            : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
        }
        int d0=2*c0-7*sum0,d1=2*c1-7*sum1,d2=2*c2-7*sum0,d3=2*c3-7*sum1;
        float v0=fmaxf(__fadd_rn(__fmul_rn(__fmul_rn(float(d0),step0),key_factors[row]),bias0),0.f)*gate0;
        float v1=fmaxf(__fadd_rn(__fmul_rn(__fmul_rn(float(d1),step1),key_factors[row]),bias1),0.f)*gate1;
        float v2=fmaxf(__fadd_rn(__fmul_rn(__fmul_rn(float(d2),step0),key_factors[row+8]),bias0),0.f)*gate0;
        float v3=fmaxf(__fadd_rn(__fmul_rn(__fmul_rn(float(d3),step1),key_factors[row+8]),bias1),0.f)*gate1;
        if constexpr(CaptureDebug) {
          int rr[4]={row,row,row+8,row+8},hh[4]={h,h+1,h,h+1},dd[4]={d0,d1,d2,d3};
          float vv[4]={v0,v1,v2,v3};
          #pragma unroll
          for(int j=0;j<4;++j) {
            int id=first+rr[j];
            if(id<n) {
              int length=max(0,min(n,lengths[b]));
              int64_t slot=id<length?int64_t(pages[id/64])*64+id%64:-1;
              bool valid=slot>=0&&slot<capacity;
              int64_t offset=(int64_t(b)*n+id)*Vectors+hh[j];
              captured[offset]=valid?dd[j]:INT_MIN;terms[offset]=valid?vv[j]:0.f;
            }
          }
        }
        float p0=v0+v1,p1=v2+v3;
        p0+=__shfl_xor_sync(0xffffffffu,p0,1,4);
        p1+=__shfl_xor_sync(0xffffffffu,p1,1,4);
        p0+=__shfl_xor_sync(0xffffffffu,p0,2,4);
        p1+=__shfl_xor_sync(0xffffffffu,p1,2,4);
        // Match exactly the old sub0 result before assigning output ownership.
        p0=__shfl_sync(0xffffffffu,p0,0,4);
        p1=__shfl_sync(0xffffffffu,p1,0,4);
        if(sub==((tile/16)&3)) {
          int slot=tile/64;
          total0[slot]=__fadd_rn(total0[slot],p0);
          total1[slot]=__fadd_rn(total1[slot],p1);
        }
      }
    }
  }
  // All32 lanes own four different output keys and participate in histograms.
  #pragma unroll
  for(int j=0;j<2;++j) {
    #pragma unroll
    for(int half=0;half<2;++half) {
      int id=first+(sub+4*j)*16+group+half*8;
      bool exists=b<batch&&id<n;
      int length=b<batch?max(0,min(n,lengths[b])):0;
      int64_t physical=exists&&id<length?int64_t(pages[id/64])*64+id%64:-1;
      bool valid=physical>=0&&physical<capacity;
      unsigned mask=__ballot_sync(0xffffffffu,valid);
      if(valid) {
        float score=(half?total1[j]:total0[j]);
        uint32_t bits=ordered_bits(score);prefixes[b*n+id]=bits>>18;
        if constexpr(CaptureScores)scores[b*n+id]=score;
        unsigned peers=__match_any_sync(mask,bits>>21);
        if(lane==__ffs(peers)-1)
          atomicAdd(histogram+(b*Shards+blockIdx.x%Shards)*Bins+(bits>>21),__popc(peers));
      } else if(exists) {
        prefixes[b*n+id]=0;if constexpr(CaptureScores)scores[b*n+id]=-CUDART_INF_F;
      }
    }
  }
}
