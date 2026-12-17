// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// Prefetch the common forward sign sidecar before waiting on GEMM accumulators.
// Kind 0 is uint8 [C/64][M][8] in the forward GEMM pixel/nibble order.
template<int Kind>
struct PackedSlope {
  struct SharedStorage {};
  struct Arguments { const uint8_t* ptr; int M,N,H,W,nimg; };
  using Params=Arguments;
  template<class P> static constexpr Params to_underlying_arguments(P const&, Arguments const& a, void*) { return a; }
  template<class P> static bool can_implement(P const&, Arguments const&) { return true; }
  template<class P> static size_t get_workspace_size(P const&, Arguments const&) { return 0; }
  template<class P> static cutlass::Status initialize_workspace(P const&, Arguments const&, void*, cudaStream_t, cutlass::CudaHostAdapter* = nullptr) { return cutlass::Status::kSuccess; }
  CUTLASS_HOST_DEVICE PackedSlope() {}
  CUTLASS_HOST_DEVICE PackedSlope(Params const& p, SharedStorage const&) : pp(&p) {}
  Params const* pp;
  CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
  CUTLASS_DEVICE bool is_C_load_needed() const { return false; }
  template<class... A> CUTLASS_DEVICE auto get_producer_load_callbacks(fusion::ProducerLoadArgs<A...> const&) { return fusion::EmptyProducerLoadCallbacks{}; }
  template<class CT, class RT, int E, int NM, int NN>
  struct Callbacks : fusion::EmptyConsumerStoreCallbacks {
    CT coords; RT residue; Params const* p;
    int cm=0,cn=0;
    CUTLASS_DEVICE Callbacks(CT c,RT r,Params const* a):coords(c),residue(r),p(a){}
    uint32_t all_words[NM*NN][E/32] = {};
    CUTLASS_DEVICE void begin(){
      #pragma unroll
      for(int en=0;en<NN;++en) {
        #pragma unroll
        for(int em=0;em<NM;++em) load_words(em,en);
      }
    }
    CUTLASS_DEVICE void load_words(int em,int en){
      auto &words=all_words[em+NM*en];
      auto c=cute::coalesce(coords(cute::_,cute::_,cute::_,em,en))(0);
      cm=p->M-cute::get<0>(residue)+cute::get<0>(c);
      cn=p->N-cute::get<1>(residue)+cute::get<1>(c);
      int m=cm,n=cn;
      static_assert(Kind==0,"common packed layout only");
      if constexpr(E%64==0) {
        #pragma unroll
        for(int j=0;j<E/64;++j) {
          if(m<p->M && n+64*j+64<=p->N) {
            auto ptr=reinterpret_cast<uint2 const*>(p->ptr)+int64_t((n+64*j)/64)*p->M+m;
            uint2 v=*ptr;words[2*j]=v.x;words[2*j+1]=v.y;
          }
        }
      } else {
        #pragma unroll
        for(int j=0;j<E/32;++j) if(m<p->M && n+32*j+32<=p->N)
          words[j]=reinterpret_cast<uint32_t const*>(p->ptr)[(int64_t((n+32*j)/64)*p->M+m)*2+((n+32*j)%64)/32];
      }

    }
    template<typename EA,int FS>
    CUTLASS_DEVICE auto visit(cutlass::Array<EA,FS> const& acc,int ev,int em,int en){
      static_assert(FS==32 || FS==64 || FS==128,"packed EVT needs 32/64/128-channel fragments");
      auto const &words=all_words[em+NM*en];
      cutlass::Array<float,FS> out;
      #pragma unroll
      for(int i=0;i<FS;i++){
        bool neg;
        int b=i%8,j=(i%32)/8;
        neg=(words[ev*(FS/32)+i/32]>>(4*(2*(b&3)+(b>>2))+j))&1;
        out[i]=neg ? float(acc[i])*float(DX_LEAKY_SLOPE) : float(acc[i]);
      }
      return cutlass::NumericArrayConverter<ElementOut,float,FS>{}(out);
    }
  };
  template<bool RS,class... A> CUTLASS_DEVICE auto get_consumer_store_callbacks(fusion::ConsumerStoreArgs<A...> const& a){
    constexpr int E=decltype(cute::size(a.tCcD(cute::_,cute::_,cute::_,0,0)))::value;
    constexpr int NM=decltype(cute::size<3>(a.tCcD))::value;
    constexpr int NN=decltype(cute::size<4>(a.tCcD))::value;
    return Callbacks<cute::remove_cvref_t<decltype(a.tCcD)>,cute::remove_cvref_t<decltype(a.residue_tCcD)>,E,NM,NN>(a.tCcD,a.residue_tCcD,pp);
  }
};

template<int Kind,class Tile>
static torch::Tensor dx_packed_impl(torch::Tensor dy,torch::Tensor w,torch::Tensor mask,int raster,int swizzle){
  const c10::cuda::CUDAGuard guard(dy.device());
  TORCH_CHECK(dy.is_cuda() && w.is_cuda() && mask.is_cuda() && dy.device()==w.device() && dy.device()==mask.device(),"CUDA device mismatch");
  TORCH_CHECK(dy.scalar_type()==torch::kBFloat16 && w.scalar_type()==torch::kBFloat16 && mask.scalar_type()==torch::kUInt8,"dtype mismatch");
  TORCH_CHECK(dy.dim()==4 && w.dim()==2 && dy.is_contiguous() && w.is_contiguous() && mask.is_contiguous(),"shape/layout mismatch");
  int ni=dy.size(0),h=dy.size(1),wi=dy.size(2),m=ni*h*wi,k=dy.size(3),n=w.size(1);
  TORCH_CHECK(w.size(0)==k && n%64==0 && k%8==0,"channels unsupported");
  int64_t size=int64_t(m)*n/8;
  TORCH_CHECK(mask.numel()==size && (reinterpret_cast<uintptr_t>(mask.data_ptr())%16)==0,"invalid mask size/alignment");
  torch::Tensor out=torch::empty({ni,h,wi,n},dy.options());
  using E=PackedSlope<Kind>;
  typename E::Arguments a{mask.data_ptr<uint8_t>(),m,n,h,wi,ni};
  return run_dx_one<Tile,Shape<_2,_1,_1>,cutlass::gemm::collective::KernelScheduleAuto,cutlass::epilogue::collective::EpilogueScheduleAuto,E>(dy,w,m,n,k,out,nullptr,a,raster,swizzle);
}
