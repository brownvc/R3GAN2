// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// Dense grouped 3x3 dW, B200 / sm_100a / CUDA 12.9.
// Exact gradients for independent groups of 32; no pruning, metadata or im2col.
// One halo per tile. M128 encodes ci/dx; N96 encodes co/reversed dy.
// Z has two zero rows at each tile edge; M rows 96:128 are discarded.
// At 8x8, A's K8 stride jumps one 10-pixel halo row (640 bytes).
// Four stages at 8x8, two at 16x16; both target two CTA grid waves.
// Fixed-order split-K reduction returns canonical fp32 [C,32,3,3].
// Keep the noinline issue helper: the initial inline form failed on CUDA 12.9.
#include <cstdint>
#include <mutex>

#include <cuda.h>
#include <cutlass/arch/config.h>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>

#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "grouped_wgrad_kernel.cu is an sm_100a-only TU: nvcc >= 12.8 with CUTLASS SM100 support is required"
#endif

using namespace cute;
using TypeAB = cutlass::bfloat16_t;
namespace dense_wgrad {

template<int TILE>
struct Geometry {
  static constexpr int TW = TILE, TH = TILE;
  static constexpr int HALO_W = TW + 2, HALO_H = TH + 2;
  static constexpr int HALO_PITCH = HALO_W * 32;
  static constexpr int HALO_ELEMS = HALO_H * HALO_PITCH;
  static constexpr int HALO_PAD = TILE == 8 ? 384 : 256;
  static constexpr int TILE_ELEMS = TW * 32 * TH;

  CUTE_HOST_DEVICE static constexpr auto mma_b_layout() {
    auto plain = make_layout(
      make_shape(make_shape(make_shape(Int<32>{}, Int<3>{}), Int<16>{}), Int<1>{}, Int<16>{}),
      make_stride(make_stride(make_stride(Int<1>{}, Int<TW*32>{}), Int<32>{}), Int<0>{}, Int<512>{}));
    return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
  }

  CUTE_HOST_DEVICE static constexpr auto halo_layout() {
    [[maybe_unused]] auto plain = make_layout(
      make_shape (Int<32>{}, Int<HALO_W>{}, Int<HALO_H>{}),
      make_stride(Int<1>{},  Int<32>{},    Int<HALO_PITCH>{}));
    return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
  }
  CUTE_HOST_DEVICE static constexpr auto z_layout() {
    [[maybe_unused]] auto plain = make_layout(
      make_shape (Int<32>{}, Int<TW>{}, Int<TH>{}),
      make_stride(Int<1>{},  Int<32>{},    Int<TW * 32>{}));
    return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
  }
  template <class T>
  CUTE_HOST static auto make_tma_x(T const* d, int N, int H, int W_, int C) {
    Tensor g = make_tensor(make_gmem_ptr(d),
        make_shape (C, W_, H, N),
        make_stride(Int<1>{}, int64_t(C), int64_t(W_) * C, int64_t(H) * W_ * C));
    return make_tma_copy(SM90_TMA_LOAD{}, g, halo_layout());
  }
  template <class T>
  CUTE_HOST static auto make_tma_z(T const* d, int N, int H, int W_, int C) {
    Tensor g = make_tensor(make_gmem_ptr(d),
        make_shape (C, W_, H, N),
        make_stride(Int<1>{}, int64_t(C), int64_t(W_) * C, int64_t(H) * W_ * C));
    return make_tma_copy(SM90_TMA_LOAD{}, g, z_layout());
  }

  template <int STAGES>
  struct SharedStorage {
    alignas(1024) TypeAB A[STAGES * (HALO_ELEMS + HALO_PAD)];
    alignas(1024) TypeAB Z[STAGES * (TILE_ELEMS + (4*TILE*32))];
    alignas(16) cute::uint64_t full[STAGES];
    alignas(16) cute::uint64_t mma_done[STAGES];
    alignas(16) cute::uint64_t drain_done;
    alignas(16) cute::uint32_t tmem_base;
  };

  CUTE_HOST_DEVICE static constexpr auto mma_a_layout() {
    [[maybe_unused]] auto plain = make_layout(
      make_shape (make_shape(make_shape(Int<32>{}, Int<4>{}),
                             make_shape(Int<8>{}, Int<2>{})),
                  Int<1>{}, make_shape(Int<16>{}, Int<3>{})),
      make_stride(make_stride(make_stride(Int<1>{}, Int<32>{}),
                              make_stride(Int<32>{}, Int<(TILE == 8 ? HALO_PITCH : 256)>{})),
                  Int<0>{}, make_stride(Int<HALO_PITCH>{}, Int<HALO_PITCH>{})));
    return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
  }

};
__device__ __forceinline__ void dense_mma(uint32_t d,uint64_t a,uint64_t b,uint32_t id,uint32_t sc) {
  asm volatile("{.reg .pred p; setp.ne.b32 p,%4,0; tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,p;}"
               :: "r"(d),"l"(a),"l"(b),"r"(id),"r"(sc) : "memory");
}
template<int ROWS,int STEP,int AY,int BY>
__device__ __noinline__ void issue_tile(uint32_t d,uint64_t a,uint64_t b,
                                       uint32_t id,uint32_t sc,uint32_t barrier) {
  #pragma unroll
  for(int r=0;r<ROWS;r+=STEP)
    dense_mma(d,a+uint64_t(r*AY),b+uint64_t(r*BY),id,r==0?sc:1u);
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
               :: "r"(barrier) : "memory");
}
template <int TILE, int STAGES, class TmaA, class TmaZ>
__global__ void __launch_bounds__(128, 1)
dense_device(CUTE_GRID_CONSTANT TmaA const tmaA,
               CUTE_GRID_CONSTANT TmaZ const tmaZ,
               float* __restrict__ ws,
               int N, int H, int W_, int C,
               long items_per_slab, int tpi, int tpr, int peers)
{
  using G = Geometry<TILE>;
  constexpr int IMGE = G::HALO_ELEMS + G::HALO_PAD;
  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<typename G::template SharedStorage<STAGES>*>(smem_raw);

  const int S    = C / 32;
  const int slab = blockIdx.x % S;
  const int peer = blockIdx.x / S;
  const int c0   = slab * 32;
  const int tid  = threadIdx.x;
  if constexpr (TILE == 8) {
    for (int i=tid;i<STAGES*G::HALO_PAD;i+=128)
      ss.A[(i/G::HALO_PAD)*IMGE+G::HALO_ELEMS+i%G::HALO_PAD]=TypeAB(0);
    __syncthreads();
  }

  long it0 = peer;
  long jmax = (items_per_slab - it0 + peers - 1) / peers;
  if (it0 >= items_per_slab) jmax = 0;

  float* slot = ws + int64_t(blockIdx.x) * 288 * 32;
  if (jmax == 0) {
    for (int i = tid; i < 288 * 32; i += 128) slot[i] = 0.f;
    return;
  }

  for (int i = tid; i < STAGES * (4*TILE*32); i += 128) {
    int st=i/(4*TILE*32), off=i%(4*TILE*32);
    int zoff=off < 2*G::TW*32 ? off : off+G::TILE_ELEMS;
    ss.Z[st*(G::TILE_ELEMS+(4*TILE*32))+zoff]=TypeAB(0);
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();
  if (tid == 0) {
    CUTE_UNROLL
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full[s], 1);
      cute::initialize_barrier(ss.mma_done[s], 1);
    }
    cute::initialize_barrier(ss.drain_done, 1);
  }
  uint32_t elect_one_warp = (tid / 32 == 0);
  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  if (elect_one_warp) { tmem_allocator.allocate(128, &ss.tmem_base); tmem_allocator.release_allocation_lock(); asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_F16BF16_SS<TypeAB, TypeAB, float, 128, 32,
                           UMMA::Major::MN, UMMA::Major::MN>{});
  ThrMMA cta_mma = tiled_mma.get_slice(0);
  auto wide_mma = make_tiled_mma(SM100_MMA_F16BF16_SS<TypeAB,TypeAB,float,128,96,UMMA::Major::MN,UMMA::Major::MN>{});
  auto wide_cta = wide_mma.get_slice(0);

  auto gW_proto = make_tensor(make_gmem_ptr(slot),
      make_layout(make_shape(Int<128>{}, Int<32>{}),
                  make_stride(Int<1>{}, Int<288>{})));
  auto tCgW = cta_mma.partition_C(gW_proto);
  using AccT = decltype(cta_mma.make_fragment_C(tCgW));
  AccT acc[3] = {cta_mma.make_fragment_C(tCgW), cta_mma.make_fragment_C(tCgW),
                 cta_mma.make_fragment_C(tCgW)};
  CUTE_UNROLL
  for (int dy = 0; dy < 3; ++dy) acc[dy].data() = ss.tmem_base + uint32_t((2 - dy) * 32);

  constexpr uint32_t STAGE_TX = uint32_t(G::HALO_ELEMS + G::TILE_ELEMS) * 2;
  constexpr uint32_t A_YSTEP = uint32_t(G::HALO_PITCH * 2 / 16);
  constexpr uint32_t B_YSTEP = uint32_t(G::TW * 32 * 2 / 16);
  auto const* mapA = tmaA.get_tma_descriptor();
  auto const* mapZ = tmaZ.get_tma_descriptor();
  if (tid == 32) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(mapA)) : "memory");
  if (tid == 33) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(mapZ)) : "memory");

  if (tid >= 32 && tid < 34) {

    const int part = tid - 32;
    int n_cur = int(it0 / tpi), t_cur = int(it0 % tpi);
    int s = 0;
    auto issue = [&]() {
      const int r0 = (t_cur / tpr) * G::TH, cl0 = (t_cur % tpr) * G::TW;
      if (part == 0) cute::set_barrier_transaction_bytes(ss.full[s], STAGE_TX);
      __syncwarp(0x3u);
      if (part == 0)
        SM90_TMA_LOAD_4D::copy(mapA, &ss.full[s], 0, (void*)(ss.A + s * IMGE), c0, cl0 - 1, r0 - 1, n_cur);
      else
        SM90_TMA_LOAD_4D::copy(mapZ, &ss.full[s], 0, (void*)(ss.Z + s * (G::TILE_ELEMS + (4*TILE*32)) + 2 * G::TW * 32), c0, cl0, r0, n_cur);

      t_cur += peers; n_cur += t_cur / tpi; t_cur %= tpi;
      s = (s + 1 == STAGES) ? 0 : s + 1;
    };
    for (long j = 0; j < (jmax < STAGES ? jmax : (long)STAGES); ++j) issue();
    uint32_t ph_md = 0u;
    for (long j = 0; j + STAGES < jmax; ++j) {
      cute::wait_barrier(ss.mma_done[s], (ph_md >> s) & 1u);
      ph_md ^= 1u << s;
      issue();
    }
  }

  if (tid < 32) {
    uint64_t daS[STAGES], dbS[STAGES];
    CUTE_UNROLL
    for (int s = 0; s < STAGES; ++s) {
      auto fA = cta_mma.make_fragment_A(make_tensor(make_smem_ptr(ss.A + s * IMGE), G::mma_a_layout()));
      auto fB = wide_cta.make_fragment_B(make_tensor(make_smem_ptr(ss.Z + s * (G::TILE_ELEMS + (4*TILE*32))), G::mma_b_layout()));
      daS[s] = uint64_t(fA(_, _, make_coord(0, 0))[0]);
      dbS[s] = uint64_t(fB(_, _, 0)[0]);
    }
    const uint32_t idesc = uint32_t(UMMA::make_runtime_instr_desc<>(tiled_mma.idesc_) >> 32);
    const uint32_t d0 = ss.tmem_base;
    uint32_t ph_full = 0u;
    int s = 0;
    for (long j = 0; j < jmax; ++j) {
      cute::wait_barrier(ss.full[s], (ph_full >> s) & 1u);
      ph_full ^= 1u << s;
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      if (cute::elect_one_sync()) {
        const uint64_t da = daS[s], db = dbS[s];
        const uint32_t first = (j == 0) ? 0u : 1u;
        const uint32_t triple_id=(idesc & ~(63u<<17)) | (12u<<17);
        issue_tile<(TILE+2),(16/TILE),A_YSTEP,B_YSTEP>(d0,da,db,triple_id,first,cast_smem_ptr_to_uint(&ss.mma_done[s]));
      }
      __syncwarp();
      s = (s + 1 == STAGES) ? 0 : s + 1;
    }
  }

  if (tid < 32) cutlass::arch::umma_arrive(&ss.drain_done);
  cute::wait_barrier(ss.drain_done, 0);

  TiledCopy t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, acc[0]);
  ThrCopy thr_t2r = t2r.get_slice(tid);
  Tensor cW = make_identity_tensor(make_shape(Int<128>{}, Int<32>{}));
  auto tCcW = cta_mma.partition_C(cW);
  Tensor tDcW = thr_t2r.partition_D(tCcW);
  CUTE_UNROLL
  for (int dy = 0; dy < 3; ++dy) {
    Tensor gWt = make_tensor(make_gmem_ptr(slot + dy * 96),
        make_layout(make_shape(Int<128>{}, Int<32>{}),
                    make_stride(Int<1>{}, Int<288>{})));
    auto tDgW = thr_t2r.partition_D(cta_mma.partition_C(gWt));
    Tensor tDtA = thr_t2r.partition_S(acc[dy]);
    Tensor tDrA = make_tensor<float>(shape(tDgW));
    copy(t2r, tDtA, tDrA);
    CUTE_UNROLL
    for (int i = 0; i < size(tDrA); ++i)
      if (get<0>(tDcW(i)) < 96) tDgW(i) = tDrA(i);
  }

  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (elect_one_warp) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");

    tmem_allocator.free(ss.tmem_base, 128);
  }
}

__global__ void wg100_reduce(float const* __restrict__ ws,
                             float* __restrict__ dw,
                             int total, int stride, int peers)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    float acc = 0.f;
    for (int p = 0; p < peers; ++p) acc += ws[int64_t(p) * stride + i];
    const int co = i / 288, k = i - co * 288, dy = k / 96, dx = (k - dy * 96) >> 5, ci = k & 31;
    dw[co * 288 + ci * 9 + dy * 3 + dx] = acc;
  }
}

namespace {

int device_sms() {
  static int sms[64] = {};
  int dev = 0; cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  if (sms[dev] == 0)
    cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
  return sms[dev];
}

template <class TmaT, class MakeFn>
TmaT tma_cached(void const* ptr, int a, int b, int c, int d, MakeFn make) {
  struct Entry { const void* p; int dev, a, b, c, d; TmaT t; };
  static Entry ring[32];
  static int fill = 0, evict = 0;
  static std::mutex mu;
  int dev = 0; cudaGetDevice(&dev);
  std::lock_guard<std::mutex> lk(mu);
  for (int i = 0; i < fill; ++i) {
    Entry& e = ring[i];
    if (e.p == ptr && e.dev == dev &&
        e.a == a && e.b == b && e.c == c && e.d == d) return e.t;
  }
  int slot = (fill < 32) ? fill++ : (evict++ & 31);
  ring[slot] = Entry{ptr, dev, a, b, c, d, make()};
  return ring[slot].t;
}

static bool supported_sizes(int N, int C, int H, int W_) {
  if (N < 1 || C < 128 || C % 128 != 0 || H < 1 || W_ < 1) return false;
  if ((long long)C * 288 > (long long)INT32_MAX) return false;
  const long long hw = (long long)H * W_;
  if (hw > (1LL << 39) / C || hw * C >= (1LL << 39)) return false;
  return true;
}

template<int TILE>
struct DenseConfig {
  using G=Geometry<TILE>;
  static constexpr int STAGES=TILE==8?4:2, WAVES=2;
  static constexpr size_t smem_bytes() { return sizeof(typename G::template SharedStorage<STAGES>); }
  static bool can(int N, int C, int H, int W_) {
    if (!supported_sizes(N, C, H, W_) || smem_bytes() > 227 * 1024) return false;
    if constexpr (TILE==8) return H==8 && W_==8;
    return (H % G::TH == 0) && (W_ % G::TW == 0);
  }

  static void geom(int N, int C, int H, int W_,
                   int& S, long& items, int& tpi, int& tpr, int& peers) {
    S = C / 32;
    tpr = W_ / G::TW; tpi = (H / G::TH) * tpr;
    items = long(N) * tpi;
    long pl = long(device_sms()) * WAVES / S;
    if (pl < 1) pl = 1;
    if (pl > items) pl = items;
    peers = int(pl);
  }
  static long ws_elems(int N, int C, int H, int W_) {
    int S, tpi, tpr, peers; long items;
    geom(N, C, H, W_, S, items, tpi, tpr, peers);
    return long(S) * peers * 288 * 32;
  }
  static int run(const void* a1, const void* dz2, float* ws, float* dw,
                 int N, int C, int H, int W_, void* stream_) {
    auto stream = (cudaStream_t)stream_;
    auto makeA = [&] { return G::make_tma_x((TypeAB const*)a1, N, H, W_, C); };
    auto makeZ = [&] { return G::make_tma_z((TypeAB const*)dz2, N, H, W_, C); };
    using TmaA = decltype(makeA());
    using TmaZ = decltype(makeZ());
    TmaA tmaA = tma_cached<TmaA>(a1, N, H, W_, C, makeA);
    TmaZ tmaZ = tma_cached<TmaZ>(dz2, N, H, W_, C + 1, makeZ);
    auto* kern = dense_device<TILE, STAGES, TmaA, TmaZ>;
    static std::once_flag attr_once[64];
    static cudaError_t attr_err[64] = {};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    std::call_once(attr_once[dev], [&] {
      attr_err[dev] = cudaFuncSetAttribute(kern,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes());
    });
    if (attr_err[dev] != cudaSuccess) return (int)attr_err[dev];
    int S, tpi, tpr, peers; long items;
    geom(N, C, H, W_, S, items, tpi, tpr, peers);
    dim3 grid(unsigned(S * peers)), block(128);
    kern<<<grid, block, smem_bytes(), stream>>>(
        tmaA, tmaZ, ws, N, H, W_, C, items, tpi, tpr, peers);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    int total = C * 288;
    int rb = 256, rg = (total + rb - 1) / rb;
    if (rg > 1024) rg = 1024;
    wg100_reduce<<<rg, rb, 0, stream>>>(ws, dw, total, total, peers);
    return (int)cudaGetLastError();
  }
};

using WgRunFn = int (*)(const void*, const void*, float*, float*,
                        int, int, int, int, void*);
struct WgEntry {
  const char* name;
  bool (*can)(int, int, int, int);
  long (*ws)(int, int, int, int);
  WgRunFn run;
};

static const WgEntry kWgEntries[] = {
  {"wgD_r8",&DenseConfig<8>::can,&DenseConfig<8>::ws_elems,&DenseConfig<8>::run},
  {"wgD_t16",&DenseConfig<16>::can,&DenseConfig<16>::ws_elems,&DenseConfig<16>::run},
};

}

extern "C" int wg100_count() {
  return int(sizeof(kWgEntries) / sizeof(kWgEntries[0]));
}
extern "C" const char* wg100_name(int i) { return kWgEntries[i].name; }
extern "C" int wg100_can(int i, int N, int C, int H, int W_) {
  return kWgEntries[i].can(N, C, H, W_) ? 1 : 0;
}
extern "C" long wg100_ws_elems(int i, int N, int C, int H, int W_) {
  return kWgEntries[i].ws(N, C, H, W_);
}
extern "C" int wg100_run(int i, const void* a1, const void* dz2, void* ws,
                         void* dw, int N, int C, int H, int W_, void* stream) {
  return kWgEntries[i].run(a1, dz2, (float*)ws, (float*)dw, N, C, H, W_, stream);
}

}
