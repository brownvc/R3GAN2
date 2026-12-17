// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_kernel.cu -- sm100 grouped 3x3 conv (sm100_packed_gconv32), kernel TU with ZERO torch headers
// by design (torch/extension.h in this TU made ptxas spill 4 of 8 instantiations, ~1.8x slower).
// tcgen05 UMMA + TMEM, warp-specialized: warp 0 issues MMAs, warp 1 issues the halo TMA boxes,
// warps 4-7 (and 8-11 under EPI2Q) drain TMEM and store.
//
// Admissibility (a GENERAL rule on the dimensions, no list of resolutions).  The fused block's
// grouped 3x3 L2 on B200 has exactly two kernel geometries, instantiated as the four kernels below (group slab 4):
//   IS8      H == 8 && W == 8 && N % 2 == 0    the interleaved image-PAIR kernel: one 5-D TMA box per group pair
//   generic  H % 16 == 0 && W % 8 == 0, N >= 1  16x8 output tiles (M = 128 rows of ONE image), any tile count
// plus C % 128 == 0 (a slab is 4 groups x 32 channels) and the resource limits of sm100_packed_gconv32_route() below.
//   act    IS8       FACT EPI2Q            lrelu epilogue, two TMEM drain quads, interleaved image pairs
//   act    generic   FACT EPI2Q UISSUE     + hand-rolled tcgen05.mma issue loop from a descriptor table
//   slope  IS8       FSLP UISSUE PARISSUE  slope-multiply epilogue, issue loop, box issue on GS loader lanes
//   slope  generic   FSLP UISSUE
// The generic routes were MEASURED at 16x16 and 32x32 (the r16 / r32 regimes of the training workload); every
// other generic geometry (48x48, 64x64, 96x96, 16x24, 32x8, ...) runs the SAME binary -- the per-tile arithmetic
// is identical, so each output tile is bitwise what the same tile produces at 16x16 / 32x32 -- at an unmeasured
// speed.  sm100_packed_gconv32_run_act / sm100_packed_gconv32_run_slope (bottom of the file) route by that rule and return GCONV32_ERR_ROUTE
// / GCONV32_ERR_LIMIT for anything else (nothing launched).  There is no plain-fprop kernel, no GS2 kernel, no
// other variant combination, no sign-bitmap emission and no research mock: a request outside the rule is refused
// by the binding (grouped_conv_binding.cpp) before any output is allocated.
//
// What a new geometry needs (the real limits, not a list):
//   * H not a multiple of 16 (4x4, 8x16, 12x12, 20x20, 8xW): the generic kernel's M = 128 tile is 16 rows of ONE
//     image and the IS8 kernel pairs exactly two 8x8 images.  A 4x4 stage needs a kernel that packs 8 images into
//     one M tile (a 6-D TMA box + a new epilogue lane map); an 8xW stage needs the pair layout generalized to W.
//   * W not a multiple of 8: the tile is 8 columns wide (M = 16 x 8); a partial last column tile needs a masked
//     epilogue store (the halo TMA box already zero-fills out-of-bounds columns; the store does not mask).
//   * N odd at 8x8: the pair kernel's TMA box carries two images; an odd tail needs a half-pair epilogue path.
//
// Feature terms (kept from the measured routing, all bitwise-equal in output):
//   EPI2Q    384-thread block; warps 8-11 form a second TMEM quad and split the epilogue groups
//   UISSUE   raw tcgen05.mma issue loop reading (desc_a, desc_b) pairs from a table the MMA warp fills once
//   PARISSUE activation box issue spread across the GS loader lanes of warp 1 (the r8 regime)

#include <cstdint>
#include <algorithm>
#include <mutex>

#include <cuda_runtime.h>

#include <cutlass/arch/config.h>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/numeric/integral_constant.hpp>
#include <cute/algorithm/cooperative_copy.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>

#if !defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
#error "grouped_conv_kernel.cu is an sm_100a-only TU: nvcc >= 12.8 with CUTLASS SM100 support is required"
#endif

using namespace cute;

static constexpr int GS      = 4;               // groups per slab: the one production slab
static constexpr int TH      = 16, TW = 8;      // output tile 16x8 = M 128
static constexpr int HALO_H  = TH + 2, HALO_W = TW + 2;   // 18 x 10
static constexpr int PITCH   = HALO_W * 32;     // 320 elems / halo row / group
static constexpr int IMG_EL  = HALO_H * PITCH;  // 5760 elems per group image
static constexpr int WBLK_EL = 32 * 288;        // per-group packed weight block

// Host-side return codes of sm100_packed_gconv32_run_act / sm100_packed_gconv32_run_slope (0 = launched; > 0 = a cudaError_t; < 0 = these).
//   ERR_ROUTE  the geometry has no kernel (the rule in the header)     ERR_LIMIT  a resource limit is exceeded
enum : int { GCONV32_ERR_LAUNCH = -1, GCONV32_ERR_ROUTE = -2, GCONV32_ERR_LIMIT = -3 };

// The ONE admissibility rule of this TU, used by both entry points (the binding repeats it with messages, the
// Python in_scope mirrors it).  Returns the route, or ROUTE_NONE with *err set.
//   generic kernel   H % TH == 0 && W % TW == 0, any N >= 1        IS8 kernel   H == 8 && W == 8, N even
//   C % 128 == 0 (GS * 32 channels per slab), every extent >= 1 (a TMA tensor map needs nonzero extents).
// Resource limits (ERR_LIMIT), the real ones found in this TU:
//   * the epilogue addresses one output tile with int32 offsets from a per-tile int64 base: the tile spans TH rows
//     of pitch W * C elements, so TH * W * C must be <= INT32_MAX (W * C < 2^27; 43,690 columns at C = 3072);
//   * the TMA tensor map (cuTensorMapEncodeTiled) needs every global stride < 2^40 bytes: the image stride
//     H * W * C * 2 B (the IS8 map's pair stride is 2x that, still 8x8 only), and extents < 2^32 (ints here);
//   * the tile count N * (H / TH) * (W / TW) and every image offset are int64 (`long items`, `base_el`).
enum : int { GCONV32_ROUTE_NONE = 0, GCONV32_ROUTE_IS8 = 1, GCONV32_ROUTE_GENERIC = 2 };
static int sm100_packed_gconv32_route(int N, int H, int W, int C, int* err)
{
  *err = 0;
  if (N < 1 || H < 1 || W < 1 || C < 128 || C % 128 != 0) { *err = GCONV32_ERR_ROUTE; return GCONV32_ROUTE_NONE; }
  int route = GCONV32_ROUTE_NONE;
  if (H == 8 && W == 8) {
    if (N % 2 != 0) { *err = GCONV32_ERR_ROUTE; return GCONV32_ROUTE_NONE; }
    route = GCONV32_ROUTE_IS8;
  } else if (H % TH == 0 && W % TW == 0) {
    route = GCONV32_ROUTE_GENERIC;
  } else {
    *err = GCONV32_ERR_ROUTE; return GCONV32_ROUTE_NONE;
  }
  const long long wc = (long long)W * C;
  if ((long long)TH * wc > (long long)INT32_MAX) { *err = GCONV32_ERR_LIMIT; return GCONV32_ROUTE_NONE; }
  if ((long long)H * wc * 2 >= (1LL << 40))      { *err = GCONV32_ERR_LIMIT; return GCONV32_ROUTE_NONE; }
  return route;
}

// ---- layouts (G2-proven family) --------------------------------------------
// A window: canonical B64 K-major, halo row pitch in the SBO slot, taps folded
// into NumK = (6,3) : (16, 320)  [(k16,dx) fused contiguous, dy at row pitch]
template <int DY>   // dy tap stride: 320 (16x8 tiles) or 640 (8x8 pair, cfg4)
CUTE_HOST_DEVICE constexpr auto make_win_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (make_shape(make_shape(Int<8>{}, Int<16>{}), make_shape(Int<8>{}, Int<2>{})),
                Int<1>{}, make_shape(Int<6>{}, Int<3>{})),
    make_stride(make_stride(make_stride(Int<32>{}, Int<PITCH>{}), make_stride(Int<1>{}, Int<8>{})),
                Int<0>{}, make_stride(Int<16>{}, Int<DY>{})));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}
static constexpr int IMG_EL8 = 2 * 10 * 10 * 32;   // cfg4: two interleaved 8x8 images

// Pipeline depth: X-ring stages == TMEM accumulator sets (tile parity couples them).
static constexpr int PDEPTH = 2;

template <class TiledMma>
CUTE_HOST_DEVICE constexpr auto make_wblk_layout(TiledMma const& mma) {
  return UMMA::tile_to_mma_shape(UMMA::Layout_K_SW64_Atom<cutlass::bfloat16_t>{},
           partition_shape_B(mma, make_shape(Int<32>{}, Int<288>{})));
}

// TMA view of one group halo image: modes (32ch, (10px, 18row)) so
// make_tma_copy maps them onto the gmem (C, W, H, N) tensor's leading modes.
CUTE_HOST_DEVICE constexpr auto make_img_tma_layout() {
  // v1.41: FLAT rank-3, one smem mode per gmem tile mode (C, W, H) -- the
  // nested (10,18) form risked mispairing against the rank-4 gmem tensor.
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, Int<HALO_W>{}, Int<HALO_H>{}),
    make_stride(Int<1>{},  Int<32>{},     Int<PITCH>{}));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

// The im8 pair interleave offset(im,row) = im*320 + row*640 el is CONTIGUOUS as
// the 4-mode nest (C, W, im, row) with strides (1, 32, 320, 640), so a 5D tensor
// map (C, W, im, H, pair) delivers a group's whole image pair (12,800 B) in ONE
// TMA call instead of 20 x 640 B row-calls (which stall the loader on TMA
// small-transaction backpressure): fprop r8 +17%, act r8 +15%, bitwise-equal.
CUTE_HOST_DEVICE constexpr auto make_img8_pair_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, Int<10>{}, Int<2>{}, Int<10>{}),
    make_stride(Int<1>{},  Int<32>{}, Int<320>{}, Int<640>{}));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

template <class TypeAB>
CUTE_HOST auto make_conv_tma8_pair(TypeAB const* dIn, int N, int W, int C) {
  Tensor gA = make_tensor(make_gmem_ptr(dIn),
      make_shape (C, W, Int<2>{}, Int<8>{}, N / 2),
      make_stride(Int<1>{}, int64_t(C), int64_t(8) * W * C, int64_t(W) * C,
                  int64_t(16) * W * C));
  return make_tma_copy(SM90_TMA_LOAD{}, gA, make_img8_pair_layout());
}

template <class TypeAB>
CUTE_HOST auto make_wpk_tma(TypeAB const* dWpk, int C) {
  // wpk = [C/32 blocks][9216 elems], blocks contiguous; one (256, GS*36)
  // box covers a slab's weights. Flat layouts both sides (host pre-permuted).
  Tensor gW = make_tensor(make_gmem_ptr(dWpk),
      make_shape (Int<256>{}, (C / 32) * 36),
      make_stride(Int<1>{},   Int<256>{}));
  auto sW = make_layout(make_shape(Int<256>{}, Int<GS * 36>{}),
                        make_stride(Int<1>{}, Int<256>{}));
  return make_tma_copy(SM90_TMA_LOAD{}, gW, sW);
}

template <class TypeAB>
CUTE_HOST auto make_conv_tma(TypeAB const* dIn, int N, int H, int W, int C) {
  Tensor gA = make_tensor(make_gmem_ptr(dIn),
      make_shape (C, W, H, N),
      make_stride(Int<1>{}, int64_t(C), int64_t(W) * C, int64_t(H) * W * C));
  return make_tma_copy(SM90_TMA_LOAD{}, gA, make_img_tma_layout());
}

template <class TypeAB, class BBlkLayout>
struct SharedStorageGC
{
  alignas(1024) cute::ArrayEngine<TypeAB, PDEPTH * GS * IMG_EL8> A;      // PDEPTH stages x GS images (8x8-pair size >= 16x8)
  alignas(1024) cute::ArrayEngine<TypeAB, GS * cute::cosize_v<BBlkLayout>> W;
  alignas(16)   cute::uint64_t w_full;          // weights TMA   (expect_tx, count 1)
  alignas(16)   cute::uint64_t stage_full[PDEPTH];   // loaders -> mma   (count 96)
  alignas(16)   cute::uint64_t mma_done[PDEPTH];     // umma retirement  (count 1)
  alignas(16)   cute::uint64_t acc_free[PDEPTH];     // epi tld done     (count 128)
  alignas(16)   cute::uint32_t tmem_base_ptr;
  // UISSUE: (s,k,g) -> (desc_a, desc_b) table, filled once by the MMA warp (+2,304 B).
  alignas(16)   cute::uint64_t dtab[PDEPTH * 18 * GS * 2];
};

CUTE_DEVICE void mbar_arrive(cute::uint64_t& bar) {
  uint32_t a = cast_smem_ptr_to_uint(&bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
template <class TDo, class TDj>
CUTE_DEVICE void store_y(TDo const& tDo, TDj& dj) { cute::copy(tDo, dj); }

template <class SharedStorage, class TypeAB, class BBlkLayout, class TiledMma, class TmaT, class TmaW,
          bool IS8, bool FACT, bool FSLP, bool PARISSUE, bool EPI2Q, bool UISSUE, bool PACKED>
__global__ static void __launch_bounds__(EPI2Q ? 384 : 256, 1)
sm100_packed_gconv32_device(CUTE_GRID_CONSTANT TmaT const tma,
                CUTE_GRID_CONSTANT TmaW const tmaw,
                TypeAB const* __restrict__ in,      // NHWC
                TypeAB const* __restrict__ wpk,     // [S][GS][32n][288k] packed
                TypeAB* __restrict__ out,           // NHWC, output pitch == C
                TiledMma tiled_mma,
                int N, int H, int W, int C,
                int S, int peers, long items_per_slab,
                float alpha,
                TypeAB const* __restrict__ slope_src, uint8_t* __restrict__ mask_out)   // FSLP: bf16 NHWC, same shape as `in`
{
  static_assert(FACT != FSLP, "one epilogue per kernel: lrelu (FACT) or slope multiply (FSLP)");
  // v1.0 warp specialization (256 threads):
  //   warp 0        MMA issue only
  //   warps 4-7     epilogue: tmem 32x load (warp%4 == lane group),
  //                 convert+stage to E, coalesced flush
  //   warp 1        thread 32 issues all activation-halo TMA (post-TMA rewrite;
  //                 remaining loader-warp threads idle by design)
  // TMEM accumulators double-buffered: set p = tile parity, 2x128 of 512 cols.
  // Pipeline barriers (tile parity p couples stage p <-> acc set p):
  //   stage_full[p] : loaders done          -> mma may read stage p
  //   mma_done[p]   : tile-p MMAs retired   -> loaders may refill stage p (j+2)
  //                                            AND epi may drain acc set p
  //   acc_free[p]   : epi tld complete      -> mma may Zero acc set p (j+2)
  extern __shared__ char smem_raw[];
  SharedStorage& ss = *reinterpret_cast<SharedStorage*>(smem_raw);

  int slab = blockIdx.x % S;
  int peer = blockIdx.x / S;
  int c0   = slab * (GS * 32);
  constexpr int IMGE = IS8 ? IMG_EL8 : IMG_EL;
  int tpr  = IS8 ? 1 : W / TW;
  int tpi  = IS8 ? 1 : (H / TH) * tpr;

  int warp = threadIdx.x >> 5;
  bool is_mma  = (warp == 0);
  bool is_epi  = (warp >= 4);                  // threads 128..: warp%4 == TMEM lane group (hardware constraint)

  ThrMMA cta_mma = tiled_mma.get_slice(0);
  uint32_t elect_one_warp = (threadIdx.x / 32 == 0);

  using TmemAllocator = cute::TMEM::Allocator1Sm;
  TmemAllocator tmem_allocator{};
  constexpr int ACOLS = PDEPTH * GS * 32;   // tcgen05.alloc column count (256, a power of two)
  if (elect_one_warp) {
    tmem_allocator.allocate(ACOLS, &ss.tmem_base_ptr);   // PDEPTH acc sets x GS groups
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");     // the alloc's smem write is ordered before the barrier below
  }
  if (threadIdx.x == 0) {
    cute::initialize_barrier(ss.w_full, 1);
    for (int p = 0; p < PDEPTH; ++p) {
      cute::initialize_barrier(ss.stage_full[p], 1);   // expect_tx arrive
      cute::initialize_barrier(ss.mma_done[p], 1);
      cute::initialize_barrier(ss.acc_free[p], EPI2Q ? 256 : 128);
    }
  }
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");                    // every thread's tcgen05 use of tmem_base_ptr after the barrier (PTX ISA tcgen05.fence)

  // ---- weights: one TMA box per CTA (K2; flat both sides since v1.72) ----
  static_assert(cute::cosize_v<BBlkLayout> == WBLK_EL,
                "flat weight load assumes a compact canonical block layout");
  if (threadIdx.x == 0) {
    cute::set_barrier_transaction_bytes(ss.w_full, GS * WBLK_EL * 2);
    Tensor gWc = tmaw.get_tma_tensor(make_shape(Int<256>{}, (C / 32) * 36));
    Tensor gBoxW = domain_offset(make_coord(0, slab * GS * 36),
        make_tensor(gWc.data(), make_shape(Int<256>{}, Int<GS * 36>{}), gWc.stride()));
    Tensor sW = make_tensor(make_smem_ptr(ss.W.begin()),
        make_layout(make_shape(Int<256>{}, Int<GS * 36>{}),
                    make_stride(Int<1>{}, Int<256>{})));
    auto [tG, tS] = tma_partition(tmaw, Int<0>{}, Layout<_1>{},
                                  group_modes<0,2>(sW), group_modes<0,2>(gBoxW));
    copy(tmaw.with(ss.w_full), tG, tS);
  }
  // K3: only the MMA warp reads W -- it alone waits (below), so the loader's
  // first halo TMA and all construction proceed under the weights transfer.
  __syncthreads();

  // ---- hoisted MMA fragments (warp 0 uses these) ----
  auto mkA = [&](int st, int g) {
    return cta_mma.make_fragment_A(
        make_tensor(make_smem_ptr(ss.A.begin() + st * (GS * IMGE) + g * IMGE), make_win_layout<IS8 ? 640 : 320>()));
  };
  auto mkB = [&](int g) {
    return cta_mma.make_fragment_B(
        make_tensor(make_smem_ptr(ss.W.begin() + g * cute::cosize_v<BBlkLayout>), BBlkLayout{}));
  };
  using FA = decltype(mkA(0, 0));
  using FB = decltype(mkB(0));
  FA fA[2][GS] = {{mkA(0,0), mkA(0,1), mkA(0,2), mkA(0,3)},
                  {mkA(1,0), mkA(1,1), mkA(1,2), mkA(1,3)}};
  FB fB[GS]    =  {mkB(0),   mkB(1),   mkB(2),   mkB(3)};

  // ---- accumulators: 2 sets x GS, disjoint TMEM columns ----
  auto gD_proto = make_tensor(make_gmem_ptr(out),
      make_layout(make_shape(make_shape(Int<TW>{}, Int<TH>{}), Int<32>{}),
                  make_stride(make_stride(C, W * C), _1{})));
  auto tCgD_proto = cta_mma.partition_C(gD_proto);
  using AccT = decltype(cta_mma.make_fragment_C(tCgD_proto));
  AccT acc[PDEPTH][GS] = {
    {cta_mma.make_fragment_C(tCgD_proto), cta_mma.make_fragment_C(tCgD_proto),
     cta_mma.make_fragment_C(tCgD_proto), cta_mma.make_fragment_C(tCgD_proto)},
    {cta_mma.make_fragment_C(tCgD_proto), cta_mma.make_fragment_C(tCgD_proto),
     cta_mma.make_fragment_C(tCgD_proto), cta_mma.make_fragment_C(tCgD_proto)}
  };
  for (int p = 0; p < PDEPTH; ++p)
    for (int g = 0; g < GS; ++g)
      acc[p][g].data() = ss.tmem_base_ptr + uint32_t(p * (GS * 32) + g * 32);

  // ---- hoisted epilogue machinery (warps 4-7 / 4-11; lane map at -128 offset) ----
  int tid_e = threadIdx.x - 128;  // epi copy-thread; warp%4 = lane group
  // EPI2Q: warps 8-11 form a SECOND full TMEM quad (any warp%4-complete set may
  // issue 32dp loads); the quads split the groups, halving the epilogue phase.
  const int equad = EPI2Q ? (tid_e >> 7) : 0;
  if constexpr (EPI2Q) tid_e &= 127;
  constexpr int EG_N = EPI2Q ? GS / 2 : GS;   // groups per quad
  const int eg_lo = equad * EG_N;
  TiledCopy epi_t2r = make_tmem_copy(SM100_TMEM_LOAD_32dp32b32x{}, acc[0][0]);
  ThrCopy   epi_thr = epi_t2r.get_slice(is_epi ? tid_e : 0);
  auto mk_tdt = [&](int p, int g) { return epi_thr.partition_S(acc[p][g]); };
  auto mk_tde = [&](int g) {   // gmem destination proto (base offset added per tile)
    if constexpr (IS8) {
      // pair path: tmem row m = mx + 8*img + 16*my; gmem (img,my) do NOT
      // flatten (strides 8WC, WC) -> honest nested mode
      Tensor gDg = make_tensor(make_gmem_ptr(out + g * 32),
          make_layout(make_shape (make_shape(Int<8>{}, make_shape(Int<2>{}, Int<8>{})), Int<32>{}),
                      make_stride(make_stride(C, make_stride(8 * W * C, W * C)), _1{})));
      return epi_thr.partition_D(cta_mma.partition_C(gDg));
    } else {
      Tensor gDg = make_tensor(make_gmem_ptr(out + g * 32),
          make_layout(make_shape(make_shape(Int<TW>{}, Int<TH>{}), Int<32>{}),
                      make_stride(make_stride(C, W * C), _1{})));
      return epi_thr.partition_D(cta_mma.partition_C(gDg));
    }
  };
  using TDt = decltype(mk_tdt(0, 0));
  using TDe = decltype(mk_tde(0));
  TDt epi_src[2][GS] = {{mk_tdt(0,0), mk_tdt(0,1), mk_tdt(0,2), mk_tdt(0,3)},
                        {mk_tdt(1,0), mk_tdt(1,1), mk_tdt(1,2), mk_tdt(1,3)}};
  TDe epi_dst[GS]    =  {mk_tde(0),   mk_tde(1),   mk_tde(2),   mk_tde(3)};

  auto item_coords = [&](long it, int& n, int& row0, int& col0) {
    if constexpr (IS8) { n = int(it) * 2; row0 = 0; col0 = 0; return; }  // n = first of pair
    long t = it % tpi;
    n    = int(it / tpi);
    row0 = int(t / tpr) * TH;
    col0 = int(t % tpr) * TW;
  };

  long it0 = peer;
  long jmax = (items_per_slab - it0 + peers - 1) / peers;   // tiles this CTA runs
  if (it0 >= items_per_slab) jmax = 0;
  if (jmax == 0) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (elect_one_warp) {
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      tmem_allocator.release_allocation_lock();
      tmem_allocator.free(ss.tmem_base_ptr, ACOLS);
    }
    return;
  }

  // =========================== LOADERS (warp 1) ==============================
  // PARISSUE: box issue costs ~1180 cy of scalar cute work per box on one
  // thread; spread the GS boxes across threads 32..32+GS-1.
  if (PARISSUE ? (threadIdx.x >= 32 && threadIdx.x < 32 + GS)
               : (threadIdx.x == 32)) {
    constexpr unsigned LMASK = (1u << GS) - 1u;   // lanes 0..GS-1 of warp 1
    const int g_lo = PARISSUE ? int(threadIdx.x) - 32 : 0;
    const int g_hi = PARISSUE ? g_lo + 1 : GS;
    int ph_md[PDEPTH] = {};
    [[maybe_unused]] auto gFull = [&] {
      if constexpr (IS8)
        return tma.get_tma_tensor(make_shape(C, W, Int<2>{}, Int<8>{}, N / 2));
      else
        return tma.get_tma_tensor(make_shape(C, W, H, N));
    }();
    for (long j = 0; j < jmax; ++j) {
      int s = int(j % PDEPTH);
      if (j >= PDEPTH) { cute::wait_barrier(ss.mma_done[s], ph_md[s]); ph_md[s] ^= 1; }
      if (threadIdx.x == 32)
        cute::set_barrier_transaction_bytes(ss.stage_full[s], GS * IMGE * 2);
      if constexpr (PARISSUE) __syncwarp(LMASK);
      int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
      for (int g = g_lo; g < g_hi; ++g) {
        if constexpr (IS8) {   // two per-image boxes; padding never crosses the pair
          // ONE 5D box per group: (32ch, 10w, 2img, 10row) at pair n>>1.
          Tensor gBox = domain_offset(make_coord(c0 + g * 32, -1, 0, -1, int(n >> 1)),
              make_tensor(gFull.data(),
                          make_shape(Int<32>{}, Int<10>{}, Int<2>{}, Int<10>{}, Int<1>{}),
                          gFull.stride()));
          Tensor sImg = make_tensor(
              make_smem_ptr(ss.A.begin() + s * (GS * IMGE) + g * IMGE),
              make_img8_pair_layout());
          auto [tG, tS] = tma_partition(tma, Int<0>{}, Layout<_1>{},
                                        group_modes<0,4>(sImg), group_modes<0,5>(gBox));
          copy(tma.with(ss.stage_full[s]), tG, tS);
        } else {
          Tensor gBox = domain_offset(make_coord(c0 + g * 32, cl0 - 1, r0 - 1, n),
              make_tensor(gFull.data(),
                          make_shape(Int<32>{}, Int<HALO_W>{}, Int<HALO_H>{}, Int<1>{}),
                          gFull.stride()));
          Tensor sImg = make_tensor(make_smem_ptr(ss.A.begin() + s * (GS * IMGE) + g * IMGE),
                                    make_img_tma_layout());
          auto [tG, tS] = tma_partition(tma, Int<0>{}, Layout<_1>{},
                                        group_modes<0,3>(sImg), group_modes<0,4>(gBox));
          copy(tma.with(ss.stage_full[s]), tG, tS);
        }
      }
    }
  }

  // ============================= MMA (warp 0) ================================
  if (is_mma) {
    cute::wait_barrier(ss.w_full, 0);            // weights resident (K3)
    // UISSUE setup: run cute's descriptor machinery ONCE into the smem table.
    [[maybe_unused]] uint32_t uis_idesc_hi = 0, uis_dtab = 0;
    [[maybe_unused]] uint32_t uis_tmem[PDEPTH][GS];
    if constexpr (UISSUE) {
      int lane = threadIdx.x & 31;
      for (int e = lane; e < PDEPTH * 18 * GS; e += 32) {
        int sd = e / (18 * GS), rr = e % (18 * GS);
        int kd = rr / GS, gd = rr % GS;
        auto sa = fA[sd][gd](_, _, kd);
        auto sb = fB[gd](_, _, kd);
        ss.dtab[e * 2 + 0] = uint64_t(sa(_0{}, _0{}));
        ss.dtab[e * 2 + 1] = uint64_t(sb(_0{}, _0{}));
      }
      __syncwarp();
      uis_idesc_hi = uint32_t(UMMA::make_runtime_instr_desc<>(tiled_mma.idesc_) >> 32);
      for (int pp = 0; pp < PDEPTH; ++pp)
        for (int gg = 0; gg < GS; ++gg)
          uis_tmem[pp][gg] = raw_pointer_cast(acc[pp][gg].data());
      uis_dtab = cast_smem_ptr_to_uint(ss.dtab);
    }
    int ph_sf[PDEPTH] = {}, ph_af[PDEPTH] = {};
    for (long j = 0; j < jmax; ++j) {
      int s = int(j % PDEPTH);
      cute::wait_barrier(ss.stage_full[s], ph_sf[s]); ph_sf[s] ^= 1;
      if (j >= PDEPTH) { cute::wait_barrier(ss.acc_free[s], ph_af[s]); ph_af[s] ^= 1; }
      if constexpr (UISSUE) {
        // One election for the whole k-loop; descriptors from the precomputed
        // table (ld.shared.v2.u64) + raw tcgen05.mma. Same instruction-stream
        // semantics as the cute path; outputs bitwise-equal.
        if (cute::elect_one_sync()) {
          uint32_t ubase = uis_dtab + uint32_t(s) * uint32_t(18 * GS * 16);
          uint32_t umask[4] = {0, 0, 0, 0};
          CUTE_UNROLL
          for (int k = 0; k < 18; ++k) {
            uint32_t scaleC = (k != 0) ? 1u : 0u;
            CUTE_UNROLL
            for (int g = 0; g < GS; ++g) {
              uint64_t da, db;
              uint32_t uaddr = ubase + uint32_t((k * GS + g) * 16);
              asm volatile("ld.shared.v2.u64 {%0, %1}, [%2];"
                           : "=l"(da), "=l"(db) : "r"(uaddr));
              asm volatile(
                "{\n\t.reg .pred p;\n\t"
                "setp.ne.b32 p, %4, 0;\n\t"
                "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5, %6, %7, %8}, p;\n\t"
                "}\n"
                :
                : "r"(uis_tmem[s][g]), "l"(da), "l"(db), "r"(uis_idesc_hi),
                  "r"(scaleC), "r"(umask[0]), "r"(umask[1]), "r"(umask[2]), "r"(umask[3]));
            }
          }
        }
        __syncwarp();
      } else {
        tiled_mma.accumulate_ = UMMA::ScaleOut::Zero;
        if (s == 0) {
          for (int k = 0; k < 18; ++k) {
            CUTE_UNROLL
            for (int g = 0; g < GS; ++g)
              cute::gemm(tiled_mma, fA[0][g](_,_,k), fB[g](_,_,k), acc[0][g]);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
        } else {
          for (int k = 0; k < 18; ++k) {
            CUTE_UNROLL
            for (int g = 0; g < GS; ++g)
              cute::gemm(tiled_mma, fA[1][g](_,_,k), fB[g](_,_,k), acc[1][g]);
            tiled_mma.accumulate_ = UMMA::ScaleOut::One;
          }
        }
      }   // UISSUE else
      cutlass::arch::umma_arrive(&ss.mma_done[s]);
    }
  }

  // ========================= EPILOGUE (warps 4-7 / 4-11) =======================
  if (is_epi) {
    int ph_md[PDEPTH] = {};
    for (long j = 0; j < jmax; ++j) {
      int s = int(j % PDEPTH);
      int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
      long base_el = (((long)n * H + r0) * W + cl0) * C + c0;
      [[maybe_unused]] uint32_t slw[EG_N][16];
      [[maybe_unused]] uint32_t signs[EG_N];
      if constexpr (FSLP && !PACKED) {   // pre-wait register prefetch: hides slope-read latency
        CUTE_UNROLL
        for (int gg = 0; gg < EG_N; ++gg) {
          const int g = eg_lo + gg;
          const uint4* sp = reinterpret_cast<const uint4*>(
              slope_src + (size_t)(raw_pointer_cast(epi_dst[g].data()) - out) + base_el);
          CUTE_UNROLL
          for (int k = 0; k < 4; ++k) {
            uint4 q = sp[k];
            slw[gg][4*k] = q.x; slw[gg][4*k+1] = q.y; slw[gg][4*k+2] = q.z; slw[gg][4*k+3] = q.w;
          }
        }
      }
      if constexpr (FSLP && PACKED) {
        CUTE_UNROLL
        for (int gg=0; gg<EG_N; ++gg) {
          const int g=eg_lo+gg;
          const long offset=(raw_pointer_cast(epi_dst[g].data())-out)+base_el;
          const long pixel=offset/C; const int channel=offset%C;
          signs[gg]=reinterpret_cast<uint32_t const*>(slope_src)[((long(channel/64)*N*H*W+pixel)*2)+(channel%64)/32];
        }
      }
      cute::wait_barrier(ss.mma_done[s], ph_md[s]); ph_md[s] ^= 1;
      Tensor tDr = make_tensor<float>(shape(epi_dst[0]));
      Tensor tDo = make_tensor<TypeAB>(shape(epi_dst[0]));
      // The accumulator set is a compile-time index (epi_src[sp] / acc_free[sp] must never be indexed at run
      // time: the cute tensor arrays would go to local memory); the two stages share one body.
      auto drain_stage = [&](auto stage) {
        constexpr int sp = decltype(stage)::value;
        CUTE_UNROLL
        for (int gg = 0; gg < EG_N; ++gg) {
          const int g = eg_lo + gg;
          copy(epi_t2r, epi_src[sp][g], tDr);
          if (gg == EG_N - 1) mbar_arrive(ss.acc_free[sp]);
          Tensor dj = make_tensor(epi_dst[g].data() + base_el, epi_dst[g].layout());
          if constexpr (FSLP && !PACKED) {
            CUTE_UNROLL
            for (int k = 0; k < 16; ++k) {         // prefetched pairs; sign bits 15, 31 (-0 -> alpha)
              uint32_t sb = slw[gg][k];
              tDr(2 * k)     *= (sb & 0x00008000u) ? alpha : 1.0f;
              tDr(2 * k + 1) *= (sb & 0x80000000u) ? alpha : 1.0f;
            }
          }
          if constexpr (FSLP && PACKED) {
            CUTE_UNROLL
            for (int i=0; i<32; ++i) {
              constexpr auto unused=0;
              int b=i%8, j=i/8;
              tDr(i) *= ((signs[gg] >> (4*(2*(b&3)+(b>>2))+j)) & 1u) ? alpha : 1.f;
            }
          }
          if constexpr (FACT) {
            CUTE_UNROLL
            for (int i = 0; i < size(tDr); ++i) {
              float v = tDr(i);
              tDo(i) = TypeAB(fmaxf(v, alpha * v));    // lrelu in fp32, predicate-free; ONE bf16 rounding here
            }
          } else {
            CUTE_UNROLL
            for (int i = 0; i < size(tDr); ++i) tDo(i) = TypeAB(tDr(i));   // ONE bf16 rounding
          }
          if constexpr (FACT && PACKED) {
            uint32_t bits=0;
            const uint32_t* words=reinterpret_cast<uint32_t const*>(tDo.data());
            CUTE_UNROLL
            for (int j=0;j<4;++j) {
              uint32_t t=__byte_perm(words[4*j],words[4*j+1],0x7531u);
              uint32_t u=__byte_perm(words[4*j+2],words[4*j+3],0x7531u);
              bits |= (((t>>7)&0x01010101u)|((u>>3)&0x10101010u))<<j;
            }
            const long offset=(raw_pointer_cast(epi_dst[g].data())-out)+base_el;
            const long pixel=offset/C; const int channel=offset%C;
            reinterpret_cast<uint32_t*>(mask_out)[((long(channel/64)*N*H*W+pixel)*2)+(channel%64)/32]=bits;
          }
          store_y(tDo, dj);
        }
      };
      if (s == 0) drain_stage(Int<0>{}); else drain_stage(Int<1>{});
    }
  }

  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if (elect_one_warp) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    tmem_allocator.release_allocation_lock();
    tmem_allocator.free(ss.tmem_base_ptr, ACOLS);
  }
}


// ============================ host launch glue ============================
using TypeAB = cutlass::bfloat16_t;

// map caches: activation/weight pointers recycle (allocator / per-step pack).
// Returns BY VALUE under a mutex: a reference into the ring could be evicted (deleted) by another host
// thread between lookup and launch (a descriptor is ~128 B; the copy is free next to that hazard).
template <class Maker>
static auto cached_tma(Maker make, void const* p, int n, int h, int w, int c)
{
  using T = decltype(make());
  struct K { void const* p; int n, h, w, c, dev;
    bool operator==(K const& o) const
    { return p==o.p&&n==o.n&&h==o.h&&w==o.w&&c==o.c&&dev==o.dev; } };
  static K  ck[8] = {};
  static T* cv[8] = {};
  static int ci = 0;
  static std::mutex mu;
  int dev = 0; cudaGetDevice(&dev);   // multi-GPU: descriptors are per-device
  K k{p, n, h, w, c, dev};
  std::lock_guard<std::mutex> lk(mu);
  for (int i = 0; i < 8; ++i) if (cv[i] && ck[i] == k) return T(*cv[i]);
  T made = make();
  delete cv[ci];
  cv[ci] = new T(made);
  ck[ci] = k;
  ci = (ci + 1) & 7;
  return made;
}

template <bool IS8, bool FACT, bool FSLP, bool PARISSUE, bool EPI2Q, bool UISSUE, bool PACKED=false,
          class TmaT, class TmaW>
static int sm100_packed_gconv32_launch_i(TmaT const& tma, TmaW const& tmaw,
                             void const* x, void const* wpk, void* y,
                             int N, int H, int W, int C, cudaStream_t stream,
                             float alpha, void const* slope_src, void* mask_out=nullptr)
{
  TiledMMA tiled_mma = make_tiled_mma(
      SM100_MMA_F16BF16_SS<TypeAB, TypeAB, float, 128, 32,
                           UMMA::Major::K, UMMA::Major::K>{});
  auto wblk = make_wblk_layout(tiled_mma);
  using SS = SharedStorageGC<TypeAB, decltype(wblk)>;
  auto* kptr = &sm100_packed_gconv32_device<SS, TypeAB, decltype(wblk), decltype(tiled_mma),
                                TmaT, TmaW, IS8, FACT, FSLP, PARISSUE, EPI2Q, UISSUE, PACKED>;
  // per-device: the attribute install and SM count are device-scoped state;
  // a single static queried against device 0 breaks any multi-GPU process.
  // std::call_once per device (thread-safe); the status is kept so a failed
  // install is reported by every launch instead of being tried once and lost.
  static int  sms_by_dev[64] = {};
  static cudaError_t attr_err[64] = {};
  static std::once_flag attr_once[64];
  int dev = 0; cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  std::call_once(attr_once[dev], [&] {
    cudaError_t e = cudaDeviceGetAttribute(&sms_by_dev[dev], cudaDevAttrMultiProcessorCount, dev);
    if (e == cudaSuccess) e = cudaFuncSetAttribute(kptr, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(SS));
    attr_err[dev] = e;
  });
  if (attr_err[dev] != cudaSuccess) return (int)attr_err[dev];
  int sms = sms_by_dev[dev];
  int S = C / (GS * 32);
  long items = IS8 ? (long)N / 2 : (long)N * (H / TH) * (W / TW);
  int  maxcta = sms;                            // 1 CTA / SM (launch_bounds)
  int  peers = (int)std::max(1L, std::min((long)std::max(1, maxcta / S), items));
  int  grid  = S * peers;
  // Launch via cutlass::launch_kernel_on_cluster (cudaLaunchKernelEx, cluster
  // 1x1x1): plain <<<>>> measured ~1.8x slower for this kernel from the torch
  // process; this launch is semantically identical.
  cutlass::ClusterLaunchParams params = {
      dim3(grid, 1, 1), dim3(EPI2Q ? 384 : 256, 1, 1), dim3(1, 1, 1),
      (int)sizeof(SS), stream};
  const cutlass::Status st = cutlass::launch_kernel_on_cluster(params, (void const*)kptr,
      tma, tmaw, reinterpret_cast<TypeAB const*>(x), reinterpret_cast<TypeAB const*>(wpk),
      reinterpret_cast<TypeAB*>(y), tiled_mma,
      N, H, W, C, S, peers, items, alpha,
      reinterpret_cast<TypeAB const*>(slope_src), reinterpret_cast<uint8_t*>(mask_out));
  if (st != cutlass::Status::kSuccess) {
    const cudaError_t e = cudaGetLastError();          // the launch error when the runtime recorded one
    return e != cudaSuccess ? (int)e : GCONV32_ERR_LAUNCH;
  }
  return 0;
}


// ---- C entry points for the binding TU ------------------------------------
// Both route by sm100_packed_gconv32_route() (the general rule in the header): IS8 -> the image-pair kernel, generic -> the
// 16x8-tile kernel, anything else -> GCONV32_ERR_ROUTE / GCONV32_ERR_LIMIT with nothing launched.  The binding
// has already checked the operands (layout, dtype, alignment) and repeats the geometry rule with messages.
// The activation TMA map is keyed on (pointer, N, H, W, C, device); the IS8 map is a 5-D pair map (H fixed at 8).

// y = lrelu(conv(x, wpk), alpha): the activation route (FACT).
extern "C" int sm100_packed_gconv32_run_act(void const* x, void const* wpk, void* y,
                               int N, int H, int W, int C, float alpha,
                               cudaStream_t stream)
{
  int err = 0;
  const int route = sm100_packed_gconv32_route(N, H, W, C, &err);
  if (route == GCONV32_ROUTE_NONE) return err;
  auto xp = reinterpret_cast<TypeAB const*>(x);
  auto wp = reinterpret_cast<TypeAB const*>(wpk);
  auto tw = cached_tma([&]{ return make_wpk_tma<TypeAB>(wp, C); }, wpk, GS, 0, 0, C);
  if (route == GCONV32_ROUTE_IS8) {
    auto tma = cached_tma([&]{ return make_conv_tma8_pair(xp, N, W, C); }, x, N, 8, W, C);
    return sm100_packed_gconv32_launch_i<true, true, false, false, true, false>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, nullptr);
  }
  auto tma = cached_tma([&]{ return make_conv_tma(xp, N, H, W, C); }, x, N, H, W, C);
  return sm100_packed_gconv32_launch_i<false, true, false, false, true, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, nullptr);
}

// y = conv(x, wpk) * slope(slope_src): the slope routes (FSLP).  slope = alpha where the bf16 source's sign
// bit is set, else 1.  dgrad: x = dz2, wpk = the dgrad pack, slope_src = a1 -> dz1; conv-slope: the forward pack.
extern "C" int sm100_packed_gconv32_run_slope(void const* x, void const* wpk, void* y,
                                 int N, int H, int W, int C, float alpha,
                                 void const* slope_src, cudaStream_t stream)
{
  int err = 0;
  const int route = sm100_packed_gconv32_route(N, H, W, C, &err);
  if (route == GCONV32_ROUTE_NONE) return err;
  auto xp = reinterpret_cast<TypeAB const*>(x);
  auto wp = reinterpret_cast<TypeAB const*>(wpk);
  auto tw = cached_tma([&]{ return make_wpk_tma<TypeAB>(wp, C); }, wpk, GS, 0, 0, C);
  if (route == GCONV32_ROUTE_IS8) {
    auto tma = cached_tma([&]{ return make_conv_tma8_pair(xp, N, W, C); }, x, N, 8, W, C);
    return sm100_packed_gconv32_launch_i<true, false, true, true, false, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, slope_src);
  }
  auto tma = cached_tma([&]{ return make_conv_tma(xp, N, H, W, C); }, x, N, H, W, C);
  return sm100_packed_gconv32_launch_i<false, false, true, false, false, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, slope_src);
}

// The SMEM-order gather map of the weight pack ([C, 32, 3, 3] -> [C, 288]); the Python pack consumes it.
extern "C" void sm100_packed_gconv32_pack_order_fill(long long* p)
{
  TiledMMA mma = make_tiled_mma(
      SM100_MMA_F16BF16_SS<TypeAB, TypeAB, float, 128, 32,
                           UMMA::Major::K, UMMA::Major::K>{});
  auto l = make_wblk_layout(mma);
  for (int i = 0; i < 32 * 288; ++i) {
    int n = i % 32;
    int k = (i / 32) % 16 + 16 * (i / 512);
    uint32_t byte = uint32_t(l.layout_b()(i)) * 2u;   // fg 24: byte-domain swizzle
    byte ^= ((byte >> 3) & 0x30u);
    p[byte / 2] = (long long)n * 288 + k;
  }
}

extern "C" int sm100_packed_gconv32_run_act_mask(void const* x, void const* wpk, void* y,
                               int N, int H, int W, int C, float alpha,
                               void* mask_out, cudaStream_t stream)
{
  int err = 0;
  const int route = sm100_packed_gconv32_route(N, H, W, C, &err);
  if (route == GCONV32_ROUTE_NONE) return err;
  auto xp = reinterpret_cast<TypeAB const*>(x);
  auto wp = reinterpret_cast<TypeAB const*>(wpk);
  auto tw = cached_tma([&]{ return make_wpk_tma<TypeAB>(wp, C); }, wpk, GS, 0, 0, C);
  if (route == GCONV32_ROUTE_IS8) {
    auto tma = cached_tma([&]{ return make_conv_tma8_pair(xp, N, W, C); }, x, N, 8, W, C);
    return sm100_packed_gconv32_launch_i<true, true, false, false, true, false, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, nullptr, mask_out);
  }
  auto tma = cached_tma([&]{ return make_conv_tma(xp, N, H, W, C); }, x, N, H, W, C);
  return sm100_packed_gconv32_launch_i<false, true, false, false, true, true, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, nullptr, mask_out);
}


extern "C" int sm100_packed_gconv32_run_slope_mask(void const* x, void const* wpk, void* y,
                                 int N, int H, int W, int C, float alpha,
                                 void const* slope_src, cudaStream_t stream)
{
  int err = 0;
  const int route = sm100_packed_gconv32_route(N, H, W, C, &err);
  if (route == GCONV32_ROUTE_NONE) return err;
  auto xp = reinterpret_cast<TypeAB const*>(x);
  auto wp = reinterpret_cast<TypeAB const*>(wpk);
  auto tw = cached_tma([&]{ return make_wpk_tma<TypeAB>(wp, C); }, wpk, GS, 0, 0, C);
  if (route == GCONV32_ROUTE_IS8) {
    auto tma = cached_tma([&]{ return make_conv_tma8_pair(xp, N, W, C); }, x, N, 8, W, C);
    return sm100_packed_gconv32_launch_i<true, false, true, true, false, true, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, slope_src);
  }
  auto tma = cached_tma([&]{ return make_conv_tma(xp, N, H, W, C); }, x, N, H, W, C);
  return sm100_packed_gconv32_launch_i<false, false, true, false, false, true, true>(tma, tw, x, wpk, y, N, H, W, C, stream, alpha, slope_src);
}

