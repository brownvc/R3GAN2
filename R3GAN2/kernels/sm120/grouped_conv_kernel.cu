// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_kernel.cu -- the sm120 (RTX PRO 6000 Blackwell class, cc 12.0 EXACTLY, sm_120a) grouped 3x3
// convolution (gconv32) and its weight gradient: the kernel TU (ZERO torch headers; the two-TU split is
// load-bearing, see below).  The kernel bodies, the smem layouts, the TMA halo loader
// and every synchronization step are the certified sources VERBATIM; what changed is the surface -- the plain
// fprop entry (EPI 0), the sign-bitmap emission of the activation route, the cp.async-loader configuration
// (gc_cpa_*, an sm80-portability variant never selected on cc 12.0), the TW = 16 configuration (a winner of the
// retired plain op only) and the losing 3-stage wgrad variant are not instantiated any more: the
// extension holds exactly the configurations the package's selection rules can name (grouped_conv.py,
// grouped_wgrad.py).
//
// Production port of sm100/grouped_conv_kernel.cu to cc 12.0 (no tcgen05 / TMEM on cc 12.0: the TMA halo loader
// is kept, the compute core runs on mma.sync m16n8k16 + ldmatrix with register accumulators).
//
// -----------------------------------------------------------------------------
// Contract
// -----------------------------------------------------------------------------
//   Op          grouped 2-D conv, 3x3, stride 1, pad 1, groups of exactly 32
//               channels (groups = C/32, Cout = Cin = C).
//   Layout      logical NCHW, physical channels_last (NHWC); output likewise.
//   Dtypes      x / wpk / y / slope_src bf16; accumulation fp32; the output is
//               rounded to bf16 ONCE at the store.
//   Shapes      C % 128 == 0 (the binding's slab rule; the GS = 2 configuration
//               consumes 64 channels per CTA, GS = 1 32); general path
//               H % 16 == 0 && W % TW == 0 (TW = 8); the 8x8 pair path requires
//               H == W == 8 and N even (two images per 16x8 tile).  H == 8 with
//               W != 8 has NO kernel (neither path).  GS = 4 slabs (sm100's big
//               configuration) do not fit cc 12.0's 99 KB opt-in shared memory
//               (2 stages x 4 groups x 12.8 KB halo images = 102 KB before the
//               weights): the widest slab here is GS = 2 (88 KB).
//   Weights     wpk is the host-packed [C, 288] tensor, K order
//               k = ci + 32*kx + 96*ky (tensor.pack_gconv / pack_gconv_dgrad;
//               dgrad = the same kernel on the transposed rot180 pack --
//               geometry is self-adjoint at stride 1 / pad 1 / 3x3).
//   Epilogues   EPI 1 (FACT): y = lrelu(conv, alpha), 0 <= alpha <= 1
//                 (predicate-free fmaxf(v, alpha * v)).
//               EPI 2 (FSLP): y = conv * (alpha where slope_src's bf16 SIGN
//                 BIT is set -- -0 counts negative -- else 1).
//               EPI 0 (plain store) is not instantiated (no production caller).
//
// -----------------------------------------------------------------------------
// Design (what runs, and why)
// -----------------------------------------------------------------------------
//   * Per group-tile GEMM: M = TW*16 output pixels, N = 32 channels, K = 288
//     (32 ch x 9 taps). Implicit im2col: one halo image (tile + 1px border)
//     per group per stage in smem; the mma reads overlapping 3x3 windows of
//     it through the (M, K) window layout -- zero im2col materialization.
//     Inherited from sm100, where the walk lived in the UMMA descriptor.
//   * Loader: TMA halo boxes with domain_offset OOB zero-fill = the entire
//     padding implementation (verified verbatim on sm120; beats
//     cp.async at every cell).  The cp.async-zfill loader (USE_TMA = false)
//     remains in the template as the certified source's second loader but no
//     production configuration instantiates it (the sm8x packages have their
//     own cp.async port).
//   * Compute: mma.sync m16n8k16 bf16 + ldmatrix, register accumulators,
//     all warps compute and store their own epilogue (sm120 has no
//     tcgen05/TMEM). K-loop ping-pongs two fragment buffers.
//   * Epilogue stores stream (st.global.cs): y is written once and never
//     re-read; evict-first keeps it from displacing halo data in L2 --
//     the single biggest lever found, -18..-26%.
//   * Persistent grid: slab (GS groups) x peer decomposition; each CTA
//     loops tiles it = peer + j*peers with a STAGES-deep TMA pipeline.
//
// -----------------------------------------------------------------------------
// Load-bearing invariants (breaking any of these reintroduces a measured bug
// or a measured regression -- see the cited entries before touching)
// -----------------------------------------------------------------------------
//   * fence.proxy.async BEFORE the consumer's empty-barrier arrive:
//     ldmatrix reads are generic-proxy, the TMA refill is async-proxy;
//     unfenced, the refill races the tail of the reads (~1/200 silent
//     corruption in EVERY TMA configuration).
//   * This TU stays torch-free (two-TU split): torch/extension.h in a kernel
//     TU made ptxas spill on sm100, measured 1.8x.
//   * Swizzle<2,4,3> is written by TMA/cp.async and read by ldmatrix through
//     the SAME ComposedLayout -- consistency by construction.
//   * expect_tx bytes must equal the exact issued TMA bytes or the kernel
//     hangs (STAGE_TX below).
//   * Config table entries are the measured winner set (re-validated at
//     production shapes). Dead axes -- 3-stage pipelines, 4/16-warp variants,
//     plain launch vs cudaLaunchKernelEx, k-single-buffering, slope prefetch,
//     streaming bitmap stores, 2x2 rasterization -- were all measured and
//     pruned.
//
// Resource limits of this TU (the binding checks them BEFORE the launch; grouped_conv.in_scope repeats them):
//   every extent <= 2^31 - 1 (int kernel arguments / TMA coordinates); 16 * W * C <= 2^31 - 1 (the epilogue
//   addresses one 16-row tile through int strides C and W * C); H * W * C * 2 < 2^40 (the TMA tensor map's image
//   stride, bytes); for the wgrad, C * 288 <= 2^31 - 1 (the split-K reduce indexes dW with an int).

#include <cstdint>
#include <mutex>

#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>

#include <cute/tensor.hpp>

using namespace cute;
using TypeAB = cutlass::bfloat16_t;

// -----------------------------------------------------------------------------
// Tile geometry
// -----------------------------------------------------------------------------
static constexpr int TH = 16;                     // tile height (fixed)
static constexpr int HALO_H = TH + 2;             // 18 halo rows
static constexpr int IMG_EL8 = 2 * 10 * 10 * 32;  // 8x8 pair-image slot (elems)

// TW is the tile-width axis: TW=8 -> M=128; TW=16 -> M=256
// with lower halo re-read amplification but 1 CTA/SM.
template <int TW_>
struct TileC {
  static constexpr int TW     = TW_;
  static constexpr int HALO_W = TW_ + 2;
  static constexpr int PITCH  = HALO_W * 32;      // elems per halo row
  static constexpr int IMG_EL = HALO_H * PITCH;   // per group per stage
  static constexpr int IMGE   =                   // A slot (8x8-pair capable)
      (TW_ == 8 && IMG_EL8 > IMG_EL) ? IMG_EL8 : IMG_EL;
};

// -----------------------------------------------------------------------------
// Shared-memory layouts
// -----------------------------------------------------------------------------
// A-operand window layout in (M, K16, (6,3)) form for ldmatrix + mma.sync:
//   M     = (xTW, y16) : (32, PITCH)   output pixel base in the halo image
//   K16   = 16 : 1                     16 contiguous channels (c-half)
//   Krest = (6, 3) : (16, DY)          d = h + 2*dx sweeps 96 contiguous
//                                      elems (3 taps x 32ch); dy at row pitch
// GEMM k = c16 + 16*d + 96*dy == c + 32*dx + 96*dy. DY = PITCH (general) or
// 640 (8x8 pair: the two images' rows interleave at 320).
template <int TW_, int DY>
CUTE_HOST_DEVICE constexpr auto make_win_layout_mk() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (make_shape(Int<TW_>{}, Int<16>{}), Int<16>{}, make_shape(Int<6>{}, Int<3>{})),
    make_stride(make_stride(Int<32>{}, Int<TileC<TW_>::PITCH>{}), Int<1>{}, make_stride(Int<16>{}, Int<DY>{})));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

// B-operand block layout (one group): (N=32, K16, KT=18). Rows padded to PAD
// elems; unswizzled — the kernel writes its own B smem (bank conflicts
// measured negligible).
template <int PAD>
CUTE_HOST_DEVICE constexpr auto make_wblk_layout_nk() {
  return make_layout(
    make_shape (Int<32>{}, Int<16>{}, Int<18>{}),
    make_stride(Int<PAD>{}, Int<1>{}, Int<16>{}));
}

// TMA smem views of one group halo image (identical structure to sm100).
template <int TW_>
CUTE_HOST_DEVICE constexpr auto make_img_tma_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, Int<TileC<TW_>::HALO_W>{}, Int<HALO_H>{}),
    make_stride(Int<1>{},  Int<32>{},                 Int<TileC<TW_>::PITCH>{}));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}
CUTE_HOST_DEVICE constexpr auto make_img8_tma_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, Int<10>{}, Int<10>{}),
    make_stride(Int<1>{},  Int<32>{}, Int<640>{}));   // rows interleave 2 imgs
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

template <int TW_, class T>
CUTE_HOST auto make_conv_tma(T const* dIn, int N, int H, int W, int C) {
  Tensor gA = make_tensor(make_gmem_ptr(dIn),
      make_shape (C, W, H, N),
      make_stride(Int<1>{}, int64_t(C), int64_t(W) * C, int64_t(H) * W * C));
  return make_tma_copy(SM90_TMA_LOAD{}, gA, make_img_tma_layout<TW_>());
}
template <class T>
CUTE_HOST auto make_conv_tma8(T const* dIn, int N, int W, int C) {
  Tensor gA = make_tensor(make_gmem_ptr(dIn),
      make_shape (C, W, 8, N),
      make_stride(Int<1>{}, int64_t(C), int64_t(W) * C, int64_t(8) * W * C));
  return make_tma_copy(SM90_TMA_LOAD{}, gA, make_img8_tma_layout());
}

// -----------------------------------------------------------------------------
// Shared storage + device helpers
// -----------------------------------------------------------------------------
template <int GS, int STAGES, int PAD, int IMGE>
struct GcSmem {
  alignas(1024) TypeAB A[STAGES * GS * IMGE];   // halo-image pipeline
  alignas(1024) TypeAB W[GS * 32 * PAD];        // weights, resident per slab
  alignas(16) cute::uint64_t full[STAGES];      // TMA tx-count arrival
  alignas(16) cute::uint64_t empty[STAGES];     // all-thread consumer release
};

CUTE_DEVICE void mbar_arrive(cute::uint64_t& bar) {
  uint32_t a = cast_smem_ptr_to_uint(&bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}
CUTE_DEVICE void cp_async_zfill16(uint32_t smem_byte, void const* gmem, bool valid) {
  int src_size = valid ? 16 : 0;   // src_size 0 => zero-fill: this IS pad=1
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_byte), "l"(gmem), "r"(src_size));
}
CUTE_DEVICE void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

// -----------------------------------------------------------------------------
// Device kernel
// -----------------------------------------------------------------------------
// USE_TMA=false selects the cp.async-zfill loader (the certified source's
// sm80-portable path; NO production configuration instantiates it on cc 12.0
// -- the table below is TMA-only -- it is kept so the kernel body stays the
// certified text).  TmaT is the host-built descriptor type, passed by value
// as grid constant (unused by the cp.async variant but kept for a uniform
// signature).
template <int GS, int WARPS, int STAGES, int PAD, int TW_, bool USE_TMA,
          int EPI, bool IS8, int OCC, class TmaT>
__global__ void __launch_bounds__(WARPS * 32, OCC)
gconv_device(CUTE_GRID_CONSTANT TmaT const tma,
             TypeAB const* __restrict__ wpk,
             TypeAB* __restrict__ out,
             TypeAB const* __restrict__ xin,   // cp.async loader source
             TypeAB const* __restrict__ slope, // EPI==2 only
             float alpha,
             int N, int H, int W, int C,
             long items_per_slab, int tpi, int tpr, int peers)
{
  static_assert(TW_ == 8 || !IS8, "8x8 pair path requires the TW=8 tile");
  using TC = TileC<TW_>;
  constexpr int TW = TW_, PITCH = TC::PITCH, IMG_EL = TC::IMG_EL,
                IMGE = TC::IMGE, M_TILE = TW_ * TH;
  constexpr int WPG = WARPS / GS;             // warps per group (M-split)
  static_assert(M_TILE % (16 * WPG) == 0);
  constexpr int DY = IS8 ? 640 : PITCH;

  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<GcSmem<GS, STAGES, PAD, IMGE>*>(smem_raw);

  const int S    = C / (GS * 32);          // slabs
  const int slab = blockIdx.x % S;
  const int peer = blockIdx.x / S;
  const int c0   = slab * GS * 32;
  const int warp = threadIdx.x / 32;
  const int g    = warp / WPG;             // this warp's group within the slab
  const int tid  = threadIdx.x;

  // ---- barriers ----
  if (tid == 0) {
    CUTE_UNROLL
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full[s], 1);
      cute::initialize_barrier(ss.empty[s], WARPS * 32);
    }
  }

  // ---- weights: cooperative gmem -> padded smem rows, once per CTA ----
  {
    constexpr int CH = 36;   // 36 x 16B chunks per 288-elem row
    const uint4* src = reinterpret_cast<const uint4*>(wpk + int64_t(c0) * 288);
    for (int i = tid; i < GS * 32 * CH; i += WARPS * 32) {
      int r = i / CH, v = i % CH;
      reinterpret_cast<uint4*>(ss.W + r * PAD)[v] = src[int64_t(r) * CH + v];
    }
  }
  __syncthreads();   // barrier init + weights visible

  long it0 = peer;
  long jmax = (items_per_slab - it0 + peers - 1) / peers;
  if (it0 >= items_per_slab) return;

  auto item_coords = [&](long it, int& n, int& r0, int& cl0) {
    if constexpr (IS8) { n = int(it) * 2; r0 = 0; cl0 = 0; return; }
    long t = it % tpi;
    n   = int(it / tpi);
    r0  = int(t / tpr) * TH;
    cl0 = int(t % tpr) * TW;
  };

  // ---- MMA machinery ----
  TiledMMA tiled_mma = make_tiled_mma(
      MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
      Layout<Shape<Int<WPG>, _1, _1>>{});
  const int gtid = tid - g * WPG * 32;     // thread id within the group tile
  auto thr_mma = tiled_mma.get_slice(gtid);

  auto cpA = make_tiled_copy_A(Copy_Atom<SM75_U32x4_LDSM_N, TypeAB>{}, tiled_mma);
  auto cpB = make_tiled_copy_B(Copy_Atom<SM75_U32x2_LDSM_N, TypeAB>{}, tiled_mma);
  auto thrA = cpA.get_slice(gtid);
  auto thrB = cpB.get_slice(gtid);

  // Stage tensors are cheap pointer math on sm120 (no descriptors to hoist).
  auto mkA = [&](int st) {
    return make_tensor(make_smem_ptr(ss.A + (st * GS + g) * IMGE),
                       make_win_layout_mk<TW_, DY>());
  };
  Tensor sB = make_tensor(make_smem_ptr(ss.W + g * 32 * PAD),
                          make_wblk_layout_nk<PAD>());
  Tensor tXsB = thrB.partition_S(sB);

  // Two fragment buffers: the (fully unrolled) k-loop ping-pongs them so
  // k-step kk+1's ldmatrix overlaps k-step kk's mma.
  using RA = decltype(thr_mma.partition_fragment_A(mkA(0)(_, _, make_coord(0, 0))));
  using RB = decltype(thr_mma.partition_fragment_B(sB(_, _, 0)));
  RA rA[2] = {thr_mma.partition_fragment_A(mkA(0)(_, _, make_coord(0, 0))),
              thr_mma.partition_fragment_A(mkA(0)(_, _, make_coord(0, 0)))};
  RB rB[2] = {thr_mma.partition_fragment_B(sB(_, _, 0)),
              thr_mma.partition_fragment_B(sB(_, _, 0))};

  // Accumulators + gmem output prototype (per warp, group-g column block).
  auto mk_gD = [&](TypeAB* base) {
    if constexpr (IS8) {
      // pair path: m = x + 8*(img + 2*y); (img, y) strides don't flatten
      return make_tensor(make_gmem_ptr(base),
        make_layout(make_shape (make_shape(Int<8>{}, make_shape(Int<2>{}, Int<8>{})), Int<32>{}),
                    make_stride(make_stride(C, make_stride(8 * W * C, W * C)), _1{})));
    } else {
      return make_tensor(make_gmem_ptr(base),
        make_layout(make_shape (make_shape(Int<TW>{}, Int<TH>{}), Int<32>{}),
                    make_stride(make_stride(C, W * C), _1{})));
    }
  };
  auto gD_proto = mk_gD(out + g * 32);
  auto tCgD_proto = thr_mma.partition_C(gD_proto);
  auto acc = thr_mma.make_fragment_C(tCgD_proto);

  // ---- pipeline state ----
  int ph_full[STAGES], ph_empty[STAGES];
  CUTE_UNROLL
  for (int s = 0; s < STAGES; ++s) { ph_full[s] = 0; ph_empty[s] = 0; }

  // expect_tx bytes MUST equal the exact issued TMA bytes (else: hang).
  constexpr uint32_t STAGE_TX = uint32_t(GS) * (IS8 ? IMG_EL8 : IMG_EL) * 2;
  Tensor gFull = [&] {
    if constexpr (IS8) return tma.get_tma_tensor(make_shape(C, W, 8, N));
    else               return tma.get_tma_tensor(make_shape(C, W, H, N));
  }();

  // TMA loader: one box per group (two for the 8x8 pair); negative halo
  // origins via domain_offset — the hardware zero-fills OOB = padding.
  auto tma_issue = [&](long j) {
    int s = int(j % STAGES);
    cute::set_barrier_transaction_bytes(ss.full[s], STAGE_TX);
    int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
    CUTE_UNROLL
    for (int gg = 0; gg < GS; ++gg) {
      if constexpr (IS8) {
        CUTE_UNROLL
        for (int im = 0; im < 2; ++im) {
          Tensor gBox = domain_offset(make_coord(c0 + gg * 32, -1, -1, n + im),
              make_tensor(gFull.data(),
                          make_shape(Int<32>{}, Int<10>{}, Int<10>{}, Int<1>{}),
                          gFull.stride()));
          Tensor sImg = make_tensor(
              make_smem_ptr(ss.A + (s * GS + gg) * IMGE + im * 320),
              make_img8_tma_layout());
          auto [tG, tS] = tma_partition(tma, Int<0>{}, Layout<_1>{},
                                        group_modes<0,3>(sImg), group_modes<0,4>(gBox));
          copy(tma.with(ss.full[s]), tG, tS);
        }
      } else {
        Tensor gBox = domain_offset(make_coord(c0 + gg * 32, cl0 - 1, r0 - 1, n),
            make_tensor(gFull.data(),
                        make_shape(Int<32>{}, Int<TC::HALO_W>{}, Int<HALO_H>{}, Int<1>{}),
                        gFull.stride()));
        Tensor sImg = make_tensor(make_smem_ptr(ss.A + (s * GS + gg) * IMGE),
                                  make_img_tma_layout<TW_>());
        auto [tG, tS] = tma_partition(tma, Int<0>{}, Layout<_1>{},
                                      group_modes<0,3>(sImg), group_modes<0,4>(gBox));
        copy(tma.with(ss.full[s]), tG, tS);
      }
    }
  };

  // cp.async loader (portable): all threads cooperate, one 16B chunk per
  // (pixel, c-half); predicated zero-fill implements the padding. Dest
  // addresses resolve through the same swizzled layout ldmatrix reads.
  auto cpa_issue = [&](long j) {
    int s = int(j % STAGES);
    int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
    constexpr int HH = IS8 ? 10 : HALO_H;
    constexpr int WWp = IS8 ? 10 : TC::HALO_W;
    constexpr int NIMG = IS8 ? 2 : 1;
    constexpr int CHUNKS = NIMG * HH * WWp * 4;   // per group
    const int64_t sW = int64_t(C), sH = int64_t(W) * C, sN = int64_t(H) * W * C;
    for (int i = tid; i < GS * CHUNKS; i += WARPS * 32) {
      int gg = i / CHUNKS, rr = i % CHUNKS;
      int c8 = rr & 3;
      int px = rr >> 2;
      int w_ = px % WWp;
      int h_ = (px / WWp) % HH;
      int im = px / (WWp * HH);
      int gw = cl0 - 1 + w_;
      int gh = r0 - 1 + h_;
      bool ok = (gw >= 0) & (gw < W) & (gh >= 0) & (gh < H);
      TypeAB* sbase = ss.A + (s * GS + gg) * IMGE + (IS8 ? im * 320 : 0);
      uint32_t dst;
      if constexpr (IS8) {
        Tensor sImg = make_tensor(make_smem_ptr(sbase), make_img8_tma_layout());
        dst = cast_smem_ptr_to_uint(&sImg(c8 * 8, w_, h_));
      } else {
        Tensor sImg = make_tensor(make_smem_ptr(sbase), make_img_tma_layout<TW_>());
        dst = cast_smem_ptr_to_uint(&sImg(c8 * 8, w_, h_));
      }
      const TypeAB* src = ok
          ? xin + int64_t(n + im) * sN + int64_t(gh) * sH
                + int64_t(gw) * sW + c0 + gg * 32 + c8 * 8
          : xin;   // valid dummy; src_size=0 zero-fills without reading
      cp_async_zfill16(dst, src, ok);
    }
    cp_async_commit();
  };

  // ---- prologue ----
  // cp.async group counts must stay aligned even when jmax < STAGES, so
  // short prologues commit EMPTY groups (complete immediately).
  if constexpr (USE_TMA) {
    if (tid == 0) {
      for (long j = 0; j < (jmax < STAGES ? jmax : (long)STAGES); ++j)
        tma_issue(j);
    }
  } else {
    for (long j = 0; j < STAGES; ++j) {
      if (j < jmax) cpa_issue(j); else cp_async_commit();
    }
  }

  // ---- main loop ----
  Tensor rS = make_tensor<TypeAB>(shape(acc));   // FSLP slope staging
  for (long j = 0; j < jmax; ++j) {
    int s = int(j % STAGES);
    int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
    int64_t base_el = ((int64_t(n) * H + r0) * W + cl0) * C + c0;

    if constexpr (USE_TMA) {
      cute::wait_barrier(ss.full[s], ph_full[s]);
      ph_full[s] ^= 1;
    } else {
      cp_async_wait<STAGES - 1>();
      __syncthreads();
    }

    clear(acc);
    {
      Tensor sAj = mkA(s);
      Tensor tXsA = thrA.partition_S(sAj);
      auto ldk = [&](int kk, int buf) {
        copy(cpA, tXsA(_, _, _, make_coord(kk % 6, kk / 6)), thrA.retile_D(rA[buf]));
        copy(cpB, tXsB(_, _, _, kk), thrB.retile_D(rB[buf]));
      };
      ldk(0, 0);
      CUTE_UNROLL
      for (int kk = 0; kk < 18; ++kk) {
        if (kk + 1 < 18) ldk(kk + 1, (kk + 1) & 1);
        gemm(tiled_mma, rA[kk & 1], rB[kk & 1], acc);
      }
    }

    // Stage consumed: release it to the producer. LOAD-BEARING: the
    // ldmatrix reads above are generic-proxy, the next TMA write to this
    // stage is async-proxy; without fence.proxy.async the arrive does NOT
    // order them and the refill can race the tail of the reads.
    if constexpr (USE_TMA) {
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      mbar_arrive(ss.empty[s]);
      if (tid == 0 && j + STAGES < jmax) {
        cute::wait_barrier(ss.empty[s], ph_empty[s]);
        ph_empty[s] ^= 1;
        tma_issue(j + STAGES);
      }
    } else {
      __syncthreads();
      if (j + STAGES < jmax) cpa_issue(j + STAGES);
      else cp_async_commit();   // keep group counts aligned
    }

    // ---- epilogue (overlaps the just-issued next-stage load) ----
    {
      auto tCgD = tCgD_proto;
      tCgD.data() = tCgD_proto.data() + base_el;

      if constexpr (EPI == 2) {   // FSLP: alpha where slope_src sign bit set
        auto tCgS = thr_mma.partition_C(
            mk_gD(const_cast<TypeAB*>(slope) + g * 32));
        tCgS.data() = tCgS.data() + base_el;
        copy(tCgS, rS);
        CUTE_UNROLL
        for (int i = 0; i < size(acc); ++i)
          acc(i) *= (rS(i).raw() & 0x8000) ? alpha : 1.0f;
      }

      Tensor rD = make_tensor<TypeAB>(shape(acc));
      CUTE_UNROLL
      for (int i = 0; i < size(acc); ++i) {
        float v = acc(i);
        if constexpr (EPI == 1) v = fmaxf(v, alpha * v);  // predicate-free lrelu
        rD(i) = TypeAB(v);
      }

      // Streaming stores: y is written once and never re-read here;
      // evict-first keeps it from displacing halo data in L2 (measured as
      // the single biggest perf lever in this kernel).
      Tensor gD32 = recast<uint32_t>(tCgD);
      Tensor rD32 = recast<uint32_t>(rD);
      CUTE_UNROLL
      for (int i = 0; i < size(rD32); ++i)
        asm volatile("st.global.cs.b32 [%0], %1;\n"
                     :: "l"(&gD32(i)), "r"(rD32(i)) : "memory");
    }
  }
}


// -----------------------------------------------------------------------------
// Grouped 3x3 wgrad: dW[C,32,3,3] = wgrad(a1, dz2)
// -----------------------------------------------------------------------------
// Per group-tile GEMM: dW[(ci,tap)=288, co=32] += A[(ci,tap), pix] * B[co, pix]
// with K = M_TILE pixels. A is the SAME halo image the fprop kernel loads —
// its TMA zero-fill makes padding contribute exactly zero to dW, so there is
// no edge masking anywhere. Both operands are channel-contiguous while the
// contraction runs over pixels, so both load via TRANSPOSED ldmatrix.
// The 288x32 fp32 accumulator lives in registers across the CTA's whole
// persistent tile loop (48 regs/lane at 6 warps); each CTA writes ONE partial
// to a split-K workspace, reduced by gconv_wgrad_reduce in fixed order
// (deterministic — no atomics).

// A view of the halo image as (M=(ci,dx,dy), K16=(x,ylo), KT=yhi) for wgrad
// — fprop's 3-mode (M, K16, KT) structure with the roles of pixels and
// (channel, tap) swapped. K16 = one 16-pixel chunk (8 x-cols x 2 rows).
template <int TW_, int DY>
CUTE_HOST_DEVICE constexpr auto make_wgrad_a_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (make_shape(Int<32>{}, Int<3>{}, Int<3>{}),
                make_shape(Int<TW_>{}, Int<2>{}), Int<8>{}),
    make_stride(make_stride(Int<1>{}, Int<32>{}, Int<DY>{}),
                make_stride(Int<32>{}, Int<TileC<TW_>::PITCH>{}),
                Int<2 * TileC<TW_>::PITCH>{}));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

// dz2 tile: (N=co32, K16=(x,ylo), KT=yhi). Row pitch is 256 elems on both
// paths (TW=8 general; 8x8 pair rows interleave im + 2*y at the same pitch).
template <int TW_>
CUTE_HOST_DEVICE constexpr auto make_wgrad_b_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, make_shape(Int<TW_>{}, Int<2>{}), Int<8>{}),
    make_stride(Int<1>{},  make_stride(Int<32>{}, Int<TW_ * 32>{}),
                Int<2 * TW_ * 32>{}));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

// TMA smem view for the dz2 tile (16x8 general path: one (32, TW, 16) box;
// 8x8 pair path: two (32, 8, 8) boxes at row-interleaved offsets).
template <int TW_>
CUTE_HOST_DEVICE constexpr auto make_tile_tma_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, Int<TW_>{}, Int<16>{}),
    make_stride(Int<1>{},  Int<32>{},  Int<TW_ * 32>{}));
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}
CUTE_HOST_DEVICE constexpr auto make_tile8_tma_layout() {
  [[maybe_unused]] auto plain = make_layout(
    make_shape (Int<32>{}, Int<8>{}, Int<8>{}),
    make_stride(Int<1>{},  Int<32>{}, Int<512>{}));   // rows interleave 2 imgs
  return ComposedLayout<Swizzle<2,4,3>, smem_ptr_flag_bits<16>, decltype(plain)>{};
}

template <int TW_, class T>
CUTE_HOST auto make_tile_tma(T const* d, int N, int H, int W, int C) {
  Tensor g = make_tensor(make_gmem_ptr(d),
      make_shape (C, W, H, N),
      make_stride(Int<1>{}, int64_t(C), int64_t(W) * C, int64_t(H) * W * C));
  return make_tma_copy(SM90_TMA_LOAD{}, g, make_tile_tma_layout<TW_>());
}
template <class T>
CUTE_HOST auto make_tile_tma8(T const* d, int N, int W, int C) {
  Tensor g = make_tensor(make_gmem_ptr(d),
      make_shape (C, W, 8, N),
      make_stride(Int<1>{}, int64_t(C), int64_t(W) * C, int64_t(8) * W * C));
  return make_tma_copy(SM90_TMA_LOAD{}, g, make_tile8_tma_layout());
}

template <int STAGES, int TILE_EL_, int IMGE_>
struct WgSmem {
  alignas(1024) TypeAB A[STAGES * IMGE_];     // a1 halo pipeline (one group)
  alignas(1024) TypeAB Z[STAGES * TILE_EL_];  // dz2 tile pipeline
  alignas(16) cute::uint64_t full[STAGES];
  alignas(16) cute::uint64_t empty[STAGES];
};

// One CTA = (group slab, peer); accumulates its tile subset into registers
// and writes one 288x32 fp32 partial to ws[blockIdx.x].
template <int WARPS, int STAGES, int TW_, bool IS8, int OCC,
          class TmaA, class TmaZ>
__global__ void __launch_bounds__(WARPS * 32, OCC)
gconv_wgrad_device(CUTE_GRID_CONSTANT TmaA const tmaA,
                   CUTE_GRID_CONSTANT TmaZ const tmaZ,
                   float* __restrict__ ws,
                   int N, int H, int W, int C,
                   long items_per_slab, int tpi, int tpr, int peers)
{
  static_assert(TW_ == 8, "wgrad ships the TW=8 tile only");
  using TC = TileC<TW_>;
  constexpr int PITCH = TC::PITCH, IMG_EL = TC::IMG_EL, IMGE = TC::IMGE;
  constexpr int TILE_EL = TW_ * 32 * 16;      // 4096 elems (both paths)
  constexpr int DY = IS8 ? 640 : PITCH;

  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<WgSmem<STAGES, TILE_EL, IMGE>*>(smem_raw);

  const int S    = C / 32;                    // one group per CTA
  const int slab = blockIdx.x % S;
  const int peer = blockIdx.x / S;
  const int c0   = slab * 32;
  const int tid  = threadIdx.x;

  if (tid == 0) {
    CUTE_UNROLL
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full[s], 1);
      cute::initialize_barrier(ss.empty[s], WARPS * 32);
    }
  }
  __syncthreads();

  long it0 = peer;
  long jmax = (items_per_slab - it0 + peers - 1) / peers;

  auto item_coords = [&](long it, int& n, int& r0, int& cl0) {
    if constexpr (IS8) { n = int(it) * 2; r0 = 0; cl0 = 0; return; }
    long t = it % tpi;
    n   = int(it / tpi);
    r0  = int(t / tpr) * TH;
    cl0 = int(t % tpr) * TW_;
  };

  // ---- MMA: M = 288 (ci,tap), N = 32 (co), K = 128 pixels ----
  TiledMMA tiled_mma = make_tiled_mma(
      MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>{},
      Layout<Shape<Int<WARPS>, _1, _1>>{});
  auto thr_mma = tiled_mma.get_slice(tid);

  auto cpA = make_tiled_copy_A(Copy_Atom<SM75_U16x8_LDSM_T, TypeAB>{}, tiled_mma);
  auto cpB = make_tiled_copy_B(Copy_Atom<SM75_U16x4_LDSM_T, TypeAB>{}, tiled_mma);
  auto thrA = cpA.get_slice(tid);
  auto thrB = cpB.get_slice(tid);

  auto mkA = [&](int st) {
    return make_tensor(make_smem_ptr(ss.A + st * IMGE),
                       make_wgrad_a_layout<TW_, DY>());
  };
  auto mkZ = [&](int st) {
    return make_tensor(make_smem_ptr(ss.Z + st * TILE_EL),
                       make_wgrad_b_layout<TW_>());
  };

  Tensor rA = thr_mma.partition_fragment_A(mkA(0)(_, _, 0));
  Tensor rB = thr_mma.partition_fragment_B(mkZ(0)(_, _, 0));

  // persistent fp32 accumulator: ws slot viewed (M=288, N=32) but stored
  // co-major (n stride 288) so the slot's flat memory is [co][k] — the flat
  // reduce then lands directly in dw's [C, 288] = [co_global][k] layout.
  Tensor gW = make_tensor(make_gmem_ptr(ws + int64_t(blockIdx.x) * 288 * 32),
      make_layout(make_shape(Int<288>{}, Int<32>{}),
                  make_stride(Int<1>{}, Int<288>{})));
  auto tCgW = thr_mma.partition_C(gW);
  auto acc = thr_mma.make_fragment_C(tCgW);
  clear(acc);

  if (it0 >= items_per_slab) {   // idle peer still owns a workspace slot
    if (jmax <= 0) { copy(acc, tCgW); return; }
  }

  int ph_full[STAGES], ph_empty[STAGES];
  CUTE_UNROLL
  for (int s = 0; s < STAGES; ++s) { ph_full[s] = 0; ph_empty[s] = 0; }

  constexpr uint32_t STAGE_TX =
      uint32_t((IS8 ? IMG_EL8 : IMG_EL) + TILE_EL) * 2;
  Tensor gFa = [&] {
    if constexpr (IS8) return tmaA.get_tma_tensor(make_shape(C, W, 8, N));
    else               return tmaA.get_tma_tensor(make_shape(C, W, H, N));
  }();
  Tensor gFz = [&] {
    if constexpr (IS8) return tmaZ.get_tma_tensor(make_shape(C, W, 8, N));
    else               return tmaZ.get_tma_tensor(make_shape(C, W, H, N));
  }();

  auto tma_issue = [&](long j) {
    int s = int(j % STAGES);
    cute::set_barrier_transaction_bytes(ss.full[s], STAGE_TX);
    int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
    if constexpr (IS8) {
      CUTE_UNROLL
      for (int im = 0; im < 2; ++im) {
        Tensor aBox = domain_offset(make_coord(c0, -1, -1, n + im),
            make_tensor(gFa.data(),
                        make_shape(Int<32>{}, Int<10>{}, Int<10>{}, Int<1>{}),
                        gFa.stride()));
        Tensor sImg = make_tensor(make_smem_ptr(ss.A + s * IMGE + im * 320),
                                  make_img8_tma_layout());
        auto [tGa, tSa] = tma_partition(tmaA, Int<0>{}, Layout<_1>{},
                                        group_modes<0,3>(sImg), group_modes<0,4>(aBox));
        copy(tmaA.with(ss.full[s]), tGa, tSa);
        Tensor zBox = domain_offset(make_coord(c0, 0, 0, n + im),
            make_tensor(gFz.data(),
                        make_shape(Int<32>{}, Int<8>{}, Int<8>{}, Int<1>{}),
                        gFz.stride()));
        Tensor sZt = make_tensor(make_smem_ptr(ss.Z + s * TILE_EL + im * 256),
                                 make_tile8_tma_layout());
        auto [tGz, tSz] = tma_partition(tmaZ, Int<0>{}, Layout<_1>{},
                                        group_modes<0,3>(sZt), group_modes<0,4>(zBox));
        copy(tmaZ.with(ss.full[s]), tGz, tSz);
      }
    } else {
      Tensor aBox = domain_offset(make_coord(c0, cl0 - 1, r0 - 1, n),
          make_tensor(gFa.data(),
                      make_shape(Int<32>{}, Int<TC::HALO_W>{}, Int<HALO_H>{}, Int<1>{}),
                      gFa.stride()));
      Tensor sImg = make_tensor(make_smem_ptr(ss.A + s * IMGE),
                                make_img_tma_layout<TW_>());
      auto [tGa, tSa] = tma_partition(tmaA, Int<0>{}, Layout<_1>{},
                                      group_modes<0,3>(sImg), group_modes<0,4>(aBox));
      copy(tmaA.with(ss.full[s]), tGa, tSa);
      Tensor zBox = domain_offset(make_coord(c0, cl0, r0, n),
          make_tensor(gFz.data(),
                      make_shape(Int<32>{}, Int<TW_>{}, Int<16>{}, Int<1>{}),
                      gFz.stride()));
      Tensor sZt = make_tensor(make_smem_ptr(ss.Z + s * TILE_EL),
                               make_tile_tma_layout<TW_>());
      auto [tGz, tSz] = tma_partition(tmaZ, Int<0>{}, Layout<_1>{},
                                      group_modes<0,3>(sZt), group_modes<0,4>(zBox));
      copy(tmaZ.with(ss.full[s]), tGz, tSz);
    }
  };

  if (tid == 0) {
    for (long j = 0; j < (jmax < STAGES ? jmax : (long)STAGES); ++j)
      tma_issue(j);
  }

  for (long j = 0; j < jmax; ++j) {
    int s = int(j % STAGES);
    cute::wait_barrier(ss.full[s], ph_full[s]);
    ph_full[s] ^= 1;

    {
      Tensor sA = mkA(s);
      Tensor sZ = mkZ(s);
      Tensor tXsA = thrA.partition_S(sA);
      Tensor tXsB = thrB.partition_S(sZ);
      CUTE_UNROLL
      for (int kk = 0; kk < 8; ++kk) {          // 128 pixels / k16
        copy(cpA, tXsA(_, _, _, kk), thrA.retile_D(rA));
        copy(cpB, tXsB(_, _, _, kk), thrB.retile_D(rB));
        gemm(tiled_mma, rA, rB, acc);
      }
    }

    // consumer release (the proxy fence is load-bearing here too)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    mbar_arrive(ss.empty[s]);
    if (tid == 0 && j + STAGES < jmax) {
      cute::wait_barrier(ss.empty[s], ph_empty[s]);
      ph_empty[s] ^= 1;
      tma_issue(j + STAGES);
    }
  }

  copy(acc, tCgW);   // one fp32 partial per CTA
}

// ws[peers][S][9216] -> dw[S][9216], fixed summation order (deterministic).
__global__ void gconv_wgrad_reduce(float const* __restrict__ ws,
                                   float* __restrict__ dw,
                                   int total, int stride, int peers)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    float acc = 0.f;
    for (int p = 0; p < peers; ++p) acc += ws[int64_t(p) * stride + i];
    dw[i] = acc;
  }
}

// -----------------------------------------------------------------------------
// Host side
// -----------------------------------------------------------------------------
namespace {

int device_sms() {
  static int sms[64] = {};   // per-device (0 = unqueried)
  int dev = 0; cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  if (sms[dev] == 0)
    cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
  return sms[dev];
}

// TMA descriptor ring cache keyed (device, ptr, N, H, W, C). 32 entries
// covers the bench harness's cold-rotation buffers as well as production's
// allocator pointer reuse. Returns BY VALUE: a reference into the ring could
// be evicted by another host thread between lookup and launch, and a stale
// descriptor silently reads the wrong tensor (descriptors are ~128 B; the
// copy is free next to that hazard).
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

template <int GS, int WARPS, int STAGES, int PAD, bool USE_TMA, int TW_ = 8>
struct Cfg {
  static constexpr size_t smem_bytes() {
    return sizeof(GcSmem<GS, STAGES, PAD, TileC<TW_>::IMGE>);
  }
  // cc 12.0: 100 KB smem/SM, 1536 threads/SM; occupancy clamped to 2 CTAs
  // (the measured optimum never exceeded it).
  static constexpr int occ() {
    int by_smem = int((100 * 1024) / smem_bytes());
    int by_thr  = 1536 / (WARPS * 32);
    int o = by_smem < by_thr ? by_smem : by_thr;
    return o < 1 ? 1 : (o > 2 ? 2 : o);
  }
  static bool can(int N, int C, int H, int W) {
    if (C % 128 || smem_bytes() > 99 * 1024) return false;
    bool gen = (H % 16 == 0) && (W % TW_ == 0);
    bool is8 = (TW_ == 8) && (H == 8) && (W == 8) && (N % 2 == 0);
    return gen || is8;
  }

  template <bool IS8, int EPI>
  static int launch(const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    int N, int C, int H, int W, cudaStream_t stream) {
    auto make = [&] {
      if constexpr (IS8) return make_conv_tma8((TypeAB const*)x, N, W, C);
      else               return make_conv_tma<TW_>((TypeAB const*)x, N, H, W, C);
    };
    using TmaT = decltype(make());
    // The cp.async path still passes a (device-unused) descriptor of the
    // right type; the cache makes that free after the first call per x ptr.
    TmaT tma = tma_cached<TmaT>(x, N, H, W, C, make);
    auto* kern = gconv_device<GS, WARPS, STAGES, PAD, TW_, USE_TMA, EPI, IS8,
                              occ(), TmaT>;
    // per-device: the opt-in smem attribute applies to the active device
    static std::once_flag attr_once[64];
    static cudaError_t attr_err[64] = {};
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    std::call_once(attr_once[dev], [&] {
      attr_err[dev] = cudaFuncSetAttribute(kern,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes());
    });
    if (attr_err[dev] != cudaSuccess) return (int)attr_err[dev];

    int S = C / (GS * 32);
    int tpr = W / TW_, tpi = (H / TH) * tpr;
    long items = IS8 ? long(N) / 2 : long(N) * tpi;
    long maxcta = long(device_sms()) * occ();
    long peers = maxcta / S;
    if (peers < 1) peers = 1;
    if (peers > items) peers = items;
    dim3 grid(unsigned(S * peers)), block(WARPS * 32);

    // Plain launch: cudaLaunchKernelEx measured identical on sm120 (the
    // sm100 1.8x plain-launch anomaly does not reproduce here).
    kern<<<grid, block, smem_bytes(), stream>>>(
        tma, (TypeAB const*)wpk, (TypeAB*)y, (TypeAB const*)x,
        (TypeAB const*)slope, alpha,
        N, H, W, C, items, tpi, tpr, int(peers));
    return (int)cudaGetLastError();
  }

  template <int EPI>
  static int run_epi(const void* x, const void* wpk, void* y,
                     const void* slope, float alpha,
                     int N, int C, int H, int W, void* stream) {
    auto st = (cudaStream_t)stream;
    if (H == 8 && W == 8) {
      if constexpr (TW_ == 8)
        return launch<true, EPI>(x, wpk, y, slope, alpha, N, C, H, W, st);
      else return (int)cudaErrorInvalidValue;   // can() rejects this shape
    }
    return launch<false, EPI>(x, wpk, y, slope, alpha, N, C, H, W, st);
  }

  // The two production epilogues.  There is no plain-fprop entry (EPI 0): no production caller exists,
  // so it is not instantiated.
  static int run_act(const void* x, const void* wpk, void* y,
                     const void*, float alpha,
                     int N, int C, int H, int W, void* stream) {
    return run_epi<1>(x, wpk, y, nullptr, alpha, N, C, H, W, stream);
  }
  static int run_slope(const void* x, const void* wpk, void* y,
                       const void* slope, float alpha,
                       int N, int C, int H, int W, void* stream) {
    return run_epi<2>(x, wpk, y, slope, alpha, N, C, H, W, stream);
  }
};


// ---- wgrad host side --------------------------------------------------------
template <int WARPS, int STAGES>
struct WgCfg {
  static constexpr int TILE_EL = 8 * 32 * 16;
  static constexpr size_t smem_bytes() {
    return sizeof(WgSmem<STAGES, TILE_EL, TileC<8>::IMGE>);
  }
  static constexpr int occ() {
    int by_smem = int((100 * 1024) / smem_bytes());
    int by_thr  = 1536 / (WARPS * 32);
    int o = by_smem < by_thr ? by_smem : by_thr;
    return o < 1 ? 1 : (o > 2 ? 2 : o);
  }
  static bool can(int N, int C, int H, int W) {
    if (C % 128 || smem_bytes() > 99 * 1024) return false;
    return ((H % 16 == 0) && (W % 8 == 0)) ||
           (H == 8 && W == 8 && N % 2 == 0);
  }
  static void geom(int N, int C, int H, int W, bool is8,
                   int& S, long& items, int& tpi, int& tpr, int& peers) {
    S = C / 32;
    tpr = W / 8; tpi = (H / TH) * tpr;
    items = is8 ? long(N) / 2 : long(N) * tpi;
    long maxcta = long(device_sms()) * occ();
    long pl = maxcta / S;
    if (pl < 1) pl = 1;
    if (pl > items) pl = items;
    peers = int(pl);
  }
  static long ws_elems(int N, int C, int H, int W) {
    bool is8 = (H == 8 && W == 8);
    int S, tpi, tpr, peers; long items;
    geom(N, C, H, W, is8, S, items, tpi, tpr, peers);
    return long(S) * peers * 288 * 32;
  }

  template <bool IS8>
  static int launch(const void* a1, const void* dz2, float* ws, float* dw,
                    int N, int C, int H, int W, cudaStream_t stream) {
    auto makeA = [&] {
      if constexpr (IS8) return make_conv_tma8((TypeAB const*)a1, N, W, C);
      else               return make_conv_tma<8>((TypeAB const*)a1, N, H, W, C);
    };
    auto makeZ = [&] {
      if constexpr (IS8) return make_tile_tma8((TypeAB const*)dz2, N, W, C);
      else               return make_tile_tma<8>((TypeAB const*)dz2, N, H, W, C);
    };
    using TmaA = decltype(makeA());
    using TmaZ = decltype(makeZ());
    TmaA tmaA = tma_cached<TmaA>(a1, N, H, W, C, makeA);
    TmaZ tmaZ = tma_cached<TmaZ>(dz2, N, H, W, C + 1, makeZ);  // distinct key space
    auto* kern = gconv_wgrad_device<WARPS, STAGES, 8, IS8, occ(), TmaA, TmaZ>;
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
    geom(N, C, H, W, IS8, S, items, tpi, tpr, peers);
    dim3 grid(unsigned(S * peers)), block(WARPS * 32);
    kern<<<grid, block, smem_bytes(), stream>>>(
        tmaA, tmaZ, ws, N, H, W, C, items, tpi, tpr, peers);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    int total = S * 288 * 32;
    int rb = 256, rg = (total + rb - 1) / rb;
    if (rg > 1024) rg = 1024;
    gconv_wgrad_reduce<<<rg, rb, 0, stream>>>(ws, dw, total, total, peers);
    return (int)cudaGetLastError();
  }

  static int run(const void* a1, const void* dz2, float* ws, float* dw,
                 int N, int C, int H, int W, void* stream) {
    auto st = (cudaStream_t)stream;
    if (H == 8 && W == 8)
      return launch<true>(a1, dz2, ws, dw, N, C, H, W, st);
    return launch<false>(a1, dz2, ws, dw, N, C, H, W, st);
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

// wg_w6_s2 (6 warps, 2-stage TMA ring, 42 KB, 2 CTAs/SM): the winner at EVERY measured cell (8x8 / 16x16 / 32x32
// / 64x64 x C 1024 / 2048; the 3-stage variant lost everywhere and is not instantiated).  grouped_wgrad.wgrad_config
// names it for every admissible geometry.
#define GCONV_WG_CFGS(X) \
  X(wg_w6_s2, 6, 2)

#define X_WGENTRY(nm, wp, st) \
  WgEntry{#nm, &WgCfg<wp, st>::can, &WgCfg<wp, st>::ws_elems, \
          &WgCfg<wp, st>::run},
static const WgEntry kWgEntries[] = { GCONV_WG_CFGS(X_WGENTRY) };
#undef X_WGENTRY

using RunFn = int (*)(const void*, const void*, void*, const void*,
                      float, int, int, int, int, void*);
struct Entry {
  const char* name;
  long smem;
  bool (*can)(int, int, int, int);
  RunFn run_act, run_slope;
};

// The production configuration set = every configuration grouped_conv.py's selection rules can name (measured
// per op on the RTX PRO 6000 Blackwell, re-validated at production shapes; grouped_conv.py has the cells):
//   gc_tma_g1w4_s2_kbst   1 group per slab, 4 warps, 2 TMA stages, 44 KB, 2 CTAs/SM: the 8x8 pair cells and
//                         the act route at 16x16 / C <= 1024 (latency-friendly)
//   gc_tma_g2w8_s2_kbst   2 groups per slab, 8 warps, 2 TMA stages, 88 KB, 1 CTA/SM: the r16+ workhorse
// Not instantiated: gc_tw16_g1w8_s2_kbst (TW = 16; a
// winner of the retired plain op only) and gc_cpa_g1w4_s2_kbst (the cp.async loader: never selected on cc 12.0).
// Names keep the historical kbst suffix (k-loop double-buffer + streaming stores) -- both are unconditional in
// the kernel body.  Columns: GS, WARPS, STAGES, PAD, USE_TMA, TW.
#define GCONV_CFGS(X) \
  X(gc_tma_g1w4_s2_kbst,  1, 4, 2, 296, true,  8)  \
  X(gc_tma_g2w8_s2_kbst,  2, 8, 2, 296, true,  8)

#define X_ENTRY(nm, gs, wp, st, pad, tma_, tw_) \
  Entry{#nm, (long)Cfg<gs, wp, st, pad, tma_, tw_>::smem_bytes(), \
        &Cfg<gs, wp, st, pad, tma_, tw_>::can, \
        &Cfg<gs, wp, st, pad, tma_, tw_>::run_act, \
        &Cfg<gs, wp, st, pad, tma_, tw_>::run_slope},
static const Entry kEntries[] = { GCONV_CFGS(X_ENTRY) };
#undef X_ENTRY

}  // namespace

// -----------------------------------------------------------------------------
// C ABI (consumed by grouped_conv_binding.cpp): names / smem / can, the two epilogue entries, the wgrad table.
// -----------------------------------------------------------------------------
extern "C" {
int gconv_count() { return (int)(sizeof(kEntries) / sizeof(kEntries[0])); }
const char* gconv_name(int i) { return kEntries[i].name; }
long gconv_smem(int i) { return kEntries[i].smem; }
int gconv_can(int i, int N, int C, int H, int W) {
  return kEntries[i].can(N, C, H, W) ? 1 : 0;
}
int gconv_run_act(int i, const void* x, const void* wpk, void* y,
                  float alpha,
                  int N, int C, int H, int W, void* stream) {
  return kEntries[i].run_act(x, wpk, y, nullptr, alpha, N, C, H, W, stream);
}
int gconv_run_slope(int i, const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    int N, int C, int H, int W, void* stream) {
  return kEntries[i].run_slope(x, wpk, y, slope, alpha, N, C, H, W, stream);
}
int gconv_wgrad_count() {
  return (int)(sizeof(kWgEntries) / sizeof(kWgEntries[0]));
}
const char* gconv_wgrad_name(int i) { return kWgEntries[i].name; }
int gconv_wgrad_can(int i, int N, int C, int H, int W) {
  return kWgEntries[i].can(N, C, H, W) ? 1 : 0;
}
long gconv_wgrad_ws_elems(int i, int N, int C, int H, int W) {
  return kWgEntries[i].ws(N, C, H, W);
}
int gconv_wgrad_run(int i, const void* a1, const void* dz2, void* ws, void* dw,
                    int N, int C, int H, int W, void* stream) {
  return kWgEntries[i].run(a1, dz2, (float*)ws, (float*)dw, N, C, H, W, stream);
}
}
