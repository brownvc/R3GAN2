// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_kernel.cu -- sm90 (Hopper, cc 9.0) grouped 3x3 convolution (gconv32) + grouped wgrad, kernel TU.
//
// The production TU of R3GAN2/kernels/sm90.  It instantiates the WGMMA halo kernels the
// selection rules of grouped_conv.py / grouped_wgrad.py can name and NOTHING else: no plain (EPI 0) fprop, no sign
// bitmap, no mma.sync / cp.async configurations, no item-lookahead (PIPE) variant.
//
// -----------------------------------------------------------------------------
// Contract
// -----------------------------------------------------------------------------
//   Op          grouped 2-D conv, 3x3, stride 1, pad 1, groups of exactly 32
//               channels (groups = C/32, Cout = Cin = C).
//   Layout      logical NCHW, physical channels_last (NHWC); output likewise.
//   Dtypes      x / wpk / y / slope_src bf16; accumulation fp32; db / ds fp32.
//   Shapes      C % 128 == 0 (slabs of GS groups); general path H % 16 == 0 && W % TW == 0 (TW = 8 or 16 per
//               configuration); 8x8 pair path requires H == W == 8 and N even (TW = 8 configurations only).
//               Every extent fits int32 (kernel arguments / TMA coordinates); the TMA tensor map needs the image
//               stride H * W * C * 2 < 2^40 B.  The epilogue addresses pixels with int64 (no 16 * W * C bound).
//   Weights     wpk is the host-packed [C, 288] tensor, K order k = ci + 32*kx + 96*ky (tensor.pack_gconv /
//               pack_gconv_dgrad; dgrad = the same kernel on the transposed rot180 pack -- geometry is
//               self-adjoint at stride 1 / pad 1 / 3x3).
//   Epilogues   EPI 1 (FACT): y = lrelu(conv, alpha) = fmaxf(v, alpha * v)   (alpha in [0, 1]).
//               EPI 2 (FSLP): y = conv * (alpha where slope_src's bf16 SIGN BIT is set -- -0 counts negative --
//                 else 1).  STATS 1 / 2 add the db / ds channel reductions of the STORED bf16 y (fp32
//                 accumulation, fmaf leaves for ds, fixed (peer, warp) order + a finalizer: deterministic).
//   Every epilogue rounds ONCE (the packed fp32 -> bf16x2 conversion at the store).
//
// -----------------------------------------------------------------------------
// Design (what runs, and why) -- unchanged from the H100 campaign
// -----------------------------------------------------------------------------
//   * Per group-tile GEMM: M = TW*16 output pixels, N = 32 channels, K = 288
//     (32 ch x 9 taps). Implicit im2col: one halo image (tile + 1px border)
//     per group per stage in smem; the wgmma reads overlapping 3x3 windows of
//     it through matrix descriptors -- zero im2col materialization.
//   * Loader: TMA halo boxes with domain_offset OOB zero-fill = the entire
//     padding implementation.
//   * Compute: wgmma.m64n32k16 with BOTH operands straight from shared memory
//     through SW64 K-major descriptors (no ldmatrix): A = the TMA halo image
//     as-is (a 3x3 tap and a 16-channel half are start-address offsets), B =
//     the group's weight block re-laid out once per CTA as [tap][co][ci].
//   * Epilogue stores stream (st.global.cs) after an in-quad 4x4 word transpose
//     (one 16-B store per lane); the slope-source read is the same 16-B load,
//     issued before the wgmma wait.
//   * Persistent grid: slab (GS groups) x peer decomposition; each CTA
//     loops tiles it = peer + j*peers with a STAGES-deep TMA pipeline sized
//     from the compiled kernel's real occupancy on the active device.
//   * wgrad (wgw_*): the same halo image and the dz2 tile as MN-major operands
//     (M = channels, K = pixels), 9 taps as 5 m64 tiles, accumulator persistent
//     in registers across the CTA's split-K items, one fp32 partial per CTA,
//     reduced in fixed order (deterministic, no atomics).
//
// -----------------------------------------------------------------------------
// Load-bearing invariants (breaking any of these reintroduces a measured bug
// or a measured regression)
// -----------------------------------------------------------------------------
//   * fence.proxy.async BEFORE the consumer's empty-barrier arrive: the
//     generic-proxy weight writes precede async-proxy (wgmma / TMA) reads.
//   * This TU stays torch-free (two-TU split): torch/extension.h in a kernel
//     TU made ptxas spill on sm100, measured 1.8x.
//   * Swizzle<2,4,3> is written by TMA and read by the wgmma descriptors on the
//     ABSOLUTE smem address bits -- consistency by construction.
//   * expect_tx bytes must equal the exact issued TMA bytes or the kernel
//     hangs (STAGE_TX below).
//   * Any thread-divergent use of the CTA-uniform indices (peer / slab)
//     demotes them from uniform registers for the whole kernel (+44% on the
//     1-CTA/SM configs): idle peers return early, the stats workspace is
//     memset by the host.
//   * No CTA barrier after the persistent loop (ptxas reconvergence barriers
//     around the thread-0 TMA-issue branch, +40%).
//   * -DNDEBUG (build_ext): device asserts are calls that serialize the wgmma
//     pipeline (ptxas C7510), measured 7-10% at every cell.
//
// Host launchers report failure instead of printing it: 0 = launched, > 0 = a
// cudaError_t (attribute install, launch).  The binding raises on a nonzero
// code so a caller never receives an output buffer no kernel wrote.



#include <cstdint>
#include <mutex>
#include <type_traits>

#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>

#include <cute/tensor.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>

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
// Device helpers
// -----------------------------------------------------------------------------

CUTE_DEVICE void mbar_arrive(cute::uint64_t& bar) {
  uint32_t a = cast_smem_ptr_to_uint(&bar);
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(a) : "memory");
}

// -----------------------------------------------------------------------------
// WGMMA compute core (Hopper): the tensor core reads BOTH operands straight
// from shared memory through matrix descriptors -- no ldmatrix, no register
// fragments, no LSU wavefronts. This is the mechanism that removed the
// shared-memory-pipe ceiling measured on the mma.sync port (ncu: L1TEX 78%,
// tensor 36%, 80.7M ldmatrix wavefronts per r16 call).
//
//   * A operand = the TMA halo image AS-IS. In SW64 K-major terms a "row" is
//     one pixel's 32 channels (64 B), 8 consecutive x-pixels are the 8 rows
//     of a swizzle atom (contiguous 64 B rows), and image rows are the 8-row
//     group stride (SBO = PITCH*2 B). A 3x3 tap (dx,dy) and channel half h
//     are start-address offsets (dx*64 B, dy*PITCH*2 B, h*32 B): the halo
//     window walk lives entirely in the descriptor, exactly as the sm100
//     UMMA kernel did it ("aliased-desc halo"). The Swizzle<2,4,3> XOR is
//     applied by the hardware on absolute smem address bits, which is also
//     how TMA wrote the image -- consistency by construction.
//   * B operand = the group's weight block re-laid out ONCE per CTA as
//     [tap][co][ci] SW64 K-major (row = co's 32 ci of one tap = 64 B; 8-row
//     group stride 512 B; tap = +2 KB, half = +32 B).
//   * One warpgroup (4 warps) per group: m64n32k16 x (M_TILE/64) m-tiles x
//     18 k-steps per item, fp32 accumulators in registers (16 per m-tile per
//     thread), scale_d = 0 on the first k-step (no clear).
//   * Accumulator layout (PTX wgmma m64nN): warp w of the warpgroup owns
//     rows 16w..16w+15 of each m64 tile; lane l holds rows l/4 and l/4+8,
//     cols 8j + 2(l%4) + {0,1} for n8-chunk j -- the same per-warp shape as
//     the mma.sync m16n8 C fragment, so the epilogue math is unchanged.
// -----------------------------------------------------------------------------
static constexpr uint64_t kGmmaSw64 = uint64_t(2) << 62;   // LayoutType::B64

// Descriptor for a SW64 K-major operand at absolute smem byte address `addr`
// with 8-row-group stride `sbo` bytes (LBO field = 1 as cute does for the
// swizzled K-major modes; base_offset 0: every base here is 1024-aligned).
CUTE_DEVICE uint64_t gmma_desc_sw64(uint32_t addr, uint32_t sbo) {
  uint64_t d = 0;
  d |= uint64_t((addr & 0x3FFFFu) >> 4);
  d |= uint64_t(1) << 16;
  d |= uint64_t((sbo >> 4) & 0x3FFFu) << 32;
  d |= kGmmaSw64;
  return d;
}

// 4x4 transpose of 32-bit words across the 4 lanes of a quad. In the wgmma
// accumulator layout lane q of a quad holds channel pairs {8k+2q, 8k+2q+1}
// for k = 0..3 of one pixel row; after the transpose lane q holds the
// CONTIGUOUS channels 8q..8q+7 (word k = pair {8q+2k, 8q+2k+1}) -> one
// 16-B vector store per lane instead of four 4-B stores spread over rows
// (full 32-B sectors at L2, 4x fewer L1TEX store wavefronts). Applied in
// reverse to the 16-B slope-source loads. 3 shuffles + 2 runtime rotations.
CUTE_DEVICE void quad_rotl(uint32_t (&w)[4], int r) {   // w'[k] = w[(k + r) & 3]
  if (r & 1) { uint32_t t = w[0]; w[0] = w[1]; w[1] = w[2]; w[2] = w[3]; w[3] = t; }
  if (r & 2) { uint32_t t0 = w[0], t1 = w[1]; w[0] = w[2]; w[1] = w[3]; w[2] = t0; w[3] = t1; }
}
CUTE_DEVICE void quad_transpose4(uint32_t (&w)[4], int lane) {
  const int q = lane & 3;
  quad_rotl(w, q);                       // t[k] = in[(k + q) & 3]
  uint32_t u[4];
  u[0] = w[0];
  u[1] = __shfl_sync(0xffffffffu, w[3], (lane & ~3) | ((q + 1) & 3));
  u[2] = __shfl_sync(0xffffffffu, w[2], (lane & ~3) | ((q + 2) & 3));
  u[3] = __shfl_sync(0xffffffffu, w[1], (lane & ~3) | ((q + 3) & 3));
  quad_rotl(u, (4 - q) & 3);             // out[k] = u[(k - q) & 3]
  w[0] = u[0]; w[1] = u[1]; w[2] = u[2]; w[3] = u[3];
}

template <int GS, int STAGES, int IMGE>
struct GwSmem {
  alignas(1024) TypeAB A[STAGES * GS * IMGE];   // halo-image pipeline (TMA, SW64)
  alignas(1024) TypeAB W[GS * 9 * 32 * 32];     // [g][tap][co][ci] SW64 K-major
  alignas(16) cute::uint64_t full[STAGES];
  alignas(16) cute::uint64_t empty[STAGES];
};
// STATS (EPI==2 only): 0 = none; 1 = db partials; 2 = db + ds partials.
//   db[c] = sum over pixels of dz1[pix, c], ds[c] = sum noise[pix] * dz1[pix, c],
//   both from the BF16-ROUNDED dz1 that is stored (the reduction contract of
//   ops/dbds_reduce: bf16 leaves, fp32 accumulation, fmaf for ds, noise
//   never quantized). Each lane accumulates its 8 channels over every row of
//   every item the CTA handles; then a fixed-order reduce: the 8 x-lanes of a
//   quad (butterfly, commutative pairs -> identical on every lane), and one
//   partial per (peer, warp, c) in stats_ws[((peer*4 + w)*2 + which)*C + c],
//   summed (peer, warp) by (peer, warp) by gconv_stats_finalize. No CTA
//   barrier after the persistent loop: a __syncthreads() there made ptxas
//   emit reconvergence barriers around the thread-0 TMA-issue branch inside
//   the loop, +40% on the 1-CTA/SM configs. Deterministic: the grid is a pure
//   function of (shape, device, binary).
template <int GS, int STAGES, int TW_, int EPI, bool IS8, int OCC, bool PIPE, int STATS, class TmaT>
__global__ void __launch_bounds__(GS * 128, OCC)
gconv_wgmma_device(CUTE_GRID_CONSTANT TmaT const tma,
                   TypeAB const* __restrict__ wpk,
                   TypeAB* __restrict__ out,
                   TypeAB const* __restrict__ slope, // EPI==2 only
                   float alpha,
                   float const* __restrict__ noise,  // STATS==2: per-pixel fp32 [N*H*W]
                   float* __restrict__ stats_ws,     // STATS>=1: [peers][2][C] fp32
                   int N, int H, int W, int C,
                   long items_per_slab, int tpi, int tpr, int peers)
{
  static_assert(STATS == 0 || EPI == 2, "db/ds statistics ride the dgrad-slope epilogue");
  static_assert(TW_ == 8 || !IS8, "8x8 pair path requires the TW=8 tile");
  using TC = TileC<TW_>;
  constexpr int WARPS = GS * 4;
  constexpr int TW = TW_, PITCH = TC::PITCH, IMG_EL = TC::IMG_EL, IMGE = TC::IMGE;
  constexpr int MT = (TW_ * TH) / 64;         // m64 tiles per group tile
  constexpr int XH = TW_ / 8;                 // 8-pixel x-halves per row
  constexpr int DY = IS8 ? 640 : PITCH;       // tap dy stride (elements)
  constexpr uint32_t SBO_A = uint32_t(PITCH) * 2;   // 8-row group = one image row
  constexpr uint32_t SBO_B = 512;                   // 8 co rows x 64 B
  constexpr int NACC = PIPE ? 2 : 1;          // accumulator sets (item lookahead)

  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<GwSmem<GS, STAGES, IMGE>*>(smem_raw);

  const int S    = C / (GS * 32);
  const int slab = blockIdx.x % S;
  const int peer = blockIdx.x / S;
  const int c0   = slab * GS * 32;
  const int tid  = threadIdx.x;
  const int warp = tid / 32;
  const int lane = tid & 31;
  const int g    = warp / 4;                  // warpgroup == group
  const int wg_w = warp & 3;                  // warp within the warpgroup

  if (tid == 0) {
    CUTE_UNROLL
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full[s], 1);
      cute::initialize_barrier(ss.empty[s], WARPS * 32);
    }
  }

  // ---- weights -> [g][tap][co][ci] SW64 K-major, once per CTA ----
  // Packed row co: 288 elems = 9 taps x 32 ci (k = ci + 32*kx + 96*ky, so
  // tap = kx + 3*ky is the 64-B chunk index). 16-B chunk v of tap t of row co
  // lands at ((g*9 + t)*32 + co)*64 + v*16, XOR-swizzled on the absolute
  // address (bits [4,6) ^= bits [7,9)) -- the same Swizzle<2,4,3> TMA uses.
  {
    const uint4* src = reinterpret_cast<const uint4*>(wpk + int64_t(c0) * 288);
    const uint32_t wbase = cast_smem_ptr_to_uint(ss.W);
    for (int i = tid; i < GS * 32 * 36; i += WARPS * 32) {
      int r = i / 36, v = i % 36;            // r = g*32 + co, v = 16-B chunk of the row
      int gg = r >> 5, co = r & 31;
      int t = v >> 2, c8 = v & 3;
      uint32_t addr = wbase + uint32_t(((gg * 9 + t) * 32 + co) * 64 + c8 * 16);
      addr ^= ((addr >> 3) & 0x30u);
      uint4 val = src[int64_t(r) * 36 + v];
      asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n"
                   :: "r"(addr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
    }
  }
  // generic-proxy writes -> async-proxy (wgmma) reads
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncthreads();

  long it0 = peer;
  long jmax = (items_per_slab - it0 + peers - 1) / peers;
  // Idle peers (it0 >= items) own zero partial rows: the host memsets the
  // workspace, so nothing is written here. (Touching peer/c0 from a
  // thread-divergent loop demoted the CTA-uniform indices to vector
  // registers for the whole kernel, +44% on the 1-CTA/SM configs.)
  if (it0 >= items_per_slab) return;

  auto item_coords = [&](long it, int& n, int& r0, int& cl0) {
    if constexpr (IS8) { n = int(it) * 2; r0 = 0; cl0 = 0; return; }
    long t = it % tpi;
    n   = int(it / tpi);
    r0  = int(t / tpr) * TH;
    cl0 = int(t % tpr) * TW;
  };

  // ---- db / ds running sums: this lane's 8 channels (8jn + 2q + cp) ----
  float db_acc[4][2], ds_acc[4][2];
  CUTE_UNROLL
  for (int jn = 0; jn < 4; ++jn) { db_acc[jn][0] = db_acc[jn][1] = 0.f; ds_acc[jn][0] = ds_acc[jn][1] = 0.f; }

  // ---- descriptor bases ----
  const uint32_t a_base = cast_smem_ptr_to_uint(ss.A);
  const uint64_t descB0 = gmma_desc_sw64(cast_smem_ptr_to_uint(ss.W) + uint32_t(g) * (9 * 32 * 64), SBO_B);

  // ---- pipeline state ----
  int ph_full[STAGES], ph_empty[STAGES];
  CUTE_UNROLL
  for (int s = 0; s < STAGES; ++s) { ph_full[s] = 0; ph_empty[s] = 0; }

  constexpr uint32_t STAGE_TX = uint32_t(GS) * (IS8 ? IMG_EL8 : IMG_EL) * 2;
  Tensor gFull = [&] {
    if constexpr (IS8) return tma.get_tma_tensor(make_shape(C, W, 8, N));
    else               return tma.get_tma_tensor(make_shape(C, W, H, N));
  }();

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

  if (tid == 0) {
    for (long j = 0; j < (jmax < STAGES ? jmax : (long)STAGES); ++j)
      tma_issue(j);
  }

  using Mma = cute::SM90::GMMA::MMA_64x32x16_F32BF16BF16_SS<
      cute::GMMA::Major::K, cute::GMMA::Major::K>;
  float acc[NACC][MT][16];

  // per-thread output geometry (fixed for the whole persistent loop)
  const int q  = lane & 3;          // quad lane -> channel pair 2q, 2q+1 (+8j)
  const int xr = lane >> 2;         // x within the 8-pixel row (0..7)

  // Linear pixel index of this thread's (mt, rp) output row for item coords.
  auto pixel_of = [&](int n, int r0, int cl0, int mt, int rp) -> int64_t {
    const int xh = mt % XH, yb = mt / XH;
    const int x = xh * 8 + xr;
    const int yy = 8 * yb + 2 * wg_w + rp;   // M = x + 8*yy
    if constexpr (IS8) {
      const int im = yy & 1, y = yy >> 1;
      return (int64_t(n + im) * H + y) * W + x;
    } else {
      return (int64_t(n) * H + (r0 + yy)) * W + (cl0 + x);
    }
  };

  // Issue the 18 k-steps x MT m-tiles of item (stage s) into acc[b]; async.
  // b is a compile-time cute::Int so the accumulator sets stay in registers
  // (a runtime index would spill the whole array to local memory).
  auto issue_mma = [&](int s, auto bc) {
    constexpr int b = decltype(bc)::value;
    const uint64_t descA0 = gmma_desc_sw64(
        a_base + uint32_t((s * GS + g) * IMGE) * 2, SBO_A);
    CUTE_UNROLL
    for (int mt = 0; mt < MT; ++mt)
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) { acc[b][mt][i] = 0.f; cute::warpgroup_fence_operand(acc[b][mt][i]); }
    cute::warpgroup_arrive();
    CUTE_UNROLL
    for (int kk = 0; kk < 18; ++kk) {
      const int dy = kk / 6, d = kk % 6, dx = d >> 1, h = d & 1;
      const uint32_t offA = uint32_t((dy * DY + dx * 32 + 16 * h) * 2) >> 4;
      const uint32_t offB = uint32_t(((dx + 3 * dy) * 32 * 32 + 16 * h) * 2) >> 4;
      const uint64_t dB = descB0 + offB;
      CUTE_UNROLL
      for (int mt = 0; mt < MT; ++mt) {
        const int xh = mt % XH, yb = mt / XH;
        const uint32_t offM = uint32_t((xh * 8 * 32 + yb * 8 * PITCH) * 2) >> 4;
        Mma::fma(descA0 + offA + offM, dB,
                 acc[b][mt][0],  acc[b][mt][1],  acc[b][mt][2],  acc[b][mt][3],
                 acc[b][mt][4],  acc[b][mt][5],  acc[b][mt][6],  acc[b][mt][7],
                 acc[b][mt][8],  acc[b][mt][9],  acc[b][mt][10], acc[b][mt][11],
                 acc[b][mt][12], acc[b][mt][13], acc[b][mt][14], acc[b][mt][15],
                 kk == 0 ? cute::GMMA::ScaleOut::Zero : cute::GMMA::ScaleOut::One);
      }
    }
    cute::warpgroup_commit_batch();
  };

  // Slope-source words in accumulator layout for item coords (EPI 2): one
  // 16-B load per (mt, rp) row, issued BEFORE the MMA wait so the DRAM
  // latency hides under the tensor work.
  uint32_t sgn[MT][2][4];
  auto load_slope = [&](int n, int r0, int cl0) {
    if constexpr (EPI == 2) {
      const int cg = c0 + g * 32;
      CUTE_UNROLL
      for (int mt = 0; mt < MT; ++mt)
        CUTE_UNROLL
        for (int rp = 0; rp < 2; ++rp) {
          const int64_t pix = pixel_of(n, r0, cl0, mt, rp);
          const uint4 sv = *reinterpret_cast<const uint4*>(slope + pix * C + cg + 8 * q);
          sgn[mt][rp][0] = sv.x; sgn[mt][rp][1] = sv.y; sgn[mt][rp][2] = sv.z; sgn[mt][rp][3] = sv.w;
        }
    }
  };

  auto epilogue = [&](int n, int r0, int cl0, auto bc) {
    constexpr int b = decltype(bc)::value;
    const int cg = c0 + g * 32;
    CUTE_UNROLL
    for (int mt = 0; mt < MT; ++mt) {
      CUTE_UNROLL
      for (int rp = 0; rp < 2; ++rp) {
        const int64_t pix = pixel_of(n, r0, cl0, mt, rp);
        TypeAB* orow = out + pix * C + cg;
        uint32_t v32[4];
        uint32_t sg[4] = {0u, 0u, 0u, 0u};
        if constexpr (EPI == 2) {
          sg[0] = sgn[mt][rp][0]; sg[1] = sgn[mt][rp][1]; sg[2] = sgn[mt][rp][2]; sg[3] = sgn[mt][rp][3];
          quad_transpose4(sg, lane);   // -> accumulator layout
        }
        [[maybe_unused]] float nz = 0.f;
        if constexpr (STATS == 2) nz = noise[pix];
        [[maybe_unused]] uint32_t wsave[4];
        CUTE_UNROLL
        for (int jn = 0; jn < 4; ++jn) {
          float v0 = acc[b][mt][4 * jn + 2 * rp + 0];
          float v1 = acc[b][mt][4 * jn + 2 * rp + 1];
          if constexpr (EPI == 2) {
            v0 *= (sg[jn] & 0x8000u) ? alpha : 1.0f;
            v1 *= (sg[jn] & 0x80000000u) ? alpha : 1.0f;
          }
          if constexpr (EPI == 1) {
            v0 = fmaxf(v0, alpha * v0);
            v1 = fmaxf(v1, alpha * v1);
          }
          // Packed round-to-nearest conversion (one F2FP.PACK_AB); the two
          // halves are only ever consumed through the packed word -- scalar
          // bf16 conversions would fall back to the quarter-rate F2F pipe.
          __nv_bfloat162 pk = __floats2bfloat162_rn(v0, v1);   // .x = v0 (low), .y = v1
          const uint32_t w = *reinterpret_cast<uint32_t const*>(&pk);
          v32[jn] = w;
          if constexpr (STATS >= 1) wsave[jn] = w;
        }
        quad_transpose4(v32, lane);    // lane q now holds channels 8q..8q+7
        asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};\n"
                     :: "l"(orow + 8 * q), "r"(v32[0]), "r"(v32[1]), "r"(v32[2]), "r"(v32[3])
                     : "memory");
        if constexpr (STATS >= 1) {
          // db/ds from the bf16 leaves exactly as stored, AFTER the row's
          // store has been issued (the compiler otherwise hoists this chain
          // ahead of the store and starves the memory pipeline).
          asm volatile("" ::: "memory");
          CUTE_UNROLL
          for (int jn = 0; jn < 4; ++jn) {
            const uint32_t w = wsave[jn];
            const float d0 = __uint_as_float(w << 16), d1 = __uint_as_float(w & 0xFFFF0000u);
            db_acc[jn][0] += d0; db_acc[jn][1] += d1;
            if constexpr (STATS == 2) {
              ds_acc[jn][0] = fmaf(nz, d0, ds_acc[jn][0]);
              ds_acc[jn][1] = fmaf(nz, d1, ds_acc[jn][1]);
            }
          }
        }
      }
    }
  };

  auto release = [&](long j) {   // item j's MMA reads are complete: refill
    int s = int(j % STAGES);
    mbar_arrive(ss.empty[s]);
    if (tid == 0 && j + STAGES < jmax) {
      cute::wait_barrier(ss.empty[s], ph_empty[s]);
      ph_empty[s] ^= 1;
      tma_issue(j + STAGES);
    }
  };
  auto fence_acc = [&](auto bc) {
    constexpr int b = decltype(bc)::value;
    CUTE_UNROLL
    for (int mt = 0; mt < MT; ++mt)
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) cute::warpgroup_fence_operand(acc[b][mt][i]);
  };

  if constexpr (!PIPE) {
    for (long j = 0; j < jmax; ++j) {
      int s = int(j % STAGES);
      int n, r0, cl0; item_coords(it0 + j * peers, n, r0, cl0);
      cute::wait_barrier(ss.full[s], ph_full[s]);
      ph_full[s] ^= 1;
      issue_mma(s, Int<0>{});
      load_slope(n, r0, cl0);
      cute::warpgroup_wait<0>();
      fence_acc(Int<0>{});
      release(j);
      epilogue(n, r0, cl0, Int<0>{});
    }
  } else {
    // Item lookahead: MMA(j+1) is in flight while item j's epilogue runs, so
    // the tensor core never idles on the stores and the stores never wait on
    // the tensor core. Two accumulator sets alternate.
    auto step = [&](long j, auto bc) {
      constexpr int b = decltype(bc)::value;
      int n, r0, cl0;
      item_coords(it0 + j * peers, n, r0, cl0);
      load_slope(n, r0, cl0);
      if (j + 1 < jmax) {
        int s1 = int((j + 1) % STAGES);
        cute::wait_barrier(ss.full[s1], ph_full[s1]);
        ph_full[s1] ^= 1;
        issue_mma(s1, Int<b ^ 1>{});
        cute::warpgroup_wait<1>();     // item j complete, item j+1 in flight
      } else {
        cute::warpgroup_wait<0>();
      }
      fence_acc(bc);
      release(j);
      epilogue(n, r0, cl0, bc);
    };
    cute::wait_barrier(ss.full[0], ph_full[0]);
    ph_full[0] ^= 1;
    issue_mma(0, Int<0>{});
    for (long j = 0; j < jmax; j += 2) {
      step(j, Int<0>{});
      if (j + 1 < jmax) step(j + 1, Int<1>{});
    }
  }

  if constexpr (STATS >= 1) {
    // (1) the 8 x-lanes sharing q: butterfly over lane bits 2..4
    CUTE_UNROLL
    for (int jn = 0; jn < 4; ++jn)
      CUTE_UNROLL
      for (int cp = 0; cp < 2; ++cp) {
        float v = db_acc[jn][cp];
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        db_acc[jn][cp] = v;
        if constexpr (STATS == 2) {
          float u = ds_acc[jn][cp];
          u += __shfl_xor_sync(0xffffffffu, u, 4);
          u += __shfl_xor_sync(0xffffffffu, u, 8);
          u += __shfl_xor_sync(0xffffffffu, u, 16);
          ds_acc[jn][cp] = u;
        }
      }
    // (2) lanes 0..3 hold the group's 32 channels: one partial per warp
    if (lane < 4) {
      const int cbase = c0 + g * 32;
      float* row_db = stats_ws + ((int64_t(peer) * 4 + wg_w) * 2 + 0) * C + cbase;
      float* row_ds = stats_ws + ((int64_t(peer) * 4 + wg_w) * 2 + 1) * C + cbase;
      CUTE_UNROLL
      for (int jn = 0; jn < 4; ++jn)
        CUTE_UNROLL
        for (int cp = 0; cp < 2; ++cp) {
          const int c32 = 8 * jn + 2 * lane + cp;
          row_db[c32] = db_acc[jn][cp];
          if constexpr (STATS == 2) row_ds[c32] = ds_acc[jn][cp];
        }
    }
  }
}

// stats_ws[peers*4][2][C] -> db[C] (+ ds[C]) summed slot by slot (deterministic).
__global__ void gconv_stats_finalize(float const* __restrict__ ws,
                                     float* __restrict__ db, float* __restrict__ ds,
                                     int C, int slots)
{
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float d = 0.f, e = 0.f;
  for (int p = 0; p < slots; ++p) {
    d += ws[(int64_t(p) * 2 + 0) * C + c];
    if (ds != nullptr) e += ws[(int64_t(p) * 2 + 1) * C + c];
  }
  db[c] = d;
  if (ds != nullptr) ds[c] = e;
}

// -----------------------------------------------------------------------------
// Grouped 3x3 wgrad: dW[C,32,3,3] = wgrad(a1, dz2)
// -----------------------------------------------------------------------------
// Per group-tile GEMM: dW[(ci,tap)=288, co=32] += A[(ci,tap), pix] * B[co, pix]
// with K = M_TILE pixels. A is the SAME halo image the fprop kernel loads --
// its TMA zero-fill makes padding contribute exactly zero to dW, so there is
// no edge masking anywhere. Both operands are channel-contiguous while the
// contraction runs over pixels.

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

// WGMMA wgrad core. Same split-K structure as gconv_wgrad_device (one group
// per CTA, register accumulator across the CTA's items, one fp32 partial to
// ws[blockIdx.x]), but the contraction over pixels runs on wgmma with BOTH
// operands MN-major straight from the TMA tiles:
//   A [M=(ci,tap), K=pix]: the halo image. M = 32 ci contiguous (64 B), K =
//     x-pixels at 64 B and image rows at PITCH*2 B (SBO). A tap is a start
//     offset; the two 32-row M blocks of an m64 tile are two taps at LBO
//     (64 B for dx-neighbours, one dy row for dy-neighbours). 9 taps -> 5
//     m64 tiles (the 10th block of the last tile is padding, discarded).
//   B [N=co, K=pix]: the dz2 tile, N = 32 co contiguous, K rows at 64 B,
//     row groups at 512 B (SBO).
// 8 k16 blocks (16 pixels = 2 image rows) x 5 m-tiles = 40 wgmma per item.
// Accumulator: 5 x 16 fp32 per thread. Both descriptors use the absolute-
// address SW64 XOR the TMA wrote with (proven by the fprop kernel above).
struct WgTap { int dxA, dyA, dxB, dyB; };
__device__ __forceinline__ WgTap wg_tap_pair(int mt) {
  // mt 0..2: (dx0,dx1) @ dy=mt ; mt 3: (dx2@dy0, dx2@dy1) ; mt 4: (dx2@dy2, pad)
  if (mt < 3) return WgTap{0, mt, 1, mt};
  if (mt == 3) return WgTap{2, 0, 2, 1};
  return WgTap{2, 2, 2, 2};
}

CUTE_DEVICE uint64_t gmma_desc_sw64_mn(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  uint64_t d = 0;
  d |= uint64_t((addr & 0x3FFFFu) >> 4);
  d |= uint64_t((lbo >> 4) & 0x3FFFu) << 16;
  d |= uint64_t((sbo >> 4) & 0x3FFFu) << 32;
  d |= kGmmaSw64;
  return d;
}

template <int STAGES, bool IS8, int OCC, class TmaA, class TmaZ>
__global__ void __launch_bounds__(128, OCC)
gconv_wgrad_wgmma_device(CUTE_GRID_CONSTANT TmaA const tmaA,
                         CUTE_GRID_CONSTANT TmaZ const tmaZ,
                         float* __restrict__ ws,
                         int N, int H, int W, int C,
                         long items_per_slab, int tpi, int tpr, int peers)
{
  constexpr int TW_ = 8;
  using TC = TileC<TW_>;
  constexpr int PITCH = TC::PITCH, IMG_EL = TC::IMG_EL, IMGE = TC::IMGE;
  constexpr int TILE_EL = TW_ * 32 * 16;      // 4096 elems (both paths)
  constexpr int DY = IS8 ? 640 : PITCH;       // tap dy stride (elements)
  constexpr uint32_t SBO_A = uint32_t(PITCH) * 2;   // k-row group = image row
  constexpr uint32_t SBO_B = 512;                   // 8 x-pixels x 64 B
  constexpr int MT = 5;

  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<WgSmem<STAGES, TILE_EL, IMGE>*>(smem_raw);

  const int S    = C / 32;
  const int slab = blockIdx.x % S;
  const int peer = blockIdx.x / S;
  const int c0   = slab * 32;
  const int tid  = threadIdx.x;
  const int warp = tid / 32, lane = tid & 31;

  if (tid == 0) {
    CUTE_UNROLL
    for (int s = 0; s < STAGES; ++s) {
      cute::initialize_barrier(ss.full[s], 1);
      cute::initialize_barrier(ss.empty[s], 128);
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

  using Mma = cute::SM90::GMMA::MMA_64x32x16_F32BF16BF16_SS<
      cute::GMMA::Major::MN, cute::GMMA::Major::MN>;
  float acc[MT][16];
  CUTE_UNROLL
  for (int mt = 0; mt < MT; ++mt)
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) acc[mt][i] = 0.f;

  // ws slot viewed [co][k] flat: element (m=k, n=co) at n*288 + m.
  float* wsp = ws + int64_t(blockIdx.x) * 288 * 32;
  auto writeback = [&] {
    const int q = lane & 3, r8 = lane >> 2;
    CUTE_UNROLL
    for (int mt = 0; mt < MT; ++mt) {
      const WgTap tp = wg_tap_pair(mt);
      CUTE_UNROLL
      for (int rp = 0; rp < 2; ++rp) {
        const int mrow = 16 * warp + r8 + 8 * rp;     // 0..63 within the tile
        const int blk = mrow >> 5, ci = mrow & 31;
        if (mt == 4 && blk == 1) continue;             // padding block
        const int tap = blk ? (tp.dxB + 3 * tp.dyB) : (tp.dxA + 3 * tp.dyA);
        const int k = ci + 32 * tap;
        CUTE_UNROLL
        for (int jn = 0; jn < 4; ++jn) {
          const int co = 8 * jn + 2 * q;
          wsp[(co) * 288 + k]     = acc[mt][4 * jn + 2 * rp + 0];
          wsp[(co + 1) * 288 + k] = acc[mt][4 * jn + 2 * rp + 1];
        }
      }
    }
  };

  if (it0 >= items_per_slab) {   // idle peer still owns a workspace slot
    if (jmax <= 0) { writeback(); return; }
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

  const uint32_t a_base = cast_smem_ptr_to_uint(ss.A);
  const uint32_t z_base = cast_smem_ptr_to_uint(ss.Z);
  CUTE_UNROLL
  for (int mt = 0; mt < MT; ++mt)
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) cute::warpgroup_fence_operand(acc[mt][i]);

  for (long j = 0; j < jmax; ++j) {
    int s = int(j % STAGES);
    cute::wait_barrier(ss.full[s], ph_full[s]);
    ph_full[s] ^= 1;

    const uint32_t a_st = a_base + uint32_t(s * IMGE) * 2;
    const uint32_t z_st = z_base + uint32_t(s * TILE_EL) * 2;
    cute::warpgroup_arrive();
    CUTE_UNROLL
    for (int kb = 0; kb < 8; ++kb) {            // 16 pixels = 2 image rows
      const uint64_t dB = gmma_desc_sw64_mn(z_st + uint32_t(kb) * 1024, 16, SBO_B);
      const uint32_t a_k = uint32_t(kb * 2 * PITCH) * 2;   // 2 halo rows per k-block
      CUTE_UNROLL
      for (int mt = 0; mt < MT; ++mt) {
        const WgTap tp = wg_tap_pair(mt);
        const uint32_t offA = uint32_t((tp.dyA * DY + tp.dxA * 32) * 2);
        const uint32_t offB = uint32_t((tp.dyB * DY + tp.dxB * 32) * 2);
        const uint32_t lbo = (mt == 4) ? 64u : (offB - offA);
        const uint64_t dA = gmma_desc_sw64_mn(a_st + a_k + offA, lbo, SBO_A);
        Mma::fma(dA, dB,
                 acc[mt][0],  acc[mt][1],  acc[mt][2],  acc[mt][3],
                 acc[mt][4],  acc[mt][5],  acc[mt][6],  acc[mt][7],
                 acc[mt][8],  acc[mt][9],  acc[mt][10], acc[mt][11],
                 acc[mt][12], acc[mt][13], acc[mt][14], acc[mt][15],
                 cute::GMMA::ScaleOut::One);
      }
    }
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();

    // consumer release (async-proxy reads complete after wait_group 0)
    mbar_arrive(ss.empty[s]);
    if (tid == 0 && j + STAGES < jmax) {
      cute::wait_barrier(ss.empty[s], ph_empty[s]);
      ph_empty[s] ^= 1;
      tma_issue(j + STAGES);
    }
  }
  CUTE_UNROLL
  for (int mt = 0; mt < MT; ++mt)
    CUTE_UNROLL
    for (int i = 0; i < 16; ++i) cute::warpgroup_fence_operand(acc[mt][i]);
  writeback();   // one fp32 partial per CTA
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

// Per-device opt-in shared memory limit (bytes per block). Hopper: 227 KB.
int device_smem_optin() {
  static int lim[64] = {};
  int dev = 0; cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  if (lim[dev] == 0)
    cudaDeviceGetAttribute(&lim[dev], cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  return lim[dev];
}

// Real occupancy of one compiled kernel on the active device (registers +
// smem + threads of THIS binary), memoized per (kernel, device). This is what
// sizes the persistent grid; the OCC template column is only the compiler's
// register-budget hint.
template <class Kern>
int kernel_occupancy(Kern kern, int threads, size_t smem) {
  struct Entry { const void* k; int dev; int occ; };
  static Entry ring[128];
  static int fill = 0;
  static std::mutex mu;
  int dev = 0; cudaGetDevice(&dev);
  const void* kp = reinterpret_cast<const void*>(kern);
  std::lock_guard<std::mutex> lk(mu);
  for (int i = 0; i < fill; ++i)
    if (ring[i].k == kp && ring[i].dev == dev) return ring[i].occ;
  int occ = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, threads, smem);
  if (occ < 1) occ = 1;
  if (fill < 128) ring[fill++] = Entry{kp, dev, occ};
  return occ;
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

// The geometry rule of one tile width (grouped_conv.in_scope states the same rule for the whole package):
// C % 128 == 0 (slabs of GS groups always divide 128 / 32 = 4 groups) and either the generic tile grid
// (H % 16 == 0 && W % TW == 0) or the 8x8 image-pair path (TW == 8, N even).
template <int TW_>
bool geometry_ok(int N, int C, int H, int W) {
  if (N < 1 || C < 1 || H < 1 || W < 1 || C % 128) return false;
  const bool gen = (H % 16 == 0) && (W % TW_ == 0);
  const bool is8 = (TW_ == 8) && (H == 8) && (W == 8) && (N % 2 == 0);
  return gen || is8;
}

// One gconv configuration: GS groups per slab (one warpgroup each), STAGES-deep TMA ring, TW-wide tile, OCC =
// the __launch_bounds__ min-blocks hint.  Every configuration is a WGMMA (KIND 1) configuration of the archived
// table; the mma.sync / cp.async / PIPE variants are not instantiated.
template <int GS, int STAGES, int TW_, int OCC_>
struct Cfg {
  static constexpr int WARPS = GS * 4;
  static constexpr bool PIPE = false;
  static constexpr size_t smem_bytes() { return sizeof(GwSmem<GS, STAGES, TileC<TW_>::IMGE>); }
  static constexpr int occ() { return OCC_; }
  static bool can(int N, int C, int H, int W) {
    if (!geometry_ok<TW_>(N, C, H, W)) return false;
    return smem_bytes() <= size_t(device_smem_optin());
  }

  template <bool IS8, int EPI, int STATS, class TmaT>
  static auto kernel_ptr() {
    return &gconv_wgmma_device<GS, STAGES, TW_, EPI, IS8, occ(), PIPE, STATS, TmaT>;
  }

  // Persistent-grid geometry for one kernel instance (peers = concurrent
  // CTAs per slab from the compiled kernel's real occupancy).
  template <class Kern>
  static void geometry(Kern kern, int N, int C, int H, int W, bool is8,
                       int& S, long& items, int& tpi, int& tpr, long& peers) {
    S = C / (GS * 32);
    tpr = W / TW_; tpi = (H / TH) * tpr;
    items = is8 ? long(N) / 2 : long(N) * tpi;
    long maxcta = long(device_sms()) *
                  kernel_occupancy(kern, WARPS * 32, smem_bytes());
    peers = maxcta / S;
    if (peers < 1) peers = 1;
    if (peers > items) peers = items;
  }

  template <bool IS8, int EPI, int STATS = 0>
  static int launch(const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    const float* noise, float* stats_ws,
                    int N, int C, int H, int W, cudaStream_t stream,
                    long* peers_out = nullptr) {
    auto make = [&] {
      if constexpr (IS8) return make_conv_tma8((TypeAB const*)x, N, W, C);
      else               return make_conv_tma<TW_>((TypeAB const*)x, N, H, W, C);
    };
    using TmaT = decltype(make());
    TmaT tma = tma_cached<TmaT>(x, N, H, W, C, make);
    auto* kern = kernel_ptr<IS8, EPI, STATS, TmaT>();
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

    int S, tpi, tpr; long items, peers;
    geometry(kern, N, C, H, W, IS8, S, items, tpi, tpr, peers);
    if (peers_out) *peers_out = peers;
    dim3 grid(unsigned(S * peers)), block(WARPS * 32);
    kern<<<grid, block, smem_bytes(), stream>>>(
        tma, (TypeAB const*)wpk, (TypeAB*)y,
        (TypeAB const*)slope, alpha, noise, stats_ws,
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
        return launch<true, EPI>(x, wpk, y, slope, alpha, nullptr, nullptr, N, C, H, W, st);
      else return (int)cudaErrorInvalidValue;   // can() rejects this shape
    }
    return launch<false, EPI>(x, wpk, y, slope, alpha, nullptr, nullptr, N, C, H, W, st);
  }

  // Number of peers the stats launch will use (workspace = peers * 4 * 2 * C).
  template <bool IS8, int STATS>
  static long stats_peers(int N, int C, int H, int W) {
    using TmaT = std::conditional_t<IS8,
        decltype(make_conv_tma8((TypeAB const*)nullptr, 2, 8, 128)),
        decltype(make_conv_tma<TW_>((TypeAB const*)nullptr, 1, 16, TW_, 128))>;
    auto* kern = kernel_ptr<IS8, 2, STATS, TmaT>();
    static std::once_flag attr_once[64];
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    std::call_once(attr_once[dev], [&] {
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)smem_bytes());
    });
    int S, tpi, tpr; long items, peers;
    geometry(kern, N, C, H, W, IS8, S, items, tpi, tpr, peers);
    return peers;
  }
  static long slope_stats_ws_elems(int N, int C, int H, int W, int mode) {
    const bool is8 = (H == 8 && W == 8);
    long peers;
    if (is8) {
      if constexpr (TW_ == 8)
        peers = (mode >= 2) ? stats_peers<true, 2>(N, C, H, W) : stats_peers<true, 1>(N, C, H, W);
      else return -1;   // can() rejects 8x8 on TW=16 configs
    } else {
      peers = (mode >= 2) ? stats_peers<false, 2>(N, C, H, W) : stats_peers<false, 1>(N, C, H, W);
    }
    return peers * 4 * 2 * long(C);   // (peer, warp) slots x {db, ds} x C
  }

  // dgrad-slope with fused db (mode 1) / db + ds (mode 2) partials, then the
  // finalizer. ws must hold slope_stats_ws_elems() floats.
  static int run_slope_stats(const void* x, const void* wpk, void* y,
                             const void* slope, float alpha,
                             const float* noise, float* ws,
                             float* db, float* ds, int mode,
                             int N, int C, int H, int W, void* stream) {
    auto st = (cudaStream_t)stream;
    const bool is8 = (H == 8 && W == 8);
    long peers = 0; int rc;
    {
      const long ws_elems = slope_stats_ws_elems(N, C, H, W, mode);
      if (ws_elems <= 0) return (int)cudaErrorInvalidValue;
      cudaError_t me = cudaMemsetAsync(ws, 0, size_t(ws_elems) * sizeof(float), st);
      if (me != cudaSuccess) return (int)me;
    }
    if (mode >= 2) {
      if (is8) { if constexpr (TW_ == 8) rc = launch<true, 2, 2>(x, wpk, y, slope, alpha, noise, ws, N, C, H, W, st, &peers);
                 else return (int)cudaErrorInvalidValue; }
      else rc = launch<false, 2, 2>(x, wpk, y, slope, alpha, noise, ws, N, C, H, W, st, &peers);
    } else {
      if (is8) { if constexpr (TW_ == 8) rc = launch<true, 2, 1>(x, wpk, y, slope, alpha, nullptr, ws, N, C, H, W, st, &peers);
                 else return (int)cudaErrorInvalidValue; }
      else rc = launch<false, 2, 1>(x, wpk, y, slope, alpha, nullptr, ws, N, C, H, W, st, &peers);
    }
    if (rc != 0) return rc;
    const int tb = 256, gb = (C + tb - 1) / tb;
    gconv_stats_finalize<<<gb, tb, 0, st>>>(ws, db, mode >= 2 ? ds : nullptr, C, int(peers) * 4);
    return (int)cudaGetLastError();
  }

  static int run_act(const void* x, const void* wpk, void* y, float alpha,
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
// One wgrad configuration: the WGMMA split-K kernel (one warpgroup per CTA) with a STAGES-deep TMA ring; OCC = the
// __launch_bounds__ min-blocks hint.  The mma.sync (wg_w6_*) configurations of the archived table are not
// instantiated.
template <int STAGES, int OCC_>
struct WgCfg {
  static constexpr int WARPS = 4;
  static constexpr int TILE_EL = 8 * 32 * 16;
  static constexpr size_t smem_bytes() {
    return sizeof(WgSmem<STAGES, TILE_EL, TileC<8>::IMGE>);
  }
  static constexpr int occ() { return OCC_; }
  static bool can(int N, int C, int H, int W) {
    if (!geometry_ok<8>(N, C, H, W)) return false;
    return smem_bytes() <= size_t(device_smem_optin());
  }
  // Real occupancy of the (IS8-specialized) wgrad kernel; queried through
  // the same template the launch uses so geom() and ws_elems() agree. The
  // descriptor TYPES are taken by decltype (unevaluated) -- no descriptor is
  // encoded here.
  template <bool IS8>
  static int occupancy() {
    using TmaA = std::conditional_t<IS8,
        decltype(make_conv_tma8((TypeAB const*)nullptr, 2, 8, 128)),
        decltype(make_conv_tma<8>((TypeAB const*)nullptr, 1, 16, 8, 128))>;
    using TmaZ = std::conditional_t<IS8,
        decltype(make_tile_tma8((TypeAB const*)nullptr, 2, 8, 128)),
        decltype(make_tile_tma<8>((TypeAB const*)nullptr, 1, 16, 8, 128))>;
    auto* kern = kernel_ptr<IS8, TmaA, TmaZ>();
    static std::once_flag attr_once[64];
    int dev = 0; cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    std::call_once(attr_once[dev], [&] {
      cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)smem_bytes());
    });
    return kernel_occupancy(kern, WARPS * 32, smem_bytes());
  }
  template <bool IS8, class TmaA, class TmaZ>
  static auto kernel_ptr() {
    return &gconv_wgrad_wgmma_device<STAGES, IS8, OCC_, TmaA, TmaZ>;
  }
  static void geom(int N, int C, int H, int W, bool is8,
                   int& S, long& items, int& tpi, int& tpr, int& peers) {
    S = C / 32;
    tpr = W / 8; tpi = (H / TH) * tpr;
    items = is8 ? long(N) / 2 : long(N) * tpi;
    long maxcta = long(device_sms()) * (is8 ? occupancy<true>() : occupancy<false>());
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
    auto* kern = kernel_ptr<IS8, TmaA, TmaZ>();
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

// The wgrad configurations the rule grouped_wgrad.wgrad_config can name (archived table columns WARPS 4, KIND 1).
// Columns: STAGES, OCC hint.
#define GCONV_WG_CFGS(X) \
  X(wgw_s2,    2, 2) \
  X(wgw_s3_o3, 3, 3)

#define X_WGENTRY(nm, st, oc) \
  WgEntry{#nm, &WgCfg<st, oc>::can, &WgCfg<st, oc>::ws_elems, &WgCfg<st, oc>::run},
static const WgEntry kWgEntries[] = { GCONV_WG_CFGS(X_WGENTRY) };
#undef X_WGENTRY

using ActFn = int (*)(const void*, const void*, void*, float,
                      int, int, int, int, void*);
using SlopeFn = int (*)(const void*, const void*, void*, const void*, float,
                        int, int, int, int, void*);
using StatsFn = int (*)(const void*, const void*, void*, const void*, float,
                        const float*, float*, float*, float*, int,
                        int, int, int, int, void*);
struct Entry {
  const char* name;
  long smem;
  bool (*can)(int, int, int, int);
  ActFn run_act;
  SlopeFn run_slope;
  long (*stats_ws)(int, int, int, int, int);
  StatsFn run_slope_stats;
};

// The gconv configurations the rules of grouped_conv.py can name (archived table columns: WARPS = 4 * GS,
// PAD 296, USE_TMA true, KIND 1).  Columns: GS, STAGES, TW, OCC hint.
#define GCONV_CFGS(X) \
  X(gw_g1w4_s2,      1, 2, 8,  2) \
  X(gw_g1w4_s3,      1, 3, 8,  2) \
  X(gw_g2w8_s2,      2, 2, 8,  2) \
  X(gw_g4w16_s2,     4, 2, 8,  1) \
  X(gw_tw16_g1w4_s2, 1, 2, 16, 2) \
  X(gw_tw16_g2w8_s2, 2, 2, 16, 1)

#define X_ENTRY(nm, gs, st, tw_, oc) \
  Entry{#nm, (long)Cfg<gs, st, tw_, oc>::smem_bytes(), \
        &Cfg<gs, st, tw_, oc>::can, \
        &Cfg<gs, st, tw_, oc>::run_act, \
        &Cfg<gs, st, tw_, oc>::run_slope, \
        &Cfg<gs, st, tw_, oc>::slope_stats_ws_elems, \
        &Cfg<gs, st, tw_, oc>::run_slope_stats},
static const Entry kEntries[] = { GCONV_CFGS(X_ENTRY) };
#undef X_ENTRY

}  // namespace

// -----------------------------------------------------------------------------
// C ABI (consumed by grouped_conv_binding.cpp)
// -----------------------------------------------------------------------------
extern "C" {
int gconv_count() { return (int)(sizeof(kEntries) / sizeof(kEntries[0])); }
const char* gconv_name(int i) { return kEntries[i].name; }
long gconv_smem(int i) { return kEntries[i].smem; }
int gconv_can(int i, int N, int C, int H, int W) {
  return kEntries[i].can(N, C, H, W) ? 1 : 0;
}
int gconv_run_act(int i, const void* x, const void* wpk, void* y, float alpha,
                  int N, int C, int H, int W, void* stream) {
  return kEntries[i].run_act(x, wpk, y, alpha, N, C, H, W, stream);
}
int gconv_run_slope(int i, const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    int N, int C, int H, int W, void* stream) {
  return kEntries[i].run_slope(x, wpk, y, slope, alpha, N, C, H, W, stream);
}
// db/ds statistics fused into the dgrad-slope epilogue. mode 1 = db, 2 = db+ds.
long gconv_slope_stats_ws_elems(int i, int N, int C, int H, int W, int mode) {
  return kEntries[i].stats_ws(N, C, H, W, mode);
}
int gconv_run_slope_stats(int i, const void* x, const void* wpk, void* y,
                          const void* slope, float alpha, const void* noise,
                          void* ws, void* db, void* ds, int mode,
                          int N, int C, int H, int W, void* stream) {
  return kEntries[i].run_slope_stats(x, wpk, y, slope, alpha, (const float*)noise,
                                     (float*)ws, (float*)db, (float*)ds, mode,
                                     N, C, H, W, stream);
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
