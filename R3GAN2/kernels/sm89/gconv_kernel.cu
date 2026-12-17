// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// gconv_kernel.cu — the sm8x (cc 8.0 / 8.6 / 8.9) grouped 3x3 convolution (gconv32) and its weight gradient.
// ONE source for the sm89 (Ada), sm86 (GA102) and sm80 (GA100) packages; each package builds it for its own
// target with its own resource macros (GC_SMEM_SM_KB / GC_SMEM_BLOCK_KB / GC_MAX_THREADS_SM, below).
//
// Port of the sm120 kernel (itself the sm100 design on mma.sync + ldmatrix) to the Ampere-class ISA: NO TMA, NO
// mbarrier (both are sm90+; CUTLASS's mbarrier wrappers compile to a trap below sm90).  Every loader is the
// cp.async-zfill loader: all threads cooperate, one 16-B chunk per (pixel, channel-half), src_size=0 zero-fill
// implements pad=1; the pipeline is cp.async.wait_group + __syncthreads (no proxy fences needed: cp.async writes
// are generic-proxy like the ldmatrix reads).  The wgrad kernel uses the same loader for both operands.
//
// Contract (strict): x/wpk/y/slope bf16 NHWC, C % 128 == 0, H % 16 == 0 && W % TW == 0 or the 8x8
// pair path (N even); TWO fused epilogues -- EPI 1 (lrelu, the activation route) and EPI 2 (the sign-bit slope
// multiply, the dgrad-slope / conv-slope routes); wpk [C, 288] with k = ci + 32*kx + 96*ky, dgrad = the same
// kernel on the rot180 transposed pack.  fp32 accumulate; y is rounded ONCE at the store.  The plain fprop entry
// (EPI 0) and the sign-bitmap emission of the activation route were retired (no production caller):
// the extension instantiates the two epilogues and the wgrad configurations and nothing else.
//
// Per-target facts: L40S (sm_89) 142 SMs, 99 KB opt-in smem per block, 1536 thr/SM, 96 MB L2, ~864 GB/s GDDR6;
// RTX A6000 (sm_86) 84 SMs, 99 KB, 1536 thr/SM, 6 MB L2, 768 GB/s; A100 (sm_80, BUILT BLIND) 108 SMs, 163 KB,
// 2048 thr/SM, 40 MB L2, HBM.  The configurations whose shared storage exceeds the 99 KB GA10x class are
// instantiated only for targets whose per-block limit admits them (GC_SMEM_BLOCK_KB > 99 guards below).

#include <cstdint>
#include <mutex>

#include <cutlass/bfloat16.h>

#include <cute/tensor.hpp>

using namespace cute;
using TypeAB = cutlass::bfloat16_t;

// -----------------------------------------------------------------------------
// Tile geometry
// -----------------------------------------------------------------------------
static constexpr int TH = 16;                     // tile height (fixed)
static constexpr int HALO_H = TH + 2;             // 18 halo rows
static constexpr int IMG_EL8 = 2 * 10 * 10 * 32;  // 8x8 pair-image slot (elems)

// The cp.async loaders precompute the SWIZZLED stage-0 smem address of every
// chunk once and add a linear byte offset per stage/tile.  Swizzle<2,4,3> acts
// on absolute smem address bits [4,9), so that linear offset commutes with the
// swizzle only when every slot is a multiple of the 512-B swizzle period; every
// slot is therefore padded to it (TW=8: 6400 elems already is; TW=16: 10368 ->
// 10496).  Unpadded, the odd stages of the TW=16 GS=1 configs (slot 20736 B,
// bit 8 set) wrote each chunk 16 B away from where ldmatrix read it — the
// gc_tw16_g1w8_* wrong-output fault found 2026-09-15 (every STAGES-th image).
static constexpr int SWZ_PERIOD_EL = 512 / int(sizeof(TypeAB));   // 256 elems
CUTE_HOST_DEVICE constexpr int pad_to_swizzle_period(int el) {
  return (el + SWZ_PERIOD_EL - 1) / SWZ_PERIOD_EL * SWZ_PERIOD_EL;
}

// TW is the tile-width axis: TW=8 -> M=128; TW=16 -> M=256
// with lower halo re-read amplification but 1 CTA/SM.
template <int TW_>
struct TileC {
  static constexpr int TW     = TW_;
  static constexpr int HALO_W = TW_ + 2;
  static constexpr int PITCH  = HALO_W * 32;      // elems per halo row
  static constexpr int IMG_EL = HALO_H * PITCH;   // per group per stage
  static constexpr int IMGE   =                   // A slot (8x8-pair capable)
      pad_to_swizzle_period((TW_ == 8 && IMG_EL8 > IMG_EL) ? IMG_EL8 : IMG_EL);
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

// -----------------------------------------------------------------------------
// Shared storage + device helpers
// -----------------------------------------------------------------------------
template <int GS, int STAGES, int PAD, int IMGE>
struct GcSmem {
  alignas(1024) TypeAB A[STAGES * GS * IMGE];   // halo-image pipeline
  alignas(1024) TypeAB W[GS * 32 * PAD];        // weights, resident per slab
};

// Per-SM resource limits of the TARGET arch (set by build_ext.py per build):
//   GA10x / AD10x (sm_86, sm_89): 100 KB smem/SM, 99 KB/block, 1536 threads/SM
//   GA100 (sm_80):                164 KB smem/SM, 163 KB/block, 2048 threads/SM
// They feed occ() -> __launch_bounds__ (register budget!) and can(), so a wrong
// value is a silent spill or a false "cannot run".
#ifndef GC_SMEM_SM_KB
#define GC_SMEM_SM_KB 100
#endif
#ifndef GC_SMEM_BLOCK_KB
#define GC_SMEM_BLOCK_KB 99
#endif
#ifndef GC_MAX_THREADS_SM
#define GC_MAX_THREADS_SM 1536
#endif

// GC_CPASYNC: 0 = cp.async.ca (cache in L1 too; the sm120 form), 1 = cp.async.cg
// (16-B only, bypasses L1: the halo is consumed from smem and never re-read through
// L1), 2 = .cg with the .L2::128B prefetch-size qualifier (fetch the whole 128-B
// line: the two 64-B halves of a pixel's line belong to the two groups of a slab).
#ifndef GC_CPASYNC
#define GC_CPASYNC 0
#endif
CUTE_DEVICE void cp_async_zfill16(uint32_t smem_byte, void const* gmem, bool valid) {
  int src_size = valid ? 16 : 0;   // src_size 0 => zero-fill: this IS pad=1
#if GC_CPASYNC == 2
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
               :: "r"(smem_byte), "l"(gmem), "r"(src_size));
#elif GC_CPASYNC == 1
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_byte), "l"(gmem), "r"(src_size));
#else
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(smem_byte), "l"(gmem), "r"(src_size));
#endif
}
CUTE_DEVICE void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

// Same copy with an L2 evict-first policy (PTX createpolicy + .L2::cache_hint, sm80+)
// for operands read exactly once (the wgrad dz2 tile): on a 6 MB L2 they would
// otherwise displace the halo lines the next tile re-reads.  GC_Z_EVICT_FIRST=0 disables.
#ifndef GC_Z_EVICT_FIRST
#define GC_Z_EVICT_FIRST 0
#endif
CUTE_DEVICE void cp_async_zfill16_stream(uint32_t smem_byte, void const* gmem, bool valid) {
#if GC_Z_EVICT_FIRST
  int src_size = valid ? 16 : 0;
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
               :: "r"(smem_byte), "l"(gmem), "r"(src_size), "l"(pol));
#else
  cp_async_zfill16(smem_byte, gmem, valid);
#endif
}

// In-quad 4x4 word transpose (ported from sm90): lane q of a quad holds words
// w[nt] = channels (8nt+2q, 8nt+2q+1) of one output row (the mma.sync C
// fragment for four n8 tiles); after the transpose lane q holds channels
// 8q..8q+7 contiguous -> ONE 16-B store per lane per row instead of four 4-B
// stores scattered over 64 B (partial-sector streaming stores cost +15% DRAM
// write traffic on L40S).  quad_rotl is a register rotation by a lane-uniform
// (per quad) amount, done with selects so no local memory is touched.
CUTE_DEVICE void quad_rotl(uint32_t (&w)[4], int r) {
  uint32_t t[4];
  CUTE_UNROLL
  for (int k = 0; k < 4; ++k) {
    int src = (k + r) & 3;
    t[k] = (src == 0) ? w[0] : (src == 1) ? w[1] : (src == 2) ? w[2] : w[3];
  }
  w[0] = t[0]; w[1] = t[1]; w[2] = t[2]; w[3] = t[3];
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

// -----------------------------------------------------------------------------
// Device kernel
// -----------------------------------------------------------------------------
// cp.async-zfill loader only (sm80+ ISA).
template <int GS, int WARPS, int STAGES, int PAD, int TW_,
          int EPI, bool IS8, int OCC>
__global__ void __launch_bounds__(WARPS * 32, OCC)
gconv_device(TypeAB const* __restrict__ wpk,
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
  static_assert((size_t(GS) * IMGE * sizeof(TypeAB)) % 512 == 0,
                "stage slot must be a multiple of the swizzle period (loader adds a linear stage offset)");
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

  // ---- weights: cooperative gmem -> padded smem rows, once per CTA ----
  {
    constexpr int CH = 36;   // 36 x 16B chunks per 288-elem row
    const uint4* src = reinterpret_cast<const uint4*>(wpk + int64_t(c0) * 288);
    for (int i = tid; i < GS * 32 * CH; i += WARPS * 32) {
      int r = i / CH, v = i % CH;
      reinterpret_cast<uint4*>(ss.W + r * PAD)[v] = src[int64_t(r) * CH + v];
    }
  }
  __syncthreads();   // weights visible

  // Item order: each peer owns a CONTIGUOUS run of tiles (adjacent columns, then
  // the next tile row of the same image), so the halo rows/columns shared with the
  // previous tile are true L2 hits.  Interleaving peers over consecutive tiles (the
  // sm120 order) makes neighbouring CTAs miss L2 on the same halo lines at the
  // same time (measured: DRAM reads 1.27x of x at r16, 1.42x at r32 on L40S).
  const long chunk = (items_per_slab + peers - 1) / peers;
  const long it_begin = long(peer) * chunk;
  long jmax = items_per_slab - it_begin;
  if (jmax > chunk) jmax = chunk;
  if (jmax <= 0) return;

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

  // cp.async loader (portable): all threads cooperate, one 16B chunk per
  // (pixel, c-half); predicated zero-fill implements the padding. Dest
  // addresses resolve through the same swizzled layout ldmatrix reads.
  // Loader tables, computed ONCE per CTA: each thread owns chunks
  // i = tid + k*WARPS*32 of the (group, image, halo pixel, c-half) space; the
  // smem destination (stage 0), the gmem offset relative to the tile origin, and
  // the halo coordinates are tile-invariant.  Per tile only the origin, the
  // bounds mask and the stage byte offset change (was ~30 int ops per chunk of
  // div/mod by 10 / 18; the loader issue path showed as lg/mio throttle).
  constexpr int HH = IS8 ? 10 : HALO_H;
  constexpr int WWp = IS8 ? 10 : TC::HALO_W;
  constexpr int NIMG = IS8 ? 2 : 1;
  constexpr int CHUNKS = NIMG * HH * WWp * 4;          // per group
  constexpr int TOTAL = GS * CHUNKS;
  constexpr int NCH = (TOTAL + WARPS * 32 - 1) / (WARPS * 32);
  constexpr uint32_t STAGE_BYTES = uint32_t(GS) * IMGE * sizeof(TypeAB);
  const int64_t sW = int64_t(C), sH = int64_t(W) * C, sN = int64_t(H) * W * C;
  uint32_t ld_dst[NCH];   // smem byte address for stage 0
  int32_t  ld_off[NCH];   // gmem element offset from the tile origin (n, r0, cl0, c0)
  uint32_t ld_hw[NCH];    // h_ | w_ << 8 | valid << 16 | line-leader << 17
  CUTE_UNROLL
  for (int k = 0; k < NCH; ++k) {
    const int i = tid + k * WARPS * 32;
    const bool valid = i < TOTAL;
    const int ii = valid ? i : 0;
    const int gg = ii / CHUNKS, rr = ii % CHUNKS;
    const int c8 = rr & 3;
    const int px = rr >> 2;
    const int w_ = px % WWp;
    const int h_ = (px / WWp) % HH;
    const int im = px / (WWp * HH);
    TypeAB* sbase = ss.A + gg * IMGE + (IS8 ? im * 320 : 0);
    if constexpr (IS8) {
      Tensor sImg = make_tensor(make_smem_ptr(sbase), make_img8_tma_layout());
      ld_dst[k] = cast_smem_ptr_to_uint(&sImg(c8 * 8, w_, h_));
    } else {
      Tensor sImg = make_tensor(make_smem_ptr(sbase), make_img_tma_layout<TW_>());
      ld_dst[k] = cast_smem_ptr_to_uint(&sImg(c8 * 8, w_, h_));
    }
    ld_off[k] = int32_t(int64_t(im) * sN + int64_t(h_ - 1) * sH + int64_t(w_ - 1) * sW
                        + gg * 32 + c8 * 8);
    ld_hw[k] = uint32_t(h_) | (uint32_t(w_) << 8) | (uint32_t(valid) << 16)
             | (uint32_t(c8 == 0 && gg == 0) << 17);
  }

  auto cpa_issue = [&](long j) {
    const int s = int(j % STAGES);
    int n, r0, cl0; item_coords(it_begin + j, n, r0, cl0);
    const int64_t base = int64_t(n) * sN + int64_t(r0) * sH + int64_t(cl0) * sW + c0;
    const uint32_t sadd = uint32_t(s) * STAGE_BYTES;
    CUTE_UNROLL
    for (int k = 0; k < NCH; ++k) {
      const uint32_t hw = ld_hw[k];
      if (k == NCH - 1 && !(hw & (1u << 16))) continue;   // only the last entry can be short
      const int gh = r0 - 1 + int(hw & 0xff);
      const int gw = cl0 - 1 + int((hw >> 8) & 0xff);
      const bool ok = (gw >= 0) & (gw < W) & (gh >= 0) & (gh < H);
      const TypeAB* src = ok ? xin + base + ld_off[k] : xin;   // dummy when zero-filling
      cp_async_zfill16(ld_dst[k] + sadd, src, ok);
    }
    cp_async_commit();
  };

  // L2 prefetch of a future tile's halo lines (one per pixel: the line-leader
  // chunks), GC_PF_AHEAD tiles ahead of the cp.async issue.
  auto l2_prefetch = [&](long j) {
    if (j >= jmax) return;
    int n, r0, cl0; item_coords(it_begin + j, n, r0, cl0);
    const int64_t base = int64_t(n) * sN + int64_t(r0) * sH + int64_t(cl0) * sW + c0;
    CUTE_UNROLL
    for (int k = 0; k < NCH; ++k) {
      const uint32_t hw = ld_hw[k];
      if (!(hw & (1u << 17)) || !(hw & (1u << 16))) continue;
      const int gh = r0 - 1 + int(hw & 0xff);
      const int gw = cl0 - 1 + int((hw >> 8) & 0xff);
      if ((gw >= 0) & (gw < W) & (gh >= 0) & (gh < H))
        asm volatile("prefetch.global.L2 [%0];" :: "l"(xin + base + ld_off[k]));
    }
  };

  // ---- prologue ----
  // cp.async group counts must stay aligned even when jmax < STAGES, so
  // short prologues commit EMPTY groups (complete immediately).
  for (long j = 0; j < STAGES; ++j) {
    if (j < jmax) cpa_issue(j); else cp_async_commit();
  }
#ifndef GC_PF_AHEAD
#define GC_PF_AHEAD 1
#endif
  for (long j = STAGES; j < STAGES + GC_PF_AHEAD; ++j) l2_prefetch(j);

  // ---- main loop ----
  for (long j = 0; j < jmax; ++j) {
    int s = int(j % STAGES);
    int n, r0, cl0; item_coords(it_begin + j, n, r0, cl0);
    int64_t base_el = ((int64_t(n) * H + r0) * W + cl0) * C + c0;

    cp_async_wait<STAGES - 1>();
    __syncthreads();

    // FSLP: issue this tile's slope-row loads (one 16-B chunk per lane per output
    // row) BEFORE the K-loop so their DRAM latency overlaps the 18 k-steps; on a
    // 6 MB-L2 84-SM part (A6000) the epilogue-issued loads were the top stall
    // (long_scoreboard, DRAM 65%).  GC_SLOPE_HOIST=0 restores the epilogue loads.
#ifndef GC_SLOPE_HOIST
#define GC_SLOPE_HOIST 1
#endif
    const int q = threadIdx.x & 3;
    constexpr int MT_ = decltype(size<1>(acc))::value;
    [[maybe_unused]] uint4 sv_pre[MT_][2];
    if constexpr (EPI == 2 && GC_SLOPE_HOIST) {
      auto tCgS = thr_mma.partition_C(mk_gD(const_cast<TypeAB*>(slope) + g * 32));
      tCgS.data() = tCgS.data() + base_el;
      Tensor gS32 = recast<uint32_t>(tCgS);
      CUTE_UNROLL
      for (int m = 0; m < size<1>(acc); ++m) {
        CUTE_UNROLL
        for (int rp = 0; rp < 2; ++rp) {
          const char* srow = reinterpret_cast<const char*>(&gS32(make_coord(make_coord(0, rp), m, q))) - 4 * q;
          sv_pre[m][rp] = *reinterpret_cast<const uint4*>(srow);
        }
      }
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

    // Stage consumed: every thread's ldmatrix reads are done after this
    // barrier, then the stage is refilled (cp.async = generic proxy, no fence).
    __syncthreads();
    if (j + STAGES < jmax) cpa_issue(j + STAGES);
    else cp_async_commit();   // keep group counts aligned
    l2_prefetch(j + STAGES + GC_PF_AHEAD);

    // ---- epilogue (overlaps the just-issued next-stage load) ----
    {
      auto tCgD = tCgD_proto;
      tCgD.data() = tCgD_proto.data() + base_el;

      // 32-bit views of the output fragment addresses: word (v=(0,rp), m, nt) is
      // channel 8nt+2q of row (m, rp); channel 8q of that row is 4q bytes below
      // its nt=q word.
      Tensor gD32 = recast<uint32_t>(tCgD);
      if constexpr (EPI == 2) {   // FSLP: alpha where slope_src sign bit set
        auto tCgS = thr_mma.partition_C(
            mk_gD(const_cast<TypeAB*>(slope) + g * 32));
        tCgS.data() = tCgS.data() + base_el;
        Tensor gS32 = recast<uint32_t>(tCgS);
        CUTE_UNROLL
        for (int m = 0; m < size<1>(acc); ++m) {
          CUTE_UNROLL
          for (int rp = 0; rp < 2; ++rp) {
            uint4 sv;
            if constexpr (GC_SLOPE_HOIST) {
              sv = sv_pre[m][rp];
            } else {
              const char* srow = reinterpret_cast<const char*>(&gS32(make_coord(make_coord(0, rp), m, q))) - 4 * q;
              sv = *reinterpret_cast<const uint4*>(srow);        // channels 8q..8q+7
            }
            uint32_t sg[4] = {sv.x, sv.y, sv.z, sv.w};
            quad_transpose4(sg, threadIdx.x & 31);                    // -> fragment layout
            CUTE_UNROLL
            for (int nt = 0; nt < size<2>(acc); ++nt) {
              acc(make_coord(make_coord(0, rp), m, nt)) *= (sg[nt] & 0x8000u) ? alpha : 1.0f;
              acc(make_coord(make_coord(1, rp), m, nt)) *= (sg[nt] & 0x80000000u) ? alpha : 1.0f;
            }
          }
        }
      }

      Tensor rD = make_tensor<TypeAB>(shape(acc));
      CUTE_UNROLL
      for (int i = 0; i < size(acc); ++i) {
        float v = acc(i);
        if constexpr (EPI == 1) v = fmaxf(v, alpha * v);  // predicate-free lrelu
        rD(i) = TypeAB(v);
      }

      // Streaming 16-B stores: each row's 32 channels leave the quad as four
      // full 16-B chunks (one per lane) after the in-quad transpose.
      Tensor rD32 = recast<uint32_t>(rD);
      CUTE_UNROLL
      for (int m = 0; m < size<1>(acc); ++m) {
        CUTE_UNROLL
        for (int rp = 0; rp < 2; ++rp) {
          uint32_t w[4];
          CUTE_UNROLL
          for (int nt = 0; nt < 4; ++nt) w[nt] = rD32(make_coord(make_coord(0, rp), m, nt));
          quad_transpose4(w, threadIdx.x & 31);
          char* drow = reinterpret_cast<char*>(&gD32(make_coord(make_coord(0, rp), m, q))) - 4 * q;
#ifdef GC_STORE_CS
          asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};\n"
                       :: "l"(drow), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
#else
          asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};\n"
                       :: "l"(drow), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]) : "memory");
#endif
        }
      }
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

template <int STAGES, int TILE_EL_, int IMGE_>
struct WgSmem {
  alignas(1024) TypeAB A[STAGES * IMGE_];     // a1 halo pipeline (one group)
  alignas(1024) TypeAB Z[STAGES * TILE_EL_];  // dz2 tile pipeline
};

// One CTA = (group slab, peer); accumulates its tile subset into registers
// and writes one 288x32 fp32 partial to ws[blockIdx.x].
template <int WARPS, int STAGES, int TW_, bool IS8, int OCC>
__global__ void __launch_bounds__(WARPS * 32, OCC)
gconv_wgrad_device(TypeAB const* __restrict__ a1,    // halo source (fprop input)
                   TypeAB const* __restrict__ dz2,   // output cotangent tile source
                   float* __restrict__ ws,
                   int N, int H, int W, int C,
                   long items_per_slab, int tpi, int tpr, int peers)
{
  static_assert(TW_ == 8, "wgrad ships the TW=8 tile only");
  using TC = TileC<TW_>;
  constexpr int PITCH = TC::PITCH, IMG_EL = TC::IMG_EL, IMGE = TC::IMGE;
  constexpr int TILE_EL = TW_ * 32 * 16;      // 4096 elems (both paths)
  static_assert((size_t(IMGE) * sizeof(TypeAB)) % 512 == 0 && (size_t(TILE_EL) * sizeof(TypeAB)) % 512 == 0,
                "stage slots must be multiples of the swizzle period (loader adds a linear stage offset)");
  constexpr int DY = IS8 ? 640 : PITCH;

  extern __shared__ char smem_raw[];
  auto& ss = *reinterpret_cast<WgSmem<STAGES, TILE_EL, IMGE>*>(smem_raw);

  const int S    = C / 32;                    // one group per CTA
  const int slab = blockIdx.x % S;
  const int peer = blockIdx.x / S;
  const int c0   = slab * 32;
  const int tid  = threadIdx.x;

  const long chunk = (items_per_slab + peers - 1) / peers;   // contiguous runs (see fprop)
  const long it_begin = long(peer) * chunk;
  long jmax = items_per_slab - it_begin;
  if (jmax > chunk) jmax = chunk;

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

  if (jmax <= 0) { copy(acc, tCgW); return; }   // idle peer still owns a workspace slot

  // cp.async loaders (both operands, all threads cooperate, 16-B chunks), with
  // per-thread chunk tables hoisted out of the tile loop (see the fprop kernel).
  // A = a1 halo image with zero-fill padding (one group); Z = the dz2 output
  // tile (always in-bounds).
  const int64_t sW = int64_t(C), sH = int64_t(W) * C, sN = int64_t(H) * W * C;
  constexpr int HH = IS8 ? 10 : HALO_H;
  constexpr int WWp = IS8 ? 10 : TC::HALO_W;
  constexpr int NIMG = IS8 ? 2 : 1;
  constexpr int CHUNKS_A = NIMG * HH * WWp * 4;
  constexpr int NCH_A = (CHUNKS_A + WARPS * 32 - 1) / (WARPS * 32);
  constexpr int ZH = IS8 ? 8 : 16;
  constexpr int ZW = IS8 ? 8 : TW_;
  constexpr int CHUNKS_Z = NIMG * ZH * ZW * 4;
  constexpr int NCH_Z = (CHUNKS_Z + WARPS * 32 - 1) / (WARPS * 32);
  constexpr uint32_t A_STAGE_BYTES = uint32_t(IMGE) * sizeof(TypeAB);
  constexpr uint32_t Z_STAGE_BYTES = uint32_t(TILE_EL) * sizeof(TypeAB);
  uint32_t la_dst[NCH_A]; int32_t la_off[NCH_A]; uint32_t la_hw[NCH_A];
  uint32_t lz_dst[NCH_Z]; int32_t lz_off[NCH_Z]; uint32_t lz_ok[NCH_Z];
  CUTE_UNROLL
  for (int k = 0; k < NCH_A; ++k) {
    const int i = tid + k * WARPS * 32;
    const bool valid = i < CHUNKS_A;
    const int ii = valid ? i : 0;
    const int c8 = ii & 3, px = ii >> 2;
    const int w_ = px % WWp, h_ = (px / WWp) % HH, im = px / (WWp * HH);
    TypeAB* sbase = ss.A + (IS8 ? im * 320 : 0);
    if constexpr (IS8) {
      Tensor sImg = make_tensor(make_smem_ptr(sbase), make_img8_tma_layout());
      la_dst[k] = cast_smem_ptr_to_uint(&sImg(c8 * 8, w_, h_));
    } else {
      Tensor sImg = make_tensor(make_smem_ptr(sbase), make_img_tma_layout<TW_>());
      la_dst[k] = cast_smem_ptr_to_uint(&sImg(c8 * 8, w_, h_));
    }
    la_off[k] = int32_t(int64_t(im) * sN + int64_t(h_ - 1) * sH + int64_t(w_ - 1) * sW + c8 * 8);
    la_hw[k] = uint32_t(h_) | (uint32_t(w_) << 8) | (uint32_t(valid) << 16);
  }
  CUTE_UNROLL
  for (int k = 0; k < NCH_Z; ++k) {
    const int i = tid + k * WARPS * 32;
    const bool valid = i < CHUNKS_Z;
    const int ii = valid ? i : 0;
    const int c8 = ii & 3, px = ii >> 2;
    const int w_ = px % ZW, h_ = (px / ZW) % ZH, im = px / (ZW * ZH);
    TypeAB* zbase = ss.Z + (IS8 ? im * 256 : 0);
    if constexpr (IS8) {
      Tensor sZt = make_tensor(make_smem_ptr(zbase), make_tile8_tma_layout());
      lz_dst[k] = cast_smem_ptr_to_uint(&sZt(c8 * 8, w_, h_));
    } else {
      Tensor sZt = make_tensor(make_smem_ptr(zbase), make_tile_tma_layout<TW_>());
      lz_dst[k] = cast_smem_ptr_to_uint(&sZt(c8 * 8, w_, h_));
    }
    lz_off[k] = int32_t(int64_t(im) * sN + int64_t(h_) * sH + int64_t(w_) * sW + c8 * 8);
    lz_ok[k] = uint32_t(valid);
  }

  auto cpa_issue = [&](long j) {
    const int s = int(j % STAGES);
    int n, r0, cl0; item_coords(it_begin + j, n, r0, cl0);
    const int64_t base = int64_t(n) * sN + int64_t(r0) * sH + int64_t(cl0) * sW + c0;
    const uint32_t sa = uint32_t(s) * A_STAGE_BYTES, sz = uint32_t(s) * Z_STAGE_BYTES;
    CUTE_UNROLL
    for (int k = 0; k < NCH_A; ++k) {
      const uint32_t hw = la_hw[k];
      if (k == NCH_A - 1 && !(hw & (1u << 16))) continue;
      const int gh = r0 - 1 + int(hw & 0xff);
      const int gw = cl0 - 1 + int((hw >> 8) & 0xff);
      const bool ok = (gw >= 0) & (gw < W) & (gh >= 0) & (gh < H);
      const TypeAB* src = ok ? a1 + base + la_off[k] : a1;
      cp_async_zfill16(la_dst[k] + sa, src, ok);
    }
    CUTE_UNROLL
    for (int k = 0; k < NCH_Z; ++k) {
      if (k == NCH_Z - 1 && !lz_ok[k]) continue;
      cp_async_zfill16_stream(lz_dst[k] + sz, dz2 + base + lz_off[k], true);
    }
    cp_async_commit();
  };

  for (long j = 0; j < STAGES; ++j) {
    if (j < jmax) cpa_issue(j); else cp_async_commit();
  }

  for (long j = 0; j < jmax; ++j) {
    int s = int(j % STAGES);
    cp_async_wait<STAGES - 1>();
    __syncthreads();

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

    // consumer release: all ldmatrix reads done, refill the stage
    __syncthreads();
    if (j + STAGES < jmax) cpa_issue(j + STAGES);
    else cp_async_commit();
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

template <int GS, int WARPS, int STAGES, int PAD, int TW_ = 8>
struct Cfg {
  static constexpr size_t smem_bytes() {
    return sizeof(GcSmem<GS, STAGES, PAD, TileC<TW_>::IMGE>);
  }
  // cc 8.9: 100 KB smem/SM, 1536 threads/SM; occupancy clamped to 2 CTAs
  // (as measured on sm120; re-validated on L40S by the winner sweep).
  static constexpr int occ() {
    int by_smem = int((GC_SMEM_SM_KB * 1024) / smem_bytes());
    int by_thr  = GC_MAX_THREADS_SM / (WARPS * 32);
    int o = by_smem < by_thr ? by_smem : by_thr;
    return o < 1 ? 1 : (o > 2 ? 2 : o);
  }
  static bool can(int N, int C, int H, int W) {
    if (C % 128 || smem_bytes() > GC_SMEM_BLOCK_KB * 1024) return false;
    bool gen = (H % 16 == 0) && (W % TW_ == 0);
    bool is8 = (TW_ == 8) && (H == 8) && (W == 8) && (N % 2 == 0);
    return gen || is8;
  }

  template <bool IS8, int EPI>
  static int launch(const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    int N, int C, int H, int W, cudaStream_t stream) {
    auto* kern = gconv_device<GS, WARPS, STAGES, PAD, TW_, EPI, IS8, occ()>;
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

    kern<<<grid, block, smem_bytes(), stream>>>(
        (TypeAB const*)wpk, (TypeAB*)y, (TypeAB const*)x,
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
    int by_smem = int((GC_SMEM_SM_KB * 1024) / smem_bytes());
    int by_thr  = GC_MAX_THREADS_SM / (WARPS * 32);
    int o = by_smem < by_thr ? by_smem : by_thr;
    return o < 1 ? 1 : (o > 2 ? 2 : o);
  }
  static bool can(int N, int C, int H, int W) {
    if (C % 128 || smem_bytes() > GC_SMEM_BLOCK_KB * 1024) return false;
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
    auto* kern = gconv_wgrad_device<WARPS, STAGES, 8, IS8, occ()>;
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
        (TypeAB const*)a1, (TypeAB const*)dz2, ws, N, H, W, C, items, tpi, tpr, peers);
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

// Production configurations; research recipes supply their own table before including this file.
#ifndef GCONV_WG_CFGS
#if R3GAN2_SM8X_TARGET == 80
#define GCONV_WG_CFGS(X) \
  X(wg_w6_s4, 6, 4)
#elif R3GAN2_SM8X_TARGET == 86
#define GCONV_WG_CFGS(X) \
  X(wg_w6_s3, 6, 3) \
  X(wg_w6_s4, 6, 4)
#elif R3GAN2_SM8X_TARGET == 89
#define GCONV_WG_CFGS(X) \
  X(wg_w6_s2, 6, 2) \
  X(wg_w6_s4, 6, 4)
#else
#error "R3GAN2_SM8X_TARGET must select 80, 86 or 89"
#endif
#endif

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

// Production configurations; research recipes supply their own table before including this file.
#ifndef GCONV_CFGS
#if R3GAN2_SM8X_TARGET == 80
#define GCONV_CFGS(X) \
  X(gc_g2w8_s2,       2, 8, 2, 296, 8)
#elif R3GAN2_SM8X_TARGET == 86
#define GCONV_CFGS(X) \
  X(gc_g2w8_s2,       2, 8, 2, 296, 8)
#elif R3GAN2_SM8X_TARGET == 89
#define GCONV_CFGS(X) \
  X(gc_g1w4_s2,       1, 4, 2, 296, 8) \
  X(gc_g1w4_s3,       1, 4, 3, 296, 8) \
  X(gc_g2w8_s2,       2, 8, 2, 296, 8)
#else
#error "R3GAN2_SM8X_TARGET must select 80, 86 or 89"
#endif
#endif

#define X_ENTRY(nm, gs, wp, st, pad, tw_) \
  Entry{#nm, (long)Cfg<gs, wp, st, pad, tw_>::smem_bytes(), \
        &Cfg<gs, wp, st, pad, tw_>::can, \
        &Cfg<gs, wp, st, pad, tw_>::run_act, \
        &Cfg<gs, wp, st, pad, tw_>::run_slope},
static const Entry kEntries[] = { GCONV_CFGS(X_ENTRY) };
#undef X_ENTRY

}  // namespace

// -----------------------------------------------------------------------------
// C ABI (consumed by gconv_binding.cpp): the configuration table (names / smem / can), the two epilogue routes
// and the wgrad table.  Every entry returns 0 or a cudaError_t; nothing prints.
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
