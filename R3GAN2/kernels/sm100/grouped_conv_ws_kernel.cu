// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_ws_kernel.cu -- the dense weight-stationary grouped 3x3 conv of the sm100 fused block (L2), the
// "WS64" kernel: tcgen05.mma.ws M32 N256 K16 (dense, bf16 in, fp32 accumulate, ONE bf16 rounding at the store),
// group PAIR per CTA on 64-channel SW128 halo panels, the B collector reused across the three dx taps by the
// zero-column-mask shift, dy by the descriptor row offset, 14-row x 16-column strips, A (the packed weights)
// read from shared memory through a K-major descriptor, eight TMEM accumulator sets, warp-uniform MMA issue with
// a single elected lane, table-free static-chunk epilogue drained by tcgen05.ld.16x256b.x8, TMA stores released
// on read completion.  Serves every admissible geometry with W % 16 == 0 (grouped_conv.py: the 16x8-tile kernel
// keeps W % 16 != 0, the image-pair kernel keeps 8x8); bitwise-identical outputs to those kernels.
//
// Three epilogues: MODE 0 = lrelu (fprop_act); MODE 1 = the activation-slope multiply from the slope source
// panel loaded in place of the output stage (fprop_slope without a sign mask); MODE 3 = the slope multiply from
// the L1 GEMM's sign sidecar ([C/64][pixel][2 x uint32]: word g, nibble 2 (b & 3) + (b >> 2) = the sign bits of
// channels 64 cbi + 32 g + 8 j + b, j = 0..3 -- gemm_forward's SignSidecarStore), a 1.8 KB TMA box per item
// instead of the 28 KB source panel (fprop_slope with sign_mask).
// MODE 2 (the forward-emitted lane-layout sidecar) and the sidecar emission of MODE 0 are compiled but not
// reachable through the binding.
//
// The WS64_* switches below are tuning knobs; their defaults are the certified configuration (bitwise vs the
// 16x8-tile kernel at 16x16 / 32x32 act, dgrad-slope and conv-slope; e2e parity with the paired 2:4 route).  Every
// other value is uncertified.  Diagnostic switches (WS64_NO*, WS64_DIAG_*, WS64_FREERUN, WS64_TIMING) change
// numerics or timing only and are never set in production.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/cluster_launch.hpp>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <mutex>
#include <algorithm>
#include <climits>

#ifndef WS64_AR
#define WS64_AR 3            // forward halo stages
#endif
#ifndef WS64_NOUT
#define WS64_NOUT 2          // forward output stages
#endif
#ifndef WS64_READREL
#define WS64_READREL 2       // 2: one store in flight, release the previous stage on its read completion; 1: read 0; 0: full completion
#endif
#ifndef WS64_PREFETCH
#define WS64_PREFETCH 1
#endif
#ifndef WS64_SLOPE_ROWS
#define WS64_SLOPE_ROWS 13   // slope strip rows: 13 (3 halo stages) or 14 (2 halo stages)
#endif
#ifndef WS64_FROWS
#define WS64_FROWS 14        // forward strip rows (14: 224 / 256 positions useful; 13: 208 / 256 but 3 + 3 stages fit)
#endif
#ifndef WS64_ALIAS
#define WS64_ALIAS 0         // forward: alias the last output stage onto the weight staging buffer (dead after the TMEM park)
#endif
#ifndef WS64_SPLIT
#define WS64_SPLIT 0         // >0: cap every TMA load / store box at WS64_SPLIT rows
#endif
#ifndef WS64_LOCKSTEP
#define WS64_LOCKSTEP 1      // 1: grid = pairs x K, the 16 channel-pair CTAs of a spatial region run in lockstep; 0: contiguous ranges
#endif
#ifndef WS64_INTERLEAVE
#define WS64_INTERLEAVE 2    // 0: group after group; 2: dy-block level (bitwise); 4: switch every two MMAs (bitwise)
#endif
#ifndef WS64_SMEMA
#define WS64_SMEMA 1         // 1: A (weights) read from shared memory through a K-major descriptor, no TMEM parks -> up to 8 accumulator sets
#endif
#ifndef WS64_SETS
#define WS64_SETS (WS64_SMEMA ? 8 : 3)   // accumulator sets rotating over (item, group) units
#endif
#ifndef WS64_LOADERGATE
#define WS64_LOADERGATE 1    // 1: the loader waits for the item's accumulator sets before loading its stage, so the issuer waits on `loaded` only (needs SETS >= 6)
#endif
static_assert(!WS64_LOADERGATE || WS64_SETS >= 6, "the loader gate needs >= 3 items of accumulator slack");
#ifndef WS64_TWOCHAIN
#define WS64_TWOCHAIN 0      // >0: each strip = two N128 half-chains (positions 0-127 / 128-255) alternating per instruction (72 MMAs/item).
                             // 1: buffers (kh, h) = 2 kh + h, K order (dy, dx, kh) per chain (bitwise); 2: buffers 2 h + kh (the interleaved
                             // kernel's assignment), same order; 3: two live buffers (b_h), K order (dy, kh, dx) per chain (reassociated);
                             // 4: as 1 but every chain in its own 64-column set (4 sets per item; needs WS64_SMEMA=1, SETS 8);
                             // 5: no alternation: chain 0's 6 MMAs of the (dy, g) block, then chain 1's (buffers 2 h + kh, 2 live);
                             // 6: as 1 with chain 1 issued before chain 0 in every pair
#endif
#ifndef WS64_IDMASK
#define WS64_IDMASK 0        // 1: input sign sidecar from two identity-weight MMAs per group (center tap, k = 0/1 into a spare set) instead of ldmatrix; needs WS64_SMEMA=1, SETS 8
#endif
#define UNITS_PER_ITEM ((WS64_TWOCHAIN == 4 || WS64_IDMASK) ? 4 : 2)   // accumulator sets consumed per item
static_assert(!WS64_IDMASK || (WS64_SMEMA && WS64_SETS >= 8 && WS64_INTERLEAVE == 2 && !WS64_TWOCHAIN && !WS64_LOADERGATE), "IDMASK needs A from shared memory, 8 sets, interleave mode 2; the issuer gates all four sets itself (no loader gate: it would wait for the previous item)");
constexpr int IDW_EL = 2 * 512;   // identity A blocks: 2 K-halves x (2 sub-blocks x 32 rows x 8 elements)
static_assert(WS64_TWOCHAIN != 4 || (WS64_SMEMA && WS64_SETS >= 8), "TWOCHAIN 4 needs A from shared memory and 8 sets");
#ifndef WS64_TIMING
#define WS64_TIMING 0
#endif
#ifndef WS64_STATICEPI
#define WS64_STATICEPI 1
#endif
#ifndef WS64_LDX
#define WS64_LDX 8
#endif
#ifndef WS64_EPI2Q
#define WS64_EPI2Q 0
#endif
#ifndef WS64_L2PF
#define WS64_L2PF 0
#endif
#ifndef WS64_HINT
#define WS64_HINT 0          // bit 0: stores evict_first; bit 1: loads evict_last; bit 2: loads evict_first
#endif
#ifndef WS64_EARLYCOMMIT
#define WS64_EARLYCOMMIT 0   // interleave modes 2 / 4: commit group 0's result right after its last MMA so the epilogue drains it under group 1's tail
#endif
#ifndef WS64_SLACK
#define WS64_SLACK 1         // keep the 2 KB slack buffer (0 frees it: FROWS=13 AR=4 NOUT=2 then fits)
#endif
#ifndef WS64_DIAG_N
#define WS64_DIAG_N 0        // timing only: override the MMA N in the instruction descriptor (128: half the work per instruction)
#endif
#ifndef WS64_FREERUN
#define WS64_FREERUN 0       // timing only: issuer never waits on acc_free; epilogue and store warps do nothing (pure MMA stream floor)
#endif
#ifndef WS64_XFAST
#define WS64_XFAST 1         // item order within a pair: 1 = x tile fastest (the two 16-wide columns of a strip row back to back: x-halo re-reads hit L2); 0 = row tile fastest
#endif
#ifndef WS64_STG
#define WS64_STG 0           // 1: the epilogue warps write the output stage to global memory with st.global (no TMA store)
#endif
#ifndef WS64_INEXTRACT
#define WS64_INEXTRACT 2     // input sidecar extraction (measured best = 2): 2 = warps 2 (group 0, with the TMA store) and 3 (group 1); 4 = warp 3 (combos 0..SPLIT-1) + store warp (the rest, one item behind); 3 = warp 3 alone; 1 = epilogue warps at iteration start; 0 = epilogue warps after the pack
#endif
#ifndef WS64_INSPLIT
#define WS64_INSPLIT 5       // INEXTRACT 4: number of the 8 (group, quadrant) combos warp 3 takes
#endif
#ifndef WS64_DIAG_NOLDM
#define WS64_DIAG_NOLDM 0    // timing only: the input-sidecar extractor skips its ldmatrix reads (register garbage)
#endif
#ifndef WS64_DIAG_G0ONLY
#define WS64_DIAG_G0ONLY 0   // two-chain diag: skip group 1's MMAs
#endif
#ifndef WS64_DIAG_SWAPSETS
#define WS64_DIAG_SWAPSETS 0 // two-chain diag: group 0 accumulates into set1, group 1 into set0 (epilogue swapped too)
#endif
#ifndef WS64_DIAG_GORDER
#define WS64_DIAG_GORDER 0   // two-chain diag: issue group 1's MMAs before group 0's in every dy block
#endif
#ifndef WS64_L2PROMO_LD
#define WS64_L2PROMO_LD 128  // TMA L2 promotion of the input map: 0 (none) / 64 / 128 / 256 bytes
#endif
#ifndef WS64_L2PROMO_ST
#define WS64_L2PROMO_ST 128  // TMA L2 promotion of the output map
#endif
#ifndef WS64_CLUSTER
#define WS64_CLUSTER 0       // >0: thread-block cluster of this many consecutive CTAs (the channel pairs of one spatial region under LOCKSTEP);
                             // the loaders (and the store warps, WS64_CLUSTER_ST) synchronise across the cluster before every issue -> DRAM page locality
#endif
#ifndef WS64_CLUSTER_ST
#define WS64_CLUSTER_ST 1    // with WS64_CLUSTER: also synchronise the TMA store issue across the cluster
#endif
#ifndef WS64_TESTWAIT
#define WS64_TESTWAIT 1      // 1: the issuer probes `loaded` with mbarrier.test_wait first and only blocks when it is not complete
#endif
static_assert(WS64_CLUSTER == 0 || (WS64_LOCKSTEP && (WS64_CLUSTER == 2 || WS64_CLUSTER == 4 || WS64_CLUSTER == 8 || WS64_CLUSTER == 16)), "WS64_CLUSTER needs the lockstep mapping and a size in {2,4,8,16}");
#ifndef WS64_GRIDK
#define WS64_GRIDK 0         // >0: LOCKSTEP regions per channel pair (grid = 16 x K), overriding the SM-count default
#endif
#ifndef WS64_GRIDDIV
#define WS64_GRIDDIV 1       // timing only: launch 1 / GRIDDIV of the CTAs (per-SM vs aggregate limits)
#endif
#ifndef WS64_NOMMA
#define WS64_NOMMA 0
#endif
#ifndef WS64_NOEPI
#define WS64_NOEPI 0
#endif
#ifndef WS64_EPI_NOLD
#define WS64_EPI_NOLD 0
#endif
#ifndef WS64_EPI_NOPACK
#define WS64_EPI_NOPACK 0
#endif
#ifndef WS64_NOSTORE
#define WS64_NOSTORE 0
#endif
#ifndef WS64_NOLOAD
#define WS64_NOLOAD 0
#endif
#ifndef WS64_DISCARD
#define WS64_DISCARD 0       // no collector reuse: every MMA reads B from shared memory (results unchanged)
#endif
static_assert(WS64_LDX == 1 || WS64_LDX == 2 || WS64_LDX == 4 || WS64_LDX == 8, "WS64_LDX in {1,2,4,8}");

namespace sm100_packed_gconv32_ws {
using namespace cute;
using BF = cutlass::bfloat16_t;
constexpr int PW = 18, TW = 16, NPOS = 256, QW = NPOS / 4;   // QW = positions per lane quadrant
constexpr int WBLK = 36;
constexpr int SETS = WS64_SETS;               // M32 N256 accumulator sets (64 TMEM columns each)
constexpr int AW = 64 * SETS;                 // A parks: 2 x 144 columns after the accumulators (SETS <= 3)
constexpr int ACOLS = 512;
constexpr int NTHREADS = WS64_EPI2Q ? 384 : 256;
constexpr int NEPIQ = WS64_EPI2Q ? 2 : 1;     // epilogue quads
static_assert(AW + (WS64_SMEMA ? 0 : 288) <= ACOLS, "accumulator sets + two weight parks must fit 512 TMEM columns");

#if WS64_TIMING
__device__ unsigned long long g_tstat[32];
// counter indices
enum { T_LD_WAITDONE = 0, T_LD_TOTAL = 1, T_LD_ISSUE = 2, T_LD_WAITACC = 3, T_IS_WAITLOADED = 4, T_IS_WAITACC = 5, T_IS_PARK = 6, T_IS_TOTAL = 7,
       T_ST_WAITFULL = 10, T_ST_WAITREAD = 11, T_ST_TOTAL = 12, T_ST_ISSUE = 13, T_EP_WAITRESULT = 14, T_EP_LD = 15, T_EP_WAITFREE = 16,
       T_EP_PACK = 17, T_EP_TOTAL = 18, T_EP_EXTRACT = 19, T_KERNEL = 20, T_ITEMS = 21, T_CTAS = 22, T_EPWARPS = 23 };
#define TW_DECL long long tw[8] = {0, 0, 0, 0, 0, 0, 0, 0}
#define TW_BEGIN const long long _tb = clock64();
#define TW_END(k) tw[k] += clock64() - _tb;
#define TW_FLUSH(base, n) { for (int _k = 0; _k < (n); ++_k) atomicAdd(&g_tstat[(base) + _k], (unsigned long long)tw[_k]); }
#else
#define TW_DECL
#define TW_BEGIN
#define TW_END(k)
#define TW_FLUSH(base, n)
#endif

__device__ uint64_t desc_noswz(uint32_t base, uint32_t lbo, uint32_t sbo) {
  return ((uint64_t(base) >> 4) & 0x3fffu) | ((uint64_t(lbo >> 4) & 0x3fffu) << 16)
       | ((uint64_t(sbo >> 4) & 0x3fffu) << 32) | (1ull << 46);
}
__device__ uint64_t desc_sw128(uint32_t addr) {
  return ((uint64_t(addr) >> 4) & 0x3fffu) | (1ull << 16) | (uint64_t(1024 >> 4) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ uint32_t tm(uint32_t base, int col, int lane) { return ((base + col) & 65535u) | (uint32_t(lane) << 16); }

struct MapPack { CUtensorMap map[16]; };
// MODE 0: forward (lrelu), optionally emitting sign-mask sidecars of its input (from the halo stage) and output;
// MODE 1: slope from the source panel (masks loaded in place of the output stage, output written in place);
// MODE 2: slope from a sidecar (2 KB of sign bits per item), forward geometry with separate output stages.
constexpr int MASK_BYTES = 2048;   // per item: [group 2][quadrant 4][lane 32] x 8 B, bit 2 (4 c + j) + e = sign of that lane's element
// Strip position of lane row jj in chunk c of TMEM lane quadrant q.  One N256 chain: quadrant q holds positions
// 64 q .. 64 q + 63 in columns 0..63 of the set.  Two N128 chains: chain h's D occupies set columns 32 h .. 32 h + 31,
// quadrant q holds its positions 128 h + 32 q .. + 31; chunk c < 4 belongs to chain 0, c >= 4 to chain 1.
__device__ __forceinline__ int chunk_pos(int q, int c, int jj) {
#if WS64_TWOCHAIN
  return (c < 4) ? (32 * q + 8 * c + jj) : (128 + 32 * q + 8 * (c - 4) + jj);
#else
  return QW * q + 8 * c + jj;
#endif
}
template <int MODE> struct Geo {
  static constexpr bool SLOPE = MODE >= 1, INPLACE = MODE == 1, SIDE = MODE >= 2;   // SIDE: slope bits from a sidecar (2: lane layout, 3: GEMM pixel layout)
  static constexpr int ROWS = INPLACE ? WS64_SLOPE_ROWS : WS64_FROWS;   // strip rows per item
  static constexpr int PROWS = ROWS + 2;
  static constexpr int PANEL_LOAD_EL = PROWS * PW * 64;
  static constexpr int PANEL_EL = ((PANEL_LOAD_EL + 511) / 512) * 512;
  static constexpr int OUT_EL = ROWS * TW * 64;
  static constexpr int AR = INPLACE ? (WS64_SLOPE_ROWS >= 14 ? 2 : 3) : WS64_AR;   // halo stages
  static constexpr int NO = INPLACE ? AR : WS64_NOUT;            // output stages (in-place slope: on the mask stages)
  static constexpr int NOX = (!SLOPE && WS64_ALIAS) ? NO - 1 : NO;   // explicit output buffers (the last one may alias `weights`)
  static constexpr int NM = SIDE ? AR : 1;                       // sidecar mask stages
  static_assert(SLOPE || !WS64_ALIAS || 2 * WBLK * 256 >= OUT_EL, "aliased output stage must fit the weight buffer");
  static_assert(PW * ROWS <= NPOS, "strip must fit the MMA N");
};
template <int MODE> struct alignas(1024) Storage {
  using G = Geo<MODE>;
  alignas(1024) uint16_t weights[2 * WBLK * 256 + (WS64_IDMASK ? IDW_EL : 0)];   // packed weights (+ the identity blocks)
  alignas(1024) uint16_t stage[G::AR][G::PANEL_EL];
  alignas(1024) uint16_t outm[G::NOX][G::OUT_EL];                        // forward / sidecar slope: output stages; in-place slope: mask stages
  alignas(1024) uint8_t mstage[G::NM][MASK_BYTES];                        // sidecar mask stages (MODE 2)
  alignas(1024) uint16_t junk[4 * 256];
  alignas(1024) uint16_t slack[WS64_SLACK ? 1024 : 8];
  alignas(16) uint64_t loaded[G::AR], done[G::AR], out_full[G::NO], out_free[G::NO], result[SETS], acc_free[SETS];
  alignas(16) uint64_t weight_ready, park_done, park_quiesce;
  alignas(16) uint64_t lsync, ssync;                                       // WS64_CLUSTER: cluster-wide load / store issue barriers
  alignas(16) uint32_t base;
};
static_assert(sizeof(Storage<0>) <= 232448, "forward storage exceeds 227 KB");
static_assert(sizeof(Storage<1>) <= 232448, "slope storage exceeds 227 KB");
static_assert(sizeof(Storage<2>) <= 232448, "sidecar slope storage exceeds 227 KB");
static_assert(sizeof(Storage<3>) <= 232448, "GEMM-sidecar slope storage exceeds 227 KB");

template <int MODE>
__device__ __forceinline__ uint16_t* out_stage(Storage<MODE>& s, int os) {
  if constexpr (!Geo<MODE>::SLOPE && WS64_ALIAS) return os == Geo<MODE>::NO - 1 ? s.weights : s.outm[os];
  else return s.outm[os];
}

// Epilogue chunk table per lane quadrant (WS64_STATICEPI == 0 path): <= 8 chunks of 8 strip positions [cs, cs+8)
// with valid range [clo, chi); loads stay inside the quadrant's QW columns.
struct Chunks { int cs[8], clo[8], chi[8]; };
__constant__ int g_chunks[2][4][3][8];   // [slope][quadrant][cs / clo / chi][k]
template <int Q, int ROWS>
__host__ __device__ constexpr Chunks make_chunks() {
  Chunks t{};
  int nc = 0;
  for (int r = (QW * Q) / PW; r < ROWS && PW * r < QW * Q + QW; ++r) {
    int a = PW * r > QW * Q ? PW * r : QW * Q;
    int b = PW * r + TW < QW * Q + QW ? PW * r + TW : QW * Q + QW;
    if (b <= a) continue;
    if (b - a <= 8) { t.cs[nc] = a < QW * Q + QW - 8 ? a : QW * Q + QW - 8; t.clo[nc] = a; t.chi[nc] = b; ++nc; }
    else { t.cs[nc] = a; t.clo[nc] = a; t.chi[nc] = a + 8; ++nc; t.cs[nc] = b - 8; t.clo[nc] = a + 8; t.chi[nc] = b; ++nc; }
  }
  for (int k = nc; k < 8; ++k) { t.cs[k] = QW * Q; t.clo[k] = 0; t.chi[k] = 0; }
  return t;
}
template <int ROWS> static void fill_chunk_tables(int slope) {
  int h[4][3][8];
  const Chunks t[4] = {make_chunks<0, ROWS>(), make_chunks<1, ROWS>(), make_chunks<2, ROWS>(), make_chunks<3, ROWS>()};
  for (int q = 0; q < 4; ++q) for (int k = 0; k < 8; ++k) { h[q][0][k] = t[q].cs[k]; h[q][1][k] = t[q].clo[k]; h[q][2][k] = t[q].chi[k]; }
  cudaMemcpyToSymbol(g_chunks, h, sizeof(h), size_t(slope) * sizeof(h));
}
#if WS64_SMEMA
using AOp = uint64_t;        // A: shared-memory matrix descriptor
#define A_FMT "%1"
#define A_CON "l"
#else
using AOp = uint32_t;        // A: TMEM address
#define A_FMT "[%1]"
#define A_CON "r"
#endif
template <int BUF, int USE>
__device__ void mma(uint32_t d, AOp a, uint64_t b, uint32_t id, uint32_t sc, uint64_t zcm) {
#if WS64_DISCARD
#define DO_MMA(BUF, OP) asm volatile("{.reg .pred p;setp.ne.b32 p,%4,0;tcgen05.mma.ws.cta_group::1.kind::f16 [%0]," A_FMT ",%2,%3,p,%5;}" \
    :: "r"(d), A_CON(a), "l"(b), "r"(id), "r"(sc), "l"(zcm) : "memory")
#else
#define DO_MMA(BUF, OP) asm volatile("{.reg .pred p;setp.ne.b32 p,%4,0;tcgen05.mma.ws.cta_group::1.kind::f16.collector::" BUF "::" OP " [%0]," A_FMT ",%2,%3,p,%5;}" \
    :: "r"(d), A_CON(a), "l"(b), "r"(id), "r"(sc), "l"(zcm) : "memory")
#endif
  if constexpr (BUF == 0) { if constexpr (USE == 0) DO_MMA("b0", "fill"); else if constexpr (USE == 2) DO_MMA("b0", "lastuse"); else DO_MMA("b0", "use"); }
  else if constexpr (BUF == 1) { if constexpr (USE == 0) DO_MMA("b1", "fill"); else if constexpr (USE == 2) DO_MMA("b1", "lastuse"); else DO_MMA("b1", "use"); }
  else if constexpr (BUF == 2) { if constexpr (USE == 0) DO_MMA("b2", "fill"); else if constexpr (USE == 2) DO_MMA("b2", "lastuse"); else DO_MMA("b2", "use"); }
  else { if constexpr (USE == 0) DO_MMA("b3", "fill"); else if constexpr (USE == 2) DO_MMA("b3", "lastuse"); else DO_MMA("b3", "use"); }
#undef DO_MMA
}
// TMEM loads, 16x256b shape: repetition i (8 columns) lands in registers 4i .. 4i+3 with the x1 fragment layout
template <int X> __device__ __forceinline__ void ldx(uint32_t addr, uint32_t* r);
template <> __device__ __forceinline__ void ldx<1>(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x1.b32 {%0,%1,%2,%3},[%4];"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr) : "memory");
}
template <> __device__ __forceinline__ void ldx<2>(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x2.b32 {%0,%1,%2,%3,%4,%5,%6,%7},[%8];"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]) : "r"(addr) : "memory");
}
template <> __device__ __forceinline__ void ldx<4>(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x4.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
      "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]) : "r"(addr) : "memory");
}
template <> __device__ __forceinline__ void ldx<8>(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.16x256b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},[%32];"
    : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
      "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
      "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
      "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31]) : "r"(addr) : "memory");
}
// Sign bits of four bf16x2 registers (j = 0..3, elements e = 0 (low) / 1 (high)) as one byte, bit 2 j + e: the high
// bytes of each half gathered by two byte permutes, then the four bit-7 flags of a word compacted by a multiply.
__device__ __forceinline__ uint32_t sign8(uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3) {
  const uint32_t w0 = __byte_perm(m0, m1, 0x7531), w1 = __byte_perm(m2, m3, 0x7531);   // [m0.b1 m0.b3 m1.b1 m1.b3], [m2.b1 ...]
  return (((w0 & 0x80808080u) * 0x00204081u) >> 28) | (((w1 & 0x80808080u) * 0x00204081u) >> 24);
}
// L2 cache policies (the values CUTLASS passes as TMA cache hints)
constexpr uint64_t POL_NONE = 0, POL_EVICT_FIRST = 0x12F0000000000000ull, POL_EVICT_LAST = 0x14F0000000000000ull;
constexpr uint64_t LOAD_HINT = (WS64_HINT & 2) ? POL_EVICT_LAST : (WS64_HINT & 4) ? POL_EVICT_FIRST : POL_NONE;
constexpr uint64_t STORE_HINT = (WS64_HINT & 1) ? POL_EVICT_FIRST : POL_NONE;

__device__ __forceinline__ void tma_store4(CUtensorMap const* map, uint16_t const* src, int c0, int c1, int c2, int c3) {
  if constexpr (STORE_HINT != 0) {
    asm volatile("cp.async.bulk.tensor.4d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%2, %3, %4, %5}], [%1], %6;"
      :: "l"(reinterpret_cast<uint64_t>(map)), "r"(cast_smem_ptr_to_uint(src)), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "l"(STORE_HINT) : "memory");
  } else {
    SM90_TMA_STORE_4D::copy(map, src, c0, c1, c2, c3);
  }
}
// mbarrier arrive on the same-offset barrier of another CTA of the cluster (DSMEM)
__device__ __forceinline__ void cluster_arrive_remote(uint64_t* bar, uint32_t cta) {
  uint32_t a = cast_smem_ptr_to_uint(bar), r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(cta));
  asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(r) : "memory");
}
__device__ __forceinline__ bool test_wait_parity(uint64_t* bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{.reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p;}" : "=r"(ok) : "r"(cast_smem_ptr_to_uint(bar)), "r"(parity) : "memory");
  return ok != 0;
}
__device__ __forceinline__ void tma_prefetch4(CUtensorMap const* map, int c0, int c1, int c2, int c3) {
  asm volatile("cp.async.bulk.prefetch.tensor.4d.L2.global.tile [%0, {%1, %2, %3, %4}];"
    :: "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(c3) : "memory");
}
template <int PROWS>
__device__ void input_panel(MapPack const& maps, uint64_t& barrier, uint16_t* dst, int cb, int x0, int y0, int img, int H) {
  int copied = 0, yy = y0 - 1;
  while (copied < PROWS) {
    int take = min(PROWS - copied, H - yy);
    if (WS64_SPLIT > 0 && take > WS64_SPLIT) {           // split the box; stay inside this image
      SM90_TMA_LOAD_4D::copy(&maps.map[WS64_SPLIT - 1], &barrier, LOAD_HINT, dst + copied * (PW * 64), cb, x0 - 1, yy, img);
      copied += WS64_SPLIT; yy += WS64_SPLIT; continue;
    }
    SM90_TMA_LOAD_4D::copy(&maps.map[take - 1], &barrier, LOAD_HINT, dst + copied * (PW * 64), cb, x0 - 1, yy, img);
    copied += take; yy = -1; ++img;
  }
}
template <int PROWS>
__device__ void prefetch_panel(MapPack const& maps, int cb, int x0, int y0, int img, int H) {   // same boxes as input_panel, L2 only
  int copied = 0, yy = y0 - 1;
  while (copied < PROWS) {
    int take = min(PROWS - copied, H - yy);
    tma_prefetch4(&maps.map[take - 1], cb, x0 - 1, yy, img);
    copied += take; yy = -1; ++img;
  }
}
template <int ROWS>
__device__ void slope_panel(MapPack const& maps, uint64_t& barrier, uint16_t* dst, int cb, int x0, int y0, int img, int H) {
  int copied = 0, yy = y0;
  while (copied < ROWS) {
    int take = min(ROWS - copied, H + 1 - yy);
    SM90_TMA_LOAD_4D::copy(&maps.map[take - 1], &barrier, LOAD_HINT, dst + copied * (TW * 64), cb, x0, yy, img);
    copied += take; yy = 0; ++img;
  }
}
// MODE 3: the item's sign-mask box from the GEMM sidecar: 8 B per pixel (64 channels of the pair), two pixels per
// 16-B inner element, 8 inner elements per 16-column row, ROWS rows (image rows beyond H read zeros: junk outputs)
template <int ROWS>
__device__ void mask_panel(MapPack const& maps, uint64_t& barrier, uint8_t* dst, int pair, int x0, int y0, int img, int H) {
  int copied = 0, yy = y0;
  while (copied < ROWS) {
    int take = min(ROWS - copied, H + 1 - yy);
    SM90_TMA_LOAD_5D::copy(&maps.map[take - 1], &barrier, LOAD_HINT, dst + copied * 128, 0, x0 / 2, yy, img, pair);
    copied += take; yy = 0; ++img;
  }
}
template <int ROWS>
__device__ void prefetch_slope_panel(MapPack const& maps, int cb, int x0, int y0, int img, int H) {
  int copied = 0, yy = y0;
  while (copied < ROWS) {
    int take = min(ROWS - copied, H + 1 - yy);
    tma_prefetch4(&maps.map[take - 1], cb, x0, yy, img);
    copied += take; yy = 0; ++img;
  }
}
template <int ROWS>
__device__ void store_panel(MapPack const& maps, uint16_t const* src, int cb, int x0, int y0, int img, int H, int N) {
  int copied = 0, yy = y0;
  while (copied < ROWS && img < N) {
    int take = min(ROWS - copied, H + 1 - yy), valid = min(take, H - yy);
    if (WS64_SPLIT > 0 && valid > WS64_SPLIT) {
      tma_store4(&maps.map[WS64_SPLIT - 1], src + copied * (TW * 64), cb, x0, yy, img);
      copied += WS64_SPLIT; yy += WS64_SPLIT; continue;
    }
    if (valid > 0) tma_store4(&maps.map[valid - 1], src + copied * (TW * 64), cb, x0, yy, img);
    copied += take; yy = 0; ++img;
  }
}
// Item cursor: item = pair * per_pair + xi * tiles + t, walked incrementally (the 64-bit div/mod version cost ~600
// cycles per item in every role, the issuer included).
struct Cursor {
  int pair, xi, t, xtiles, tiles;
  __device__ void init(int64_t item, int64_t per_pair, int64_t tiles_, int xtiles_) {
    pair = int(item / per_pair); const int local = int(item % per_pair); tiles = int(tiles_); xtiles = xtiles_;
#if WS64_XFAST
    t = local / xtiles; xi = local - t * xtiles;
#else
    xi = local / tiles; t = local - xi * tiles;
#endif
  }
#if WS64_XFAST
  __device__ void advance() { if (++xi == xtiles) { xi = 0; if (++t == tiles) { t = 0; ++pair; } } }
#else
  __device__ void advance() { if (++t == tiles) { t = 0; if (++xi == xtiles) { xi = 0; ++pair; } } }
#endif
  __device__ bool next_is_new_pair() const { return t + 1 == tiles && xi + 1 == xtiles; }
  __device__ int64_t index(int64_t per_pair) const { return int64_t(pair) * per_pair + (WS64_XFAST ? int64_t(t) * xtiles + xi : int64_t(xi) * tiles + t); }
  template <int ROWS> __device__ void coords(int H, int& x0, int& y0, int& img) const {
    x0 = xi * TW; const int row = t * ROWS; img = row / (H + 1); y0 = row - img * (H + 1);
  }
};

// Input sign sidecar of one item from its halo stage: for lane quadrant qq and group g, this lane's 64 sign bits
// (bit 2 (4 c + j) + e), read with the ldmatrix addressing the in-place slope epilogue uses.  `only_g` >= 0 restricts
// to one group; qq = -1 covers all four quadrants (for warps outside the epilogue quad).
template <int ROWS>
__device__ __forceinline__ void extract_input_mask(uint32_t pstage, uint32_t junk, int qq, int lane, uint8_t* dst, int only_g, int combo_lo = 0, int combo_hi = 8) {
  const int jj = lane % 8;
  const int q0 = qq < 0 ? 0 : qq, q1 = qq < 0 ? 4 : qq + 1;
  #pragma unroll 1
  for (int q = q0; q < q1; ++q) {
    uint32_t addr[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int n = chunk_pos(q, c, jj);
      const int r = n / PW, col = n - PW * r;
      const bool valid = col < TW && r < ROWS;
      int src = ((r + 1) * PW + (col + 1)) * 64 + 8 * (lane / 8); src ^= (src & 0x1c0) >> 3;   // halo panel: interior element (r, col)
      addr[c] = valid ? (pstage + uint32_t(src) * 2u) : junk;
    }
    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
      if (only_g >= 0 && g != only_g) continue;
      if (g * 4 + q < combo_lo || g * 4 + q >= combo_hi) continue;
      uint32_t m[8][4];
      #pragma unroll
      for (int c = 0; c < 8; ++c) {                                  // all eight loads in flight before any bit work
#if WS64_DIAG_NOLDM
        m[c][0] = addr[c] ^ g; m[c][1] = addr[c] + c; m[c][2] = lane; m[c][3] = c;
#else
        asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3},[%4];" : "=r"(m[c][0]), "=r"(m[c][1]), "=r"(m[c][2]), "=r"(m[c][3]) : "r"(addr[c] ^ (64u * g)) : "memory");   // group 1 = +64 B = chunk bit 2: XOR on the swizzled address
#endif
      }
      uint32_t lo = 0, hi = 0;
      #pragma unroll
      for (int c = 0; c < 4; ++c) lo |= sign8(m[c][0], m[c][1], m[c][2], m[c][3]) << (8 * c);
      #pragma unroll
      for (int c = 4; c < 8; ++c) hi |= sign8(m[c][0], m[c][1], m[c][2], m[c][3]) << (8 * (c - 4));
      *reinterpret_cast<uint2*>(dst + ((g * 4 + q) * 32 + lane) * 8) = make_uint2(lo, hi);
    }
  }
}

template <int MODE>
__global__ void __launch_bounds__(NTHREADS, 1)
sm100_packed_gconv32_ws_kernel(CUTE_GRID_CONSTANT MapPack const tmap, CUTE_GRID_CONSTANT MapPack const omap, CUTE_GRID_CONSTANT MapPack const smap,
              uint16_t const* __restrict__ pk, uint16_t* __restrict__ yout, uint8_t const* __restrict__ mask_src,
              uint8_t* __restrict__ mask_in_out, uint8_t* __restrict__ mask_out_out,
              int N, int C, int H, int W, int64_t tiles, int64_t per_pair, int64_t items, float alpha) {
  using G = Geo<MODE>;
  constexpr bool SLOPE = G::SLOPE, SIDE = G::SIDE;
  constexpr int ROWS = G::ROWS, AR = G::AR, NO = G::NO;
  extern __shared__ char storage[];
  auto& s = *reinterpret_cast<Storage<MODE>*>(storage);
  const bool emit_in = mask_in_out != nullptr;                  // forward: sign sidecar of the input (read from the halo stage by the epilogue warps)
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
#if WS64_LOCKSTEP
  const int npairs = C / 64, kk = int(blockIdx.x) / npairs, KK = int(gridDim.x) / npairs;
  const int64_t cta_pair = int64_t(blockIdx.x % npairs);
  const int64_t w0 = cta_pair * per_pair + (int64_t(kk) * per_pair) / KK, w1 = cta_pair * per_pair + (int64_t(kk + 1) * per_pair) / KK;
#else
  const int64_t w0 = (int64_t(blockIdx.x) * items) / gridDim.x, w1 = (int64_t(blockIdx.x + 1) * items) / gridDim.x;
#endif
#if WS64_PREFETCH
  if (warp == 3) {
    if (lane < 16) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&tmap.map[lane])) : "memory");
    else if (lane < 30) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&omap.map[lane - 16])) : "memory");
    if constexpr (G::INPLACE || MODE == 3) if (lane < 14) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<uint64_t>(&smap.map[lane])) : "memory");
  }
#endif
  if (warp == 0) { TMEM::Allocator1Sm{}.allocate(ACOLS, &s.base); asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
#if WS64_IDMASK
  if (warp == 3) {   // identity A blocks for K-half kh: sub-block kk, row c, element e = 1.0 iff c == 16 kh + 8 kk + e (the packed-weight layout)
    for (int o = lane; o < IDW_EL; o += 32) {
      const int kh = o / 512, kk = (o / 256) % 2, c = (o / 8) % 32, e = o % 8;
      s.weights[2 * WBLK * 256 + o] = (c == 16 * kh + 8 * kk + e) ? uint16_t(0x3F80) : uint16_t(0);
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
#endif
  if (tid == 0) {
    initialize_barrier(s.weight_ready, 1); initialize_barrier(s.park_done, 1); initialize_barrier(s.park_quiesce, 2);
    // done[]: the MMA commit, plus one arrival per epilogue warp when the epilogue reads the stage (input sidecar / sidecar masks)
    const int done_count = 1 + (SIDE ? 4 * NEPIQ : 0) + ((MODE == 0 && emit_in) ? (WS64_INEXTRACT == 3 ? 1 : WS64_INEXTRACT >= 2 ? 2 : 4 * NEPIQ) : 0);   // + the warps that read the stage for the input sidecar
    for (int i = 0; i < AR; ++i) { initialize_barrier(s.loaded[i], 1); initialize_barrier(s.done[i], done_count); }
    for (int i = 0; i < NO; ++i) { initialize_barrier(s.out_full[i], 128 * NEPIQ); initialize_barrier(s.out_free[i], 1); }
    for (int i = 0; i < SETS; ++i) { initialize_barrier(s.result[i], 1); initialize_barrier(s.acc_free[i], 128); }
    if constexpr (WS64_CLUSTER > 0) { initialize_barrier(s.lsync, WS64_CLUSTER); initialize_barrier(s.ssync, WS64_CLUSTER); }
  }
  __syncthreads(); asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if constexpr (WS64_CLUSTER > 0) { cutlass::arch::fence_barrier_init(); cute::cluster_sync(); }   // barriers visible cluster-wide before any remote arrive
#if WS64_TIMING
  const long long t_kernel0 = clock64();
#endif
  const uint32_t base = s.base;
  constexpr int MMA_N = WS64_DIAG_N ? WS64_DIAG_N : (WS64_TWOCHAIN ? NPOS / 2 : NPOS);
  const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | (uint32_t(MMA_N >> 3) << 17) | (uint32_t(32 >> 4) << 24) | (2u << 30);

  if (warp == 1 && lane == 0) {
    // ================= panel loader =================
    TW_DECL;
    int iter = 0;
    Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
#if WS64_L2PF
    Cursor pfc; pfc.init(std::min(w0 + WS64_L2PF, w1), per_pair, tiles, W / TW);
#endif
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int slot = iter % AR;
      if (iter >= AR) {
        TW_BEGIN
        wait_barrier(s.done[slot], ((iter / AR) - 1) & 1);                 // the item's MMAs retired: halo stage free
        if constexpr (G::INPLACE) wait_barrier(s.out_free[slot], ((iter / AR) - 1) & 1);   // its in-place output was stored
        TW_END(0)
      }
#if WS64_LOADERGATE
      {                                                                     // the item's accumulator sets were drained: the issuer needs no acc_free wait
        TW_BEGIN
        const int u0 = UNITS_PER_ITEM * iter, u1 = u0 + ((WS64_TWOCHAIN == 4 || WS64_IDMASK) ? 2 : 1), set0 = u0 % SETS, set1 = u1 % SETS;
        if (u0 >= SETS) wait_barrier(s.acc_free[set0], ((u0 / SETS) - 1) & 1);
        if (u1 >= SETS) wait_barrier(s.acc_free[set1], ((u1 / SETS) - 1) & 1);
        if constexpr (WS64_IDMASK) {                                        // the two identity sets of the item
          if (u0 + 1 >= SETS) wait_barrier(s.acc_free[(u0 + 1) % SETS], (((u0 + 1) / SETS) - 1) & 1);
          if (u1 + 1 >= SETS) wait_barrier(s.acc_free[(u1 + 1) % SETS], (((u1 + 1) / SETS) - 1) & 1);
        }
        TW_END(3)
      }
#endif
      const int pair = cur.pair; int x0, y0, img; cur.template coords<ROWS>(H, x0, y0, img);
#if WS64_CLUSTER > 0
      {                                                                     // all loaders of the cluster issue this item's load together
        #pragma unroll
        for (int r = 0; r < WS64_CLUSTER; ++r) cluster_arrive_remote(&s.lsync, uint32_t(r));
        wait_barrier(s.lsync, iter & 1);
      }
#endif
#if WS64_NOLOAD
      set_barrier_transaction_bytes(s.loaded[slot], 0);
#else
      set_barrier_transaction_bytes(s.loaded[slot], (G::PANEL_LOAD_EL + (G::INPLACE ? G::OUT_EL : 0)) * 2 + (MODE == 2 ? MASK_BYTES : MODE == 3 ? ROWS * 128 : 0));
      { TW_BEGIN
      input_panel<G::PROWS>(tmap, s.loaded[slot], s.stage[slot], 64 * pair, x0, y0, img, H);
      if constexpr (G::INPLACE) slope_panel<ROWS>(smap, s.loaded[slot], s.outm[slot], 64 * pair, x0, y0, img, H);
      if constexpr (MODE == 2)
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
          :: "r"(cast_smem_ptr_to_uint(s.mstage[slot])), "l"(mask_src + cur.index(per_pair) * MASK_BYTES), "r"(MASK_BYTES), "r"(cast_smem_ptr_to_uint(&s.loaded[slot])) : "memory");
      if constexpr (MODE == 3) mask_panel<ROWS>(smap, s.loaded[slot], s.mstage[slot], pair, x0, y0, img, H);
      TW_END(2) }
#if WS64_L2PF
      if (item + WS64_L2PF < w1) {
        int px, py, pi; pfc.template coords<ROWS>(H, px, py, pi);
        prefetch_panel<G::PROWS>(tmap, 64 * pfc.pair, px, py, pi, H);
        if constexpr (G::INPLACE) prefetch_slope_panel<ROWS>(smap, 64 * pfc.pair, px, py, pi, H);
        pfc.advance();
      }
#endif
#endif
    }
#if WS64_TIMING
    tw[1] = clock64() - t_kernel0; TW_FLUSH(T_LD_WAITDONE, 4);
    atomicAdd(&g_tstat[T_ITEMS], (unsigned long long)(w1 - w0)); atomicAdd(&g_tstat[T_CTAS], 1ull);
#endif
  } else if (warp == 0) {
    // ================= weight park + MMA issue (warp-uniform loop, elected single-lane issue) =================
    // Issue-path law: run this loop with ALL lanes so every MMA operand is a warp-uniform value the compiler keeps
    // in uniform registers; elect one lane only around the tcgen05 instructions.
    TW_DECL;
    int iter = 0, parked = -1, wphase = 0, pphase = 0;
    Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int slot = iter % AR;
      const int pair = cur.pair;
      if (pair != parked) {
        TW_BEGIN
        if (parked >= 0) {
          if (cute::elect_one_sync()) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.park_done)) : "memory");
          __syncwarp();
          wait_barrier(s.park_done, pphase & 1); ++pphase;
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          if constexpr (!SLOPE && WS64_ALIAS) {
            const int last = iter - 1 - ((iter - 1 - (NO - 1)) % NO + NO) % NO;      // last item < iter with os == NO-1
            if (last >= 0) wait_barrier(s.out_free[NO - 1], (last / NO) & 1);
          }
        }
        if (cute::elect_one_sync()) {
          set_barrier_transaction_bytes(s.weight_ready, 2 * WBLK * 256 * 2);
          asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0],[%1],%2,[%3];"
            :: "r"(cast_smem_ptr_to_uint(s.weights)), "l"(pk + int64_t(pair) * (2 * WBLK * 256)), "r"(2 * WBLK * 256 * 2), "r"(cast_smem_ptr_to_uint(&s.weight_ready)) : "memory");
        }
        __syncwarp();
        wait_barrier(s.weight_ready, wphase & 1); ++wphase;
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if constexpr (!WS64_SMEMA) {
          if (cute::elect_one_sync()) {
            #pragma unroll
            for (int b = 0; b < 2 * WBLK; ++b) {
              uint64_t d = desc_noswz(cast_smem_ptr_to_uint(s.weights) + b * 512, 128, 128);
              asm volatile("tcgen05.cp.cta_group::1.32x128b.warpx4 [%0],%1;" :: "r"(tm(base, AW + 4 * b, 0)), "l"(d) : "memory");
            }
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.park_done)) : "memory");
          }
          __syncwarp();
          wait_barrier(s.park_done, pphase & 1); ++pphase;
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        } else {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // weights landed through the async proxy; MMAs read them through descriptors
        }
        parked = pair;
        TW_END(2)
      }
      { TW_BEGIN
        if (!WS64_TESTWAIT || !test_wait_parity(&s.loaded[slot], (iter / AR) & 1)) wait_barrier(s.loaded[slot], (iter / AR) & 1);
        TW_END(0) }
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      const uint64_t bdesc = desc_sw128(cast_smem_ptr_to_uint(s.stage[slot]));
#if WS64_SMEMA
      // A block (g, ks) = 2 x 512-B K sub-blocks (kk) of 32 rows x 16 B: K-major core matrices 8 rows x 16 B, SBO 128 (rows), LBO 512 (K)
      const uint64_t abase = desc_noswz(cast_smem_ptr_to_uint(s.weights), 512, 128);
#define A_AT(g, ks) (abase + uint64_t((uint32_t((g) * WBLK * 512 + (ks) * 1024)) >> 4))
#define A_ID(kh) (abase + uint64_t((uint32_t(2 * WBLK * 512 + (kh) * 1024)) >> 4))
#else
      const uint32_t abase = base + AW;
#define A_AT(g, ks) (abase + uint32_t(144 * (g) + 8 * (ks)))
#endif
#if WS64_INTERLEAVE
      {
        const int u0 = UNITS_PER_ITEM * iter, set0 = u0 % SETS, set1 = (u0 + ((WS64_TWOCHAIN == 4 || WS64_IDMASK) ? 2 : 1)) % SETS;   // group 0 / group 1 (first) sets
        { TW_BEGIN
        if (!WS64_FREERUN && !WS64_LOADERGATE && u0 >= SETS) wait_barrier(s.acc_free[set0], ((u0 / SETS) - 1) & 1);
        if (!WS64_FREERUN && !WS64_LOADERGATE && u0 + 1 >= SETS) wait_barrier(s.acc_free[set1], (((u0 + ((WS64_TWOCHAIN == 4 || WS64_IDMASK) ? 2 : 1)) / SETS) - 1) & 1);
        if constexpr (WS64_IDMASK && !WS64_FREERUN) {                       // the two identity sets (drained early by the epilogue: normally no wait)
          if (u0 + 1 >= SETS) wait_barrier(s.acc_free[(u0 + 1) % SETS], (((u0 + 1) / SETS) - 1) & 1);
          if (u0 + 3 >= SETS) wait_barrier(s.acc_free[(u0 + 3) % SETS], (((u0 + 3) / SETS) - 1) & 1);
        }
        TW_END(1) }
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t d0 = base + 64u * uint32_t(set0), d1 = base + 64u * uint32_t(set1);
        // TWOCHAIN 4: chain h of group g lives in set (u0 + 2 g + h) % SETS, i.e. 64 columns after the group's first set (wrapping at SETS)
        [[maybe_unused]] const uint32_t d0h1 = base + 64u * uint32_t((u0 + 1) % SETS), d1h1 = base + 64u * uint32_t((u0 + 3) % SETS);
        // IDMASK: the identity copies of groups 0 / 1 live in sets u0 + 1 and u0 + 3 (the real sets are u0 and u0 + 2)
        [[maybe_unused]] const uint32_t did0 = d0h1, did1 = d1h1;
        if (cute::elect_one_sync()) {
#if !WS64_NOMMA && WS64_TWOCHAIN
          // two N128 chains per group: for each (dy, g): dx 0 fills buffers (kh, h) = b0..b3, dx 1 uses, dx 2 lastuses;
          // chains alternate every instruction, each chain's K order stays (dy, dx, kh) -> bitwise vs one N256 chain
          cute::for_each(cute::make_int_sequence<72>{}, [&](auto ic) {
            constexpr int i = decltype(ic)::value;
            constexpr int dy = i / 24, g = WS64_DIAG_GORDER ? 1 - (i / 12) % 2 : (i / 12) % 2, r = i % 12;
            if constexpr (WS64_DIAG_G0ONLY && g == 1) return;
            // modes 1 / 2 / 4: r -> (dx, kh, h) with h fastest; mode 3: r -> (kh, dx, h); mode 5: r -> (h, dx, kh) (chains sequential);
            // mode 6: as 1 with h = 1 first
            constexpr int dx = WS64_TWOCHAIN == 3 ? (r / 2) % 3 : WS64_TWOCHAIN == 5 ? (r % 6) / 2 : r / 4;
            constexpr int kh = WS64_TWOCHAIN == 3 ? r / 6 : WS64_TWOCHAIN == 5 ? r % 2 : (r / 2) % 2;
            constexpr int h = WS64_TWOCHAIN == 5 ? r / 6 : WS64_TWOCHAIN == 6 ? 1 - r % 2 : r % 2;
            constexpr int k = WS64_TWOCHAIN == 3 ? (6 * dy + 3 * kh + dx) : (6 * dy + 2 * dx + kh);   // this chain's accumulation step
            constexpr int ks = 2 * (3 * dy + dx) + kh;
            constexpr int buf = WS64_TWOCHAIN == 3 ? h : (WS64_TWOCHAIN == 2 || WS64_TWOCHAIN == 5) ? 2 * h + kh : 2 * kh + h;
            constexpr int use = dx == 0 ? 0 : (dx == 2 ? 2 : 1);
            constexpr uint32_t boff = uint32_t(dy * PW * 128 + h * 128 * 128 + g * 64 + kh * 32) >> 4;
            constexpr int gg = g ^ WS64_DIAG_SWAPSETS;
            const uint32_t dchain = WS64_TWOCHAIN == 4 ? (gg ? (h ? d1h1 : d1) : (h ? d0h1 : d0)) : ((gg ? d1 : d0) + 32u * h);
            mma<buf, use>(dchain, A_AT(g, ks), bdesc + uint64_t(boff), idesc, k ? 1u : 0u, uint64_t(dx) << 56);
            if constexpr (WS64_EARLYCOMMIT && i == 59)
              asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.result[set0])) : "memory");
          });
#elif !WS64_NOMMA
          // sequence: dy -> dx -> kh -> group; group g's K-half kh lives in collector buffer 2g + kh; the first
          // MMA of each accumulator (k == 0) zeroes it
          cute::for_each(cute::make_int_sequence<36>{}, [&](auto ic) {
            constexpr int i = decltype(ic)::value;
            constexpr int dy = i / 12;
            constexpr int r  = i % 12;                       // index within the dy block
            constexpr int g  = WS64_INTERLEAVE == 2 ? r / 6 : (r / 2) % 2;
            constexpr int dx = WS64_INTERLEAVE == 2 ? (r % 6) / 2 : r / 4;
            constexpr int kh = WS64_INTERLEAVE == 2 ? (r % 6) % 2 : r % 2;
            constexpr int k = 6 * dy + 2 * dx + kh;                                      // this accumulator's K step
            constexpr int ks = 2 * (3 * dy + dx) + kh;
            constexpr int buf = 2 * g + kh;
            constexpr int use = dx == 0 ? 0 : (dx == 2 ? 2 : 1);
            constexpr uint32_t boff = uint32_t(dy * PW * 128 + g * 64 + kh * 32) >> 4;
            mma<buf, use>(g ? d1 : d0, A_AT(g, ks), bdesc + uint64_t(boff), idesc, k ? 1u : 0u, uint64_t(dx) << 56);
#if WS64_IDMASK
            // after both K-half fills of the centre row (dy 1): two identity 'use' MMAs at shift 1 copy the item's input
            // (fp32, exact) into the group's spare set: sign bits for the input sidecar without any shared-memory reads
            if constexpr (dy == 1 && dx == 0 && kh == 1) {
              if (emit_in) {
                constexpr uint32_t boff0 = uint32_t(1 * PW * 128 + g * 64 + 0 * 32) >> 4, boff1 = uint32_t(1 * PW * 128 + g * 64 + 1 * 32) >> 4;
                mma<2 * g + 0, 1>(g ? did1 : did0, A_ID(0), bdesc + uint64_t(boff0), idesc, 0u, uint64_t(1) << 56);
                mma<2 * g + 1, 1>(g ? did1 : did0, A_ID(1), bdesc + uint64_t(boff1), idesc, 1u, uint64_t(1) << 56);
              }
            }
#endif
            constexpr int last_g0 = WS64_INTERLEAVE == 2 ? 29 : 33;                     // last MMA of group 0 in this sequence
            if constexpr (WS64_EARLYCOMMIT && i == last_g0)
              asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.result[set0])) : "memory");
          });
#endif
          if constexpr (!(WS64_EARLYCOMMIT && !WS64_NOMMA))
            asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.result[set0])) : "memory");
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.result[set1])) : "memory");
        }
        __syncwarp();
      }
#else
      #pragma unroll
      for (int g = 0; g < 2; ++g) {
        const int u = 2 * iter + g, set = u % SETS;            // (item, group) unit -> accumulator set
        { TW_BEGIN if (!WS64_FREERUN && !WS64_LOADERGATE && u >= SETS) wait_barrier(s.acc_free[set], ((u / SETS) - 1) & 1); TW_END(1) }
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        const uint32_t d = base + 64u * uint32_t(set);
        if (cute::elect_one_sync()) {
#if !WS64_NOMMA
          cute::for_each(cute::make_int_sequence<18>{}, [&](auto kc) {
            constexpr int k = decltype(kc)::value, dy = k / 6, dx = (k % 6) / 2, kh = k % 2;
            constexpr int ks = 2 * (3 * dy + dx) + kh;
            constexpr int buf = (2 * dy + kh) & 3;
            constexpr int use = dx == 0 ? 0 : (dx == 2 ? 2 : 1);
            const uint32_t boff = uint32_t(dy * PW * 128 + g * 64 + kh * 32) >> 4;
            mma<buf, use>(d, A_AT(g, ks), bdesc + uint64_t(boff), idesc, k ? 1u : 0u, uint64_t(dx) << 56);
          });
#endif
          asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.result[set])) : "memory");
        }
        __syncwarp();
      }
#endif
      if (cute::elect_one_sync()) asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[slot])) : "memory");
      __syncwarp();
    }
#if WS64_TIMING
    tw[3] = clock64() - t_kernel0; if (lane == 0) TW_FLUSH(T_IS_WAITLOADED, 4);
#endif
  } else if (WS64_FREERUN && warp >= 2) {
    // free-running diagnostic: no store, no epilogue
  } else if (MODE == 0 && WS64_INEXTRACT >= 2 && emit_in && warp == 3) {
    // ================= input sidecar: warp 3 (both groups, or group 1 when warp 2 takes group 0) =================
    const uint32_t junk = cast_smem_ptr_to_uint(s.junk) + uint32_t(lane * 16);
    int iter = 0;
    Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int slot = iter % AR;
      wait_barrier(s.loaded[slot], (iter / AR) & 1);
      extract_input_mask<ROWS>(cast_smem_ptr_to_uint(s.stage[slot]), junk, -1, lane, mask_in_out + cur.index(per_pair) * MASK_BYTES,
                               WS64_INEXTRACT == 3 ? -1 : WS64_INEXTRACT == 4 ? -1 : 1, 0, WS64_INEXTRACT == 4 ? WS64_INSPLIT : 8);
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[slot])) : "memory");
    }
  } else if (WS64_STG && MODE == 0 && warp == 2) {
    // plain-store mode (forward): the epilogue stores, this warp idles
  } else if (MODE == 0 && WS64_INEXTRACT == 4 && emit_in && warp == 2) {
    // ================= TMA store (lane 0) + input sidecar combos INSPLIT..7 of the NEXT item after each store =================
    const uint32_t junk = cast_smem_ptr_to_uint(s.junk) + uint32_t(512 + lane * 16);
    int iter = 0, prev_os = -1;
    Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
    if (w0 < w1) {                                                    // item w0's share before the loop (nothing stored yet)
      wait_barrier(s.loaded[0], 0);
      extract_input_mask<ROWS>(cast_smem_ptr_to_uint(s.stage[0]), junk, -1, lane, mask_in_out + cur.index(per_pair) * MASK_BYTES, -1, WS64_INSPLIT, 8);
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[0])) : "memory");
    }
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int os = iter % NO;
      if (lane == 0) {
        const int pair = cur.pair; int x0, y0, img; cur.template coords<ROWS>(H, x0, y0, img);
        wait_barrier(s.out_full[os], (iter / NO) & 1);
#if !WS64_NOSTORE
        store_panel<ROWS>(omap, out_stage<MODE>(s, os), 64 * pair, x0, y0, img, H, N);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        const bool boundary = (item + 1 < w1) && cur.next_is_new_pair();
        if (boundary) {
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
          if (prev_os >= 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
          asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
          prev_os = -1;
        } else {
          if (prev_os >= 0) {
            asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
          }
          prev_os = os;
        }
#else
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
#endif
      }
      __syncwarp();
      if (item + 1 < w1) {                                            // next item's remaining combos (its panel landed long ago)
        Cursor nx = cur; nx.advance();
        const int ns = (iter + 1) % AR;
        wait_barrier(s.loaded[ns], ((iter + 1) / AR) & 1);
        extract_input_mask<ROWS>(cast_smem_ptr_to_uint(s.stage[ns]), junk, -1, lane, mask_in_out + nx.index(per_pair) * MASK_BYTES, -1, WS64_INSPLIT, 8);
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[ns])) : "memory");
      }
    }
#if !WS64_NOSTORE
    if (lane == 0) {
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      if (prev_os >= 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
    }
#endif
  } else if (MODE == 0 && WS64_INEXTRACT == 2 && emit_in && warp == 2) {
    // ================= input sidecar group 0 + TMA store (all lanes extract, lane 0 stores) =================
    const uint32_t junk = cast_smem_ptr_to_uint(s.junk) + uint32_t(512 + lane * 16);
    int iter = 0, prev_os = -1;
    Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int slot = iter % AR, os = iter % NO;
      wait_barrier(s.loaded[slot], (iter / AR) & 1);
      extract_input_mask<ROWS>(cast_smem_ptr_to_uint(s.stage[slot]), junk, -1, lane, mask_in_out + cur.index(per_pair) * MASK_BYTES, 0);
      __syncwarp();
      if (lane == 0) {
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[slot])) : "memory");
        const int pair = cur.pair; int x0, y0, img; cur.template coords<ROWS>(H, x0, y0, img);
        wait_barrier(s.out_full[os], (iter / NO) & 1);
#if !WS64_NOSTORE
        store_panel<ROWS>(omap, out_stage<MODE>(s, os), 64 * pair, x0, y0, img, H, N);
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
        const bool boundary = (item + 1 < w1) && cur.next_is_new_pair();
        if (boundary) {
          asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
          if (prev_os >= 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
          asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
          prev_os = -1;
        } else {
          if (prev_os >= 0) {
            asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
          }
          prev_os = os;
        }
#else
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
#endif
      }
      __syncwarp();
    }
#if !WS64_NOSTORE
    if (lane == 0) {
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      if (prev_os >= 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
    }
#endif
  } else if (warp == 2 && lane == 0) {
    // ================= TMA store: one store kept in flight; a stage is released once the PREVIOUS store has
    // finished reading it (cp.async.bulk.wait_group.read 1) =================
    TW_DECL;
    int iter = 0, prev_os = -1;
    Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int os = G::INPLACE ? iter % AR : iter % NO;
      const int pair = cur.pair; int x0, y0, img; cur.template coords<ROWS>(H, x0, y0, img);
      { TW_BEGIN wait_barrier(s.out_full[os], (iter / NO) & 1); TW_END(0) }
#if WS64_CLUSTER > 0 && WS64_CLUSTER_ST
      {
        #pragma unroll
        for (int r = 0; r < WS64_CLUSTER; ++r) cluster_arrive_remote(&s.ssync, uint32_t(r));
        wait_barrier(s.ssync, iter & 1);
      }
#endif
#if !WS64_NOSTORE
      { TW_BEGIN
      store_panel<ROWS>(omap, out_stage<MODE>(s, os), 64 * pair, x0, y0, img, H, N);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      TW_END(3) }
#if WS64_READREL >= 2
      if constexpr (!G::INPLACE) {
      const bool boundary = (item + 1 < w1) && cur.next_is_new_pair();
      if (boundary) {
        { TW_BEGIN asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); TW_END(1) }
        if (prev_os >= 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
        prev_os = -1;
        continue;
      }
      if (prev_os >= 0) {
        { TW_BEGIN asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory"); TW_END(1) }
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
      }
      prev_os = os;
      continue;
      } else {
        TW_BEGIN asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); TW_END(1)
      }
#elif WS64_READREL == 1
      { TW_BEGIN asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); TW_END(1) }
#else
      { TW_BEGIN asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); TW_END(1) }
#endif
#endif
      asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
    }
#if !WS64_NOSTORE
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    if (WS64_READREL >= 2 && prev_os >= 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[prev_os])) : "memory");
#endif
#if WS64_TIMING
    tw[2] = clock64() - t_kernel0; TW_FLUSH(T_ST_WAITFULL, 4);
#endif
  } else if (tid >= 128) {
    // ================= epilogue =================
    TW_DECL;
    const int q = (warp - 4) & 3;                 // TMEM lane quadrant of this warp
    [[maybe_unused]] const int gown = (warp - 4) >> 2;   // EPI2Q: the group this quad owns
#if !WS64_STATICEPI
    const int* __restrict__ T = &g_chunks[SLOPE ? 1 : 0][q][0][0];   // warp-uniform constant-memory table
    #define cs(k) (T[0 * 8 + (k)])
    #define clo(k) (T[1 * 8 + (k)])
    #define chi(k) (T[2 * 8 + (k)])
#endif
    const int jj = lane % 8;
    const uint32_t junk = cast_smem_ptr_to_uint(s.junk) + uint32_t(q * 512 + lane * 16);
    int iter = 0;
    [[maybe_unused]] Cursor cur; cur.init(w0, per_pair, tiles, W / TW);
#if WS64_STATICEPI
    // this lane's stmatrix row offsets (elements, swizzled; group 1 = +32 elements before the swizzle, which only moves
    // chunk bit 2 -> XOR 32) and validity per chunk are the same for every item: compute them once
    uint32_t dstc[8]; uint32_t validc = 0;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
      const int n = chunk_pos(q, c, jj);
      const int r = n / PW, col = n - PW * r;
      const bool valid = col < TW && r < ROWS;
      int dst = (TW * r + col) * 64 + 8 * (lane / 8); dst ^= (dst & 0x1c0) >> 3;
      dstc[c] = uint32_t(dst) * 2u; validc |= uint32_t(valid) << c;
    }
#endif
    [[maybe_unused]] auto extract_input = [&](int sl) {
      TW_BEGIN
      extract_input_mask<ROWS>(cast_smem_ptr_to_uint(s.stage[sl]), junk, q, lane, mask_in_out + cur.index(per_pair) * MASK_BYTES, WS64_EPI2Q ? gown : -1);
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[sl])) : "memory");
      TW_END(5)
    };
    for (int64_t item = w0; item < w1; ++item, ++iter, cur.advance()) {
      const int slot = iter % AR, os = G::INPLACE ? slot : iter % NO;
#if WS64_INEXTRACT == 1
      if constexpr (MODE == 0) if (emit_in) { wait_barrier(s.loaded[slot], (iter / AR) & 1); extract_input(slot); }
#endif
      [[maybe_unused]] uint64_t sbits[2] = {0, 0};
      if constexpr (SIDE) {                                     // this item's sidecar bits (loaded with the panel); release the stage's mask early
        wait_barrier(s.loaded[slot], (iter / AR) & 1);
        if constexpr (MODE == 2) {
          #pragma unroll
          for (int g = 0; g < 2; ++g) sbits[g] = *reinterpret_cast<uint64_t const*>(s.mstage[slot] + ((g * 4 + q) * 32 + lane) * 8);
        } else {
          // GEMM sidecar (gemm_forward SignSidecarStore): per pixel 2 x uint32, word g, nibble n(b) = 2 (b & 3) + (b >> 2)
          // = bits j of channels 32 g + 8 j + b.  This lane (b = t1) takes its nibble for its two positions (chunk c,
          // e = 0 / 1) into sbits[g] bit 8 c + 4 e + j.
          const int t0 = lane & 3, t1 = lane >> 2, nsh = 4 * (2 * (t1 & 3) + (t1 >> 2));
          #pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int n = chunk_pos(q, c, 0) + 2 * t0;                 // even: the pair (n, n + 1) never crosses a panel row
            const int r = n / PW, col = n - PW * r;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
              const bool valid = col + e < TW && r < ROWS;
              const uint2 w2 = valid ? *reinterpret_cast<uint2 const*>(s.mstage[slot] + (TW * r + col + e) * 8) : make_uint2(0u, 0u);
              sbits[0] |= uint64_t((w2.x >> nsh) & 0xFu) << (8 * c + 4 * e);
              sbits[1] |= uint64_t((w2.y >> nsh) & 0xFu) << (8 * c + 4 * e);
            }
          }
        }
        __syncwarp();
        if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.done[slot])) : "memory");
      }
#if WS64_NOEPI
      for (int g = 0; g < 2; ++g) {
        if (WS64_EPI2Q && g != gown) continue;
        const int u = UNITS_PER_ITEM * iter + ((WS64_TWOCHAIN == 4 || WS64_IDMASK) ? 2 : 1) * g, set = u % SETS; wait_barrier(s.result[set], (u / SETS) & 1);
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.acc_free[set])) : "memory");
      }
      if (!G::INPLACE && iter >= NO) wait_barrier(s.out_free[os], ((iter / NO) - 1) & 1);
      asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_full[os])) : "memory");
      continue;
#endif
      const uint32_t ostage = cast_smem_ptr_to_uint(out_stage<MODE>(s, os));
      #pragma unroll
      for (int g = 0; g < 2; ++g) {
        if (WS64_EPI2Q && g != gown) continue;
        uint32_t v[2][8][4];                          // [lane half][chunk][fragment register]
        const int u = UNITS_PER_ITEM * iter + ((WS64_TWOCHAIN == 4 || WS64_IDMASK) ? 2 : 1) * (g ^ WS64_DIAG_SWAPSETS), set = u % SETS;
        [[maybe_unused]] const int set_h1 = (u + 1) % SETS;   // TWOCHAIN 4: the group's chain-1 set
        { TW_BEGIN wait_barrier(s.result[set], (u / SETS) & 1); TW_END(0) }
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#if WS64_IDMASK
        if constexpr (MODE == 0) {
          if (emit_in) {                                  // identity copy of this group's input: signs -> input sidecar (same lane layout as the output one)
            TW_BEGIN
            uint32_t xv[2][8][4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) ldx<8>(tm(base, 64 * set_h1, q * 32 + 16 * h), xv[h][0]);
            asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
            uint32_t lo = 0, hi = 0;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
              const uint32_t b8 = sign8(__byte_perm(xv[0][c][0], xv[0][c][1], 0x7632), __byte_perm(xv[0][c][2], xv[0][c][3], 0x7632), __byte_perm(xv[1][c][0], xv[1][c][1], 0x7632), __byte_perm(xv[1][c][2], xv[1][c][3], 0x7632));
              if (c < 4) lo |= b8 << (8 * c); else hi |= b8 << (8 * (c - 4));
            }
            *reinterpret_cast<uint2*>(mask_in_out + cur.index(per_pair) * MASK_BYTES + ((g * 4 + q) * 32 + lane) * 8) = make_uint2(lo, hi);
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.acc_free[set_h1])) : "memory");
            TW_END(5)
          } else {
            asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.acc_free[set_h1])) : "memory");
          }
        }
#endif
        { TW_BEGIN
#if WS64_EPI_NOLD
        #pragma unroll
        for (int h = 0; h < 2; ++h) for (int c = 0; c < 8; ++c) for (int j = 0; j < 4; ++j) v[h][c][j] = uint32_t(lane + h + c + j);
#elif WS64_STATICEPI && WS64_TWOCHAIN == 4
        #pragma unroll
        for (int h = 0; h < 2; ++h) { ldx<4>(tm(base, 64 * set, q * 32 + 16 * h), v[h][0]); ldx<4>(tm(base, 64 * set_h1, q * 32 + 16 * h), v[h][4]); }
#elif WS64_STATICEPI
        #pragma unroll
        for (int h = 0; h < 2; ++h)
          #pragma unroll
          for (int i = 0; i < 8 / WS64_LDX; ++i) ldx<WS64_LDX>(tm(base, 64 * set + 8 * WS64_LDX * i, q * 32 + 16 * h), v[h][WS64_LDX * i]);
#else
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int col = 64 * set + cs(k) - QW * q;
          ldx<1>(tm(base, col, q * 32), v[0][k]);
          ldx<1>(tm(base, col, q * 32 + 16), v[1][k]);
        }
#endif
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        TW_END(1) }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.acc_free[set])) : "memory");
        if ((WS64_EPI2Q || g == 0) && !G::INPLACE && iter >= NO) { TW_BEGIN wait_barrier(s.out_free[os], ((iter / NO) - 1) & 1); TW_END(2) }   // separate output stages: the previous store has read it
#if !WS64_EPI_NOPACK
        { TW_BEGIN
        [[maybe_unused]] uint32_t olo = 0, ohi = 0;   // output sign sidecar halves (chunks 0-3 / 4-7)
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
#if WS64_STATICEPI
          const bool valid = (validc >> c) & 1u;
          const uint32_t addr = valid ? (ostage + (dstc[c] ^ uint32_t(64 * g))) : junk;   // group 1: +64 B = chunk bit 2, XOR on the swizzled offset
#else
          const int n = cs(c) + jj;
          const bool valid = n >= clo(c) && n < chi(c);
          const int p = TW * (n / PW) + (n % PW);
          int dst = p * 64 + 32 * g + 8 * (lane / 8); dst ^= (dst & 0x1c0) >> 3;
          const uint32_t addr = valid ? (ostage + uint32_t(dst) * 2u) : junk;
#endif
          uint32_t masks[4], packed[4];
          if constexpr (G::INPLACE) {
            asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
              : "=r"(masks[0]), "=r"(masks[1]), "=r"(masks[2]), "=r"(masks[3]) : "r"(addr) : "memory");
          }
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            float lo = __uint_as_float(v[j / 2][c][2 * (j % 2)]), hi = __uint_as_float(v[j / 2][c][2 * (j % 2) + 1]);
            if constexpr (G::INPLACE) { lo *= (masks[j] & 0x8000u) ? alpha : 1.f; hi *= (masks[j] & 0x80000000u) ? alpha : 1.f; }
            else if constexpr (MODE == 3) { lo *= ((sbits[g] >> (8 * c + j)) & 1u) ? alpha : 1.f; hi *= ((sbits[g] >> (8 * c + 4 + j)) & 1u) ? alpha : 1.f; }
            else if constexpr (SIDE) { const uint32_t b2 = uint32_t(sbits[g] >> (2 * (4 * c + j))); lo *= (b2 & 1u) ? alpha : 1.f; hi *= (b2 & 2u) ? alpha : 1.f; }
            else { lo = fmaxf(lo, alpha * lo); hi = fmaxf(hi, alpha * hi); }
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(packed[j]) : "f"(hi), "f"(lo));
          }
          asm volatile("stmatrix.sync.aligned.x4.trans.m8n8.shared.b16 [%0],{%1,%2,%3,%4};"
            :: "r"(addr), "r"(packed[0]), "r"(packed[1]), "r"(packed[2]), "r"(packed[3]) : "memory");
        }

        TW_END(3) }
#endif
      }
      if constexpr (MODE==0) if (mask_out_out) {
        static_assert(WS64_EPI2Q==0,"research shared pack uses one quad");
        asm volatile("bar.sync 1,128;" ::: "memory");
        int x0,y0,img; cur.template coords<ROWS>(H,x0,y0,img);
        const int et=tid-128;
        #pragma unroll
        for (int pixel_local=et;pixel_local<ROWS*TW;pixel_local+=128) {
          const int row=pixel_local/TW,col=pixel_local%TW;
          const int yy=y0+row,im=img+(yy>H),y=yy>H?yy-(H+1):yy;
          if(y<H && im<N) {
            uint32_t bits[2]={0,0};
            #pragma unroll
            for(int g=0;g<2;++g) {
              #pragma unroll
              for(int j=0;j<4;++j) {
                int off=pixel_local*64+g*32+j*8;off^=(off&0x1c0)>>3;
                uint4 words=*reinterpret_cast<uint4 const*>(reinterpret_cast<uint16_t const*>(out_stage<MODE>(s,os))+off);
                uint32_t t=__byte_perm(words.x,words.y,0x7531u),u=__byte_perm(words.z,words.w,0x7531u);
                bits[g]|=(((t>>7)&0x01010101u)|((u>>3)&0x10101010u))<<j;
              }
            }
            const int64_t pixel=(int64_t(im)*H+y)*W+x0+col;
            reinterpret_cast<uint2*>(mask_out_out)[int64_t(cur.pair)*N*H*W+pixel]=make_uint2(bits[0],bits[1]);
          }
        }
      }
#if WS64_INEXTRACT == 0
      if constexpr (MODE == 0) if (emit_in) extract_input(slot);
#endif
#if WS64_STG && !WS64_NOEPI
      if constexpr (MODE == 0) {
        // plain global store of the staged output: the quad (128 threads) copies ROWS x TW rows of 128 B; each thread 16 B per row-step
        asm volatile("bar.sync 1, 128;" ::: "memory");                   // all four warps' stmatrix writes are visible
        int x0, y0, img; cur.template coords<ROWS>(H, x0, y0, img);
        const int et = tid - 128;                                         // 0..127
        #pragma unroll 4
        for (int i = et; i < ROWS * TW * 8; i += 128) {                   // 16-B chunks: row p = i / 8, chunk k = i % 8
          const int p = i >> 3, k = i & 7, r = p / TW, cc = p - r * TW;
          const int yy = y0 + r; const int im = img + (yy > H ? 1 : 0); const int y = yy > H ? yy - (H + 1) : yy;
          if (y < H && im < N) {
            int src = p * 64 + k * 8; src ^= (src & 0x1c0) >> 3;
            uint4 v4 = *reinterpret_cast<uint4 const*>(reinterpret_cast<uint16_t const*>(out_stage<MODE>(s, os)) + src);
            uint4* dst = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(yout) + ((int64_t(im) * H + y) * W + x0 + cc) * int64_t(C) + 64 * cur.pair + 8 * k);
            *dst = v4;
          }
        }
        asm volatile("bar.sync 1, 128;" ::: "memory");                   // stage consumed
        if (et == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_free[os])) : "memory");
        continue;
      }
#endif
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("mbarrier.arrive.shared::cta.b64 _,[%0];" :: "r"(cast_smem_ptr_to_uint(&s.out_full[os])) : "memory");
    }
#if !WS64_STATICEPI
    #undef cs
    #undef clo
    #undef chi
#endif
#if WS64_TIMING
    tw[4] = clock64() - t_kernel0; if (lane == 0) { TW_FLUSH(T_EP_WAITRESULT, 6); atomicAdd(&g_tstat[T_EPWARPS], 1ull); }
#endif
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  if constexpr (WS64_CLUSTER > 0) cute::cluster_sync();                   // no CTA leaves while a peer may still arrive on its barriers
#if WS64_TIMING
  if (tid == 0) atomicAdd(&g_tstat[T_KERNEL], (unsigned long long)(clock64() - t_kernel0));
#endif
  if (warp == 0) { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); TMEM::Allocator1Sm{}.release_allocation_lock(); TMEM::Allocator1Sm{}.free(base, ACOLS); }
}

using EncodeFn = CUresult(*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, cuuint64_t const*, cuuint64_t const*,
  cuuint32_t const*, cuuint32_t const*, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static int make_maps(void const* ptr, int N, int H, int W, int C, int kind, MapPack& result) {
  static auto encode = []() { void* p = nullptr; cudaDriverEntryPointQueryResult q; auto e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    return e == cudaSuccess && q == cudaDriverEntryPointSuccess ? reinterpret_cast<EncodeFn>(p) : nullptr; }();
  if (!encode) return -1;
  struct Key { void const* p; int n, h, w, c, dev, kind; bool operator==(Key const& b) const { return p == b.p && n == b.n && h == b.h && w == b.w && c == b.c && dev == b.dev && kind == b.kind; } };
  static std::mutex mu; static Key keys[64] = {}; static MapPack values[64] = {}; static int count = 0, next = 0;
  int dev; auto err = cudaGetDevice(&dev); if (err != cudaSuccess) return int(err);
  Key key{ptr, N, H, W, C, dev, kind}; std::lock_guard<std::mutex> lock(mu);
  for (int i = 0; i < count; ++i) if (keys[i] == key) { result = values[i]; return 0; }
  cuuint64_t dims[4] = {cuuint64_t(C), cuuint64_t(W), cuuint64_t(H), cuuint64_t(N)};
  cuuint64_t strides[3] = {cuuint64_t(C) * 2, cuuint64_t(W) * C * 2, cuuint64_t(H) * W * C * 2};
  const int maxrows = kind == 0 ? 16 : 14;
  cuuint32_t box[4] = {64, cuuint32_t(kind == 0 ? PW : TW), 1, 1}, es[4] = {1, 1, 1, 1};
  const int promo = kind == 0 ? WS64_L2PROMO_LD : WS64_L2PROMO_ST;
  const CUtensorMapL2promotion l2p = promo == 256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : promo == 128 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
                                   : promo == 64 ? CU_TENSOR_MAP_L2_PROMOTION_L2_64B : CU_TENSOR_MAP_L2_PROMOTION_NONE;
  for (int rows = 1; rows <= maxrows; ++rows) {
    box[2] = rows;
    auto status = encode(&result.map[rows - 1], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, const_cast<void*>(ptr), dims, strides, box, es,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, l2p, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) return -4;
  }
  keys[next] = key; values[next] = result; next = (next + 1) % 64; count = std::min(64, count + 1); return 0;
}
// MODE 3: tensor maps over the GEMM sign sidecar [C/64][N H W pixels][8 B] seen as (16 B, W/2, H, N, C/64), one map
// per box height (rows 1..14), no swizzle (the stage is 8 B per pixel in strip order).
static int make_mask_maps(void const* ptr, int N, int H, int W, int C, MapPack& result) {
  static auto encode = []() { void* p = nullptr; cudaDriverEntryPointQueryResult q; auto e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
    return e == cudaSuccess && q == cudaDriverEntryPointSuccess ? reinterpret_cast<EncodeFn>(p) : nullptr; }();
  if (!encode) return -1;
  struct Key { void const* p; int n, h, w, c, dev; bool operator==(Key const& b) const { return p == b.p && n == b.n && h == b.h && w == b.w && c == b.c && dev == b.dev; } };
  static std::mutex mu; static Key keys[64] = {}; static MapPack values[64] = {}; static int count = 0, next = 0;
  int dev; auto err = cudaGetDevice(&dev); if (err != cudaSuccess) return int(err);
  Key key{ptr, N, H, W, C, dev}; std::lock_guard<std::mutex> lock(mu);
  for (int i = 0; i < count; ++i) if (keys[i] == key) { result = values[i]; return 0; }
  cuuint64_t dims[5] = {16, cuuint64_t(W / 2), cuuint64_t(H), cuuint64_t(N), cuuint64_t(C / 64)};
  cuuint64_t strides[4] = {16, cuuint64_t(8) * W, cuuint64_t(8) * W * H, cuuint64_t(8) * W * H * N};
  cuuint32_t box[5] = {16, 8, 1, 1, 1}, es[5] = {1, 1, 1, 1, 1};
  for (int rows = 1; rows <= 14; ++rows) {
    box[2] = rows;
    auto status = encode(&result.map[rows - 1], CU_TENSOR_MAP_DATA_TYPE_UINT8, 5, const_cast<void*>(ptr), dims, strides, box, es,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) return -4;
  }
  keys[next] = key; values[next] = result; next = (next + 1) % 64; count = std::min(64, count + 1); return 0;
}
template <int MODE> int launch(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha, void const* src,
                               void const* mask_src, void* mask_in_out, void* mask_out_out, cudaStream_t stream) {
  MapPack a, b, m; int e = make_maps(x, N, H, W, C, 0, a); if (e) return e;
  e = make_maps(y, N, H, W, C, 1, b); if (e) return e; m = b;
  if constexpr (MODE == 1) { e = make_maps(src, N, H, W, C, 1, m); if (e) return e; }
  if constexpr (MODE == 3) { e = make_mask_maps(mask_src, N, H, W, C, m); if (e) return e; }
  auto kernel = sm100_packed_gconv32_ws_kernel<MODE>;
  static int sms[64] = {}; static cudaError_t status[64] = {}; static std::once_flag once[64];
  int dev; auto err = cudaGetDevice(&dev); if (err != cudaSuccess) return int(err); if (dev < 0 || dev >= 64) return -3;
  static int maxcl[64] = {};
  std::call_once(once[dev], [&] { status[dev] = cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
    if (status[dev] == cudaSuccess) status[dev] = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Storage<MODE>));
    if (status[dev] == cudaSuccess && WS64_CLUSTER > 8) status[dev] = cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    if (status[dev] == cudaSuccess && WS64_CLUSTER > 0) {
      cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(WS64_CLUSTER * 64); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = sizeof(Storage<MODE>);
      cudaLaunchAttribute at; at.id = cudaLaunchAttributeClusterDimension; at.val.clusterDim.x = WS64_CLUSTER; at.val.clusterDim.y = 1; at.val.clusterDim.z = 1;
      cfg.attrs = &at; cfg.numAttrs = 1;
      int n = 0; auto e = cudaOccupancyMaxActiveClusters(&n, (void const*)kernel, &cfg);
      maxcl[dev] = (e == cudaSuccess) ? n : 0; if (e != cudaSuccess) (void)cudaGetLastError();
      fprintf(stderr, "[sm100_packed_gconv32_ws] cluster %d: max active clusters %d (%d CTAs of %d SMs)\n", WS64_CLUSTER, maxcl[dev], maxcl[dev] * WS64_CLUSTER, sms[dev]);
    } });
  if (status[dev] != cudaSuccess) return int(status[dev]);
  constexpr int ROWS = Geo<MODE>::ROWS;
  static std::once_flag tab_once[64];
  std::call_once(tab_once[dev], [&] { fill_chunk_tables<ROWS>(MODE == 1 ? 1 : 0); });
  int64_t tiles = (int64_t(N) * (H + 1) + ROWS - 1) / ROWS, per_pair = tiles * (W / TW), items = per_pair * (C / 64);
  if (items >= (1ll << 31)) return -6;   // the incremental cursor keeps 32-bit coordinates
  int grid = int(std::min(items, int64_t(sms[dev] / WS64_GRIDDIV)));
#if WS64_LOCKSTEP
  { const int npairs = C / 64; int K = std::max(1, sms[dev] / npairs / WS64_GRIDDIV); K = int(std::min(int64_t(K), std::max(int64_t(1), per_pair)));
    if (WS64_CLUSTER > 0 && maxcl[dev] > 0) K = std::max(1, std::min(K, (maxcl[dev] * WS64_CLUSTER) / npairs));   // only co-resident clusters
    if (WS64_GRIDK > 0) K = WS64_GRIDK;
    grid = npairs * K; }
#endif
  if (WS64_CLUSTER > 0 && (grid % WS64_CLUSTER)) return -7;
  cutlass::ClusterLaunchParams params = {dim3(grid), dim3(NTHREADS), dim3(WS64_CLUSTER > 0 ? WS64_CLUSTER : 1), sizeof(Storage<MODE>), stream};
  auto st = cutlass::launch_kernel_on_cluster(params, (void const*)kernel, a, b, m, (uint16_t const*)pk, (uint16_t*)y, (uint8_t const*)mask_src,
                                              (uint8_t*)mask_in_out, (uint8_t*)mask_out_out, N, C, H, W, tiles, per_pair, items, alpha);
  if (st != cutlass::Status::kSuccess) { err = cudaGetLastError(); return err != cudaSuccess ? int(err) : -1; } return 0;
}
// The one entry point of this TU (the binding routes by geometry): src == nullptr -> lrelu forward (fprop_act);
// src != nullptr -> conv * slope(src) with the source panel loaded in place (fprop_slope).  0 = launched,
// > 0 = a cudaError_t, < 0 = a kernel-TU code (-2 geometry: W % 16 == 0 and C % 64 == 0 required; -3 the TMA
// image-stride limit; -6 more than 2^31 items).
extern "C" int sm100_packed_gconv32ws_run(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha, void const* src, cudaStream_t stream) {
  if (N < 1 || C < 64 || C % 64 || H < 1 || W < 16 || W % 16) return -2;
  if (int64_t(H) * W * C * 2 >= (1ll << 40)) return -3;
  if (src) return launch<1>(x, pk, y, N, H, W, C, alpha, src, nullptr, nullptr, nullptr, stream);
  return launch<0>(x, pk, y, N, H, W, C, alpha, nullptr, nullptr, nullptr, nullptr, stream);
}
// Forward with the output sign sidecar: 2 KB per item in the epilogue's lane layout ([group][quadrant][lane] x 8 B,
// bit 8 c + 2 j + e = sign of the stored bf16 output element), items = ceil(N (H + 1) / 14) * W / 16 * C / 64; read
// back by sm100_packed_gconv32ws_run_mask_lane (MODE 2) for conv * slope(y) where y is this forward's output.
extern "C" int64_t sm100_packed_gconv32ws_lane_mask_bytes(int N, int H, int W, int C) {
  const int64_t tiles = (int64_t(N) * (H + 1) + WS64_FROWS - 1) / WS64_FROWS;
  return tiles * (W / TW) * (C / 64) * MASK_BYTES;
}
extern "C" int sm100_packed_gconv32ws_run_act_mask(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha, void* mask_out, cudaStream_t stream) {
  if (N < 1 || C < 64 || C % 64 || H < 1 || W < 16 || W % 16 || !mask_out) return -2;
  if (int64_t(H) * W * C * 2 >= (1ll << 40)) return -3;
  return launch<0>(x, pk, y, N, H, W, C, alpha, nullptr, nullptr, nullptr, mask_out, stream);
}
extern "C" int sm100_packed_gconv32ws_run_mask_lane(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha, void const* mask, cudaStream_t stream) {
  if (N < 1 || C < 64 || C % 64 || H < 1 || W < 16 || W % 16 || !mask) return -2;
  if (int64_t(H) * W * C * 2 >= (1ll << 40)) return -3;
  return launch<2>(x, pk, y, N, H, W, C, alpha, nullptr, mask, nullptr, nullptr, stream);
}
// conv * slope(sign sidecar): `mask` = gemm_forward's SignSidecarStore output for the slope source, uint8
// [C/64][N H W][8] (bit c of pixel m's 8-B word for channel block cbi = the sign bit of channel 64 cbi + c).
// Same geometry rule and codes as sm100_packed_gconv32ws_run; bitwise what sm100_packed_gconv32ws_run(src) computes.
extern "C" int sm100_packed_gconv32ws_run_mask(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha, void const* mask, cudaStream_t stream) {
  if (N < 1 || C < 64 || C % 64 || H < 1 || W < 16 || W % 16 || !mask) return -2;
  if (int64_t(H) * W * C * 2 >= (1ll << 40)) return -3;
  return launch<3>(x, pk, y, N, H, W, C, alpha, nullptr, mask, nullptr, nullptr, stream);
}
} // namespace sm100_packed_gconv32_ws
