// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// FFN block operand pack (no fixed shapes).  ONE launch derives
// every kernel operand of a FeedForwardNetwork block from its three raw weights and the two gain vectors, in the
// canonical row / column order:
//   w1k [R1, Cin] bf16 = bf16(f1[r, k] * ig[k])
//   b1  [R1] fp32 = f1[r, K1-1], s1 [R1] fp32 = f1[r, K1-2] (noise blocks)
//   w2k [R2, K2] bf16 = bf16(f2)
//   w3k [R3, K3] bf16 = bf16(f3[r, k] * (gain2 * rg[r]))
// where f_i = scale_i * Normalize(center(W_i)) is EXACTLY the normweight kernel's row math (ops/normweight/
// normweight_kernel.cu nw_fwd_row: per-thread partial sums over k = t, t+NT, t+2NT, ... in that order, then the same
// block_sum tree, the same eps / rsqrtf / division and multiply order), so every value is bitwise the multi-launch
// derivation (normweight fwd -> gain multiplies -> .contiguous() copies -> bf16 casts) that tests/test_blockops.py
// runs as the oracle.  The backward (bop_bwd + bop_colsum) is the normweight backward (nw_bwd_row) on the gain-scaled
// fp32 cotangents plus the two gain gradients:
//   d ig[k] = sum_r g1[r, k] * f1[r, k]   (row products in bop_bwd, fixed-order column sum in bop_colsum)
//   d rg[r] = gain2 * sum_k g3[r, k] * f3[r, k]   (block_sum tree)
// Both gain gradients are fp32 sums in a fixed order that differs from torch's reduce kernels: association class.
//
// Row length: EVERY K >= 1 is served by the same kernel and the same launch.  A section (W1 / W2 / W3 have their own
// K) whose rows fit the register file, K <= KMAX = ITEMS_PER_THREAD * NT = 3072, keeps the row in registers
// (load_row / row_stats_reg: ONE global read per element); a longer row takes the generic thread-strided two-pass
// row (row_stats_gen: a mean pass, a sum-of-squares pass, an output pass -- nw_fwd_row verbatim).  The path is a
// function of the section's K alone (the descriptor carries K; the kernel tests K <= KMAX once per section, a
// uniform branch), never of the workload.  The two paths are bitwise-identical by construction: the register path
// accumulates xr[i] = x[t + i*NT] in i order under the predicate t + i*NT < K, which is the strided loop
// k = t, t+NT, ... of the generic path element for element (a predicated-out term adds NOTHING, not 0.f, so even
// the sign of a zero partial is the same), and both feed the same block_sum tree.  KMAX = 3072 is kept as the
// register capacity because it covers the 3x model's widest row (W3 [1536, 3072]) on the ONE-read path: the
// regression case (static_assert below); it is a performance boundary, not an admissibility boundary.
// Backward accepts every runtime row length. When all sections fit four values per thread and at least half
// the rows are centered, it retains gradients until centering is complete; otherwise it uses the original
// thread-strided row. bop_colsum is thread-strided over the runtime extents (int64 indices), with no capacity.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "blockops.h"

namespace {

constexpr int NT = 256;                          // threads per CTA; one CTA per weight row
constexpr int ITEMS_PER_THREAD = 12;             // register-resident row elements per thread: xr[i] = x[t + i*NT]
constexpr int KMAX = ITEMS_PER_THREAD * NT;      // 3072: the longest row the register path holds (longer rows: row_stats_gen)
static_assert(KMAX == 3072, "regression case: the 3x model's W3 rows (3072) must take the register-resident path");

__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  __syncthreads();
  if (l == 0) red[w] = v;
  __syncthreads();
  v = (threadIdx.x < NT / 32) ? red[threadIdx.x] : 0.f;
  if (w == 0) for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (threadIdx.x == 0) red[0] = v;
  __syncthreads();
  return red[0];
}

// ---------------------------------------------------------------------------- register-resident row (K <= KMAX)
// xr[i] = x[t + i*NT] for t + i*NT < K, zero beyond (never read: every consumer is predicated on k < K)
__device__ __forceinline__ void load_row(const float* x, int K, float (&xr)[ITEMS_PER_THREAD]) {
  #pragma unroll
  for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
    const int k = threadIdx.x + i * NT;
    xr[i] = (k < K) ? x[k] : 0.f;
  }
}

// forward row statistics from the register row: identical to nw_fwd_row (mean over the row, ||x - mean||, n, f).
// Every loop runs over the whole register array under the predicate k = t + i*NT < K (fully unrolled, so nvcc keeps
// xr in registers -- a runtime trip count or a per-thread count spills at 12 items); the predicated-out terms add
// nothing, which is exactly the generic path's strided per-thread partial order.
__device__ __forceinline__ void row_stats_reg(const float (&xr)[ITEMS_PER_THREAD], int K, int centered, float scale,
                                              float eps, float* red, float& mean, float& n, float& norm, float& f) {
  mean = 0.f;
  if (centered) {
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) if ((int)threadIdx.x + i * NT < K) s += xr[i];
    mean = block_sum(s, red) / (float)K;
  }
  float ss = 0.f;
  #pragma unroll
  for (int i = 0; i < ITEMS_PER_THREAD; ++i) if ((int)threadIdx.x + i * NT < K) { float v = xr[i] - mean; ss += v * v; }
  norm = sqrtf(block_sum(ss, red));
  n = eps + norm * rsqrtf((float)K);
  f = scale / n;
}

// ---------------------------------------------------------------------------- generic row (K > KMAX)
// forward row statistics by the thread-strided two-pass row of nw_fwd_row: per-thread partial sums over
// k = t, t+NT, ... (each pass re-reads the row from global memory), then block_sum.  No capacity: K is a runtime int.
__device__ __forceinline__ void row_stats_gen(const float* x, int K, int centered, float scale, float eps, float* red,
                                              float& mean, float& n, float& norm, float& f) {
  mean = 0.f;
  if (centered) {
    float s = 0.f;
    for (int64_t k = threadIdx.x; k < K; k += NT) s += x[k];
    mean = block_sum(s, red) / (float)K;
  }
  float ss = 0.f;
  for (int64_t k = threadIdx.x; k < K; k += NT) { float v = x[k] - mean; ss += v * v; }
  norm = sqrtf(block_sum(ss, red));
  n = eps + norm * rsqrtf((float)K);
  f = scale / n;
}

// one weight row of a section: the statistics by the path K selects, then out(k, v) for every k < K with
// v = (x[k] - mean) * f (== the normweight fp32 output of that element), then the row's (mean, n, norm) to st[0..2].
// Both paths produce the same mean / n / norm / f (see the header) and the same v per element, so `out` sees identical
// values whichever path ran; the register path issues out() in i order per thread, the generic path in k order per
// thread -- every element exactly once in both.
template <class Out>
__device__ __forceinline__ void pack_row(const float* x, int K, int centered, float scale, float eps, float* red,
                                         float* st, Out out) {
  float mean, n, norm, f;
  if (K <= KMAX) {
    float xr[ITEMS_PER_THREAD];
    load_row(x, K, xr);
    row_stats_reg(xr, K, centered, scale, eps, red, mean, n, norm, f);
    #pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
      const int k = threadIdx.x + i * NT;
      if (k < K) out((int64_t)k, (xr[i] - mean) * f);
    }
  } else {
    row_stats_gen(x, K, centered, scale, eps, red, mean, n, norm, f);
    for (int64_t k = threadIdx.x; k < K; k += NT) out(k, (x[k] - mean) * f);
  }
  if (threadIdx.x == 0) { st[0] = mean; st[1] = n; st[2] = norm; }
}

// backward row: identical to normweight's nw_bwd_row given the cotangent G(k) (fp32) of eff[k] = (x[k]-mean)*f.
// Thread-strided over K (k = t, t+NT, ...): no register array, no capacity beyond the runtime K.
template <class GF>
__device__ __forceinline__ void row_bwd(const float* x, int K, float mean, float n, float norm, float scale, int centered,
                                        float* gx, float* red, GF G) {
  float dot = 0.f;
  for (int64_t k = threadIdx.x; k < K; k += NT) dot += G(k) * (x[k] - mean);
  dot = block_sum(dot, red);
  const float a = scale / n;
  const float b = (norm > 0.f) ? (scale / (n * n)) * dot / (norm * sqrtf((float)K)) : 0.f;
  float gsum = 0.f;
  for (int64_t k = threadIdx.x; k < K; k += NT) { float v = a * G(k) - b * (x[k] - mean); gx[k] = v; gsum += v; }
  if (centered) {
    const float gm = block_sum(gsum, red) / (float)K;
    for (int64_t k = threadIdx.x; k < K; k += NT) gx[k] -= gm;
  }
}

// Centered rows that fit four values per thread can keep their gradients
// until the mean is known, avoiding an intermediate global store and reload.
// The caller guarantees K <= 4*NT; sums and rounding match row_bwd exactly.
template <class GF>
__device__ __forceinline__ void row_bwd_cached(const float* x, int K, float mean, float n, float norm, float scale,
                                               int centered, float* gx, float* red, GF G) {
  if (!centered) { row_bwd(x, K, mean, n, norm, scale, centered, gx, red, G); return; }
  float dot = 0.f;
  for (int64_t k = threadIdx.x; k < K; k += NT) dot += G(k) * (x[k] - mean);
  dot = block_sum(dot, red);
  const float a = scale / n;
  const float b = (norm > 0.f) ? (scale / (n * n)) * dot / (norm * sqrtf((float)K)) : 0.f;
  float v[4], gsum = 0.f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = threadIdx.x + i * NT;
    if (k >= K) break;
    v[i] = a * G(k) - b * (x[k] - mean);
    gsum += v[i];
  }
  const float gm = block_sum(gsum, red) / (float)K;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int k = threadIdx.x + i * NT;
    if (k >= K) break;
    gx[k] = v[i] - gm;
  }
}

// Share the section plumbing while preserving the original kernel's direct
// row_bwd calls and code generation. The two entries differ only in row math.
#define BOP_BWD_KERNEL(NAME, ROW_OP) \
__global__ void __launch_bounds__(NT) NAME(const BopDesc d) { \
  __shared__ float red[NT / 32]; \
  int r = blockIdx.x; \
  if (r < d.R1) { \
    const int K = d.K1, Cin = d.Cin; \
    const float* x = d.W1 + (int64_t)r * K; \
    const float* st = d.stats + (int64_t)3 * r; \
    const float mean = st[0], n = st[1], norm = st[2]; \
    const float* g1 = d.g1 + (int64_t)r * Cin; \
    const bool noise = d.has_noise != 0;   /* K == Cin + 2 */ \
    auto G = [&](int64_t k) -> float { \
      if (k < Cin) return g1[k] * (d.ig ? d.ig[k] : 1.f);          /* == (dw1 * input_gain) of MulBackward */ \
      if (k == K - 1) return d.gb1 ? d.gb1[r] : 0.f; \
      return (noise && d.gs1) ? d.gs1[r] : 0.f; \
    }; \
    ROW_OP(x, K, mean, n, norm, d.scale1, d.centered1, d.gW1 + (int64_t)r * K, red, G); \
    if (d.dig_scratch) { \
      const float f = d.scale1 / n; \
      float* sc = d.dig_scratch + (int64_t)r * Cin; \
      for (int64_t k = threadIdx.x; k < Cin; k += NT) sc[k] = g1[k] * ((x[k] - mean) * f);   /* == dw1 * f1 (fp32) */ \
    } \
    return; \
  } \
  r -= d.R1; \
  if (r < d.R2) { \
    const int K = d.K2; \
    const float* st = d.stats + (int64_t)3 * (d.R1 + r); \
    const float* g2 = d.g2 + (int64_t)r * K; \
    auto G = [&](int64_t k) -> float { return g2[k]; }; \
    ROW_OP(d.W2 + (int64_t)r * K, K, st[0], st[1], st[2], d.scale2, d.centered2, d.gW2 + (int64_t)r * K, red, G); \
    return; \
  } \
  r -= d.R2; \
  { \
    const int K = d.K3; \
    const float* x = d.W3 + (int64_t)r * K; \
    const float* st = d.stats + (int64_t)3 * (d.R1 + d.R2 + r); \
    const float mean = st[0], n = st[1], norm = st[2]; \
    const float g = d.gain2 * (d.rg ? d.rg[r] : 1.f); \
    const float* g3 = d.g3 + (int64_t)r * K; \
    auto G = [&](int64_t k) -> float { return g3[k] * g; };   /* == (dw3 * G) of MulBackward */ \
    if (d.drg) { \
      const float f = d.scale3 / n; \
      float acc = 0.f; \
      for (int64_t k = threadIdx.x; k < K; k += NT) acc += g3[k] * ((x[k] - mean) * f);   /* dw3 * f3 */ \
      acc = block_sum(acc, red); \
      if (threadIdx.x == 0) d.drg[r] = acc * d.gain2; \
    } \
    ROW_OP(x, K, mean, n, norm, d.scale3, d.centered3, d.gW3 + (int64_t)r * K, red, G); \
  } \
}

BOP_BWD_KERNEL(bop_bwd_cached, row_bwd_cached)

// One CTA per weight row over the three sections in order (rows [0, R1) = W1, [R1, R1+R2) = W2, the rest W3).  Every
// index into a [R, K] operand is (int64_t)r * K + k; the stats row is (int64_t)3 * flat_row.
__global__ void __launch_bounds__(NT) bop_fwd(const BopDesc d) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x;
  if (r < d.R1) {
    const int K = d.K1, Cin = d.Cin;
    __nv_bfloat16* o = d.w1k + (int64_t)r * Cin;
    const float* ig = d.ig; float* b1 = d.b1; float* s1 = d.s1; const int has_noise = d.has_noise;
    pack_row(d.W1 + (int64_t)r * K, K, d.centered1, d.scale1, d.eps, red, d.stats + (int64_t)3 * r,
             [&](int64_t k, float v) {                          // v == the normweight fp32 output f1[r, k]
               if (k < Cin) {
                 const float g = ig ? ig[k] : 1.f;
                 o[k] = __float2bfloat16(v * g);                 // == bf16(f1 * input_gain)
               } else if (k == K - 1) {
                 b1[r] = v;
               } else if (has_noise && k == K - 2) {
                 s1[r] = v;
               }
             });
    return;
  }
  r -= d.R1;
  if (r < d.R2) {
    const int K = d.K2;
    __nv_bfloat16* o = d.w2k + (int64_t)r * K;
    pack_row(d.W2 + (int64_t)r * K, K, d.centered2, d.scale2, d.eps, red, d.stats + (int64_t)3 * (d.R1 + r),
             [&](int64_t k, float v) { o[k] = __float2bfloat16(v); });
    return;
  }
  r -= d.R2;
  {
    const int K = d.K3;
    const float g = d.gain2 * (d.rg ? d.rg[r] : 1.f);       // == (gain2 * residual_gain)[r] in fp32
    __nv_bfloat16* o = d.w3k + (int64_t)r * K;
    pack_row(d.W3 + (int64_t)r * K, K, d.centered3, d.scale3, d.eps, red, d.stats + (int64_t)3 * (d.R1 + d.R2 + r),
             [&](int64_t k, float v) { o[k] = __float2bfloat16(v * g); });
  }
}

BOP_BWD_KERNEL(bop_bwd, row_bwd)
#undef BOP_BWD_KERNEL

// d ig[k] = sum_r scratch[r, k] in a FIXED order: 32 row groups (rows g, g+32, ...) summed sequentially per thread
// (8 rows per step), then the 32 partials combined in order.  8 columns per CTA (256 threads = 8 columns x 32
// groups) -> ceil(C / 8) CTAs.  Deterministic, independent of the grid; strided over the rows R and the columns C
// with int64 indices, no capacity of its own.
__global__ void __launch_bounds__(NT) bop_colsum(const float* __restrict__ sc, float* __restrict__ out, int R, int C) {
  __shared__ float part[32][8];
  const int64_t k = (int64_t)blockIdx.x * 8 + (threadIdx.x & 7);
  const int grp = threadIdx.x >> 3;
  float acc = 0.f;
  if (k < C) {
    int64_t r = grp;
    for (; r + 32 * 7 < R; r += 32 * 8) {
      float v[8];
      #pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = sc[(r + 32 * i) * C + k];
      #pragma unroll
      for (int i = 0; i < 8; ++i) acc += v[i];
    }
    for (; r < R; r += 32) acc += sc[r * C + k];
  }
  part[grp][threadIdx.x & 7] = acc;
  __syncthreads();
  if (grp == 0 && k < C) {
    float s = 0.f;
    #pragma unroll
    for (int g = 0; g < 32; ++g) s += part[g][threadIdx.x & 7];
    out[k] = s;
  }
}

}  // namespace

extern "C" int bop_kmax() { return KMAX; }

// grids: one CTA per flat row; the binding bounds R1 + R2 + R3 (through the stats element count) and C so that
// these unsigned grid extents cannot wrap (CUDA's grid.x limit is 2^31 - 1 CTAs).
extern "C" int bop_run_fwd(const BopDesc* d, cudaStream_t stream) {
  const int64_t rows = (int64_t)d->R1 + d->R2 + d->R3;
  bop_fwd<<<(unsigned)rows, NT, 0, stream>>>(*d);
  return (int)cudaGetLastError();
}

extern "C" int bop_run_bwd(const BopDesc* d, cudaStream_t stream) {
  const int64_t rows = (int64_t)d->R1 + d->R2 + d->R3;
  // A capacity and work-balance rule, independent of particular model shapes.
  // Uncentered rows do not benefit from delaying their gradient stores.
  const int64_t centered_rows = (d->centered1 ? (int64_t)d->R1 : 0) +
                                (d->centered2 ? (int64_t)d->R2 : 0) +
                                (d->centered3 ? (int64_t)d->R3 : 0);
  const bool cache = d->K1 <= 4 * NT && d->K2 <= 4 * NT && d->K3 <= 4 * NT &&
                     2 * centered_rows >= rows;
  if (cache) bop_bwd_cached<<<(unsigned)rows, NT, 0, stream>>>(*d);
  else       bop_bwd<<<(unsigned)rows, NT, 0, stream>>>(*d);
  return (int)cudaGetLastError();
}

extern "C" int bop_run_colsum(const float* sc, float* out, int R, int C, cudaStream_t stream) {
  const int64_t ctas = ((int64_t)C + 7) / 8;
  bop_colsum<<<(unsigned)ctas, NT, 0, stream>>>(sc, out, R, C);
  return (int)cudaGetLastError();
}
