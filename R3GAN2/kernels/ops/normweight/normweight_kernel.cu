// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// Fused EffectiveWeight (MagnitudePreservingLayers.NormalizedWeight + caller scale/cast).
//   x_c = x - mean_row(x)            (if centered)
//   n   = eps + ||x_c||_2 / sqrt(K)  (fp32; Normalize(): torch.add(eps, norm, alpha=sqrt(rows/numel)) = eps + alpha*norm)
//   eff = scale * x_c / n            -> out dtype (fp32 or bf16)
// Backward (g = dL/d eff upcast to fp32):
//   g_c = (s/n) * g - (s/n^2) * x_c * <g, x_c> / (||x_c|| * sqrt(K))
//   g_x = g_c - mean_row(g_c)        (if centered)
// Multi-tensor: one launch normalizes many weights (descriptor table staged through PINNED memory + async copy).
// Single tensor: descriptor passed BY VALUE as a kernel argument (no host->device copy, no implicit sync).
// Association-class vs torch.linalg.vector_norm (cascade sum); certified by tests/test_normweight.py + a training gate.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

struct NwDesc {
  const float* x;        // raw weight fp32 [R, K]
  void* out;             // eff [R, K] (fp32 or bf16 per out_bf16)
  float* stats;          // [R, 3]: mean, n, ||x_c||
  const void* g;         // dL/deff (backward only; dtype per out_bf16)
  float* gx;             // dL/dx fp32 [R, K] (backward only)
  int R, K;
  int centered, out_bf16;
  float scale, eps;
  int row0;              // first flat row of this tensor
};

constexpr int NT = 256;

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

__device__ __forceinline__ int find_desc(const NwDesc* d, int nd, int row) {
  int lo = 0, hi = nd - 1;
  while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (d[mid].row0 <= row) lo = mid; else hi = mid - 1; }
  return lo;
}

__device__ __forceinline__ void nw_fwd_row(const NwDesc& d, int r, float* red) {
  const int K = d.K;
  const float* x = d.x + (int64_t)r * K;
  float mean = 0.f;
  if (d.centered) {
    float s = 0.f;
    for (int k = threadIdx.x; k < K; k += NT) s += x[k];
    mean = block_sum(s, red) / (float)K;
  }
  float ss = 0.f;
  for (int k = threadIdx.x; k < K; k += NT) { float v = x[k] - mean; ss += v * v; }
  const float norm = sqrtf(block_sum(ss, red));
  const float n = d.eps + norm * rsqrtf((float)K);
  const float f = d.scale / n;
  if (d.out_bf16) {
    __nv_bfloat16* o = (__nv_bfloat16*)d.out + (int64_t)r * K;
    for (int k = threadIdx.x; k < K; k += NT) o[k] = __float2bfloat16((x[k] - mean) * f);
  } else {
    float* o = (float*)d.out + (int64_t)r * K;
    for (int k = threadIdx.x; k < K; k += NT) o[k] = (x[k] - mean) * f;
  }
  if (threadIdx.x == 0) { d.stats[3 * r] = mean; d.stats[3 * r + 1] = n; d.stats[3 * r + 2] = norm; }
}

__device__ __forceinline__ void nw_bwd_row(const NwDesc& d, int r, float* red) {
  const int K = d.K;
  const float* x = d.x + (int64_t)r * K;
  const float mean = d.stats[3 * r], n = d.stats[3 * r + 1], norm = d.stats[3 * r + 2];
  const __nv_bfloat16* gb = d.out_bf16 ? (const __nv_bfloat16*)d.g + (int64_t)r * K : nullptr;
  const float* gf = d.out_bf16 ? nullptr : (const float*)d.g + (int64_t)r * K;
  auto G = [&](int k) { return d.out_bf16 ? __bfloat162float(gb[k]) : gf[k]; };
  float dot = 0.f;
  for (int k = threadIdx.x; k < K; k += NT) dot += G(k) * (x[k] - mean);
  dot = block_sum(dot, red);
  const float a = d.scale / n;
  const float b = (norm > 0.f) ? (d.scale / (n * n)) * dot / (norm * sqrtf((float)K)) : 0.f;
  float* gx = d.gx + (int64_t)r * K;
  float gsum = 0.f;
  for (int k = threadIdx.x; k < K; k += NT) { float v = a * G(k) - b * (x[k] - mean); gx[k] = v; gsum += v; }
  if (d.centered) {
    const float gm = block_sum(gsum, red) / (float)K;
    for (int k = threadIdx.x; k < K; k += NT) gx[k] -= gm;
  }
}

// S-024 (2026-09-08): register-resident forward. Same per-thread partial order (k = t, t+NT, ...), same block_sum
// tree -> bitwise-identical to nw_fwd_row; the row is loaded ONCE into registers (was 3 dependent passes), the
// next row's loads are issued before the current row's reductions, and the grid runs 8 CTAs/SM (was 4).
// KMAX: rows up to 8*NT = 2048 elements take this path; longer rows fall back to nw_fwd_row (bitwise-identical).
// A batched call (effective_weights) picks the path from max_k over the batch: the 1x / 2x FFN weights (K <= 2049)
// take it, a 3x block (W3 rows K = 3072) sends its whole batch down the generic path.
constexpr int NW_KMAX = 8 * NT;
__device__ __forceinline__ void nw_fwd_row_fast(const NwDesc& d, int r, float* red, float (&xr)[8], int nk) {
  // xr[i] = x[t + i*NT] for i < nk (already loaded by the caller)
  const int K = d.K;
  float mean = 0.f;
  if (d.centered) {
    float s = 0.f;
    for (int i = 0; i < nk; ++i) s += xr[i];
    mean = block_sum(s, red) / (float)K;
  }
  float ss = 0.f;
  for (int i = 0; i < nk; ++i) { float v = xr[i] - mean; ss += v * v; }
  const float norm = sqrtf(block_sum(ss, red));
  const float n = d.eps + norm * rsqrtf((float)K);
  const float f = d.scale / n;
  if (d.out_bf16) {
    __nv_bfloat16* o = (__nv_bfloat16*)d.out + (int64_t)r * K;
    for (int i = 0; i < nk; ++i) o[threadIdx.x + i * NT] = __float2bfloat16((xr[i] - mean) * f);
  } else {
    float* o = (float*)d.out + (int64_t)r * K;
    for (int i = 0; i < nk; ++i) o[threadIdx.x + i * NT] = (xr[i] - mean) * f;
  }
  if (threadIdx.x == 0) { d.stats[3 * r] = mean; d.stats[3 * r + 1] = n; d.stats[3 * r + 2] = norm; }
}
__device__ __forceinline__ int nw_load_row(const NwDesc& d, int r, float (&xr)[8]) {
  const int K = d.K;
  const float* x = d.x + (int64_t)r * K;
  int nk = 0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k = threadIdx.x + i * NT;
    if (k < K) { xr[i] = x[k]; nk = i + 1; } else xr[i] = 0.f;
  }
  return nk;
}

// multi-tensor: descriptor table in device memory (staged through pinned memory, async)
__global__ void __launch_bounds__(NT) nw_fwd(const NwDesc* __restrict__ descs, int nd, int total_rows) {
  __shared__ float red[NT / 32];
  for (int row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const NwDesc d = descs[find_desc(descs, nd, row)];
    nw_fwd_row(d, row - d.row0, red);
  }
}
__global__ void __launch_bounds__(NT) nw_fwd_fast(const NwDesc* __restrict__ descs, int nd, int total_rows) {
  __shared__ float red[NT / 32];
  int row = blockIdx.x;
  if (row >= total_rows) return;
  int di = find_desc(descs, nd, row);
  NwDesc d = descs[di];
  float xr[8]; int nk = nw_load_row(d, row - d.row0, xr);
  for (; row < total_rows; row += gridDim.x) {
    const int nrow = row + gridDim.x;
    float xn[8]; int nkn = 0; NwDesc dn = d; int din = di;
    if (nrow < total_rows) {                       // prefetch the next row (independent loads) before reducing this one
      din = find_desc(descs, nd, nrow); dn = descs[din];
      nkn = nw_load_row(dn, nrow - dn.row0, xn);
    }
    nw_fwd_row_fast(d, row - d.row0, red, xr, nk);
    #pragma unroll
    for (int i = 0; i < 8; ++i) xr[i] = xn[i];
    nk = nkn; d = dn; di = din;
  }
}
__global__ void __launch_bounds__(NT) nw_bwd(const NwDesc* __restrict__ descs, int nd, int total_rows) {
  __shared__ float red[NT / 32];
  for (int row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const NwDesc d = descs[find_desc(descs, nd, row)];
    nw_bwd_row(d, row - d.row0, red);
  }
}
// single tensor: descriptor by value as a kernel argument (no host->device table, no sync)
__global__ void __launch_bounds__(NT) nw_fwd1(const NwDesc d) {
  __shared__ float red[NT / 32];
  for (int r = blockIdx.x; r < d.R; r += gridDim.x) nw_fwd_row(d, r, red);
}
__global__ void __launch_bounds__(NT) nw_fwd1_fast(const NwDesc d) {
  __shared__ float red[NT / 32];
  int r = blockIdx.x;
  if (r >= d.R) return;
  float xr[8]; int nk = nw_load_row(d, r, xr);
  for (; r < d.R; r += gridDim.x) {
    const int rn = r + gridDim.x;
    float xn[8]; int nkn = 0;
    if (rn < d.R) nkn = nw_load_row(d, rn, xn);
    nw_fwd_row_fast(d, r, red, xr, nk);
    #pragma unroll
    for (int i = 0; i < 8; ++i) xr[i] = xn[i];
    nk = nkn;
  }
}
__global__ void __launch_bounds__(NT) nw_bwd1(const NwDesc d) {
  __shared__ float red[NT / 32];
  for (int r = blockIdx.x; r < d.R; r += gridDim.x) nw_bwd_row(d, r, red);
}

}  // namespace

// fast forward path (S-024): all rows <= NW_KMAX (checked by the caller via max_k); longer rows take the generic row loop.
extern "C" int normweight_run(int backward, const void* descs, int nd, int total_rows, int sms, void* stream_, int max_k, int fast) {
  auto stream = (cudaStream_t)stream_;
  const bool use_fast = fast && !backward && max_k <= NW_KMAX;
  const int per_sm = use_fast ? 8 : 4;
  int grid = total_rows < per_sm * sms ? total_rows : per_sm * sms;
  if (grid < 1) grid = 1;
  if (backward)      nw_bwd<<<grid, NT, 0, stream>>>((const NwDesc*)descs, nd, total_rows);
  else if (use_fast) nw_fwd_fast<<<grid, NT, 0, stream>>>((const NwDesc*)descs, nd, total_rows);
  else               nw_fwd<<<grid, NT, 0, stream>>>((const NwDesc*)descs, nd, total_rows);
  return (int)cudaGetLastError();
}
extern "C" int normweight_run1(int backward, const void* desc, int sms, void* stream_, int fast) {
  auto stream = (cudaStream_t)stream_;
  const NwDesc d = *(const NwDesc*)desc;
  const bool use_fast = fast && !backward && d.K <= NW_KMAX;
  const int per_sm = use_fast ? 8 : 4;
  int grid = d.R < per_sm * sms ? d.R : per_sm * sms;
  if (grid < 1) grid = 1;
  if (backward)      nw_bwd1<<<grid, NT, 0, stream>>>(d);
  else if (use_fast) nw_fwd1_fast<<<grid, NT, 0, stream>>>(d);
  else               nw_fwd1<<<grid, NT, 0, stream>>>(d);
  return (int)cudaGetLastError();
}
