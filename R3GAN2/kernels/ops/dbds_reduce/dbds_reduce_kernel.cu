// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

/* dbds_reduce_kernel.cu -- the production db / ds channel reductions of the FFN L1 backward.
 * ONE tree, no other route.
 *
 * For dz [M, C] BF16 (row-major, C % 4 == 0, M > 0) and noise [M] FP32:
 *     db[c] = sum_m dz[m, c]
 *     ds[c] = sum_m noise[m] * dz[m, c]
 * FP32 accumulation (fmaf at the leaf for ds; the noise is never quantized), FP32 outputs.
 *
 * The SWEEP tree (S-017, 2026-09-08): G = 1024 partials per channel, R = 16 rows per partial block, FOLD = 32.
 *   window w covers rows [w*G*R, (w+1)*G*R); partial b accumulates rows [w*G*R + b*R, +R) of every window
 *   ascending (rows within the block, then windows) - one fp32 accumulator per (channel, b);
 *   fold 1: sub[q] = sum of partials b in [32q, 32q+32) ascending;  fold 2: out = sum over q ascending.
 * Shape-deterministic (constants only, no dependence on the SM count) and hardware-independent, so a replay is
 * bitwise.  The thread mapping (a CTA covers whole rows, 4 channels per thread through one 8-byte load, all CTAs
 * sweep one address-ordered window) reaches the DRAM streaming rate (5.8 TB/s at M = 524288 on B200, flat read
 * ceiling 6.2).  Accuracy (relL2 vs fp64) is better than a slab tree or torch.sum because every serial chain is
 * short (M / (G * R) windows of 16 rows).
 *
 * WANT_DS = false is the noise-free (discriminator) form: the same partial kernel without the ds leaf,
 * so reduce_db(dz) == reduce_dbds(dz, noise)[0] bitwise. Db-only partials are compact and both folds
 * execute in one CTA with shared intermediates. All targets use this same two-launch implementation.
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int kVec = 4;                          /* channels per thread: one uint2 (8 B) load of 4 bf16 per row */
constexpr int kSweepG = 1024;                    /* partials per channel = the grid */
constexpr int kSweepR = 16;                      /* rows per partial block */
constexpr int kSweepFold = 32;                   /* fold 1 width */
constexpr int kSweepQ = kSweepG / kSweepFold;    /* 32 sub-partials; fold 2 width */
constexpr int kMaxThreads = 1024;                /* a CTA covers min(C / kVec, 1024) channel groups */

__device__ __forceinline__ uint2 ld4(const __nv_bfloat16* p) { return *reinterpret_cast<const uint2*>(p); }

template <bool WANT_DS>
__global__ void __launch_bounds__(kMaxThreads)
dbds_sweep_partial(const __nv_bfloat16* __restrict__ dz, const float* __restrict__ noise,
                   float* __restrict__ partial, int64_t M, int C)
{
    constexpr int R = kSweepR, G = kSweepG;
    const int b = static_cast<int>(blockIdx.x);
    const int ngroups = C / kVec;
    const int64_t wstep = static_cast<int64_t>(G) * R;
    for (int g = threadIdx.x; g < ngroups; g += blockDim.x) {
        const int c0 = g * kVec;
        float db[kVec], ds[kVec];
        #pragma unroll
        for (int k = 0; k < kVec; ++k) { db[k] = 0.f; ds[k] = 0.f; }
        int64_t r0 = static_cast<int64_t>(b) * R;
        for (; r0 + R <= M; r0 += wstep) {
            const __nv_bfloat16* p = dz + r0 * C + c0;
            uint2 v[R]; float nv[R];
            #pragma unroll
            for (int u = 0; u < R; ++u) v[u] = ld4(p + static_cast<int64_t>(u) * C);
            if (WANT_DS) {
                #pragma unroll
                for (int u = 0; u < R; ++u) nv[u] = noise[r0 + u];
            }
            #pragma unroll
            for (int u = 0; u < R; ++u) {
                const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v[u]);
                #pragma unroll
                for (int k = 0; k < kVec; ++k) {
                    const float z = __bfloat162float(h[k]);
                    db[k] += z;
                    if (WANT_DS) ds[k] = fmaf(nv[u], z, ds[k]);
                }
            }
        }
        for (int64_t i = r0; i < M && i < r0 + R; ++i) {      /* ragged tail block (M % R != 0) */
            const uint2 v = ld4(dz + i * C + c0);
            const float n = WANT_DS ? noise[i] : 0.f;
            const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&v);
            #pragma unroll
            for (int k = 0; k < kVec; ++k) {
                const float z = __bfloat162float(h[k]);
                db[k] += z;
                if (WANT_DS) ds[k] = fmaf(n, z, ds[k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < kVec; ++k) {
            const int64_t index = static_cast<int64_t>(b) * C + (c0 + k);
            if constexpr (!WANT_DS) {
                partial[index] = db[k];
            } else {
                partial[index * 2] = db[k];
                partial[index * 2 + 1] = ds[k];
            }
        }
    }
}

// The two ordered serial sums of the SWEEP tree, with their intermediate held in
// shared memory. Each eight-thread group computes one of 32 q partials; the
// first group then visits q in ascending order. No atomic or reassociation.
template <bool WANT_DS>
__global__ void __launch_bounds__(256)
dbds_sweep_finish(const float* __restrict__ partial, float* __restrict__ out, int C)
{
    constexpr int Channels = 8;
    __shared__ float sums[kSweepQ][Channels][WANT_DS ? 2 : 1];
    const int lane = threadIdx.x % Channels, q = threadIdx.x / Channels;
    const int c = blockIdx.x * Channels + lane;
    float db = 0.f, ds = 0.f;
    if (c < C) {
        #pragma unroll 8
        for (int j = q * kSweepFold; j < (q + 1) * kSweepFold; ++j) {
            const int64_t off = (static_cast<int64_t>(j) * C + c) * (WANT_DS ? 2 : 1);
            db += partial[off];
            if constexpr (WANT_DS) ds += partial[off + 1];
        }
    }
    sums[q][lane][0] = db;
    if constexpr (WANT_DS) sums[q][lane][1] = ds;
    __syncthreads();
    if (q == 0 && c < C) {
        db = 0.f; ds = 0.f;
        for (int j = 0; j < kSweepQ; ++j) {
            db += sums[j][lane][0];
            if constexpr (WANT_DS) ds += sums[j][lane][1];
        }
        out[c] = db;
        if constexpr (WANT_DS) out[static_cast<int64_t>(C) + c] = ds;
    }
}

} // namespace

/* Workspace elements (fp32): G*C*2 partial capacity.
 * The binding allocates enough for db+ds; the db-only leaf uses half the partial capacity. */
extern "C" int64_t r3gan2_dbds_sweep_pelems(int C) {
    return static_cast<int64_t>(kSweepG) * C * 2;
}

/* The one entry.  Preconditions (the binding's TORCH_CHECKs): M > 0, C % 4 == 0, dz 8-byte aligned, noise non-null
 * iff want_ds.  Returns the cudaError_t of the first failed launch as an int (0 = every launch was issued). */
extern "C" int r3gan2_dbds_sweep_run(
    const void* dz,
    const float* noise,
    float* partial,
    float* out,
    int64_t M,
    int C,
    int want_ds,
    void* stream_ptr) {

    if (C <= 0 || C % kVec != 0 || M <= 0 || (want_ds && noise == nullptr))
        return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ngroups = C / kVec;
    const int threads = ngroups < kMaxThreads ? ngroups : kMaxThreads;
    const __nv_bfloat16* dzb = reinterpret_cast<const __nv_bfloat16*>(dz);
    if (want_ds)
        dbds_sweep_partial<true><<<kSweepG, threads, 0, stream>>>(dzb, noise, partial, M, C);
    else
        dbds_sweep_partial<false><<<kSweepG, threads, 0, stream>>>(dzb, nullptr, partial, M, C);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);
    if (want_ds)
        dbds_sweep_finish<true><<<(C - 1) / 8 + 1, 256, 0, stream>>>(partial, out, C);
    else
        dbds_sweep_finish<false><<<(C - 1) / 8 + 1, 256, 0, stream>>>(partial, out, C);
    return static_cast<int>(cudaGetLastError());
}
