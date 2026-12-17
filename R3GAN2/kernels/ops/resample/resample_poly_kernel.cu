// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// resample_poly_kernel.cu (kernels/ops/resample) — NHWC bf16/fp32 POLYPHASE (channel-changing) 2x resamplers with 16-B
// channel vectors: the DESIGNATED implementation of the ratio-2 / ratio-4 width transitions (api.py), the
// numerics of the v6.3 strict plugin's `resample_r3gan_modern_polyphase*` kernels, which read one 2-byte value per
// thread.  Same idea as resample_kernel.cu (S-006/S-031): one 16-B cp.async per channel vector into a zero-filled
// shared-memory tile, unpack each vector ONCE per use-row, fp32 FMA chains in exactly the strict kernel's tap order,
// one RNE pack per output vector, deterministic fixed-order dgain.
//
// Admissibility is GENERAL (no shape list): any N <= 65535 (grid.z), any H, W >= 1 (even for the high->low family),
// any channel count whose NARROW side (CO for low->high, CI for high->low) is a multiple of the 16-B channel vector
// (8 bf16 / 4 fp32; the CTA's channel-block loop covers any multiple, partial tiles are guarded per lane).  The one
// filter geometry instantiated is K = 3 (the model's in-place 3-tap lowpass, CreateLowpassKernel(Inplace=True)); the
// launcher reports any other combination with a nonzero code and the binding RAISES -- there is no other route.
//
// Operators (r = channel ratio 2 or 4, K x K odd filter f, s = scalar gain; strict FP32 references in the .py):
//   A_up : [N, rC, H, W] -> [N, C, 2H, 2W]     y = s * B(P(x))      (P: phase expand + pixel shuffle, B: depthwise filter)
//   A_dn : [N, C, 2H, 2W] -> [N, rC, H, W]     y = s * R(U(B(x)))   (U: pixel unshuffle, R: r=2 phase pair average)
// and their transposes.  Two kernel families by data direction:
//   family LH (low -> high): A_up (TRANSPOSE=0) and A_dn^T (TRANSPOSE=1, filter flipped, r=2 coefficient 1/2)
//   family HL (high -> low): A_dn (TRANSPOSE=0) and A_up^T (TRANSPOSE=1, filter flipped, r=2 single chain over both phases)
// GAIN_MODE 1 = per-input-channel gain folded into the unpack, 2 = per-output-channel gain after the chain; DGAIN
// accumulates dgain[c] += other[c] * (chain * s) at output coordinates (the gain-grad / backward_both fusions).
//
// Tuning record (B200, 2026-09-11; every step re-certified bitwise): conflict-free [(pix*R+j)*8+cv] tile layout
// (+2x on r=4 low->high); gains/`other` read before the tap loop instead of at the store (up-transpose r=4 +1.2x);
// dgain partials in padded smem [pl][e*8+cv]; filter taps in registers; 3 CTAs/SM launch bounds (+5..30 %, the
// fused backward most).  Measured and rejected: input gains in smem (-10..-25 %), two-group cp.async staging (0..-7 %),
// phase-aware unpack (no change: the compiler already drops the unused unpacks).
//
// Bitwise contract vs the strict kernel (polyphase_compute_value): per output element the fp32 chain is
//   acc = fma(x' , f[fy][fx], acc) over fy outer, fx inner  (x' = x * gain_in, or 0.5f * x' for A_dn^T r=2)
//   r=2 A_dn: acc = fma(0.5f, chain(q=1), 0.5f * chain(q=0));  r=2 A_up^T: one chain, q=0 taps then q=1 taps
//   out = (acc [* gain_out]) * s, RNE to bf16.  Out-of-image taps are zero-filled (fma(0, f, acc) == acc).
#include <cstdint>
#include <mutex>
#include <cuda_runtime.h>

struct RpParams {
  const void* x; void* y; const void* other; const float* gain; float* dgain_partial;
  int N, H, W;                  // x spatial
  int CI, CO;                   // x / y channels
  int OH, OW;                   // y spatial
  const float* fdev;            // fp32 [K][K] raw filter (device)
  float gain_s;
  int gain_scalar;              // gain has one element (broadcast)
  int fused_assoc;              // output-gain association: 0 = (acc * gain) * s (strict plain apply), 1 = (acc * s) * gain (strict fused tiled backward)
  int tiles_x, tiles_y, ncb;
};

template <class T> struct RpVec;
template <> struct RpVec<uint16_t> { static constexpr int VEC = 8; };
template <> struct RpVec<float>    { static constexpr int VEC = 4; };

__device__ __forceinline__ void rp_unpack(const uint4& v, float* out, uint16_t*) {   // 8 bf16 -> 8 fp32 (1 op each)
  out[0] = __uint_as_float(v.x << 16); out[1] = __uint_as_float(v.x & 0xffff0000u);
  out[2] = __uint_as_float(v.y << 16); out[3] = __uint_as_float(v.y & 0xffff0000u);
  out[4] = __uint_as_float(v.z << 16); out[5] = __uint_as_float(v.z & 0xffff0000u);
  out[6] = __uint_as_float(v.w << 16); out[7] = __uint_as_float(v.w & 0xffff0000u);
}
__device__ __forceinline__ void rp_unpack(const uint4& v, float* out, float*) {
  out[0] = __uint_as_float(v.x); out[1] = __uint_as_float(v.y); out[2] = __uint_as_float(v.z); out[3] = __uint_as_float(v.w);
}
__device__ __forceinline__ uint4 rp_pack(const float* a, uint16_t*) {
  uint32_t w[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w[i]) : "f"(a[2 * i + 1]), "f"(a[2 * i]));
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint4 rp_pack(const float* a, float*) {
  return make_uint4(__float_as_uint(a[0]), __float_as_uint(a[1]), __float_as_uint(a[2]), __float_as_uint(a[3]));
}

__device__ __forceinline__ void rp_cp_async16(uint32_t smem, const void* src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smem), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

// Compile-time floor division for the low-res window geometry (a may be negative).
__host__ __device__ constexpr int rp_floordiv2(int a) { return (a >= 0) ? (a / 2) : -((-a + 1) / 2); }

// bf16 at 16-bit position pos (0..7) of a uint4, as fp32 (one integer op); fp32 element pos (0..3).
__device__ __forceinline__ float rp_at(const uint4& v, int pos, uint16_t*) {
  const uint32_t w = (pos >> 1) == 0 ? v.x : (pos >> 1) == 1 ? v.y : (pos >> 1) == 2 ? v.z : v.w;
  return (pos & 1) ? __uint_as_float(w & 0xffff0000u) : __uint_as_float(w << 16);
}
__device__ __forceinline__ float rp_at(const uint4& v, int pos, float*) {
  return __uint_as_float(pos == 0 ? v.x : pos == 1 ? v.y : pos == 2 ? v.z : v.w);
}

// Low->high window geometry: does window row rr (col cc) of a 2x2 output block carry any tap of phase py (px)?
// (K=3: the edge rows/cols carry one phase only, so half their sub-channels are never read; the fills below
// are guarded by these predicates and the compiler drops the dead unpacks.)
template <int K> __host__ __device__ constexpr bool rp_lh_phase_used(int rr, int ph) {
  constexpr int RY = K / 2, A_LO = rp_floordiv2(-RY);
  for (int o = 0; o < 2; ++o)
    for (int f = 0; f < K; ++f) {
      const int h = o + f - RY;
      if (rp_floordiv2(h) - A_LO == rr && (h & 1) == ph) return true;
    }
  return false;
}

constexpr int RP_NL = 32;   // pixel lanes per CTA (x 8 channel-vector lanes = 256 threads)

// =====================================================================================================================
// Family LH (low -> high): A_up and A_dn^T.  CTA = 8 output channel vectors (CB_OUT = 8*VEC output channels, whose
// R*CB_OUT input channels are R*8 consecutive input vectors) x a TO x TO output tile (TO/2 x TO/2 low-res pixels).
// Each pixel lane owns 2x2 output blocks = the 4 phases of one low-res pixel; its window is WR x WR low-res pixels.
// =====================================================================================================================
// Occupancy floor per variant: 3 CTAs/SM (<= 80 registers) measured 1.1-1.8x faster than the compiler's default
// (2 CTAs) on every variant except the two-pass r=2 5x5 up-transpose, which needs ~180 registers and would spill 2 KB.
template <int FAM, int R, int K, bool TRANSPOSE> struct RpMinBlocks {
  static constexpr int value = (FAM == 1 && R == 2 && K == 5 && TRANSPOSE) ? 1 : 3;
};
template <class T, int R, int K, int TO, int GAIN_MODE, bool DGAIN, bool WRITE_Y, bool TRANSPOSE>
__global__ void __launch_bounds__(RP_NL * 8, (RpMinBlocks<0, R, K, TRANSPOSE>::value))
rp_low_to_high(RpParams p)
{
  constexpr int VEC = RpVec<T>::VEC, CB_OUT = 8 * VEC, RY = K / 2;
  constexpr int A_LO = rp_floordiv2(-RY), A_HI = rp_floordiv2(1 + RY), WR = A_HI - A_LO + 1;   // 3 (K=3,5), 5 (K=7)
  constexpr int TL = TO / 2, TI = TL + WR - 1;                       // low-res pixels per tile side / staged window side
  constexpr int NBLK = TL * TL, BPL = NBLK / RP_NL;
  static_assert(NBLK % RP_NL == 0, "blocks must tile the lanes");
  constexpr int NV = R * VEC;                                          // input channels per output vector
  extern __shared__ __align__(16) uint4 sx[];                          // [TI*TI][R][8 cvec lanes] vectors (cv fastest: conflict-free)
  __shared__ float sf[K][K];
  __shared__ float sdg[RP_NL][CB_OUT];
  const int tid = threadIdx.x, cv = tid & 7, pl = tid >> 3;
  if (tid < K * K) { const int fy = tid / K, fx = tid % K; sf[fy][fx] = TRANSPOSE ? p.fdev[(K - 1 - fy) * K + (K - 1 - fx)] : p.fdev[fy * K + fx]; }
  const int cbi = blockIdx.x % p.ncb, tile = blockIdx.x / p.ncb, n = blockIdx.z;
  const int tx = tile % p.tiles_x, ty = tile / p.tiles_x;
  const int oc0 = cbi * CB_OUT + cv * VEC;                              // this lane's first output channel
  const bool cv_ok = oc0 < p.CO;
  const int ic0 = oc0 * R;                                             // its first input channel
  const int tileOutX = tx * TO, tileOutY = ty * TO;
  const int inX0 = tileOutX / 2 + A_LO, inY0 = tileOutY / 2 + A_LO;   // staged window origin (low-res)
  const T* xp = reinterpret_cast<const T*>(p.x); T* yp = reinterpret_cast<T*>(p.y); const T* op = reinterpret_cast<const T*>(p.other);
  const size_t img_in = (size_t)n * p.H * p.W * p.CI, img_out = (size_t)n * p.OH * p.OW * p.CO;
  // Two cp.async groups: the window rows the first block pass (jb = 0: block rows 0..TL/BPL-1) needs land first,
  // the rest overlaps that pass's compute.
#ifndef RP_SPLIT_STAGE
#define RP_SPLIT_STAGE 0     // 1 = stage the tile in two cp.async groups and compute on the first half early: measured neutral
#endif                       //     to -7 % on the B200 (the extra barrier costs more than the overlap buys), so off
  constexpr int ROWS_G0 = RP_SPLIT_STAGE ? ((TL / BPL) + WR - 1) : TI;
  {
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sx);
    constexpr int NVEC_ROW = TI * 8 * R;
    auto stage_rows = [&](int r0, int r1) {
      for (int i = tid + r0 * NVEC_ROW; i < r1 * NVEC_ROW; i += RP_NL * 8) {
        const int cvv = i & 7, j = (i >> 3) % R, pix = i / (8 * R);
        const int py_ = pix / TI, px_ = pix % TI;
        const int iy = inY0 + py_, ix = inX0 + px_;
        const int ic = (cbi * CB_OUT + cvv * VEC) * R + j * VEC;
        const bool inb = (iy >= 0) & (iy < p.H) & (ix >= 0) & (ix < p.W) & (ic < p.CI);
        const T* src = inb ? (xp + img_in + ((size_t)iy * p.W + ix) * p.CI + ic) : xp;
        rp_cp_async16(sbase + (uint32_t)i * 16u, src, inb);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage_rows(0, ROWS_G0);
    if constexpr (ROWS_G0 < TI) stage_rows(ROWS_G0, TI);
  }
  // input gains stay in registers (NV = 32 for r=4): reading them from shared memory per use measured -10..-25 %
  float gin[NV], gout[VEC];
  #pragma unroll
  for (int k = 0; k < NV; ++k) gin[k] = 1.f;
  #pragma unroll
  for (int k = 0; k < VEC; ++k) gout[k] = 1.f;
  if (cv_ok) {
    if constexpr (GAIN_MODE == 1) { for (int k = 0; k < NV; ++k) gin[k] = p.gain[p.gain_scalar ? 0 : ic0 + k]; }
    if constexpr (GAIN_MODE == 2) { for (int k = 0; k < VEC; ++k) gout[k] = p.gain[p.gain_scalar ? 0 : oc0 + k]; }
  }
  float dg[VEC];
  #pragma unroll
  for (int k = 0; k < VEC; ++k) dg[k] = 0.f;
  if constexpr (ROWS_G0 < TI) asm volatile("cp.async.wait_group 1;" ::: "memory"); else asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float fr[K][K];                                                      // filter taps in registers (no LDS per tap)
  #pragma unroll
  for (int fy = 0; fy < K; ++fy)
    #pragma unroll
    for (int fx = 0; fx < K; ++fx) fr[fy][fx] = sf[fy][fx];
  const size_t ostep_row = (size_t)p.OW * p.CO;
  #pragma unroll
  for (int jb = 0; jb < BPL; ++jb) {
    if constexpr (ROWS_G0 < TI) { if (jb == 1) { asm volatile("cp.async.wait_all;" ::: "memory"); __syncthreads(); } }
    const int b = pl + RP_NL * jb, bx = b % TL, by = b / TL;
    const int oy0 = tileOutY + 2 * by, ox0 = tileOutX + 2 * bx;
    if (!cv_ok || oy0 >= p.OH || ox0 >= p.OW) continue;
    uint4 ov[2][2];
    if constexpr (DGAIN) {
      #pragma unroll
      for (int orow = 0; orow < 2; ++orow)
        #pragma unroll
        for (int ocol = 0; ocol < 2; ++ocol) {
          const bool okk = (oy0 + orow < p.OH) && (ox0 + ocol < p.OW);
          const size_t off = img_out + (size_t)(oy0 + (okk ? orow : 0)) * ostep_row + (size_t)(ox0 + (okk ? ocol : 0)) * p.CO + oc0;
          ov[orow][ocol] = *reinterpret_cast<const uint4*>(op + off);
        }
    }
    float acc[2][2][VEC];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
      #pragma unroll
      for (int c = 0; c < 2; ++c)
        #pragma unroll
        for (int k = 0; k < VEC; ++k) acc[a][c][k] = 0.f;
    // Window rows rr = 0..WR-1 (low-res row by + A_LO + rr).  Per row: the raw R vectors of the WR columns, then the
    // phase-separated fp32 values xph[col][phase][k] filled ONLY for the (row, col, phase) combinations the taps of
    // this row read (compile-time predicates), with the input gain folded in.
    //   R=4: input channel of (output k, phase ph = 2py+px) is 4k+ph -> vector k/2, position 4(k&1)+ph
    //   R=2: input channel of (k, sel) is 2k+sel with sel = px (even k) / py (odd k) -> vector k/4, position 2(k&3)+sel
    #pragma unroll
    for (int rr = 0; rr < WR; ++rr) {
      uint4 raw[WR][R];
      #pragma unroll
      for (int cc = 0; cc < WR; ++cc) {
        const int pix = (by + rr) * TI + (bx + cc);
        #pragma unroll
        for (int j = 0; j < R; ++j) raw[cc][j] = sx[(pix * R + j) * 8 + cv];
      }
      float xph[WR][R][VEC];
      #pragma unroll
      for (int cc = 0; cc < WR; ++cc) {
        #pragma unroll
        for (int ph = 0; ph < R; ++ph) {
          #pragma unroll
          for (int k = 0; k < VEC; ++k) {
            bool used;
            int ic_rel, vec, pos;
            if constexpr (R == 4) {
              used = rp_lh_phase_used<K>(rr, ph >> 1) && rp_lh_phase_used<K>(cc, ph & 1);
              ic_rel = 4 * k + ph; vec = k / 2; pos = 4 * (k & 1) + ph;
            } else {
              used = ((k & 1) == 0) ? rp_lh_phase_used<K>(cc, ph) : rp_lh_phase_used<K>(rr, ph);
              ic_rel = 2 * k + ph; vec = k / 4; pos = 2 * (k & 3) + ph;
            }
            if constexpr (RpVec<T>::VEC == 4) { vec = ic_rel / 4; pos = ic_rel % 4; }
            if (!used) { xph[cc][ph][k] = 0.f; continue; }
            float v = rp_at(raw[cc][vec], pos, (T*)nullptr);
            if constexpr (GAIN_MODE == 1) v *= gin[ic_rel];
            if constexpr (TRANSPOSE && R == 2) v *= 0.5f;                  // A_dn^T: coefficient 1/2 on the r=2 phase pairs
            xph[cc][ph][k] = v;
          }
        }
      }
      // taps of output (orow, ocol): fy -> high-res row offset h = orow + fy - RY -> window row floor(h/2) - A_LO, phase h&1
      #pragma unroll
      for (int orow = 0; orow < 2; ++orow) {
        #pragma unroll
        for (int fy = 0; fy < K; ++fy) {
          const int h = orow + fy - RY;
          const int wrow = rp_floordiv2(h) - A_LO, py = h & 1;
          if (wrow != rr) continue;
          #pragma unroll
          for (int ocol = 0; ocol < 2; ++ocol) {
            #pragma unroll
            for (int fx = 0; fx < K; ++fx) {
              const int w = ocol + fx - RY;
              const int wcol = rp_floordiv2(w) - A_LO, px = w & 1;
              const float fv = fr[fy][fx];
              #pragma unroll
              for (int k = 0; k < VEC; ++k) {
                int ph;
                if constexpr (R == 4) ph = 2 * py + px;
                else ph = ((oc0 + k) & 1) ? py : px;                     // even channel: horizontal phase, odd: vertical
                acc[orow][ocol][k] = fmaf(xph[wcol][ph][k], fv, acc[orow][ocol][k]);
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (int orow = 0; orow < 2; ++orow) {
      if (oy0 + orow >= p.OH) continue;
      #pragma unroll
      for (int ocol = 0; ocol < 2; ++ocol) {
        if (ox0 + ocol >= p.OW) continue;
        const size_t off = img_out + (size_t)(oy0 + orow) * ostep_row + (size_t)(ox0 + ocol) * p.CO + oc0;
        if constexpr (DGAIN) {
          float o[8]; rp_unpack(ov[orow][ocol], o, (T*)nullptr);
          #pragma unroll
          for (int k = 0; k < VEC; ++k) dg[k] += o[k] * (acc[orow][ocol][k] * p.gain_s);
        }
        if constexpr (WRITE_Y) {
          float outv[8];
          #pragma unroll
          for (int k = 0; k < VEC; ++k) {
            float a0 = acc[orow][ocol][k];
            if constexpr (GAIN_MODE == 2) {
              const float g = gout[k];
              a0 = p.fused_assoc ? (a0 * p.gain_s) * g : (a0 * g) * p.gain_s;
            } else {
              a0 *= p.gain_s;
            }
            outv[k] = a0;
          }
          *reinterpret_cast<uint4*>(yp + off) = rp_pack(outv, (T*)nullptr);
        }
      }
    }
  }
  if constexpr (DGAIN) {
    #pragma unroll
    for (int k = 0; k < VEC; ++k) sdg[pl][cv * VEC + k] = dg[k];
    __syncthreads();
    if (tid < CB_OUT && cbi * CB_OUT + tid < p.CO) {
      float s = 0.f;
      #pragma unroll 8
      for (int l = 0; l < RP_NL; ++l) s += sdg[l][tid];
      p.dgain_partial[((size_t)n * (p.tiles_x * p.tiles_y) + tile) * p.CO + cbi * CB_OUT + tid] = s;
    }
  }
}

// =====================================================================================================================
// Family HL (high -> low): A_dn and A_up^T.  CTA = 8 INPUT channel vectors (CB_IN = 8*VEC input channels -> R*CB_IN
// output channels, R consecutive output vectors per input vector) x a TO x TO low-res output tile.  Each pixel lane owns
// one output pixel (all 4 phases) at a time; its window is (K+1) x (K+1) high-res pixels.
// =====================================================================================================================
template <class T, int R, int K, int TO, int GAIN_MODE, bool DGAIN, bool WRITE_Y, bool TRANSPOSE>
__global__ void __launch_bounds__(RP_NL * 8, (RpMinBlocks<1, R, K, TRANSPOSE>::value))
rp_high_to_low(RpParams p)
{
  constexpr int VEC = RpVec<T>::VEC, CB_IN = 8 * VEC, CB_OUT = R * CB_IN, RY = K / 2, WB = K + 1;
  constexpr int TIH = 2 * TO + K - 1;                                   // staged high-res window side
  constexpr int NPIX = TO * TO, PPL = NPIX / RP_NL;
  static_assert(NPIX % RP_NL == 0, "pixels must tile the lanes");
  constexpr int NVO = R * VEC;                                          // output channels per lane
  extern __shared__ __align__(16) uint4 sx[];                          // [TIH*TIH][8] vectors
  __shared__ float sf[K][K];
  __shared__ float sdg[RP_NL][CB_OUT + 8];                             // [pl][e*8 + cv] (+8 pad): the 32 lanes of a warp hit 32 distinct banks
  __shared__ __align__(16) float sgo[CB_OUT];                          // output-side gains of the CTA's channels (GAIN_MODE 2)
  const int tid = threadIdx.x, cv = tid & 7, pl = tid >> 3;
  if (tid < K * K) { const int fy = tid / K, fx = tid % K; sf[fy][fx] = TRANSPOSE ? p.fdev[(K - 1 - fy) * K + (K - 1 - fx)] : p.fdev[fy * K + fx]; }
  const int cbi = blockIdx.x % p.ncb, tile = blockIdx.x / p.ncb, n = blockIdx.z;
  if constexpr (GAIN_MODE == 2) {
    for (int c = tid; c < CB_OUT; c += RP_NL * 8) sgo[c] = (cbi * CB_OUT + c < p.CO) ? p.gain[p.gain_scalar ? 0 : cbi * CB_OUT + c] : 1.f;
  }
  const int tx = tile % p.tiles_x, ty = tile / p.tiles_x;
  const int ic0 = cbi * CB_IN + cv * VEC;                               // this lane's input channels
  const bool cv_ok = ic0 < p.CI;
  const int oc0 = ic0 * R;                                             // its NVO output channels
  const int tileOutX = tx * TO, tileOutY = ty * TO;
  const int inX0 = 2 * tileOutX - RY, inY0 = 2 * tileOutY - RY;
  const T* xp = reinterpret_cast<const T*>(p.x); T* yp = reinterpret_cast<T*>(p.y); const T* op = reinterpret_cast<const T*>(p.other);
  const size_t img_in = (size_t)n * p.H * p.W * p.CI, img_out = (size_t)n * p.OH * p.OW * p.CO;
  constexpr int ROWS_G0 = RP_SPLIT_STAGE ? (2 * (TO / PPL) + K) : TIH;   // high-res window rows the first pixel pass needs
  {
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sx);
    constexpr int NVEC_ROW = TIH * 8;
    auto stage_rows = [&](int r0, int r1) {
      for (int i = tid + r0 * NVEC_ROW; i < r1 * NVEC_ROW; i += RP_NL * 8) {
        const int cvv = i & 7, pix = i >> 3;
        const int py_ = pix / TIH, px_ = pix % TIH;
        const int iy = inY0 + py_, ix = inX0 + px_;
        const int ic = cbi * CB_IN + cvv * VEC;
        const bool inb = (iy >= 0) & (iy < p.H) & (ix >= 0) & (ix < p.W) & (ic < p.CI);
        const T* src = inb ? (xp + img_in + ((size_t)iy * p.W + ix) * p.CI + ic) : xp;
        rp_cp_async16(sbase + (uint32_t)i * 16u, src, inb);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage_rows(0, ROWS_G0);
    if constexpr (ROWS_G0 < TIH) stage_rows(ROWS_G0, TIH);
  }
  float gin[VEC];
  #pragma unroll
  for (int k = 0; k < VEC; ++k) gin[k] = 1.f;
  if (cv_ok) {
    if constexpr (GAIN_MODE == 1) { for (int k = 0; k < VEC; ++k) gin[k] = p.gain[p.gain_scalar ? 0 : ic0 + k]; }
  }
  if constexpr (DGAIN) {                       // per-lane dgain partials live in smem (NVO = 32 for r=4: too many registers)
    #pragma unroll
    for (int k = 0; k < NVO; ++k) sdg[pl][k * 8 + cv] = 0.f;
  }
  if constexpr (ROWS_G0 < TIH) asm volatile("cp.async.wait_group 1;" ::: "memory"); else asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  float fr[K][K];                                                      // filter taps in registers
  #pragma unroll
  for (int fy = 0; fy < K; ++fy)
    #pragma unroll
    for (int fx = 0; fx < K; ++fx) fr[fy][fx] = sf[fy][fx];
  const size_t ostep_row = (size_t)p.OW * p.CO;
  #pragma unroll
  for (int jp = 0; jp < PPL; ++jp) {
    if constexpr (ROWS_G0 < TIH) { if (jp == 1) { asm volatile("cp.async.wait_all;" ::: "memory"); __syncthreads(); } }
    const int q = pl + RP_NL * jp, ox = q % TO, oy = q / TO;
    const int oyg = tileOutY + oy, oxg = tileOutX + ox;
    if (!cv_ok || oyg >= p.OH || oxg >= p.OW) continue;
    const size_t off = img_out + (size_t)oyg * ostep_row + (size_t)oxg * p.CO + oc0;
    uint4 ov[R];                                                       // DGAIN: `other` prefetched here, consumed after the taps
    if constexpr (DGAIN) {
      #pragma unroll
      for (int j = 0; j < R; ++j) ov[j] = *reinterpret_cast<const uint4*>(op + off + j * VEC);
    }
    // Row-streaming over the (K+1) x (K+1) high-res window: window row wr holds the taps (py, fy) with py + fy == wr,
    // column wc the taps (px, fx) with px + fx == wc.  `tap` receives every tap of the row in (py, px, fx) order, which
    // keeps each phase chain in the strict kernel's (fy outer, fx inner) order.
    auto stream_rows = [&](auto&& tap) {
      #pragma unroll
      for (int wr = 0; wr < WB; ++wr) {
        float xin[WB][VEC];
        #pragma unroll
        for (int wc = 0; wc < WB; ++wc) {
          const int pix = (2 * oy + wr) * TIH + (2 * ox + wc);
          rp_unpack(sx[pix * 8 + cv], xin[wc], (T*)nullptr);
          if constexpr (GAIN_MODE == 1) {
            #pragma unroll
            for (int k = 0; k < VEC; ++k) xin[wc][k] *= gin[k];
          }
        }
        #pragma unroll
        for (int py = 0; py < 2; ++py) {
          const int fy = wr - py;
          if (fy < 0 || fy >= K) continue;
          #pragma unroll
          for (int px = 0; px < 2; ++px) {
            #pragma unroll
            for (int fx = 0; fx < K; ++fx) tap(py, px, fr[fy][fx], xin[px + fx]);
          }
        }
      }
    };
    float outv[NVO];
    if constexpr (R == 4 || !TRANSPOSE) {
      // one chain per phase: pa[py][px][k]
      float pa[2][2][VEC];
      #pragma unroll
      for (int a = 0; a < 2; ++a)
        #pragma unroll
        for (int c = 0; c < 2; ++c)
          #pragma unroll
          for (int k = 0; k < VEC; ++k) pa[a][c][k] = 0.f;
      stream_rows([&](int py, int px, float fv, const float* xrow) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k) pa[py][px][k] = fmaf(xrow[k], fv, pa[py][px][k]);
      });
      if constexpr (R == 4) {
        #pragma unroll
        for (int k = 0; k < VEC; ++k)
          #pragma unroll
          for (int ph = 0; ph < 4; ++ph) outv[k * 4 + ph] = pa[ph >> 1][ph & 1][k];
      } else {   // A_dn r=2: out[2c+pos] = fma(0.5, chain(q=1), 0.5 * chain(q=0)); even c: (py,px) = (q,pos), odd c: (pos,q)
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
          #pragma unroll
          for (int pos = 0; pos < 2; ++pos) {
            const float c0 = (k & 1) ? pa[pos][0][k] : pa[0][pos][k];
            const float c1 = (k & 1) ? pa[pos][1][k] : pa[1][pos][k];
            outv[k * 2 + pos] = fmaf(0.5f, c1, 0.5f * c0);
          }
        }
      }
    } else {
      // A_up^T r=2: out[2c+pos] is ONE chain: the q=0 phase's taps, then the q=1 phase's taps (even c: q = py, px = pos;
      // odd c: q = px, py = pos).  Two passes over the window, pass q accumulating only the phase-q taps.
      float acc2[2][VEC];
      #pragma unroll
      for (int pos = 0; pos < 2; ++pos)
        #pragma unroll
        for (int k = 0; k < VEC; ++k) acc2[pos][k] = 0.f;
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        stream_rows([&](int py, int px, float fv, const float* xrow) {
          #pragma unroll
          for (int k = 0; k < VEC; ++k) {
            if ((k & 1) == 0) { if (py == q) acc2[px][k] = fmaf(xrow[k], fv, acc2[px][k]); }
            else              { if (px == q) acc2[py][k] = fmaf(xrow[k], fv, acc2[py][k]); }
          }
        });
      }
      #pragma unroll
      for (int k = 0; k < VEC; ++k)
        #pragma unroll
        for (int pos = 0; pos < 2; ++pos) outv[k * 2 + pos] = acc2[pos][k];
    }
    #pragma unroll
    for (int j = 0; j < R; ++j) {
      float ov8[8];
      if constexpr (DGAIN) {
        float o[8]; rp_unpack(ov[j], o, (T*)nullptr);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) sdg[pl][(j * VEC + k) * 8 + cv] += o[k] * (outv[j * VEC + k] * p.gain_s);
      }
      if constexpr (WRITE_Y) {
        float gj[8];
        if constexpr (GAIN_MODE == 2) {                                 // this vector's gains: two 16-B smem loads
          const float4* g4 = reinterpret_cast<const float4*>(&sgo[cv * NVO + j * VEC]);
          const float4 a = g4[0], b = (VEC == 8) ? g4[1] : make_float4(1.f, 1.f, 1.f, 1.f);
          gj[0] = a.x; gj[1] = a.y; gj[2] = a.z; gj[3] = a.w; gj[4] = b.x; gj[5] = b.y; gj[6] = b.z; gj[7] = b.w;
        }
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
          float a0 = outv[j * VEC + k];
          if constexpr (GAIN_MODE == 2) {
            const float g = gj[k];
            a0 = p.fused_assoc ? (a0 * p.gain_s) * g : (a0 * g) * p.gain_s;
          } else {
            a0 *= p.gain_s;
          }
          ov8[k] = a0;
        }
        *reinterpret_cast<uint4*>(yp + off + j * VEC) = rp_pack(ov8, (T*)nullptr);
      }
    }
  }
  if constexpr (DGAIN) {
    __syncthreads();
    for (int c = tid; c < CB_OUT; c += RP_NL * 8) {          // channel c of the CTA = lane cv = c / NVO, element e = c % NVO
      if (cbi * CB_OUT + c >= p.CO) continue;
      const int e = c % NVO, cvv = c / NVO;
      float s = 0.f;
      #pragma unroll 8
      for (int l = 0; l < RP_NL; ++l) s += sdg[l][e * 8 + cvv];
      p.dgain_partial[((size_t)n * (p.tiles_x * p.tiles_y) + tile) * p.CO + cbi * CB_OUT + c] = s;
    }
  }
}

// =====================================================================================================================
// dgain finish: two-level fixed-order fold of the per-(image, tile) partials (same as resample_kernel.cu, S-031).
// =====================================================================================================================
__global__ void __launch_bounds__(256) rp_dgain_finish(const float* __restrict__ partial, float* __restrict__ dgain, int nparts, int C)
{
  __shared__ float part[8][32];
  const int c = blockIdx.x * 32 + (threadIdx.x & 31), grp = threadIdx.x >> 5;
  float acc = 0.f;
  if (c < C) {
    int i = grp;
    for (; i + 56 < nparts; i += 64) {
      float v[8];
      #pragma unroll
      for (int u = 0; u < 8; ++u) v[u] = partial[(size_t)(i + 8 * u) * C + c];
      #pragma unroll
      for (int u = 0; u < 8; ++u) acc += v[u];
    }
    for (; i < nparts; i += 8) acc += partial[(size_t)i * C + c];
  }
  part[grp][threadIdx.x & 31] = acc;
  __syncthreads();
  if (grp == 0 && c < C) {
    float s = 0.f;
    #pragma unroll
    for (int g = 0; g < 8; ++g) s += part[g][threadIdx.x & 31];
    dgain[c] = s;
  }
}

// =====================================================================================================================
// Launchers.  family 0 = low->high (TO 16, tile = 8x8 low-res pixels), 1 = high->low (TO 8).
// Instantiated combinations (exactly what api.py's autograd paths call), K = 3 only:
//   TRANSPOSE=0: gain {0,1,2}, WRITE_Y                       (forward apply; VJP-backward dv = A(gain * u))
//   TRANSPOSE=1: gain {0,1,2} WRITE_Y; gain 0 DGAIN no-write (gain_grad); gain 2 DGAIN + WRITE_Y (backward_both)
// Anything else returns 2 (mode combination) / 3 (K or ratio) / 4 (element size): the binding raises on every
// nonzero code (no fallback route exists).
// =====================================================================================================================
constexpr int RP_TO_LH = 16, RP_TO_HL = 8;

template <int K> struct RpGeomLH {
  static constexpr int RY = K / 2, A_LO = rp_floordiv2(-RY), A_HI = rp_floordiv2(1 + RY), WR = A_HI - A_LO + 1;
  static constexpr int TI = RP_TO_LH / 2 + WR - 1;
};
template <int K> struct RpGeomHL { static constexpr int TIH = 2 * RP_TO_HL + K - 1; };

// The dynamic-smem attribute of one kernel instantiation is installed ONCE PER DEVICE (std::call_once per device
// index): a process that drives several GPUs installs it on each.  Failure codes: 5 = the device
// index is outside the flag table, 6 = the attribute install failed, otherwise the launch's cudaGetLastError.
constexpr int RP_MAX_DEVICES = 64;
template <class Kernel>
static int rp_install_attr(Kernel k, int smem, int dev, std::once_flag* flags, cudaError_t* results)
{
  if (dev < 0 || dev >= RP_MAX_DEVICES) return 5;
  std::call_once(flags[dev], [&]() { results[dev] = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); });
  return results[dev] == cudaSuccess ? 0 : 6;
}

template <class T, int FAM, int R, int K, int GM, bool DG, bool WY, bool TR>
static int rp_launch_one(RpParams& p, int smem, dim3 grid, cudaStream_t stream)
{
  static std::once_flag attr_once[RP_MAX_DEVICES];
  static cudaError_t attr_result[RP_MAX_DEVICES];
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) return (int)cudaGetLastError();
  if constexpr (FAM == 0) {
    auto* k = rp_low_to_high<T, R, K, RP_TO_LH, GM, DG, WY, TR>;
    if (int rc = rp_install_attr(k, smem, dev, attr_once, attr_result)) return rc;
    k<<<grid, dim3(RP_NL * 8), smem, stream>>>(p);
  } else {
    auto* k = rp_high_to_low<T, R, K, RP_TO_HL, GM, DG, WY, TR>;
    if (int rc = rp_install_attr(k, smem, dev, attr_once, attr_result)) return rc;
    k<<<grid, dim3(RP_NL * 8), smem, stream>>>(p);
  }
  return (int)cudaGetLastError();
}

template <class T, int FAM, int R, int K>
static int rp_launch_family(RpParams& p, int gain_mode, bool dgain, bool write_y, bool transpose, cudaStream_t stream)
{
  constexpr int VEC = RpVec<T>::VEC;
  constexpr int TO = (FAM == 0) ? RP_TO_LH : RP_TO_HL;
  const int smem = (FAM == 0) ? (RpGeomLH<K>::TI * RpGeomLH<K>::TI * 8 * R * 16) : (RpGeomHL<K>::TIH * RpGeomHL<K>::TIH * 8 * 16);
  const int cb_chan = (FAM == 0) ? (8 * VEC) : (8 * VEC);          // channels per CTA along the CTA's own channel axis (out for LH, in for HL)
  const int nch = (FAM == 0) ? p.CO : p.CI;
  p.tiles_x = (p.OW + TO - 1) / TO; p.tiles_y = (p.OH + TO - 1) / TO;
  p.ncb = (nch + cb_chan - 1) / cb_chan;
  dim3 grid(p.tiles_x * p.tiles_y * p.ncb, 1, p.N);
#define RP_L(GM, DG, WY, TR) return rp_launch_one<T, FAM, R, K, GM, DG, WY, TR>(p, smem, grid, stream)
  if (!transpose) {
    if (dgain || !write_y) return 2;
    if (gain_mode == 0) RP_L(0, false, true, false);
    if (gain_mode == 1) RP_L(1, false, true, false);
    if (gain_mode == 2) RP_L(2, false, true, false);
    return 2;
  }
  if (!dgain) {
    if (!write_y) return 2;
    if (gain_mode == 0) RP_L(0, false, true, true);
    if (gain_mode == 1) RP_L(1, false, true, true);
    if (gain_mode == 2) RP_L(2, false, true, true);
    return 2;
  }
  if (gain_mode == 0 && !write_y) RP_L(0, true, false, true);
  if (gain_mode == 2 && write_y) RP_L(2, true, true, true);
  return 2;
#undef RP_L
}

template <class T, int FAM, int R>
static int rp_launch_k(RpParams& p, int K, int gain_mode, bool dgain, bool write_y, bool transpose, cudaStream_t stream)
{
  if (K == 3) return rp_launch_family<T, FAM, R, 3>(p, gain_mode, dgain, write_y, transpose, stream);   // the 3-tap in-place lowpass
  return 3;
}
template <class T>
static int rp_launch_t(RpParams& p, int family, int R, int K, int gain_mode, bool dgain, bool write_y, bool transpose, cudaStream_t stream)
{
  if (family == 0 && R == 2) return rp_launch_k<T, 0, 2>(p, K, gain_mode, dgain, write_y, transpose, stream);
  if (family == 0 && R == 4) return rp_launch_k<T, 0, 4>(p, K, gain_mode, dgain, write_y, transpose, stream);
  if (family == 1 && R == 2) return rp_launch_k<T, 1, 2>(p, K, gain_mode, dgain, write_y, transpose, stream);
  if (family == 1 && R == 4) return rp_launch_k<T, 1, 4>(p, K, gain_mode, dgain, write_y, transpose, stream);
  return 3;
}

// family: 0 = low->high (x [N,CI,H,W] -> y [N,CO=CI/R,2H,2W]), 1 = high->low (x [N,CI,H,W] -> y [N,CO=CI*R,H/2,W/2])
// elem: 2 = bf16, 4 = fp32.  Returns 0 ok, 2 mode combination not instantiated, 3 K / ratio not instantiated, 4 element
// size, 5 / 6 attribute install (see rp_install_attr), otherwise the launch's cudaError_t; the binding raises on
// every nonzero code.
extern "C" int resample_poly_run(const void* x, void* y, const void* other, const float* gain, float* dgain_partial,
                                 int N, int CI, int H, int W, int CO, int OH, int OW, int family, int R, int K, int transpose,
                                 int gain_mode, int gain_scalar, int dgain, int write_y, float gain_s, const float* fdev, int elem, int fused_assoc, void* stream_)
{
  RpParams p; p.x = x; p.y = y; p.other = other; p.gain = gain; p.dgain_partial = dgain_partial;
  p.N = N; p.H = H; p.W = W; p.CI = CI; p.CO = CO; p.OH = OH; p.OW = OW; p.fdev = fdev; p.gain_s = gain_s; p.gain_scalar = gain_scalar;
  p.fused_assoc = fused_assoc;
  cudaStream_t stream = (cudaStream_t)stream_;
  if (elem == 2) return rp_launch_t<uint16_t>(p, family, R, K, gain_mode, dgain != 0, write_y != 0, transpose != 0, stream);
  if (elem == 4) return rp_launch_t<float>(p, family, R, K, gain_mode, dgain != 0, write_y != 0, transpose != 0, stream);
  return 4;
}
extern "C" int resample_poly_dgain_reduce(const float* partial, float* dgain, int nparts, int C, void* stream_)
{
  rp_dgain_finish<<<(C + 31) / 32, 256, 0, (cudaStream_t)stream_>>>(partial, dgain, nparts, C);
  return (int)cudaGetLastError();
}
extern "C" int resample_poly_num_tiles(int OH, int OW, int family)
{
  const int TO = family == 0 ? RP_TO_LH : RP_TO_HL;
  return ((OH + TO - 1) / TO) * ((OW + TO - 1) / TO);
}
