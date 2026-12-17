// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// resample_kernel.cu (kernels/ops/resample) — S-006 NHWC bf16 2x up/down-sampling (upfirdn2d, 4x4 filter) with 16-B channel vectors.
// Bitwise-compatible with torch_utils/ops/resample_r3gan_modern_strict.cu for the modes training uses:
//   out = bf16_rne( gain_s * [gain_out[c]] * sum_{yy,xx} (fp32(x) * [gain_in[c]]) * f[..] )   (fma chain, yy outer, xx inner)
//   dgain[c] += other * (sum * gain_s)  (fp32; deterministic fixed-order reduction instead of smem atomics)
// One block = 64 channels x (TO_H x TO_W) output pixels; 256 threads = 8 channel-vectors x 32 pixel lanes.
#include <cstdint>
#include <cuda_runtime.h>

struct RsParams {
  const void* x; void* y; const void* other; const float* gain; float* dgain_partial;
  int N, C, H, W, OH, OW;
  int pad0x, pad0y; float gain_s;
  const float* fdev;             // raw 4x4 fp32 filter on the device; sf[fy][fx] = f[ffy][ffx], ff = flip ? f : 3 - f
  int flip;
  int tiles_x, tiles_y;
  int ncb, cb_first;             // S-031: cb_first = channel-block-fastest CTA order (16 channel blocks of one tile adjacent in launch order)
  int blk;                       // S-031: register-blocked kernel (2x2 output blocks per lane)
};

__device__ __forceinline__ int floor_div(int a, int b) { int q = a / b; return (a % b < 0) ? q - 1 : q; }
__device__ __forceinline__ float bf2f(uint32_t bits16) { return __uint_as_float(bits16 << 16); }
__device__ __forceinline__ uint32_t f2bf_rne(float v) { uint32_t x = __float_as_uint(v); uint32_t lsb = (x >> 16) & 1u; return (x + 0x7fffu + lsb) >> 16; }

template <class T> struct RsVec;
template <> struct RsVec<uint16_t> { static constexpr int VEC = 8; };   // 8 bf16 per 16-B vector
template <> struct RsVec<float>    { static constexpr int VEC = 4; };   // 4 fp32 per 16-B vector
__device__ __forceinline__ void rs_unpack(const uint4& v, float (&out)[8], uint16_t*) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
  for (int k = 0; k < 8; ++k) out[k] = bf2f((w[k >> 1] >> (16 * (k & 1))) & 0xffffu);
}
__device__ __forceinline__ void rs_unpack(const uint4& v, float (&out)[8], float*) {
  out[0] = __uint_as_float(v.x); out[1] = __uint_as_float(v.y); out[2] = __uint_as_float(v.z); out[3] = __uint_as_float(v.w);
  out[4] = out[5] = out[6] = out[7] = 0.f;
}
__device__ __forceinline__ uint4 rs_pack(const float (&a)[8], uint16_t*) {
  return make_uint4(f2bf_rne(a[0]) | (f2bf_rne(a[1]) << 16), f2bf_rne(a[2]) | (f2bf_rne(a[3]) << 16), f2bf_rne(a[4]) | (f2bf_rne(a[5]) << 16), f2bf_rne(a[6]) | (f2bf_rne(a[7]) << 16));
}
__device__ __forceinline__ uint4 rs_pack(const float (&a)[8], float*) {
  return make_uint4(__float_as_uint(a[0]), __float_as_uint(a[1]), __float_as_uint(a[2]), __float_as_uint(a[3]));
}

template <class T, int UPX, int UPY, int DOWNX, int DOWNY, int TO_H, int TO_W, int GAIN_MODE, bool DGAIN>
__global__ void __launch_bounds__(256)
resample_device(RsParams p)
{
  constexpr int FH = 4, FW = 4;
  constexpr int VEC = RsVec<T>::VEC, CB = 8 * VEC;            // channels per block
  constexpr int TI_H = ((TO_H - 1) * DOWNY + FH - 1) / UPY + 1;
  constexpr int TI_W = ((TO_W - 1) * DOWNX + FW - 1) / UPX + 1;
  constexpr int NPIX = TO_H * TO_W;
  constexpr int PPL = NPIX / 32;                     // pixels per lane
  static_assert(NPIX % 32 == 0, "tile must be a multiple of 32 pixels");
  extern __shared__ __align__(16) uint4 sx[];       // [TI_H][TI_W][8]
  __shared__ float sdg[32][64];                     // dgain lane partials (CB <= 64)
  const int tid = threadIdx.x, cv = tid & 7, pl = tid >> 3;
  __shared__ float sf[4][4];
  if (tid < 16) { const int fy = tid >> 2, fx = tid & 3; const int ffy = p.flip ? fy : 3 - fy, ffx = p.flip ? fx : 3 - fx; sf[fy][fx] = p.fdev[ffy * 4 + ffx]; }
  int tile, cbi;
  if (p.cb_first) { cbi = blockIdx.x % p.ncb; tile = blockIdx.x / p.ncb; } else { tile = blockIdx.x; cbi = blockIdx.y; }
  const int tx = tile % p.tiles_x, ty = tile / p.tiles_x;
  const int cb = cbi * CB, n = blockIdx.z;
  const int c0 = cb + cv * VEC;
  const T* xp = reinterpret_cast<const T*>(p.x); T* yp = reinterpret_cast<T*>(p.y); const T* op = reinterpret_cast<const T*>(p.other);
  const int tileOutX = tx * TO_W, tileOutY = ty * TO_H;
  const int tileMidX = tileOutX * DOWNX + UPX - 1 - p.pad0x, tileMidY = tileOutY * DOWNY + UPY - 1 - p.pad0y;
  const int tileInX = floor_div(tileMidX, UPX), tileInY = floor_div(tileMidY, UPY);
  const size_t img_in = (size_t)n * p.H * p.W * p.C, img_out = (size_t)n * p.OH * p.OW * p.C;
  // ---- stage the input tile with cp.async: lane pl owns tile column pl (TI_W <= 32), vector cv; one 16-B copy per row;
  //      out-of-image vectors are zero-filled via src-size 0 ----
  {
    static_assert(TI_W <= 32, "tile column per lane");
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sx) + (uint32_t)(pl * 8 + cv) * 16u;
    const int inX = tileInX + pl;
    const bool xin = (pl < TI_W) & (inX >= 0) & (inX < p.W);
    const T* src = xp + img_in + (size_t)(xin ? inX : 0) * p.C + cb + cv * VEC;
    const size_t rowstep = (size_t)p.W * p.C;
    int inY = tileInY;
    #pragma unroll
    for (int iy = 0; iy < TI_H; ++iy, ++inY) {
      if (pl < TI_W) {
        const bool inb = xin & (inY >= 0) & (inY < p.H);
        const T* sp = inb ? (src + (size_t)inY * rowstep) : xp;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sbase + (uint32_t)(iy * TI_W * 8) * 16u), "l"(sp), "r"(inb ? 16 : 0) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float gin[8], gout[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) { gin[k] = 1.f; gout[k] = 1.f; }
  if constexpr (GAIN_MODE == 1) { for (int k = 0; k < VEC; ++k) gin[k] = p.gain[c0 + k]; }
  if constexpr (GAIN_MODE == 2) { for (int k = 0; k < VEC; ++k) gout[k] = p.gain[c0 + k]; }
  float dg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) dg[k] = 0.f;
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  static_assert((TO_W & (TO_W - 1)) == 0, "TO_W power of two");
  constexpr int LOG_TOW = (TO_W == 8) ? 3 : 4;
  constexpr int ROWS_PER_I = 32 / TO_W;                 // tile rows advanced per i (pixels q = pl + 32 i)
  const bool tile_in = (tileOutX + TO_W <= p.OW) & (tileOutY + TO_H <= p.OH);
  const int relOutX = pl & (TO_W - 1), relOutY0 = pl >> LOG_TOW;
  const int outX = tileOutX + relOutX;
  const int midX = tileMidX + relOutX * DOWNX;
  const int inXo = (UPX == 2) ? (midX >> 1) : midX;
  const int relInX = inXo - tileInX;
  const int filterX = (UPX == 2) ? (1 - (midX & 1)) : 0;
  T* outp = yp + img_out + ((size_t)(tileOutY + relOutY0) * p.OW + outX) * p.C + c0;
  const T* othp = op + img_out + ((size_t)(tileOutY + relOutY0) * p.OW + outX) * p.C + c0;
  const size_t ostep = (size_t)ROWS_PER_I * p.OW * p.C;
  #pragma unroll
  for (int i = 0; i < PPL; ++i) {
    const int relOutY = relOutY0 + ROWS_PER_I * i;
    const int outY = tileOutY + relOutY;
    if (!tile_in && (outX >= p.OW || outY >= p.OH)) continue;
    const int midY = tileMidY + relOutY * DOWNY;
    const int inY = (UPY == 2) ? (midY >> 1) : midY;
    const int relInY = inY - tileInY;
    const int filterY = (UPY == 2) ? (1 - (midY & 1)) : 0;
    float acc[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.f;
    const uint4* sp = sx + (relInY * TI_W + relInX) * 8 + cv;
    #pragma unroll
    for (int yy = 0; yy < FH / UPY; ++yy) {
      #pragma unroll
      for (int xx = 0; xx < FW / UPX; ++xx) {
        const float fv = sf[filterY + yy * UPY][filterX + xx * UPX];
        const uint4 sv = sp[(yy * TI_W + xx) * 8];
        float xv[8]; rs_unpack(sv, xv, (T*)nullptr);
        #pragma unroll
        for (int k = 0; k < VEC; ++k) {
          if constexpr (GAIN_MODE == 1) xv[k] *= gin[k];
          acc[k] = fmaf(xv[k], fv, acc[k]);
        }
      }
    }
    if constexpr (DGAIN) {
      const uint4 ov = *reinterpret_cast<const uint4*>(othp + i * ostep);
      float o[8]; rs_unpack(ov, o, (T*)nullptr);
      #pragma unroll
      for (int k = 0; k < VEC; ++k) dg[k] += o[k] * (acc[k] * p.gain_s);
    }
    float outv[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float a0 = acc[k];
      if constexpr (GAIN_MODE == 2) a0 *= gout[k];
      outv[k] = a0 * p.gain_s;
    }
    *reinterpret_cast<uint4*>(outp + i * ostep) = rs_pack(outv, (T*)nullptr);
  }
  if constexpr (DGAIN) {
    #pragma unroll
    for (int k = 0; k < VEC; ++k) sdg[pl][cv * VEC + k] = dg[k];
    __syncthreads();
    if (tid < CB) {
      float s = 0.f;
      #pragma unroll 8
      for (int l = 0; l < 32; ++l) s += sdg[l][tid];
      // partial index: (n, tile) x C
      p.dgain_partial[((size_t)n * (p.tiles_x * p.tiles_y) + tile) * p.C + cb + tid] = s;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// S-031 (2026-09-09): register-blocked variant.  ncu on the S-006 kernel: issue-slot busy 84 %, IPC 3.4, DRAM 25 % ->
// instruction-bound, not bandwidth-bound (the bf16 unpack per tap-use, ~2 ops per element per tap, and the manual RNE
// pack dominate).  Here each lane owns 2x2 output blocks: the block's input window (6x6 for down-2x, 3x3 for up-2x) is
// unpacked ONCE per input row and reused by every tap that touches it (unpacks per output element 16 -> 9 (down),
// 4 -> 2.25 (up)), and the pack uses cvt.rn.bf16x2.  The fp32 FMA chain of every output element is unchanged (yy
// outer, xx inner, same operand order: the row loop is the yy loop) -> bitwise vs the S-006 kernel / strict plugin.
// Down tile 16x8 (32 blocks), up tile 16x16 (64 blocks = 2 per lane).
// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ uint4 rs_pack_cvt(const float (&a)[8], uint16_t*) {
  uint32_t w[4];
  #pragma unroll
  for (int i = 0; i < 4; ++i) asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(w[i]) : "f"(a[2 * i + 1]), "f"(a[2 * i]));
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint4 rs_pack_cvt(const float (&a)[8], float*) { return rs_pack(a, (float*)nullptr); }

template <int TO_H, int TO_W> struct RsBlkLanes { static constexpr int NBLK = (TO_H / 2) * (TO_W / 2); static constexpr int NL = NBLK < 32 ? NBLK : 32; };

template <class T, int UPX, int UPY, int DOWNX, int DOWNY, int TO_H, int TO_W, int GAIN_MODE, bool DGAIN, int PARY, int PARX>
__global__ void __launch_bounds__(RsBlkLanes<TO_H, TO_W>::NL * 8)
resample_blk_device(RsParams p)
{
  constexpr int FH = 4, FW = 4;
  constexpr int VEC = RsVec<T>::VEC, CB = 8 * VEC;
  constexpr int TI_H = ((TO_H - 1) * DOWNY + FH - 1) / UPY + 1;
  constexpr int TI_W = ((TO_W - 1) * DOWNX + FW - 1) / UPX + 1;
  constexpr int NBY = TO_H / 2, NBX = TO_W / 2, NBLK = NBY * NBX;
  constexpr int NL = RsBlkLanes<TO_H, TO_W>::NL, BPL = NBLK / NL;     // lanes (pixel groups) per CTA, blocks per lane
  static_assert(NBLK % NL == 0, "2x2 blocks must tile the lanes");
  constexpr int TY = FH / UPY, TX = FW / UPX;                  // taps per output (4 / 2)
  // window rows / cols of a 2x2 block and the per-output row offsets inside it (compile-time geometry, see below)
  constexpr int WR = (UPY == 2) ? (2 + PARY) : 6, WC = (UPX == 2) ? (2 + PARX) : 6;
  constexpr int OFFY1 = (UPY == 2) ? PARY : 2, OFFX1 = (UPX == 2) ? PARX : 2;   // start of output row/col 1 inside the window
  constexpr int FY0 = (UPY == 2) ? (1 - PARY) : 0, FY1 = (UPY == 2) ? PARY : 0; // filter row parity of output rows 0 / 1
  constexpr int FX0 = (UPX == 2) ? (1 - PARX) : 0, FX1 = (UPX == 2) ? PARX : 0;
  extern __shared__ __align__(16) uint4 sx[];
  __shared__ float sdg[NL][64];
  const int tid = threadIdx.x, cv = tid & 7, pl = tid >> 3;
  __shared__ float sf[4][4];
  if (tid < 16) { const int fy = tid >> 2, fx = tid & 3; const int ffy = p.flip ? fy : 3 - fy, ffx = p.flip ? fx : 3 - fx; sf[fy][fx] = p.fdev[ffy * 4 + ffx]; }
  int tile, cbi;
  if (p.cb_first) { cbi = blockIdx.x % p.ncb; tile = blockIdx.x / p.ncb; } else { tile = blockIdx.x; cbi = blockIdx.y; }
  const int tx = tile % p.tiles_x, ty = tile / p.tiles_x;
  const int cb = cbi * CB, n = blockIdx.z;
  const int c0 = cb + cv * VEC;
  const T* xp = reinterpret_cast<const T*>(p.x); T* yp = reinterpret_cast<T*>(p.y); const T* op = reinterpret_cast<const T*>(p.other);
  const int tileOutX = tx * TO_W, tileOutY = ty * TO_H;
  const int tileMidX = tileOutX * DOWNX + UPX - 1 - p.pad0x, tileMidY = tileOutY * DOWNY + UPY - 1 - p.pad0y;
  const int tileInX = floor_div(tileMidX, UPX), tileInY = floor_div(tileMidY, UPY);
  const size_t img_in = (size_t)n * p.H * p.W * p.C, img_out = (size_t)n * p.OH * p.OW * p.C;
  {
    // lane pl stages tile columns pl, pl + NL, ... (one 16-B cp.async per row, zero-filled outside the image)
    const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(sx) + (uint32_t)cv * 16u;
    const size_t rowstep = (size_t)p.W * p.C;
    #pragma unroll
    for (int col = pl; col < TI_W; col += NL) {
      const int inX = tileInX + col;
      const bool xin = (inX >= 0) & (inX < p.W);
      const T* src = xp + img_in + (size_t)(xin ? inX : 0) * p.C + cb + cv * VEC;
      int inY = tileInY;
      #pragma unroll
      for (int iy = 0; iy < TI_H; ++iy, ++inY) {
        const bool inb = xin & (inY >= 0) & (inY < p.H);
        const T* sp = inb ? (src + (size_t)inY * rowstep) : xp;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sbase + (uint32_t)((iy * TI_W + col) * 8) * 16u), "l"(sp), "r"(inb ? 16 : 0) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  float gin[8], gout[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) { gin[k] = 1.f; gout[k] = 1.f; }
  if constexpr (GAIN_MODE == 1) { for (int k = 0; k < VEC; ++k) gin[k] = p.gain[c0 + k]; }
  if constexpr (GAIN_MODE == 2) { for (int k = 0; k < VEC; ++k) gout[k] = p.gain[c0 + k]; }
  float dg[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) dg[k] = 0.f;
  asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  // Geometry (relative input coordinates of output row oy / col ox inside the tile):
  //   down (UP=1): relIn = 2*oy (tileMid == tileIn), filter row 0.. -> block rows 2by,2by+1 use window rows 4by + {0..3, 2..5}
  //   up   (UP=2): relIn(oy) = ((tileMid + oy) >> 1) - (tileMid >> 1); with PAR = tileMid & 1:
  //                PAR 0: rows {by, by} (2-row window, filter rows {1, 0} + 2yy);  PAR 1: rows {by, by+1} (3-row window, filter {0, 1} + 2yy)
  const size_t ostep_row = (size_t)p.OW * p.C;
  #pragma unroll
  for (int j = 0; j < BPL; ++j) {
    const int b = pl + NL * j, bx = b % NBX, by = b / NBX;
    const int oy0 = tileOutY + 2 * by, ox0 = tileOutX + 2 * bx;
    const bool r0ok = (oy0 < p.OH), r1ok = (oy0 + 1 < p.OH), c0ok = (ox0 < p.OW), c1ok = (ox0 + 1 < p.OW);
    if (!r0ok || !c0ok) continue;
    const int wr0 = (UPY == 2) ? by : 4 * by;        // window origin (relative input row / col)
    const int wc0 = (UPX == 2) ? bx : 4 * bx;
    uint4 ov[2][2];                                   // DGAIN: the block's `other` vectors, loaded before the taps (latency hidden by the FMAs)
    if constexpr (DGAIN) {
      #pragma unroll
      for (int orow = 0; orow < 2; ++orow)
        #pragma unroll
        for (int ocol = 0; ocol < 2; ++ocol) {
          const bool okk = (orow == 0 || r1ok) && (ocol == 0 || c1ok);
          const size_t off = img_out + (size_t)(oy0 + (okk ? orow : 0)) * ostep_row + (size_t)(ox0 + (okk ? ocol : 0)) * p.C + c0;
          ov[orow][ocol] = *reinterpret_cast<const uint4*>(op + off);
        }
    }
    float acc[2][2][8];
    #pragma unroll
    for (int a = 0; a < 2; ++a)
      #pragma unroll
      for (int c = 0; c < 2; ++c)
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[a][c][k] = 0.f;
    #pragma unroll
    for (int r = 0; r < WR; ++r) {
      float xv[WC][8];
      #pragma unroll
      for (int c = 0; c < WC; ++c) {
        const uint4 sv = sx[((wr0 + r) * TI_W + wc0 + c) * 8 + cv];
        rs_unpack(sv, xv[c], (T*)nullptr);
        if constexpr (GAIN_MODE == 1) {
          #pragma unroll
          for (int k = 0; k < VEC; ++k) xv[c][k] *= gin[k];
        }
      }
      // output row 0 uses window rows [0, TY); row 1 uses [OFFY1, OFFY1 + TY)
      #pragma unroll
      for (int orow = 0; orow < 2; ++orow) {
        const int yy = r - (orow ? OFFY1 : 0);
        if (yy < 0 || yy >= TY) continue;
        const int fy = (orow ? FY1 : FY0) + yy * UPY;
        #pragma unroll
        for (int ocol = 0; ocol < 2; ++ocol) {
          const int cx0 = ocol ? OFFX1 : 0;
          const int fx0 = ocol ? FX1 : FX0;
          #pragma unroll
          for (int xx = 0; xx < TX; ++xx) {
            const float fv = sf[fy][fx0 + xx * UPX];
            #pragma unroll
            for (int k = 0; k < VEC; ++k) acc[orow][ocol][k] = fmaf(xv[cx0 + xx][k], fv, acc[orow][ocol][k]);
          }
        }
      }
    }
    #pragma unroll
    for (int orow = 0; orow < 2; ++orow) {
      if (orow && !r1ok) continue;
      #pragma unroll
      for (int ocol = 0; ocol < 2; ++ocol) {
        if (ocol && !c1ok) continue;
        const size_t off = img_out + (size_t)(oy0 + orow) * ostep_row + (size_t)(ox0 + ocol) * p.C + c0;
        if constexpr (DGAIN) {
          float o[8]; rs_unpack(ov[orow][ocol], o, (T*)nullptr);
          #pragma unroll
          for (int k = 0; k < VEC; ++k) dg[k] += o[k] * (acc[orow][ocol][k] * p.gain_s);
        }
        float outv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          float a0 = acc[orow][ocol][k];
          if constexpr (GAIN_MODE == 2) a0 *= gout[k];
          outv[k] = a0 * p.gain_s;
        }
        *reinterpret_cast<uint4*>(yp + off) = rs_pack_cvt(outv, (T*)nullptr);
      }
    }
  }
  if constexpr (DGAIN) {
    #pragma unroll
    for (int k = 0; k < VEC; ++k) sdg[pl][cv * VEC + k] = dg[k];
    __syncthreads();
    if (tid < CB) {
      float s = 0.f;
      #pragma unroll 8
      for (int l = 0; l < NL; ++l) s += sdg[l][tid];
      p.dgain_partial[((size_t)n * (p.tiles_x * p.tiles_y) + tile) * p.C + cb + tid] = s;
    }
  }
}

// S-031: two-level fold (8 partial groups per channel, then a fixed-order combine) instead of one serial thread per
// channel over N*tiles partials (66 us at N=512): deterministic, association-class (dgain is that class already).
__global__ void __launch_bounds__(256) resample_dgain_finish(const float* __restrict__ partial, float* __restrict__ dgain, int nparts, int C)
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

template <class T, int UPX, int UPY, int DOWNX, int DOWNY, int TO_H, int TO_W>
static int launch_mode(RsParams& p, int gain_mode, bool dgain, cudaStream_t stream)
{
  constexpr int TI_H = ((TO_H - 1) * DOWNY + 3) / UPY + 1, TI_W = ((TO_W - 1) * DOWNX + 3) / UPX + 1;
  constexpr int CB = 8 * RsVec<T>::VEC;
  const int smem = TI_H * TI_W * 8 * 16;
  p.tiles_x = (p.OW + TO_W - 1) / TO_W; p.tiles_y = (p.OH + TO_H - 1) / TO_H;
  p.ncb = p.C / CB;
  dim3 grid(p.cb_first ? p.tiles_x * p.tiles_y * p.ncb : p.tiles_x * p.tiles_y, p.cb_first ? 1 : p.ncb, p.N), block(256);
#define RS_LAUNCH(GM, DG) do { auto* k = resample_device<T, UPX, UPY, DOWNX, DOWNY, TO_H, TO_W, GM, DG>; \
    static bool attr_##GM##DG = false; if (!attr_##GM##DG) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr_##GM##DG = true; } \
    k<<<grid, block, smem, stream>>>(p); } while (0)
  if (dgain) { if (gain_mode == 2) RS_LAUNCH(2, true); else return 2; }
  else if (gain_mode == 0) RS_LAUNCH(0, false);
  else if (gain_mode == 1) RS_LAUNCH(1, false);
  else RS_LAUNCH(2, false);
#undef RS_LAUNCH
  return (int)cudaGetLastError();
}

// S-031 blocked launcher: the up path is templated on the parity of tileMid (= parity of (UP-1-pad0)); tiles are 16-aligned
template <class T, int UPX, int UPY, int DOWNX, int DOWNY, int TO_H, int TO_W, int PARY, int PARX>
static int launch_blk_par(RsParams& p, int gain_mode, bool dgain, int smem, dim3 grid, cudaStream_t stream)
{
#define RS_LAUNCH(GM, DG) do { auto* k = resample_blk_device<T, UPX, UPY, DOWNX, DOWNY, TO_H, TO_W, GM, DG, PARY, PARX>; \
    static bool attr_##GM##DG = false; if (!attr_##GM##DG) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr_##GM##DG = true; } \
    k<<<grid, dim3(RsBlkLanes<TO_H, TO_W>::NL * 8), smem, stream>>>(p); } while (0)
  if (dgain) { if (gain_mode == 2) RS_LAUNCH(2, true); else return 2; }
  else if (gain_mode == 0) RS_LAUNCH(0, false);
  else if (gain_mode == 1) RS_LAUNCH(1, false);
  else RS_LAUNCH(2, false);
#undef RS_LAUNCH
  return (int)cudaGetLastError();
}
template <class T, int UPX, int UPY, int DOWNX, int DOWNY, int TO_H, int TO_W>
static int launch_blk(RsParams& p, int gain_mode, bool dgain, cudaStream_t stream)
{
  constexpr int TI_H = ((TO_H - 1) * DOWNY + 3) / UPY + 1, TI_W = ((TO_W - 1) * DOWNX + 3) / UPX + 1;
  constexpr int CB = 8 * RsVec<T>::VEC;
  const int smem = TI_H * TI_W * 8 * 16;
  p.tiles_x = (p.OW + TO_W - 1) / TO_W; p.tiles_y = (p.OH + TO_H - 1) / TO_H;
  p.ncb = p.C / CB;
  dim3 grid(p.cb_first ? p.tiles_x * p.tiles_y * p.ncb : p.tiles_x * p.tiles_y, p.cb_first ? 1 : p.ncb, p.N);
  const int pary = (UPY == 2) ? ((UPY - 1 - p.pad0y) & 1) : 0, parx = (UPX == 2) ? ((UPX - 1 - p.pad0x) & 1) : 0;
  if (pary == 0 && parx == 0) return launch_blk_par<T, UPX, UPY, DOWNX, DOWNY, TO_H, TO_W, 0, 0>(p, gain_mode, dgain, smem, grid, stream);
  if (pary == 0 && parx == 1) return launch_blk_par<T, UPX, UPY, DOWNX, DOWNY, TO_H, TO_W, 0, 1>(p, gain_mode, dgain, smem, grid, stream);
  if (pary == 1 && parx == 0) return launch_blk_par<T, UPX, UPY, DOWNX, DOWNY, TO_H, TO_W, 1, 0>(p, gain_mode, dgain, smem, grid, stream);
  return launch_blk_par<T, UPX, UPY, DOWNX, DOWNY, TO_H, TO_W, 1, 1>(p, gain_mode, dgain, smem, grid, stream);
}

// up: (upx,upy,downx,downy) in {(2,2,1,1) -> tile 16x16, (1,1,2,2) -> tile 8x8}
template <class T>
static int resample_run_t(RsParams& p, int upx, int upy, int downx, int downy, int gain_mode, int dgain, cudaStream_t stream)
{
  if (p.blk && !(dgain && upx == 2)) {
    if (upx == 2 && upy == 2 && downx == 1 && downy == 1) return launch_blk<T, 2, 2, 1, 1, 16, 16>(p, gain_mode, dgain != 0, stream);
    if (upx == 1 && upy == 1 && downx == 2 && downy == 2) return launch_blk<T, 1, 1, 2, 2, 8, 8>(p, gain_mode, dgain != 0, stream);
    return 3;
  }
  if (upx == 2 && upy == 2 && downx == 1 && downy == 1) return launch_mode<T, 2, 2, 1, 1, 16, 16>(p, gain_mode, dgain != 0, stream);
  if (upx == 1 && upy == 1 && downx == 2 && downy == 2) return launch_mode<T, 1, 1, 2, 2, 8, 8>(p, gain_mode, dgain != 0, stream);
  return 3;
}
// elem: 2 = bf16, 4 = fp32
extern "C" int resample_run(const void* x, void* y, const void* other, const float* gain, float* dgain_partial,
                            int N, int C, int H, int W, int OH, int OW, int upx, int upy, int downx, int downy,
                            int pad0x, int pad0y, float gain_s, const float* fdev, int flip, int gain_mode, int dgain, int elem, void* stream_,
                            int cb_first, int blk)
{
  RsParams p; p.x = x; p.y = y; p.other = other; p.gain = gain; p.dgain_partial = dgain_partial; p.cb_first = cb_first; p.blk = blk;
  p.N = N; p.C = C; p.H = H; p.W = W; p.OH = OH; p.OW = OW; p.pad0x = pad0x; p.pad0y = pad0y; p.gain_s = gain_s; p.fdev = fdev; p.flip = flip;
  cudaStream_t stream = (cudaStream_t)stream_;
  if (elem == 2) return resample_run_t<uint16_t>(p, upx, upy, downx, downy, gain_mode, dgain, stream);
  if (elem == 4) return resample_run_t<float>(p, upx, upy, downx, downy, gain_mode, dgain, stream);
  return 4;
}
extern "C" int resample_dgain_reduce(const float* partial, float* dgain, int nparts, int C, void* stream_)
{
  resample_dgain_finish<<<(C + 31) / 32, 256, 0, (cudaStream_t)stream_>>>(partial, dgain, nparts, C);
  return (int)cudaGetLastError();
}
extern "C" int resample_num_tiles(int OH, int OW, int upx, int blk) {   // partial count per image
  if (upx == 2) return ((OH + 15) / 16) * ((OW + 15) / 16);
  (void)blk;                                                            // S-031 blocked down keeps the 8x8 tile (128-thread CTAs)
  return ((OH + 7) / 8) * ((OW + 7) / 8);
}
