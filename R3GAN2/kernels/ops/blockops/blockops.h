// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// FFN block operand pack (no fixed shapes): the launch
// descriptor and the entry points shared by blockops_kernel.cu and blockops_binding.cpp.  Canonical row / column
// order only: no pair-layout position tables (pos1 / pos3 / dstF / dstD) and no acp images.
//
// Extents are 32-bit: the binding admits a tensor only when its element count fits int32 (INT32_MAX), which bounds
// every extent below, the flat row count R1 + R2 + R3 (through the stats tensor's 3 * rows elements) and the launch
// grids; element offsets inside the kernels are int64 (row * K + k).
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>

struct BopDesc {
  // raw weights [R, K] fp32, row-major contiguous; any K >= 1 per section (the kernel picks the register-resident
  // row for K <= bop_kmax() and the generic strided row beyond, per section, bitwise the same values)
  const float* W1; const float* W2; const float* W3;
  int R1, K1, Cin, R2, K2, R3, K3;
  int centered1, centered2, centered3;
  int has_noise;        // K1 == Cin + 2 (columns Cin = noise scale, Cin + 1 = bias) else Cin + 1 (bias)
  float scale1, scale2, scale3, gain2, eps;
  const float* ig;      // [Cin] or null (== 1)
  const float* rg;      // [R3]  or null (== 1)
  // forward outputs
  __nv_bfloat16* w1k; float* b1; float* s1; __nv_bfloat16* w2k; __nv_bfloat16* w3k;
  float* stats;         // [(R1+R2+R3), 3]: mean, n, norm
  // backward inputs (cotangents of the forward outputs, fp32) and outputs
  const float* g1; const float* gb1; const float* gs1; const float* g2; const float* g3;
  float* gW1; float* gW2; float* gW3;
  float* dig_scratch;   // [R1, Cin] products for d ig, or null
  float* drg;           // [R3] or null
};

// Entry points (blockops_kernel.cu).  The launches return cudaGetLastError() as an int (0 = success); they do NOT
// validate the descriptor -- the binding refuses every out-of-contract operand before calling them.
extern "C" int bop_kmax();                                                   // register-resident row capacity (informational: the path boundary, not a limit)
extern "C" int bop_run_fwd(const BopDesc* d, cudaStream_t stream);
extern "C" int bop_run_bwd(const BopDesc* d, cudaStream_t stream);
extern "C" int bop_run_colsum(const float* sc, float* out, int R, int C, cudaStream_t stream);
