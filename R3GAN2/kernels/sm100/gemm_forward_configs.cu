// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// Deterministic production rule: c2, c4, c4e32, c4ve64; c1 is not built.
#include "gemm_forward_kernel.cuh"

GEMM_FFN_SIG(gemm_ffn_c2) { return run_gemm<Shape<_256,_128,_64>, Shape<_2,_1,_1>>(input, weight, bias, noise, scale, leaky_slope, residual, out, sidecar); }
GEMM_FFN_SIG(gemm_ffn_c4) { return run_gemm<Shape<_256,_256,_64>, Shape<_2,_1,_1>>(input, weight, bias, noise, scale, leaky_slope, residual, out, sidecar); }
// S-001 (2026-09-08): explicit epilogue subtiles. c4e32 = 128x32 subtile (wins the residual L3 shape by 6 % burst /
// 1.4 % sustained); c4ve64 = 128x64 subtile with a void C operand (L1/L1N: -2..-6 % burst). Both bitwise vs c4.
// The explicit schedule (2SM TMA warp-specialized) is required alongside an explicit epilogue tile.
GEMM_FFN_SIG(gemm_ffn_c4e32)  { return run_gemm<Shape<_256,_256,_64>, Shape<_2,_1,_1>, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100, cutlass::epilogue::TmaWarpSpecialized2Sm, Shape<_128,_32>>(input, weight, bias, noise, scale, leaky_slope, residual, out, sidecar); }
GEMM_FFN_SIG(gemm_ffn_c4ve64) { return run_gemm<Shape<_256,_256,_64>, Shape<_2,_1,_1>, cutlass::gemm::KernelTmaWarpSpecialized2SmSm100, cutlass::epilogue::TmaWarpSpecialized2Sm, Shape<_128,_64>, true>(input, weight, bias, noise, scale, leaky_slope, residual, out, sidecar); }
