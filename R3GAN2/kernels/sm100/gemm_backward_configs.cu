// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// =============================================================================
//  sm100_ffn_backward_instances.cu
//  Production tile-shape instantiations of the SM100 backward FFN GEMMs.
//
//  gemm_backward.py binds the dx_* symbols and picks one per M (tile_for; a
//  fixed function, no autotuning). Naming: dx_<MmaM>x<N>_<clusterM>x<clusterN> ; MmaM=256 (2SM).
//  dx also takes runtime (raster, swizzle) tile-scheduler knobs (no recompile).
//
//  dx set pruned from an 8-config sweep at fixed batch (M = N*res^2), C=1024:
//    256x128_2x1  wins small M (<~16k)         -- narrow N-tile, least waste
//    256x256_2x1  workhorse, wins mid M (~65k-260k); beats cuBLAS there
//    256x256_2x2  wins the huge-M tail (>~1M)  -- cluster crossover: bigger
//                 B-multicast finally amortizes once M is enormous
//  Dropped: 1SM tiles (never won, even at M=2k); deep-K (M-independent, dead);
//  256x128_4x1 / 256x256_4x1 / 256x256_4x2 (dominated); raster/swizzle tuning
//  (no-op -- W is L2-resident, so tile placement doesn't move the needle).
//
//  Build (driven by the frontend via torch cpp_extension):
//    nvcc -gencode arch=compute_100a,code=sm_100a -std=c++17 -O3 -DGEMM_BF16
//    +  -DDX_RESIDUAL_ONLY  for a fast dx-profiling build (residual epilogue only)
// =============================================================================
#include "gemm_backward_kernel.cuh"

// ---- dx: dX = dY @ W (+ residual | . slope(act)); persistent scheduler --------
// RowMajor B (weight as-stored) -- a K-major (ColumnMajor B, transposed weight)
// variant was tested and is ~9% SLOWER at large M, so there is no layout penalty
// to recover; the UMMA feeds its B operand faster from an N-contiguous layout.
DX_SIG(dx_256x128_2x1) { return run_dx<Shape<_256,_128,_64>, Shape<_2,_1,_1>>(dY, W, residual, act, raster, swizzle); }
DX_SIG(dx_256x256_2x1) { return run_dx<Shape<_256,_256,_64>, Shape<_2,_1,_1>>(dY, W, residual, act, raster, swizzle); }
// dx_256x256_2x2 (the > 1M-row tail) is outside the workload (M <= 524288 at N = 512, res 32) and is not built.

torch::Tensor dx_packed(torch::Tensor dy,torch::Tensor w,torch::Tensor mask,int64_t kind,int64_t raster,int64_t swizzle){
#define CASE(K) if(kind==K){ if(dy.numel()/dy.size(3)<16384) return sm100_ffn_bwd::dx_packed_impl<K,Shape<_256,_128,_64>>(dy,w,mask,raster,swizzle); return sm100_ffn_bwd::dx_packed_impl<K,Shape<_256,_256,_64>>(dy,w,mask,raster,swizzle); }
CASE(0)
#undef CASE
TORCH_CHECK(false,"invalid packed layout");
}
