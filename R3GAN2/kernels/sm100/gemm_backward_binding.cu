// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// R3GAN2/kernels/sm100/bind_ffn_backward.cu
// Pybind layer for sm100_ffn_backward_instances.cu.
// Requires sm100_gemm_ffn_backward_evt.cuh to be present in this directory.
#include <torch/extension.h>
#include "gemm_backward_kernel.cuh"

// Prototypes for the instance symbols defined in sm100_ffn_backward_instances.cu.
DX_SIG(dx_256x128_2x1);
DX_SIG(dx_256x256_2x1);

torch::Tensor dx_packed(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dx_packed", &dx_packed, "SM100 FFN dX with prefetched packed slope");
  m.def("dx_256x128_2x1", &dx_256x128_2x1, "SM100 FFN dX 256x128 cluster 2x1");
  m.def("dx_256x256_2x1", &dx_256x256_2x1, "SM100 FFN dX 256x256 cluster 2x1");
}
