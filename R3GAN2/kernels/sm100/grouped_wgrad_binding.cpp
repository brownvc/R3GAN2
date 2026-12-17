// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_wgrad_binding.cpp — torch glue for the sm100 wgrad TU (two-TU split: the kernel TU stays torch-free).
//
// Surface: wgrad_names() (wgD_r8, wgD_t16), can_wgrad(i, N, C, H, W), and run_wgrad(i, a1, dz2, dw).
// wgD_r8 serves exact 8x8; wgD_t16 serves H % 16 == 0 && W % 16 == 0. Both require C % 128 == 0, N >= 1,
// and the kernel TU's resource limits.
// run_wgrad checks every operand BEFORE the workspace is allocated and raises (TORCH_CHECK) on any violation;
// nothing is cast, copied or re-laid-out.  grouped_wgrad.py owns the geometry -> configuration mapping and the
// public gconv_wgrad entry.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cstdint>

static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

extern "C" int wg100_count();
extern "C" const char* wg100_name(int);
extern "C" int wg100_can(int, int N, int C, int H, int W);
extern "C" long wg100_ws_elems(int, int N, int C, int H, int W);
extern "C" int wg100_run(int, const void* a1, const void* dz2, void* ws,
                         void* dw, int N, int C, int H, int W, void* stream);

namespace {

std::vector<std::string> wgrad_names() {
  std::vector<std::string> v;
  for (int i = 0; i < wg100_count(); ++i) v.emplace_back(wg100_name(i));
  return v;
}

// dW[C,288] fp32 = wgrad(a1, dz2), in (ci, ky, kx) order (= view(C,32,3,3)). Deterministic split-K.
void run_wgrad(int64_t i, torch::Tensor a1, torch::Tensor dz2,
               torch::Tensor dw) {
  TORCH_CHECK(i >= 0 && i < wg100_count(), "wgrad config out of range");
  TORCH_CHECK(a1.is_cuda() && dz2.is_cuda() && dw.is_cuda(), "CUDA required");
  TORCH_CHECK(dz2.device() == a1.device() && dw.device() == a1.device(),
              "a1, dz2, dw must be on the same CUDA device");
  TORCH_CHECK(a1.scalar_type() == torch::kBFloat16 &&
              dz2.scalar_type() == torch::kBFloat16 &&
              dw.scalar_type() == torch::kFloat, "a1/dz2 bf16, dw fp32");
  TORCH_CHECK(a1.dim() == 4 && a1.sizes() == dz2.sizes(),
              "a1 and dz2 must be same-shape NCHW");
  TORCH_CHECK(a1.is_contiguous(at::MemoryFormat::ChannelsLast) &&
              dz2.is_contiguous(at::MemoryFormat::ChannelsLast),
              "a1 and dz2 must be channels_last");
  TORCH_CHECK(a1.size(0) > 0 && a1.size(1) > 0 && a1.size(2) > 0 && a1.size(3) > 0,
              "wgrad: every extent must be positive, got ", a1.sizes());
  TORCH_CHECK(a1.size(0) <= INT32_MAX && a1.size(1) <= INT32_MAX && a1.size(2) <= INT32_MAX && a1.size(3) <= INT32_MAX,
              "wgrad: every extent must fit int32 (kernel arguments / TMA coordinates), got ", a1.sizes());
  int N = (int)a1.size(0), C = (int)a1.size(1),
      H = (int)a1.size(2), W = (int)a1.size(3);
  TORCH_CHECK(C % 128 == 0, "wgrad: C must be a multiple of 128 (groups of 32 channels), got ", C);
  TORCH_CHECK(aligned16(a1.data_ptr()) && aligned16(dz2.data_ptr()) && aligned16(dw.data_ptr()),
              "wgrad: a1 / dz2 / dw storage must be 16-byte aligned (TMA bases)");
  TORCH_CHECK(dw.dim() == 2 && dw.size(0) == C && dw.size(1) == 288 &&
              dw.is_contiguous(), "dw must be contiguous fp32 [C, 288]");
  TORCH_CHECK(wg100_can((int)i, N, C, H, W), "wgrad: ", wg100_name((int)i), " rejects shape [", N, ", ", C, ", ", H, ", ", W,
              "] (wgD_r8: exactly 8x8; wgD_t16: H % 16 == 0 && W % 16 == 0; C % 128 == 0, N >= 1, "
              "C * 288 <= INT32_MAX, H * W * C * 2 < 2^40 B)");
  const at::cuda::CUDAGuard guard(a1.device());
  long ws_elems = wg100_ws_elems((int)i, N, C, H, W);
  auto ws = torch::empty({ws_elems},
      torch::TensorOptions().dtype(torch::kFloat).device(a1.device()));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = wg100_run((int)i, a1.const_data_ptr(), dz2.const_data_ptr(),
                     ws.mutable_data_ptr(), dw.mutable_data_ptr(),
                     N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "wg100_run failed: ",
              rc == 999 ? "tensor map encode failed (cuTensorMapEncodeTiled)" : cudaGetErrorString((cudaError_t)rc));
}

bool can_wgrad(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  TORCH_CHECK(i >= 0 && i < wg100_count(), "wgrad config out of range");
  if (N < 1 || C < 1 || H < 1 || W < 1 || N > INT32_MAX || C > INT32_MAX || H > INT32_MAX || W > INT32_MAX)
    return false;                                   // never truncate an int64 extent into the int rule
  return wg100_can((int)i, (int)N, (int)C, (int)H, (int)W) != 0;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("wgrad_names", &wgrad_names);
  m.def("can_wgrad", &can_wgrad);
  m.def("run_wgrad", &run_wgrad);
}
