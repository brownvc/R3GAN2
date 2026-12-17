// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// gemm_ffn_binding.cpp — torch-facing TU of the sm8x FFN GEMM extension (one build per target: gemm_ffn_sm89 /
// gemm_ffn_sm86 / gemm_ffn_sm80).  Zero kernel code (two-TU split).  Index ABI to gemm_ffn_kernel.cu: names /
// epi / smem / can and run(i, A, B, D, aux, bias, noise, scale, alpha).  Every operand is checked with TORCH_CHECK
// before the launch (dtype, contiguity, shape, device, 16-byte alignment, the epilogue's required operands, the
// compile-time dx slope) and the kernel TU's status raises: a caller never receives a D no kernel wrote.

#include <cmath>
#include <cstdint>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

extern "C" {
int ffn_gemm_count();
const char* ffn_gemm_name(int);
int ffn_gemm_epi(int);
long long ffn_gemm_smem(int);
int ffn_gemm_can(int, int M, int N, int K);
int ffn_gemm_run(int, const void* A, const void* B, void* D, const void* aux,
                 const void* bias, const void* noise, const void* scale,
                 float alpha, int M, int N, int K, void* stream);
float ffn_gemm_dx_slope();
}

namespace {

enum Epi : int { kPlain = 0, kL1 = 1, kL1N = 2, kL3 = 3, kDxR = 4, kDxS = 5 };

std::vector<std::string> names() {
  std::vector<std::string> v;
  for (int i = 0; i < ffn_gemm_count(); ++i) v.emplace_back(ffn_gemm_name(i));
  return v;
}

// A [M,K] bf16 row-contig; B 2D bf16 contiguous — [N,K] for l* (ColumnMajor view) or [K,N] for dx (RowMajor);
// D [M,N] bf16; bias/scale fp32 [N]; noise fp32 [M]; aux bf16 [M,N] (residual or act).
void run(int64_t i, torch::Tensor A, torch::Tensor B, torch::Tensor D,
         std::optional<torch::Tensor> aux, std::optional<torch::Tensor> bias,
         std::optional<torch::Tensor> noise, std::optional<torch::Tensor> scale,
         double alpha) {
  TORCH_CHECK(i >= 0 && i < ffn_gemm_count(), "config index out of range");
  int epi = ffn_gemm_epi((int)i);
  TORCH_CHECK(A.is_cuda() && A.dim() == 2 && A.is_contiguous() &&
              A.scalar_type() == torch::kBFloat16, "A must be [M,K] bf16 contig");
  TORCH_CHECK(B.is_cuda() && B.dim() == 2 && B.is_contiguous() &&
              B.scalar_type() == torch::kBFloat16, "B must be 2D bf16 contig");
  TORCH_CHECK(D.is_cuda() && D.dim() == 2 && D.is_contiguous() &&
              D.scalar_type() == torch::kBFloat16, "D must be [M,N] bf16 contig");
  int M = (int)A.size(0), K = (int)A.size(1);
  bool dx = (epi == kDxR || epi == kDxS);
  int N = dx ? (int)B.size(1) : (int)B.size(0);
  TORCH_CHECK(dx ? (B.size(0) == K) : ((int)B.size(1) == K),
              "B shape mismatch: expected ", dx ? "[K,N]" : "[N,K]");
  TORCH_CHECK(D.size(0) == M && D.size(1) == N, "D shape mismatch");
  TORCH_CHECK(B.device() == A.device() && D.device() == A.device(),
              "A, B, and D must be on the same CUDA device");
  // dxs applies a COMPILE-TIME slope (sm100 contract); reject a
  // runtime alpha that silently would not be used.
  if (epi == kDxS)
    TORCH_CHECK(std::abs(alpha - (double)ffn_gemm_dx_slope()) < 1e-6,
                "dxs slope is compile-time ", (double)ffn_gemm_dx_slope(),
                " (DX_LEAKY_SLOPE); got alpha=", alpha,
                " — rebuild with -DDX_LEAKY_SLOPE=<value> to change it");
  TORCH_CHECK(ffn_gemm_can((int)i, M, N, K), "config ", ffn_gemm_name((int)i),
              " cannot run M", M, " N", N, " K", K);

  // the kernels read every operand with 16-byte vector loads (cp.async mainloop, EVT row/aux loads): a contiguous
  // view at a 4-byte offset would pass the dtype / numel checks and fault (sticky cudaErrorMisalignedAddress)
  auto aligned16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; };
  TORCH_CHECK(aligned16(A.const_data_ptr()) && aligned16(B.const_data_ptr()) && aligned16(D.const_data_ptr()),
              "A / B / D storage must be 16-byte aligned");
  auto opt_ptr = [&](std::optional<torch::Tensor>& t, torch::ScalarType ty,
                     int64_t numel, const char* what) -> const void* {
    if (!t.has_value()) return nullptr;
    TORCH_CHECK(t->is_cuda() && t->device() == A.device() &&
                t->scalar_type() == ty && t->is_contiguous() &&
                t->numel() == numel, what,
                " tensor invalid (dtype/contiguity/numel/device)");
    TORCH_CHECK(aligned16(t->const_data_ptr()), what, " storage must be 16-byte aligned");
    return t->const_data_ptr();
  };
  const void* aux_p = opt_ptr(aux, torch::kBFloat16, int64_t(M) * N, "aux");
  const void* bias_p = opt_ptr(bias, torch::kFloat, N, "bias");
  const void* noise_p = opt_ptr(noise, torch::kFloat, M, "noise");
  const void* scale_p = opt_ptr(scale, torch::kFloat, N, "scale");

  if (epi == kL1 || epi == kL1N) TORCH_CHECK(bias_p, "bias required");
  if (epi == kL1N) TORCH_CHECK(noise_p && scale_p, "noise+scale required");
  if (epi == kL3 || epi == kDxR || epi == kDxS)
    TORCH_CHECK(aux_p, "aux (residual/act) required");

  const at::cuda::CUDAGuard guard(A.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = ffn_gemm_run((int)i, A.const_data_ptr(), B.const_data_ptr(),
                        D.mutable_data_ptr(), aux_p, bias_p, noise_p, scale_p,
                        (float)alpha, M, N, K, (void*)stream);
  TORCH_CHECK(rc == 0, "ffn_gemm_run failed rc=", rc, " (cutlass status+100)");
}

bool can(int64_t i, int64_t M, int64_t N, int64_t K) {
  TORCH_CHECK(i >= 0 && i < ffn_gemm_count(), "config index out of range");
  return ffn_gemm_can((int)i, (int)M, (int)N, (int)K) != 0;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("names", &names);
  m.def("epi", [](int64_t i) { return (int64_t)ffn_gemm_epi((int)i); });
  m.def("smem", [](int64_t i) { return (int64_t)ffn_gemm_smem((int)i); });
  m.def("can", &can);
  m.def("run", &run,
        py::arg("i"), py::arg("A"), py::arg("B"), py::arg("D"),
        py::arg("aux") = std::nullopt, py::arg("bias") = std::nullopt,
        py::arg("noise") = std::nullopt, py::arg("scale") = std::nullopt,
        py::arg("alpha") = 0.2);
}
