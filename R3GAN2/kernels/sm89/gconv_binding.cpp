// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// gconv_binding.cpp — torch-facing TU of the sm8x grouped-conv extension (one build per target: gconv_sm89 /
// gconv_sm86 / gconv_sm80).  Zero kernel code here (the two-TU split is load-bearing; see gconv_kernel.cu).
// Talks to the kernel TU over the extern "C" index ABI: names / smem / can, run_act (lrelu epilogue), run_slope
// (sign-bit slope epilogue), and the wgrad table.  Every operand is checked with TORCH_CHECK BEFORE the launch and
// the kernel TU's return code raises (a caller never receives a buffer no kernel wrote).  The plain fprop entry
// and the sign-bitmap argument of run_act were retired (no production caller).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

extern "C" {
int gconv_count();
const char* gconv_name(int);
long gconv_smem(int);
int gconv_can(int, int N, int C, int H, int W);
int gconv_run_act(int, const void* x, const void* wpk, void* y,
                  float alpha,
                  int N, int C, int H, int W, void* stream);
int gconv_run_slope(int, const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    int N, int C, int H, int W, void* stream);
int gconv_wgrad_count();
const char* gconv_wgrad_name(int);
int gconv_wgrad_can(int, int N, int C, int H, int W);
long gconv_wgrad_ws_elems(int, int N, int C, int H, int W);
int gconv_wgrad_run(int, const void* a1, const void* dz2, void* ws, void* dw,
                    int N, int C, int H, int W, void* stream);
}

namespace {

std::vector<std::string> names() {
  std::vector<std::string> v;
  for (int i = 0; i < gconv_count(); ++i) v.emplace_back(gconv_name(i));
  return v;
}

void check_common(torch::Tensor const& x, torch::Tensor const& wpk,
                  torch::Tensor const& y) {
  TORCH_CHECK(x.is_cuda() && wpk.is_cuda() && y.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(wpk.device() == x.device() && y.device() == x.device(),
              "x, wpk, and y must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
              wpk.scalar_type() == torch::kBFloat16 &&
              y.scalar_type() == torch::kBFloat16, "bf16 required");
  TORCH_CHECK(x.dim() == 4 && y.dim() == 4, "x, y must be NCHW 4D");
  TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast),
              "x must be channels_last");
  TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast),
              "y must be channels_last");
  TORCH_CHECK(y.sizes() == x.sizes(), "y shape must equal x shape");
  const auto C = x.size(1);
  TORCH_CHECK(C % 128 == 0, "C must be a multiple of 128");
  TORCH_CHECK(wpk.dim() == 2 && wpk.size(0) == C && wpk.size(1) == 288 &&
              wpk.is_contiguous(), "wpk must be contiguous [C, 288]");
}

// fused fprop + lrelu: y = lrelu(conv(x, wpk), alpha), one bf16 rounding at the store.
void run_act(int64_t i, torch::Tensor x, torch::Tensor wpk, torch::Tensor y, double alpha) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "config index out of range");
  check_common(x, wpk, y);
  const at::cuda::CUDAGuard guard(x.device());
  int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  TORCH_CHECK(gconv_can((int)i, N, C, H, W), "config ", gconv_name((int)i), " cannot run shape N", N,
              " C", C, " H", H, " W", W);
  // fmaxf(v, alpha*v) == lrelu requires 0 <= alpha <= 1
  TORCH_CHECK(alpha >= 0.0 && alpha <= 1.0, "alpha must be in [0, 1], got ", alpha);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = gconv_run_act((int)i, x.const_data_ptr(), wpk.const_data_ptr(),
                         y.mutable_data_ptr(), (float)alpha,
                         N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "gconv_run_act failed: ",
              cudaGetErrorString((cudaError_t)rc));
}

// fused conv * lrelu'(slope_src) — slope alpha where slope_src sign bit set.
void run_slope(int64_t i, torch::Tensor x, torch::Tensor wpk, torch::Tensor y,
               torch::Tensor slope_src, double alpha) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "config index out of range");
  check_common(x, wpk, y);
  TORCH_CHECK(alpha >= 0.0 && alpha <= 1.0, "alpha must be in [0, 1], got ", alpha);
  TORCH_CHECK(slope_src.device() == x.device(), "slope_src must be on x's device");
  TORCH_CHECK(slope_src.scalar_type() == torch::kBFloat16 &&
              slope_src.sizes() == x.sizes() &&
              slope_src.is_contiguous(at::MemoryFormat::ChannelsLast),
              "slope_src must be bf16 channels_last, same shape as x");
  const at::cuda::CUDAGuard guard(x.device());
  int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  TORCH_CHECK(gconv_can((int)i, N, C, H, W), "config ", gconv_name((int)i), " cannot run shape N", N,
              " C", C, " H", H, " W", W);
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = gconv_run_slope((int)i, x.const_data_ptr(), wpk.const_data_ptr(),
                           y.mutable_data_ptr(), slope_src.const_data_ptr(),
                           (float)alpha, N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "gconv_run_slope failed: ",
              cudaGetErrorString((cudaError_t)rc));
}

std::vector<std::string> wgrad_names() {
  std::vector<std::string> v;
  for (int i = 0; i < gconv_wgrad_count(); ++i)
    v.emplace_back(gconv_wgrad_name(i));
  return v;
}

// dW[C,288] fp32 = wgrad(a1, dz2); k = ci + 32*kx + 96*ky (unpack via
// view(C,3,3,32).permute(0,3,1,2)). Deterministic split-K: fp32 partials in
// a per-call workspace, reduced in fixed order.
void run_wgrad(int64_t i, torch::Tensor a1, torch::Tensor dz2,
               torch::Tensor dw) {
  TORCH_CHECK(i >= 0 && i < gconv_wgrad_count(), "wgrad config out of range");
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
  int N = (int)a1.size(0), C = (int)a1.size(1),
      H = (int)a1.size(2), W = (int)a1.size(3);
  TORCH_CHECK(C % 128 == 0, "C must be a multiple of 128");
  TORCH_CHECK(dw.dim() == 2 && dw.size(0) == C && dw.size(1) == 288 &&
              dw.is_contiguous(), "dw must be contiguous fp32 [C, 288]");
  TORCH_CHECK(gconv_wgrad_can((int)i, N, C, H, W), "wgrad config ", gconv_wgrad_name((int)i),
              " cannot run shape N", N, " C", C, " H", H, " W", W);
  const at::cuda::CUDAGuard guard(a1.device());
  long ws_elems = gconv_wgrad_ws_elems((int)i, N, C, H, W);
  auto ws = torch::empty({ws_elems},
      torch::TensorOptions().dtype(torch::kFloat).device(a1.device()));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = gconv_wgrad_run((int)i, a1.const_data_ptr(), dz2.const_data_ptr(),
                           ws.mutable_data_ptr(), dw.mutable_data_ptr(),
                           N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "gconv_wgrad_run failed: ",
              cudaGetErrorString((cudaError_t)rc));
}

bool can_wgrad(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  TORCH_CHECK(i >= 0 && i < gconv_wgrad_count(), "wgrad config out of range");
  return gconv_wgrad_can((int)i, (int)N, (int)C, (int)H, (int)W) != 0;
}

bool can(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "config index out of range");
  return gconv_can((int)i, (int)N, (int)C, (int)H, (int)W) != 0;
}

int64_t smem(int64_t i) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "config index out of range");
  return gconv_smem((int)i);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("names", &names);
  m.def("smem", &smem);
  m.def("can", &can);
  m.def("run_act", &run_act,
        py::arg("i"), py::arg("x"), py::arg("wpk"), py::arg("y"), py::arg("alpha"));
  m.def("run_slope", &run_slope,
        py::arg("i"), py::arg("x"), py::arg("wpk"), py::arg("y"), py::arg("slope_src"), py::arg("alpha"));
  m.def("wgrad_names", &wgrad_names);
  m.def("can_wgrad", &can_wgrad);
  m.def("run_wgrad", &run_wgrad);
}
