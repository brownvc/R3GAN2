// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_binding.cpp -- torch-facing TU of the sm120 grouped 3x3 conv + wgrad extension (grouped_conv_sm120,
// an sm_120a build).  Zero kernel code here (the two-TU split is load-bearing; see grouped_conv_kernel.cu).  Talks
// to the kernel TU over the extern "C" index ABI: names / smem / can, run_act (lrelu epilogue), run_slope (sign-bit
// slope epilogue), and the wgrad table (wgrad_names / can_wgrad / run_wgrad).  Every operand is checked with
// TORCH_CHECK BEFORE the launch (dtype, layout, shape, device, the geometry rule, the kernel TU's resource limits,
// 16-byte TMA alignment) and the kernel TU's return code raises: a caller never receives a buffer no kernel wrote.
// The plain fprop entry (and its epilogue query) and the sign-bitmap argument of run_act were retired (no
// production caller).  There is no fallback route here and no other kernel is tried.
//
// Geometry (a GENERAL rule -- no list of resolutions; grouped_conv.in_scope repeats it in Python):
//   C % 128 == 0                                    (the slab rule: the GS = 2 configuration consumes 64 channels
//                                                    per CTA; the package-wide rule is 4 x 32)
//   (H == 8 && W == 8 && N % 2 == 0)                (the image-pair path: two 8x8 images per 16x8 tile)
//   || (H % 16 == 0 && W % 8 == 0 && N >= 1)        (the 16x8-tile path; H == 8 with W != 8 has no kernel)
//   every extent <= INT32_MAX, 16 * W * C <= INT32_MAX, H * W * C * 2 < 2^40 B     (the kernel TU's limits)
//   wgrad additionally: C * 288 <= INT32_MAX          (the fixed-order split-K reduce indexes dW with an int)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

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

static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

std::vector<std::string> names() {
  std::vector<std::string> v;
  for (int i = 0; i < gconv_count(); ++i) v.emplace_back(gconv_name(i));
  return v;
}

// The geometry rule and the resource limits of the kernel TU on one activation-shaped tensor (x / a1).
void check_geometry(torch::Tensor const& x, const char* what) {
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  TORCH_CHECK(N > 0 && C > 0 && H > 0 && W > 0, what, ": every extent must be positive (a TMA tensor map needs "
              "nonzero extents), got ", x.sizes());
  TORCH_CHECK(N <= INT32_MAX && C <= INT32_MAX && H <= INT32_MAX && W <= INT32_MAX,
              what, ": every extent must fit int32 (kernel arguments / TMA coordinates), got ", x.sizes());
  TORCH_CHECK(C % 128 == 0, what, ": C % 128 == 0 required (the slab rule), got C = ", C);
  const bool is8 = (H == 8 && W == 8), generic = (H % 16 == 0 && W % 8 == 0);
  TORCH_CHECK(is8 || generic, what, ": geometry ", H, "x", W, " has no kernel: H == W == 8 (the image-pair path) "
              "or H % 16 == 0 && W % 8 == 0 (the 16x8-tile path) required");
  TORCH_CHECK(!is8 || N % 2 == 0, what, ": the 8x8 path consumes image pairs, N must be even, got N = ", N);
  // evaluated in this order so no product overflows int64
  TORCH_CHECK(int64_t(16) * W * C <= INT32_MAX, what, ": 16 * W * C = ", int64_t(16) * W * C,
              " exceeds the int32 tile offsets of the epilogue (W * C < 2^27 required)");
  TORCH_CHECK(H * W * C * 2 < (int64_t(1) << 40), what, ": the image stride ", H * W * C * 2,
              " B exceeds the TMA tensor-map stride limit (2^40 B)");
}

void check_common(torch::Tensor const& x, torch::Tensor const& wpk, torch::Tensor const& y, const char* what) {
  TORCH_CHECK(x.is_cuda() && wpk.is_cuda() && y.is_cuda(), what, ": CUDA tensors required");
  TORCH_CHECK(wpk.device() == x.device() && y.device() == x.device(),
              what, ": x, wpk, and y must be on the same CUDA device");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 &&
              wpk.scalar_type() == torch::kBFloat16 &&
              y.scalar_type() == torch::kBFloat16, what, ": bf16 required");
  TORCH_CHECK(x.dim() == 4 && y.dim() == 4, what, ": x, y must be NCHW 4D");
  TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast), what, ": x must be channels_last");
  TORCH_CHECK(y.is_contiguous(at::MemoryFormat::ChannelsLast), what, ": y must be channels_last");
  TORCH_CHECK(y.sizes() == x.sizes(), what, ": y shape must equal x shape");
  check_geometry(x, what);
  const auto C = x.size(1);
  TORCH_CHECK(wpk.dim() == 2 && wpk.size(0) == C && wpk.size(1) == 288 &&
              wpk.is_contiguous(), what, ": wpk must be contiguous [C, 288]");
  // contiguous is not aligned: a view at an odd element offset passes every layout check but is not a legal TMA
  // base address (cute::make_tma_copy would assert / encode garbage) and the weight copy reads 16-B chunks
  TORCH_CHECK(aligned16(x.const_data_ptr()) && aligned16(wpk.const_data_ptr()) && aligned16(y.const_data_ptr()),
              what, ": x, wpk and y storage must be 16-byte aligned");
}

// fused fprop + lrelu: y = lrelu(conv(x, wpk), alpha), one bf16 rounding at the store.
void run_act(int64_t i, torch::Tensor x, torch::Tensor wpk, torch::Tensor y, double alpha) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "gconv32.run_act: config index out of range");
  check_common(x, wpk, y, "gconv32.run_act");
  int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  TORCH_CHECK(gconv_can((int)i, N, C, H, W), "gconv32.run_act: config ", gconv_name((int)i),
              " cannot run shape N", N, " C", C, " H", H, " W", W);
  // fmaxf(v, alpha*v) == lrelu requires 0 <= alpha <= 1 (a NaN fails both comparisons)
  TORCH_CHECK(alpha >= 0.0 && alpha <= 1.0, "gconv32.run_act: alpha must be in [0, 1], got ", alpha);
  const at::cuda::CUDAGuard guard(x.device());   // footgun 31
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = gconv_run_act((int)i, x.const_data_ptr(), wpk.const_data_ptr(),
                         y.mutable_data_ptr(), (float)alpha,
                         N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "gconv32.run_act failed: ", cudaGetErrorString((cudaError_t)rc));
}

// fused conv * slope(slope_src): slope = alpha where slope_src's bf16 sign bit is set (-0 -> alpha), else 1.
// dgrad: x = dz2, wpk = the dgrad pack, slope_src = a1 -> dz1.  conv-slope (R1 VJP q step): the forward pack.
void run_slope(int64_t i, torch::Tensor x, torch::Tensor wpk, torch::Tensor y,
               torch::Tensor slope_src, double alpha) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "gconv32.run_slope: config index out of range");
  check_common(x, wpk, y, "gconv32.run_slope");
  TORCH_CHECK(alpha >= 0.0 && alpha <= 1.0, "gconv32.run_slope: alpha must be in [0, 1], got ", alpha);
  TORCH_CHECK(slope_src.defined(), "gconv32.run_slope: slope_src is required (bf16 channels_last, same shape as x)");
  TORCH_CHECK(slope_src.device() == x.device(), "gconv32.run_slope: slope_src must be on x's device");
  TORCH_CHECK(slope_src.is_cuda() && slope_src.scalar_type() == torch::kBFloat16 &&
              slope_src.sizes() == x.sizes() &&
              slope_src.is_contiguous(at::MemoryFormat::ChannelsLast),
              "gconv32.run_slope: slope_src must be bf16 channels_last, same shape as x");
  TORCH_CHECK(aligned16(slope_src.const_data_ptr()), "gconv32.run_slope: slope_src storage must be 16-byte aligned");
  int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  TORCH_CHECK(gconv_can((int)i, N, C, H, W), "gconv32.run_slope: config ", gconv_name((int)i),
              " cannot run shape N", N, " C", C, " H", H, " W", W);
  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = gconv_run_slope((int)i, x.const_data_ptr(), wpk.const_data_ptr(),
                           y.mutable_data_ptr(), slope_src.const_data_ptr(),
                           (float)alpha, N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "gconv32.run_slope failed: ", cudaGetErrorString((cudaError_t)rc));
}

std::vector<std::string> wgrad_names() {
  std::vector<std::string> v;
  for (int i = 0; i < gconv_wgrad_count(); ++i)
    v.emplace_back(gconv_wgrad_name(i));
  return v;
}

// dW[C,288] fp32 = wgrad(a1, dz2); k = ci + 32*kx + 96*ky (unpack via view(C,3,3,32).permute(0,3,1,2)).
// Deterministic split-K: fp32 partials in a per-call workspace, reduced in fixed peer order (no atomics).
void run_wgrad(int64_t i, torch::Tensor a1, torch::Tensor dz2, torch::Tensor dw) {
  TORCH_CHECK(i >= 0 && i < gconv_wgrad_count(), "gconv32.run_wgrad: wgrad config out of range");
  TORCH_CHECK(a1.is_cuda() && dz2.is_cuda() && dw.is_cuda(), "gconv32.run_wgrad: CUDA required");
  TORCH_CHECK(dz2.device() == a1.device() && dw.device() == a1.device(),
              "gconv32.run_wgrad: a1, dz2, dw must be on the same CUDA device");
  TORCH_CHECK(a1.scalar_type() == torch::kBFloat16 &&
              dz2.scalar_type() == torch::kBFloat16 &&
              dw.scalar_type() == torch::kFloat, "gconv32.run_wgrad: a1/dz2 bf16, dw fp32");
  TORCH_CHECK(a1.dim() == 4 && a1.sizes() == dz2.sizes(),
              "gconv32.run_wgrad: a1 and dz2 must be same-shape NCHW");
  TORCH_CHECK(a1.is_contiguous(at::MemoryFormat::ChannelsLast) &&
              dz2.is_contiguous(at::MemoryFormat::ChannelsLast),
              "gconv32.run_wgrad: a1 and dz2 must be channels_last");
  check_geometry(a1, "gconv32.run_wgrad");
  const int64_t C64 = a1.size(1);
  TORCH_CHECK(C64 * 288 <= INT32_MAX, "gconv32.run_wgrad: C * 288 = ", C64 * 288,
              " exceeds the int index of the split-K reduce (C <= 7,456,540 required)");
  TORCH_CHECK(dw.dim() == 2 && dw.size(0) == C64 && dw.size(1) == 288 &&
              dw.is_contiguous(), "gconv32.run_wgrad: dw must be contiguous fp32 [C, 288]");
  TORCH_CHECK(aligned16(a1.const_data_ptr()) && aligned16(dz2.const_data_ptr()),
              "gconv32.run_wgrad: a1 and dz2 storage must be 16-byte aligned (TMA base addresses)");
  int N = (int)a1.size(0), C = (int)a1.size(1), H = (int)a1.size(2), W = (int)a1.size(3);
  TORCH_CHECK(gconv_wgrad_can((int)i, N, C, H, W), "gconv32.run_wgrad: wgrad config ", gconv_wgrad_name((int)i),
              " cannot run shape N", N, " C", C, " H", H, " W", W);
  const at::cuda::CUDAGuard guard(a1.device());
  long ws_elems = gconv_wgrad_ws_elems((int)i, N, C, H, W);
  auto ws = torch::empty({ws_elems},
      torch::TensorOptions().dtype(torch::kFloat).device(a1.device()));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = gconv_wgrad_run((int)i, a1.const_data_ptr(), dz2.const_data_ptr(),
                           ws.mutable_data_ptr(), dw.mutable_data_ptr(),
                           N, C, H, W, (void*)stream);
  TORCH_CHECK(rc == 0, "gconv32.run_wgrad failed: ", cudaGetErrorString((cudaError_t)rc));
}

bool can_wgrad(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  TORCH_CHECK(i >= 0 && i < gconv_wgrad_count(), "gconv32.can_wgrad: wgrad config out of range");
  if (N < 1 || C < 1 || H < 1 || W < 1 || N > INT32_MAX || C > INT32_MAX || H > INT32_MAX || W > INT32_MAX) return false;
  return gconv_wgrad_can((int)i, (int)N, (int)C, (int)H, (int)W) != 0;
}

bool can(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "gconv32.can: config index out of range");
  if (N < 1 || C < 1 || H < 1 || W < 1 || N > INT32_MAX || C > INT32_MAX || H > INT32_MAX || W > INT32_MAX) return false;
  return gconv_can((int)i, (int)N, (int)C, (int)H, (int)W) != 0;
}

int64_t smem(int64_t i) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "gconv32.smem: config index out of range");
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
  m.def("run_wgrad", &run_wgrad,
        py::arg("i"), py::arg("a1"), py::arg("dz2"), py::arg("dw"));
}
