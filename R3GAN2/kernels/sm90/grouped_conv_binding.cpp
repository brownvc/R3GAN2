// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_binding.cpp -- torch-facing TU of the sm90 grouped 3x3 conv + grouped wgrad extension
// (grouped_conv_sm90).  Deliberately contains NO kernel code (two-TU split: torch/extension.h in a kernel TU made
// ptxas spill, measured 1.8x on sm100); all device work lives in grouped_conv_kernel.cu behind the extern "C"
// index ABI.
//
// Contract (a GENERAL rule -- no list of resolutions): every route runs on bf16 channels_last
// x [N, C, H, W] with
//   C % 128 == 0                                    (group slabs; the wgrad slab is one group)
//   (H == 8 && W == 8 && N % 2 == 0)                (the image-pair path, TW = 8 configurations)
//   || (H % 16 == 0 && W % 8 == 0 && N >= 1)        (the 16-row tile grid; TW = 16 configurations need W % 16)
//   every extent in int32, H * W * C * 2 < 2^40 B   (kernel arguments / TMA coordinates, the tensor map's stride)
// the packed bf16 weight [C, 288] (tensor.pack_gconv order), alpha in [0, 1], 16-byte-aligned storage.  The
// configuration index comes from the Python rule (grouped_conv.py / grouped_wgrad.py); its own can() must agree
// (the tile width and the shared-memory budget of the active device), or the call raises -- no other configuration
// is tried.  Every check runs BEFORE any output is allocated; a failed check raises (TORCH_CHECK) and nothing is
// launched.  A nonzero code from the kernel TU raises so a caller never receives an output no kernel wrote.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <tuple>

extern "C" {
int gconv_count();
const char* gconv_name(int);
long gconv_smem(int);
int gconv_can(int, int N, int C, int H, int W);
int gconv_run_act(int, const void* x, const void* wpk, void* y, float alpha,
                  int N, int C, int H, int W, void* stream);
int gconv_run_slope(int, const void* x, const void* wpk, void* y,
                    const void* slope, float alpha,
                    int N, int C, int H, int W, void* stream);
long gconv_slope_stats_ws_elems(int, int N, int C, int H, int W, int mode);
int gconv_run_slope_stats(int, const void* x, const void* wpk, void* y,
                          const void* slope, float alpha, const void* noise,
                          void* ws, void* db, void* ds, int mode,
                          int N, int C, int H, int W, void* stream);
int gconv_wgrad_count();
const char* gconv_wgrad_name(int);
int gconv_wgrad_can(int, int N, int C, int H, int W);
long gconv_wgrad_ws_elems(int, int N, int C, int H, int W);
int gconv_wgrad_run(int, const void* a1, const void* dz2, void* ws, void* dw,
                    int N, int C, int H, int W, void* stream);
}

namespace {

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

void rc_check(int rc, const char* what) {
  TORCH_CHECK(rc == 0, "gconv32_sm90 ", what, ": CUDA error ", rc, " (", cudaGetErrorString((cudaError_t)rc), ")");
}

struct Geo { int N, C, H, W; };

// x / dz2 / a1: the activation rule above (pure geometry; the configuration's tile width is checked by can()).
Geo check_activation(torch::Tensor const& x, const char* name) {
  TORCH_CHECK(x.is_cuda(), "gconv32_sm90: ", name, " must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "gconv32_sm90: ", name, " must be bf16, got ", x.scalar_type());
  TORCH_CHECK(x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast),
              "gconv32_sm90: ", name, " must be a 4-D channels_last (NHWC) tensor, got ", x.sizes(), " strides ", x.strides());
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  TORCH_CHECK(N > 0 && C > 0 && H > 0 && W > 0,
              "gconv32_sm90: every extent of ", name, " must be positive (a TMA descriptor needs nonzero dims), got ", x.sizes());
  TORCH_CHECK(N <= INT32_MAX && C <= INT32_MAX && H <= INT32_MAX && W <= INT32_MAX,
              "gconv32_sm90: every extent of ", name, " must fit int32 (kernel arguments / TMA coordinates), got ", x.sizes());
  TORCH_CHECK(C % 128 == 0, "gconv32_sm90: C % 128 == 0 required (group slabs), got C = ", C);
  const bool is8 = (H == 8 && W == 8), generic = (H % 16 == 0 && W % 8 == 0);
  TORCH_CHECK(is8 || generic, "gconv32_sm90: geometry ", H, "x", W, " has no kernel: H == W == 8 (the image-pair path) "
              "or H % 16 == 0 && W % 8 == 0 (the 16-row tile grid) required");
  TORCH_CHECK(!is8 || N % 2 == 0, "gconv32_sm90: the 8x8 path consumes image pairs, N must be even, got N = ", N);
  TORCH_CHECK(H * W * C * 2 < (int64_t(1) << 40), "gconv32_sm90: the image stride ", H * W * C * 2,
              " B exceeds the TMA tensor-map stride limit (2^40 B)");
  // contiguous is not aligned: a view at an odd element offset passes every layout check but is not a legal TMA
  // base address; refuse it here.
  TORCH_CHECK(aligned16(x.data_ptr()), "gconv32_sm90: ", name, " storage must be 16-byte aligned (TMA operand)");
  return Geo{(int)N, (int)C, (int)H, (int)W};
}

void check_pack(torch::Tensor const& wpk, torch::Tensor const& x, int C) {
  TORCH_CHECK(wpk.is_cuda() && wpk.device() == x.device(), "gconv32_sm90: wpk must live on ", x.device());
  TORCH_CHECK(wpk.scalar_type() == torch::kBFloat16, "gconv32_sm90: wpk must be bf16");
  TORCH_CHECK(wpk.dim() == 2 && wpk.size(0) == C && wpk.size(1) == 288 && wpk.is_contiguous(),
              "gconv32_sm90: wpk must be a contiguous packed weight [C, 288] = [", C, ", 288], got ", wpk.sizes());
  TORCH_CHECK(aligned16(wpk.data_ptr()), "gconv32_sm90: wpk storage must be 16-byte aligned");
}

void check_alpha(double alpha) {
  // fmaxf(v, alpha*v) == lrelu requires 0 <= alpha <= 1 (a NaN fails both comparisons)
  TORCH_CHECK(alpha >= 0.0 && alpha <= 1.0, "gconv32_sm90: alpha must be in [0, 1], got ", alpha);
}

void check_slope(torch::Tensor const& src, torch::Tensor const& x) {
  TORCH_CHECK(src.is_cuda() && src.device() == x.device(), "gconv32_sm90: slope_src must live on ", x.device());
  TORCH_CHECK(src.scalar_type() == torch::kBFloat16 && src.sizes() == x.sizes()
              && src.is_contiguous(at::MemoryFormat::ChannelsLast),
              "gconv32_sm90: slope_src must be bf16 channels_last of the operand's shape ", x.sizes(),
              ", got ", src.sizes(), " ", src.scalar_type());
  TORCH_CHECK(aligned16(src.data_ptr()), "gconv32_sm90: slope_src storage must be 16-byte aligned");
}

int gconv_index(int64_t i) {
  TORCH_CHECK(i >= 0 && i < gconv_count(), "gconv32_sm90: configuration index ", i, " out of range [0, ", gconv_count(), ")");
  return (int)i;
}

int wgrad_index(int64_t i) {
  TORCH_CHECK(i >= 0 && i < gconv_wgrad_count(), "gconv32_sm90: wgrad configuration index ", i, " out of range [0, ",
              gconv_wgrad_count(), ")");
  return (int)i;
}

void require_can(int i, Geo const& g) {
  TORCH_CHECK(gconv_can(i, g.N, g.C, g.H, g.W), "gconv32_sm90: configuration ", gconv_name(i), " does not serve N",
              g.N, " C", g.C, " ", g.H, "x", g.W, " (tile width / shared-memory budget); no other configuration is tried");
}

std::vector<std::string> names() {
  std::vector<std::string> v;
  for (int i = 0; i < gconv_count(); ++i) v.emplace_back(gconv_name(i));
  return v;
}

std::vector<std::string> wgrad_names() {
  std::vector<std::string> v;
  for (int i = 0; i < gconv_wgrad_count(); ++i) v.emplace_back(gconv_wgrad_name(i));
  return v;
}

int64_t smem(int64_t i) { return gconv_smem(gconv_index(i)); }

bool can(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  const int k = gconv_index(i);
  if (N < 1 || C < 1 || H < 1 || W < 1 || N > INT32_MAX || C > INT32_MAX || H > INT32_MAX || W > INT32_MAX) return false;
  return gconv_can(k, (int)N, (int)C, (int)H, (int)W) != 0;
}

bool can_wgrad(int64_t i, int64_t N, int64_t C, int64_t H, int64_t W) {
  const int k = wgrad_index(i);
  if (N < 1 || C < 1 || H < 1 || W < 1 || N > INT32_MAX || C > INT32_MAX || H > INT32_MAX || W > INT32_MAX) return false;
  return gconv_wgrad_can(k, (int)N, (int)C, (int)H, (int)W) != 0;
}

// y = lrelu(conv(x, wpk), alpha): bf16 channels_last, x's shape.
torch::Tensor run_act(int64_t i, torch::Tensor x, torch::Tensor wpk, double alpha) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int k = gconv_index(i);
  const Geo g = check_activation(x, "x");
  check_pack(wpk, x, g.C);
  check_alpha(alpha);
  require_can(k, g);
  auto y = torch::empty_like(x, x.options().memory_format(at::MemoryFormat::ChannelsLast));
  rc_check(gconv_run_act(k, x.const_data_ptr(), wpk.const_data_ptr(), y.mutable_data_ptr(), (float)alpha,
                         g.N, g.C, g.H, g.W, (void*)at::cuda::getCurrentCUDAStream().stream()), "run_act");
  return y;
}

// y = conv(x, wpk) * slope(slope_src): slope = alpha where the source's bf16 sign bit is set (-0 counts), else 1.
// dgrad: x = dz2, wpk = the dgrad pack, slope_src = a1 -> dz1.  conv-slope (R1 VJP q step): the forward pack.
torch::Tensor run_slope(int64_t i, torch::Tensor x, torch::Tensor wpk, double alpha, torch::Tensor slope_src) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int k = gconv_index(i);
  const Geo g = check_activation(x, "x");
  check_pack(wpk, x, g.C);
  check_alpha(alpha);
  check_slope(slope_src, x);
  require_can(k, g);
  auto y = torch::empty_like(x, x.options().memory_format(at::MemoryFormat::ChannelsLast));
  rc_check(gconv_run_slope(k, x.const_data_ptr(), wpk.const_data_ptr(), y.mutable_data_ptr(),
                           slope_src.const_data_ptr(), (float)alpha, g.N, g.C, g.H, g.W,
                           (void*)at::cuda::getCurrentCUDAStream().stream()), "run_slope");
  return y;
}

// dgrad-slope with the db (and, with noise, ds) channel reductions fused into the epilogue:
// db[c] = sum_pix y[pix, c], ds[c] = sum_pix noise[pix] * y[pix, c] over the BF16-ROUNDED y that is stored (fp32
// accumulation, fmaf leaves, fixed-order reduce).  noise: fp32 [N*H*W] in NHWC pixel order, or None (db only).
// Returns (y, db fp32 [C], ds fp32 [C] | None).
std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>
run_slope_stats(int64_t i, torch::Tensor x, torch::Tensor wpk, double alpha, torch::Tensor slope_src,
                c10::optional<torch::Tensor> noise) {
  const c10::cuda::CUDAGuard guard(x.device());
  const int k = gconv_index(i);
  const Geo g = check_activation(x, "x");
  check_pack(wpk, x, g.C);
  check_alpha(alpha);
  check_slope(slope_src, x);
  require_can(k, g);
  const int mode = noise.has_value() ? 2 : 1;
  const void* nptr = nullptr;
  if (noise.has_value()) {
    auto const& nz = *noise;
    TORCH_CHECK(nz.is_cuda() && nz.device() == x.device() && nz.scalar_type() == torch::kFloat && nz.dim() == 1
                && nz.is_contiguous() && nz.numel() == int64_t(g.N) * g.H * g.W,
                "gconv32_sm90: noise must be a contiguous fp32 [N*H*W] = [", int64_t(g.N) * g.H * g.W,
                "] vector on ", x.device(), ", got ", nz.sizes(), " ", nz.scalar_type());
    TORCH_CHECK(aligned16(nz.data_ptr()), "gconv32_sm90: noise storage must be 16-byte aligned");
    nptr = nz.const_data_ptr();
  }
  const long ws_elems = gconv_slope_stats_ws_elems(k, g.N, g.C, g.H, g.W, mode);
  TORCH_CHECK(ws_elems > 0, "gconv32_sm90: configuration ", gconv_name(k), " has no fused db/ds statistics for N",
              g.N, " C", g.C, " ", g.H, "x", g.W);
  auto y = torch::empty_like(x, x.options().memory_format(at::MemoryFormat::ChannelsLast));
  auto opts = torch::TensorOptions().dtype(torch::kFloat).device(x.device());
  auto ws = torch::empty({ws_elems}, opts);
  auto db = torch::empty({g.C}, opts);
  c10::optional<torch::Tensor> ds;
  void* dptr = nullptr;
  if (noise.has_value()) { ds = torch::empty({g.C}, opts); dptr = ds->mutable_data_ptr(); }
  rc_check(gconv_run_slope_stats(k, x.const_data_ptr(), wpk.const_data_ptr(), y.mutable_data_ptr(),
                                 slope_src.const_data_ptr(), (float)alpha, nptr, ws.mutable_data_ptr(),
                                 db.mutable_data_ptr(), dptr, mode, g.N, g.C, g.H, g.W,
                                 (void*)at::cuda::getCurrentCUDAStream().stream()), "run_slope_stats");
  return std::make_tuple(y, db, ds);
}

// dW[C, 288] fp32 = grouped 3x3 wgrad(a1, dz2); k = ci + 32*kx + 96*ky (tensor.unpack_gconv_wgrad).
// Deterministic split-K: fp32 partials in a per-call workspace, reduced in fixed order.
torch::Tensor run_wgrad(int64_t i, torch::Tensor a1, torch::Tensor dz2) {
  const c10::cuda::CUDAGuard guard(a1.device());
  const int k = wgrad_index(i);
  const Geo g = check_activation(a1, "a1");
  const Geo g2 = check_activation(dz2, "dz2");
  TORCH_CHECK(dz2.device() == a1.device(), "gconv32_sm90: a1 and dz2 must share one device");
  TORCH_CHECK(g2.N == g.N && g2.C == g.C && g2.H == g.H && g2.W == g.W,
              "gconv32_sm90: dz2 shape ", dz2.sizes(), " must equal a1 shape ", a1.sizes());
  TORCH_CHECK(int64_t(g.C) * 288 <= INT32_MAX, "gconv32_sm90: C * 288 must fit int32 (the split-K reduce index), got C = ", g.C);
  TORCH_CHECK(gconv_wgrad_can(k, g.N, g.C, g.H, g.W), "gconv32_sm90: wgrad configuration ", gconv_wgrad_name(k),
              " does not serve N", g.N, " C", g.C, " ", g.H, "x", g.W, "; no other configuration is tried");
  const long ws_elems = gconv_wgrad_ws_elems(k, g.N, g.C, g.H, g.W);
  TORCH_CHECK(ws_elems > 0, "gconv32_sm90: wgrad workspace of ", gconv_wgrad_name(k), " is empty for this geometry");
  auto opts = torch::TensorOptions().dtype(torch::kFloat).device(a1.device());
  auto ws = torch::empty({ws_elems}, opts);
  auto dw = torch::empty({g.C, 288}, opts);
  rc_check(gconv_wgrad_run(k, a1.const_data_ptr(), dz2.const_data_ptr(), ws.mutable_data_ptr(), dw.mutable_data_ptr(),
                           g.N, g.C, g.H, g.W, (void*)at::cuda::getCurrentCUDAStream().stream()), "run_wgrad");
  return dw;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("names", &names, "the gconv configuration names (index order)");
  m.def("smem", &smem, "dynamic shared memory of a configuration (bytes)", py::arg("i"));
  m.def("can", &can, "whether configuration i serves [N, C, H, W] on the active device",
        py::arg("i"), py::arg("N"), py::arg("C"), py::arg("H"), py::arg("W"));
  m.def("run_act", &run_act, "y = lrelu(conv3x3(x, wpk), alpha)",
        py::arg("i"), py::arg("x"), py::arg("wpk"), py::arg("alpha"));
  m.def("run_slope", &run_slope, "y = conv3x3(x, wpk) * slope(slope_src)",
        py::arg("i"), py::arg("x"), py::arg("wpk"), py::arg("alpha"), py::arg("slope_src"));
  m.def("run_slope_stats", &run_slope_stats, "(y, db, ds) = conv3x3(x, wpk) * slope(slope_src) with fused db / ds",
        py::arg("i"), py::arg("x"), py::arg("wpk"), py::arg("alpha"), py::arg("slope_src"), py::arg("noise") = py::none());
  m.def("wgrad_names", &wgrad_names, "the wgrad configuration names (index order)");
  m.def("can_wgrad", &can_wgrad, "whether wgrad configuration i serves [N, C, H, W] on the active device",
        py::arg("i"), py::arg("N"), py::arg("C"), py::arg("H"), py::arg("W"));
  m.def("run_wgrad", &run_wgrad, "dW fp32 [C, 288] = grouped 3x3 wgrad(a1, dz2)",
        py::arg("i"), py::arg("a1"), py::arg("dz2"));
}
