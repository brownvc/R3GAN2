// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// grouped_conv_binding.cpp -- torch-facing TU of the sm100 grouped 3x3 conv.  Deliberately contains NO kernel
// code: torch/extension.h sharing a TU with the kernel templates made ptxas spill 4 of 8 instantiations at 254
// regs (~1.8x, measured).  All device work lives in grouped_conv_kernel.cu behind the extern "C" entry points.
//
// Contract (a GENERAL rule -- no list of resolutions): two routes, fprop_act (lrelu epilogue) and
// fprop_slope (slope-multiply epilogue), on bf16 channels_last x [N, C, H, W] with (three kernels behind them: the
// image-pair kernel at 8x8, the dense weight-stationary WS64 kernel at W % 16 == 0, the 16x8-tile kernel otherwise)
//   C % 128 == 0                                    (group slabs of 4 x 32 channels)
//   (H == 8 && W == 8 && N % 2 == 0)                (the image-pair kernel)
//   || (H % 16 == 0 && W % 8 == 0 && N >= 1)        (the 16x8-tile kernel)
//   16 * W * C <= INT32_MAX, H * W * C * 2 < 2^40 B, every extent in int32   (the kernel TU's resource limits)
// the packed bf16 weight [C, 288], alpha in [0, 1], 16-byte-aligned storage.  Every check below runs BEFORE the
// output is allocated; a failed check raises (TORCH_CHECK) and nothing is launched.  There is no fallback route
// and no variant / slab argument: the kernel TU routes by the same rule (sm100_packed_gconv32_route) and reports a code.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>

static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

extern "C" int sm100_packed_gconv32_run_act(void const* x, void const* wpk, void* y,
                               int N, int H, int W, int C, float alpha, cudaStream_t stream);
extern "C" int sm100_packed_gconv32_run_slope(void const* x, void const* wpk, void* y,
                                 int N, int H, int W, int C, float alpha,
                                 void const* slope_src, cudaStream_t stream);
extern "C" void sm100_packed_gconv32_pack_order_fill(long long* p);
// The dense weight-stationary kernel (grouped_conv_ws_kernel.cu): src == nullptr -> lrelu, else conv * slope(src).
extern "C" int sm100_packed_gconv32ws_run(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha,
                             void const* src, cudaStream_t stream);
// ... and its slope route fed by the L1 GEMM's sign sidecar (gemm_forward SignSidecarStore, uint8 [C/64][N H W][8])
extern "C" int sm100_packed_gconv32ws_run_mask(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha,
                                  void const* mask, cudaStream_t stream);
// ... the forward writing its output's sign sidecar (lane layout, sm100_packed_gconv32ws_lane_mask_bytes) and the slope route reading it
extern "C" int64_t sm100_packed_gconv32ws_lane_mask_bytes(int N, int H, int W, int C);
extern "C" int sm100_packed_gconv32ws_run_act_mask(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha,
                                      void* mask_out, cudaStream_t stream);
extern "C" int sm100_packed_gconv32ws_run_mask_lane(void const* x, void const* pk, void* y, int N, int H, int W, int C, float alpha,
                                       void const* mask, cudaStream_t stream);

extern "C" int sm100_packed_gconv32_run_act_mask(void const*,void const*,void*,int,int,int,int,float,void*,cudaStream_t);
extern "C" int sm100_packed_gconv32_run_slope_mask(void const*,void const*,void*,int,int,int,int,float,void const*,cudaStream_t);
// Route rule shared with grouped_conv.py (_ws_route): among the admissible geometries, W % 16 == 0 (and C % 64 == 0,
// implied by C % 128 == 0) goes to the weight-stationary kernel, whose pack is [C, 288] in ITS order; 8x8 keeps the
// image-pair kernel and W % 16 != 0 the 16x8-tile kernel (the pack-order pack).  Both sides apply the same rule, so
// the pack the Python layer chose always matches the kernel this TU launches.
static bool ws_route(int64_t N, int64_t H, int64_t W, int64_t C) { (void)N; return !(H == 8 && W == 8) && W % 16 == 0 && C % 64 == 0; }

// The entry points report failures instead of printing them: 0 = launched, > 0 = a cudaError_t
// (attribute install, launch), < 0 = a kernel-TU code.  The binding raises so the caller never
// receives an output tensor that no kernel wrote.
static void sm100_packed_gconv32_check(int rc, char const* what)
{
  if (rc == 0) return;
  if (rc > 0) TORCH_CHECK(false, "sm100_packed_gconv32 ", what, ": CUDA error: ", cudaGetErrorString((cudaError_t)rc));
  TORCH_CHECK(false, "sm100_packed_gconv32 ", what, ": ",
              rc == -1 ? "kernel launch failed"
            : rc == -2 ? "geometry has no kernel (8x8 with N even, or H % 16 == 0 && W % 8 == 0, C % 128 == 0)"
            : rc == -3 ? "geometry exceeds a resource limit (16 * W * C <= INT32_MAX, H * W * C * 2 < 2^40 B)"
            : "internal error",
              " (rc ", rc, ")");
}

static void checks(torch::Tensor const& x, torch::Tensor const& wpk, double alpha)
{
  TORCH_CHECK(x.is_cuda() && wpk.is_cuda(), "sm100_packed_gconv32: CUDA tensors required");
  TORCH_CHECK(x.device() == wpk.device(), "sm100_packed_gconv32: x and wpk on different devices");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && wpk.scalar_type() == torch::kBFloat16,
              "sm100_packed_gconv32: bf16 required");
  TORCH_CHECK(x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast),
              "sm100_packed_gconv32: NCHW logical + channels_last (NHWC physical) required");
  TORCH_CHECK(wpk.dim() == 2 && wpk.size(1) == 288 && wpk.is_contiguous(),
              "sm100_packed_gconv32: packed weight [C,288] required");
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  TORCH_CHECK(N > 0 && C > 0 && H > 0 && W > 0, "sm100_packed_gconv32: every extent must be positive (a TMA descriptor needs nonzero dims), got ", x.sizes());
  TORCH_CHECK(N <= INT32_MAX && C <= INT32_MAX && H <= INT32_MAX && W <= INT32_MAX,
              "sm100_packed_gconv32: every extent must fit int32 (kernel arguments / TMA coordinates), got ", x.sizes());
  TORCH_CHECK(C % 128 == 0 && wpk.size(0) == C,
              "sm100_packed_gconv32: C % 128 == 0 (group slabs of 4 x 32 channels) and wpk rows == C required, got C ", C, " wpk ", wpk.sizes());
  // The general geometry rule (the kernel TU's sm100_packed_gconv32_route, grouped_conv.in_scope): the 8x8 image-pair kernel
  // or the 16x8-tile kernel; there is no other kernel and no list of resolutions.
  const bool is8 = (H == 8 && W == 8), generic = (H % 16 == 0 && W % 8 == 0);
  TORCH_CHECK(is8 || generic, "sm100_packed_gconv32: geometry ", H, "x", W, " has no kernel: H == W == 8 (the image-pair kernel) "
              "or H % 16 == 0 && W % 8 == 0 (the 16x8-tile kernel) required");
  TORCH_CHECK(!is8 || N % 2 == 0, "sm100_packed_gconv32: the 8x8 kernel consumes image pairs, N must be even, got N = ", N);
  // Resource limits of the kernel TU (evaluated in this order so no product overflows int64): the epilogue's
  // in-tile offsets are int32 over TH = 16 rows of pitch W * C; the TMA tensor map's image stride is < 2^40 B.
  TORCH_CHECK(int64_t(16) * W * C <= INT32_MAX, "sm100_packed_gconv32: 16 * W * C = ", int64_t(16) * W * C,
              " exceeds the int32 tile offsets of the epilogue (W * C < 2^27 required)");
  TORCH_CHECK(H * W * C * 2 < (int64_t(1) << 40), "sm100_packed_gconv32: the image stride ", H * W * C * 2,
              " B exceeds the TMA tensor-map stride limit (2^40 B)");
  // contiguous is not aligned: a view at an odd element offset passes every layout check but is not a legal TMA
  // base address (cute::make_tma_copy would assert / encode garbage); refuse it here.
  TORCH_CHECK(aligned16(x.data_ptr()) && aligned16(wpk.data_ptr()), "sm100_packed_gconv32: x and wpk storage must be 16-byte aligned");
  TORCH_CHECK(alpha >= 0.0 && alpha <= 1.0, "sm100_packed_gconv32: alpha must be in [0, 1], got ", alpha);   // NaN fails both
}

// Optional sign_out is the common uint8 [C/64][N*H*W][8] layout on every supported geometry.
torch::Tensor sm100_packed_gconv32_fprop_act(torch::Tensor x, torch::Tensor wpk, double alpha, c10::optional<torch::Tensor> sign_out)
{
  const c10::cuda::CUDAGuard _dev_guard(x.device());  // footgun 31
  checks(x, wpk, alpha);
  const int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  if (sign_out.has_value()) {
    TORCH_CHECK(sign_out->is_cuda() && sign_out->device() == x.device() && sign_out->scalar_type() == torch::kUInt8 && sign_out->is_contiguous()
                && sign_out->numel() == (int64_t(N)*H*W*C/8) && aligned16(sign_out->data_ptr()),
                "sm100_packed_gconv32: sign_out must be a contiguous, 16-byte aligned uint8 CUDA tensor of N*H*W*C/8 bytes on x's device");
  }
  auto y = torch::empty_like(x, x.options().memory_format(at::MemoryFormat::ChannelsLast));
  if (sign_out.has_value())
    sm100_packed_gconv32_check((ws_route(N,H,W,C) ? sm100_packed_gconv32ws_run_act_mask : sm100_packed_gconv32_run_act_mask)(x.data_ptr(), wpk.data_ptr(), y.data_ptr(),
                                         N, H, W, C, (float)alpha, sign_out->data_ptr(), at::cuda::getCurrentCUDAStream()), "fprop_act (ws, sign out)");
  else if (ws_route(N, H, W, C))
    sm100_packed_gconv32_check(sm100_packed_gconv32ws_run(x.data_ptr(), wpk.data_ptr(), y.data_ptr(),
                                N, H, W, C, (float)alpha, nullptr, at::cuda::getCurrentCUDAStream()), "fprop_act (ws)");
  else
    sm100_packed_gconv32_check(sm100_packed_gconv32_run_act(x.data_ptr(), wpk.data_ptr(), y.data_ptr(),
                                  N, H, W, C, (float)alpha, at::cuda::getCurrentCUDAStream()), "fprop_act");
  return y;
}

// y = conv(x, wpk) * slope(slope_src): slope = 1 where the source's sign bit is clear, else alpha.
// dgrad: x = dz2, wpk = the dgrad pack, slope_src = a1 -> dz1.  conv-slope (R1 VJP q step): the forward pack.
// Optional sign_mask uses the common layout on every supported geometry.
// The block uses fprop_slope_mask directly; this BF16 primitive remains available to standalone callers.
torch::Tensor sm100_packed_gconv32_fprop_slope(torch::Tensor x, torch::Tensor wpk, double alpha, torch::Tensor slope_src,
                                  c10::optional<torch::Tensor> sign_mask, int64_t mask_kind)
{
  const c10::cuda::CUDAGuard _dev_guard(x.device());  // footgun 31
  checks(x, wpk, alpha);
  TORCH_CHECK(slope_src.defined(), "sm100_packed_gconv32: slope_src is required (bf16 channels_last, same shape as x)");
  TORCH_CHECK(slope_src.device() == x.device(), "sm100_packed_gconv32: slope_src device mismatch");
  TORCH_CHECK(slope_src.is_cuda() && slope_src.scalar_type() == torch::kBFloat16
              && slope_src.sizes() == x.sizes()
              && slope_src.is_contiguous(at::MemoryFormat::ChannelsLast),
              "sm100_packed_gconv32: slope_src must be bf16 channels_last, same shape as x");
  TORCH_CHECK(aligned16(slope_src.data_ptr()), "sm100_packed_gconv32: slope_src storage must be 16-byte aligned");
  const int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  if (sign_mask.has_value()) {
    TORCH_CHECK(mask_kind == 0, "sm100_packed_gconv32: mask_kind must be 0 (the common forward sign sidecar)");
    const int64_t need = int64_t(N)*H*W*C/8;
    TORCH_CHECK(sign_mask->is_cuda() && sign_mask->device() == x.device() && sign_mask->scalar_type() == torch::kUInt8
                && sign_mask->is_contiguous() && sign_mask->numel() >= need,
                "sm100_packed_gconv32: sign_mask must be a contiguous uint8 CUDA tensor of >= ", need, " bytes on x's device");
    TORCH_CHECK(aligned16(sign_mask->data_ptr()), "sm100_packed_gconv32: sign_mask storage must be 16-byte aligned");
  }
  auto y = torch::empty_like(x, x.options().memory_format(at::MemoryFormat::ChannelsLast));
  if (sign_mask.has_value())
    sm100_packed_gconv32_check((ws_route(N,H,W,C) ? sm100_packed_gconv32ws_run_mask : sm100_packed_gconv32_run_slope_mask)(x.data_ptr(), wpk.data_ptr(), y.data_ptr(),
                                     N, H, W, C, (float)alpha, sign_mask->data_ptr(), at::cuda::getCurrentCUDAStream()), "fprop_slope (ws, sign mask)");
  else if (ws_route(N, H, W, C))
    sm100_packed_gconv32_check(sm100_packed_gconv32ws_run(x.data_ptr(), wpk.data_ptr(), y.data_ptr(),
                                N, H, W, C, (float)alpha, slope_src.data_ptr(), at::cuda::getCurrentCUDAStream()), "fprop_slope (ws)");
  else
    sm100_packed_gconv32_check(sm100_packed_gconv32_run_slope(x.data_ptr(), wpk.data_ptr(), y.data_ptr(),
                                    N, H, W, C, (float)alpha, slope_src.data_ptr(),
                                    at::cuda::getCurrentCUDAStream()), "fprop_slope");
  return y;
}

// int64 [32 * 288]: the SMEM-order gather indices of one group's packed weight block (CPU tensor).
torch::Tensor sm100_packed_gconv32_pack_order()
{
  auto out = torch::empty({32 * 288}, torch::dtype(torch::kInt64));
  sm100_packed_gconv32_pack_order_fill(reinterpret_cast<long long*>(out.data_ptr<int64_t>()));
  return out;
}

// Explicit mask-only entry: no full BF16 slope-source tensor is required or retained.
torch::Tensor sm100_packed_gconv32_fprop_slope_mask(torch::Tensor x, torch::Tensor wpk, double alpha,
                                      torch::Tensor sign_mask, int64_t mask_kind) {
  const c10::cuda::CUDAGuard guard(x.device());
  checks(x, wpk, alpha);
  const int N=x.size(0), C=x.size(1), H=x.size(2), W=x.size(3);
  TORCH_CHECK(mask_kind==0, "packed slope: invalid layout");
  const int64_t need=int64_t(C/64)*N*H*W*8;
  TORCH_CHECK(sign_mask.is_cuda() && sign_mask.device()==x.device() && sign_mask.scalar_type()==torch::kUInt8
              && sign_mask.is_contiguous() && sign_mask.numel()==need && aligned16(sign_mask.data_ptr()),
              "packed slope: invalid mask device/dtype/layout/size/alignment");
  auto y=torch::empty_like(x,x.options().memory_format(at::MemoryFormat::ChannelsLast));
  auto stream=at::cuda::getCurrentCUDAStream();
  int rc=(ws_route(N,H,W,C) ? sm100_packed_gconv32ws_run_mask : sm100_packed_gconv32_run_slope_mask)(x.data_ptr(),wpk.data_ptr(),y.data_ptr(),N,H,W,C,float(alpha),sign_mask.data_ptr(),stream);
  sm100_packed_gconv32_check(rc,"fprop_slope_mask");
  return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fprop_slope_mask", &sm100_packed_gconv32_fprop_slope_mask);
  m.def("fprop_act", &sm100_packed_gconv32_fprop_act, "grouped 3x3 conv + lrelu (SM100; 8x8 N even, or H % 16 == 0 && W % 8 == 0); sign_out = the output's sign sidecar",
        py::arg("x"), py::arg("wpk"), py::arg("alpha"), py::arg("sign_out") = py::none());
  m.def("fprop_slope", &sm100_packed_gconv32_fprop_slope, "grouped 3x3 conv * slope(src) (SM100; 8x8 N even, or H % 16 == 0 && W % 8 == 0); sign_mask = the source's L1 sign sidecar",
        py::arg("x"), py::arg("wpk"), py::arg("alpha"), py::arg("slope_src"), py::arg("sign_mask") = py::none(), py::arg("mask_kind") = 0);
  m.def("pack_order", &sm100_packed_gconv32_pack_order, "SMEM-order gather indices of the weight pack");
}
