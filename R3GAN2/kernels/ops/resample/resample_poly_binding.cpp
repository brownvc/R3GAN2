// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// resample_poly_binding.cpp (kernels/ops/resample) -- torch binding of the polyphase (channel-changing) resampler
// kernels (resample_poly_kernel.cu; the Python surface is api.py).  Every operand check is a
// TORCH_CHECK BEFORE the launch and every nonzero launcher code RAISES -- the binding never returns an empty
// result for the caller to substitute another route.
// Admissibility is general: N <= 65535 (grid.z), any H, W >= 1 (even for the high->low family), any
// channel count whose narrow side is a multiple of the 16-B channel vector (8 bf16 / 4 fp32).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
extern "C" int resample_poly_run(const void*, void*, const void*, const float*, float*, int, int, int, int, int, int, int, int, int, int, int, int, int, int, int, float, const float*, int, int, void*);
extern "C" int resample_poly_dgain_reduce(const float*, float*, int, int, void*);
extern "C" int resample_poly_num_tiles(int, int, int);

// Polyphase apply / gain-grad / backward_both on NHWC bf16 or fp32 tensors.
//   x: [N, CI, H, W] channels_last contiguous, 16-B aligned; f: fp32 [3, 3] contiguous (raw filter, flipped by the
//   kernel for a transpose); gain: fp32 [CI] (gain_side 1) / [CO] (gain_side 2) or empty (gain_side 0)
//   family 0 (low->high): forward_up && !transpose, or !forward_up && transpose;  family 1 otherwise
//   other (optional): tensor at y's shape -> dgain[CO] = sum other * chain at output coordinates; write_y = false
//   skips y (the dgain-only launch).  The scalar gain of the strict plugin is 1 here (the API carries no scalar).
// Returns {y or an undefined tensor, dgain or an undefined tensor}; raises for every inadmissible operand and for
// every kernel combination the launcher does not instantiate.
static std::vector<torch::Tensor> run(torch::Tensor x, torch::Tensor f, torch::Tensor gain, int64_t channel_ratio, bool forward_up,
                                      bool transpose, int64_t gain_side, c10::optional<torch::Tensor> other, bool write_y) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 4, "resample_poly: x must be a rank-4 CUDA tensor, got ", x.sizes());
  TORCH_CHECK(x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32, "resample_poly: x must be bf16 or fp32, got ", x.dtype());
  TORCH_CHECK(x.is_contiguous(at::MemoryFormat::ChannelsLast), "resample_poly: x must be channels_last contiguous");
  const int elem = (x.dtype() == torch::kBFloat16) ? 2 : 4;
  TORCH_CHECK(f.is_cuda() && f.device() == x.device() && f.dtype() == torch::kFloat32 && f.dim() == 2 && f.size(0) == 3 && f.size(1) == 3 && f.is_contiguous(),
              "resample_poly: f must be a contiguous fp32 [3, 3] filter on x's device");
  const int K = 3, R = (int)channel_ratio;
  TORCH_CHECK(R == 2 || R == 4, "resample_poly: channel_ratio must be 2 or 4, got ", channel_ratio);
  TORCH_CHECK(gain_side >= 0 && gain_side <= 2, "resample_poly: gain_side must be 0, 1 or 2, got ", gain_side);
  TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0 && x.size(2) > 0 && x.size(3) > 0, "resample_poly: empty input ", x.sizes());
  TORCH_CHECK(x.size(0) <= 65535, "resample_poly: batch ", x.size(0), " exceeds the kernel's grid limit 65535");
  TORCH_CHECK(x.size(1) <= INT32_MAX && x.size(2) <= INT32_MAX && x.size(3) <= INT32_MAX, "resample_poly: dimension exceeds int32 ", x.sizes());
  const int N = (int)x.size(0), CI = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  TORCH_CHECK(aligned16(x.data_ptr()), "resample_poly: x storage must be 16-byte aligned (channel-vector loads)");
  const int family = (forward_up != transpose) ? 0 : 1;
  int CO, OH, OW;
  if (family == 0) {
    TORCH_CHECK(CI % R == 0, "resample_poly: low->high input channels ", CI, " must be divisible by the ratio ", R);
    TORCH_CHECK(H <= INT32_MAX / 2 && W <= INT32_MAX / 2, "resample_poly: output extent exceeds int32");
    CO = CI / R; OH = 2 * H; OW = 2 * W;
  } else {
    TORCH_CHECK((H & 1) == 0 && (W & 1) == 0, "resample_poly: high->low needs an even input height and width, got ", H, "x", W);
    TORCH_CHECK(CI <= INT32_MAX / R, "resample_poly: output channels exceed int32");
    CO = CI * R; OH = H / 2; OW = W / 2;
  }
  const int vec = elem == 2 ? 8 : 4;
  const int narrow = family == 0 ? CO : CI;
  TORCH_CHECK(narrow % vec == 0, "resample_poly: the narrow channel side (", narrow, ") must be a multiple of the 16-B channel vector (",
              vec, " ", elem == 2 ? "bf16" : "fp32", " channels)");
  const int nt = resample_poly_num_tiles(OH, OW, family);
  const int64_t ncb = ((int64_t)narrow + vec * 8 - 1) / (vec * 8);           // the kernel's channel blocks along its own axis
  TORCH_CHECK((int64_t)nt * ncb <= INT32_MAX, "resample_poly: grid.x (", (int64_t)nt * ncb, " CTAs) exceeds the launch limit");
  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* gp = nullptr;
  if (gain_side != 0) {
    const int expected = (gain_side == 1) ? CI : CO;
    TORCH_CHECK(gain.defined() && gain.is_cuda() && gain.device() == x.device() && gain.dtype() == torch::kFloat32 && gain.dim() == 1
                && gain.numel() == expected && gain.is_contiguous(),
                "resample_poly: gain must be a contiguous fp32 [", expected, "] tensor on x's device (a scalar gain is unsupported)");
    gp = gain.data_ptr<float>();
  }
  torch::Tensor y;
  void* yp = nullptr;
  if (write_y) { y = torch::empty({N, CO, OH, OW}, x.options().memory_format(at::MemoryFormat::ChannelsLast)); yp = y.data_ptr(); }
  torch::Tensor dgain, partial;
  const void* op = nullptr; float* pp = nullptr;
  if (other.has_value()) {
    TORCH_CHECK(other->is_cuda() && other->device() == x.device() && other->dtype() == x.dtype() && other->dim() == 4 && other->size(0) == N && other->size(1) == CO
                && other->size(2) == OH && other->size(3) == OW && other->is_contiguous(at::MemoryFormat::ChannelsLast),
                "resample_poly: other must be channels_last at the output's shape [", N, ", ", CO, ", ", OH, ", ", OW, "], same dtype, on x's device");
    TORCH_CHECK(aligned16(other->data_ptr()), "resample_poly: other storage must be 16-byte aligned");
    partial = torch::empty({(int64_t)N * nt, CO}, x.options().dtype(torch::kFloat32));
    dgain = torch::empty({CO}, x.options().dtype(torch::kFloat32));
    op = other->data_ptr(); pp = partial.data_ptr<float>();
  } else {
    TORCH_CHECK(write_y, "resample_poly: a launch must write y or accumulate dgain");
  }
  int rc = resample_poly_run(x.data_ptr(), yp, op, gp, pp, N, CI, H, W, CO, OH, OW, family, R, K, transpose ? 1 : 0, (int)gain_side, /*gain_scalar=*/0,
                             other.has_value() ? 1 : 0, write_y ? 1 : 0, /*gain_s=*/1.0f, f.data_ptr<float>(), elem, /*fused_assoc=*/0, stream.stream());
  TORCH_CHECK(rc != 2 && rc != 3 && rc != 4, "resample_poly: kernel combination not instantiated (code ", rc, ": family ", family, " ratio ", R,
              " K ", K, " transpose ", transpose, " gain_side ", gain_side, " dgain ", other.has_value(), " write_y ", write_y,
              " elem ", elem, "); no other route exists");
  TORCH_CHECK(rc == 0, "resample_poly_run failed (code ", rc, ")");
  if (other.has_value()) {
    rc = resample_poly_dgain_reduce(pp, dgain.data_ptr<float>(), N * nt, CO, stream.stream());
    TORCH_CHECK(rc == 0, "resample_poly_dgain_reduce failed (code ", rc, ")");
  }
  return {write_y ? y : torch::Tensor(), other.has_value() ? dgain : torch::Tensor()};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
