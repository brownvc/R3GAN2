// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
static bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }
extern "C" int resample_run(const void*, void*, const void*, const float*, float*, int, int, int, int, int, int, int, int, int, int, int, int, float, const float*, int, int, int, int, void*, int, int);
#include <cstdlib>
// The channel-block-first tile order and the blocked kernels are THE production path (the
// R3GAN2_RESAMPLE_CBFIRST / R3GAN2_RESAMPLE_BLK A/B switches are gone; no environment variable selects another route).
static int cb_first_flag() { return 1; }
extern "C" int resample_dgain_reduce(const float*, float*, int, int, void*);
extern "C" int resample_num_tiles(int, int, int, int);
static int blk_flag() { return 1; }
// x: bf16 channels_last NCHW; f: fp32 [4,4] (raw filter as given to the plugin); returns y (and dgain if other given)
static std::vector<torch::Tensor> run(torch::Tensor x, torch::Tensor f, torch::Tensor gain, int64_t upx, int64_t upy, int64_t downx, int64_t downy,
                                      int64_t padx0, int64_t padx1, int64_t pady0, int64_t pady1, bool flip, double gain_s, int64_t gain_mode,
                                      c10::optional<torch::Tensor> other) {
  TORCH_CHECK(x.is_cuda() && (x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32) && x.dim() == 4 && x.is_contiguous(at::MemoryFormat::ChannelsLast), "x: bf16/fp32 channels_last NCHW");
  const int elem = (x.dtype() == torch::kBFloat16) ? 2 : 4;
  TORCH_CHECK(f.dim() == 2 && f.size(0) == 4 && f.size(1) == 4 && f.dtype() == torch::kFloat32, "f: fp32 4x4");
  const int N = (int)x.size(0), C = (int)x.size(1), H = (int)x.size(2), W = (int)x.size(3);
  TORCH_CHECK(C % (elem == 2 ? 64 : 32) == 0, "C must be a multiple of 64 (bf16) / 32 (fp32)");
  // the only factor sets the kernels implement; checked BEFORE the geometry arithmetic below divides by them
  TORCH_CHECK((upx == 2 && upy == 2 && downx == 1 && downy == 1) || (upx == 1 && upy == 1 && downx == 2 && downy == 2),
              "resample: supported factors are up (2,2,1,1) and down (1,1,2,2), got up ", upx, "x", upy, " down ", downx, "x", downy);
  TORCH_CHECK(N > 0 && C > 0 && H > 0 && W > 0, "resample: empty input ", x.sizes());
  TORCH_CHECK(aligned16(x.data_ptr()), "resample: x storage must be 16-byte aligned (channel-vector loads)");
  const int OH = (int)((H * upy + pady0 + pady1 - 4) / downy + 1), OW = (int)((W * upx + padx0 + padx1 - 4) / downx + 1);
  TORCH_CHECK(OH > 0 && OW > 0, "resample: the padding yields an empty output (", OH, "x", OW, ")");
  auto y = torch::empty({N, C, OH, OW}, x.options().memory_format(at::MemoryFormat::ChannelsLast));
  TORCH_CHECK(f.is_cuda() && f.device() == x.device(), "f must be a CUDA tensor on x's device");
  auto fc = f.contiguous();                       // stays on the device: no host sync per call
  const float* sf = fc.data_ptr<float>();
  const at::cuda::CUDAGuard guard(x.device());
  auto stream = at::cuda::getCurrentCUDAStream();
  const float* gp = nullptr;
  torch::Tensor gc;
  if (gain_mode != 0) {
    TORCH_CHECK(gain.is_cuda() && gain.device() == x.device() && gain.numel() == C && gain.dtype() == torch::kFloat32, "gain: fp32 [C] on x's device");
    gc = gain.contiguous(); gp = gc.data_ptr<float>();
  }
  std::vector<torch::Tensor> out;
  if (other.has_value()) {
    TORCH_CHECK(other->is_cuda() && other->device() == x.device() && other->sizes() == y.sizes() && other->dtype() == x.dtype()
                && other->is_contiguous(at::MemoryFormat::ChannelsLast), "other: channels_last like y, same dtype, on x's device");
    TORCH_CHECK(aligned16(other->data_ptr()), "other: storage must be 16-byte aligned");
    const int nt = resample_num_tiles(OH, OW, (int)upx, blk_flag());
    auto partial = torch::empty({(int64_t)N * nt, C}, x.options().dtype(torch::kFloat32));
    auto dgain = torch::empty({C}, x.options().dtype(torch::kFloat32));
    int rc = resample_run(x.data_ptr(), y.data_ptr(), other->data_ptr(), gp, partial.data_ptr<float>(), N, C, H, W, OH, OW, (int)upx, (int)upy, (int)downx, (int)downy,
                          (int)padx0, (int)pady0, (float)gain_s, sf, flip ? 1 : 0, (int)gain_mode, 1, elem, stream.stream(), cb_first_flag(), blk_flag());
    TORCH_CHECK(rc == 0, "resample_run failed ", rc);
    rc = resample_dgain_reduce(partial.data_ptr<float>(), dgain.data_ptr<float>(), N * nt, C, stream.stream());
    TORCH_CHECK(rc == 0, "resample_dgain_reduce failed ", rc);
    out = {y, dgain};
  } else {
    int rc = resample_run(x.data_ptr(), y.data_ptr(), nullptr, gp, nullptr, N, C, H, W, OH, OW, (int)upx, (int)upy, (int)downx, (int)downy,
                          (int)padx0, (int)pady0, (float)gain_s, sf, flip ? 1 : 0, (int)gain_mode, 0, elem, stream.stream(), cb_first_flag(), blk_flag());
    TORCH_CHECK(rc == 0, "resample_run failed ", rc);
    out = {y};
  }
  return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &run); }
