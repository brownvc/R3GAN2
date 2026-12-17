// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// Binding: single-weight and multi-tensor EffectiveWeight forward/backward.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <cstring>
#include <climits>
#include <cmath>

extern "C" int normweight_run(int backward, const void* descs, int nd, int total_rows, int sms, void* stream, int max_k, int fast);
extern "C" int normweight_run1(int backward, const void* desc, int sms, void* stream, int fast);
#include <algorithm>
// The register-resident forward (rows <= NW_KMAX) is THE forward path; rows longer than NW_KMAX take the
// generic row loop of the same kernel (bitwise the same formula).  The R3GAN2_NW_FAST switch is gone.
static int nw_fast() { return 1; }

namespace {
struct NwDesc {
  const float* x; void* out; float* stats; const void* g; float* gx;
  int R, K; int centered, out_bf16; float scale, eps; int row0;
};

// Stage the descriptor table: pinned host tensor -> device (non_blocking). The pinned block is stream-recorded by the
// caching host allocator, so it stays valid until the copy completes; no cudaMemcpy sync on the critical path.
torch::Tensor stage_table(const std::vector<NwDesc>& h, torch::Device dev) {
  auto host = torch::empty({(int64_t)(h.size() * sizeof(NwDesc))},
                           torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
  std::memcpy(host.mutable_data_ptr(), h.data(), h.size() * sizeof(NwDesc));
  return host.to(dev, /*non_blocking=*/true);
}

int sms_of(int dev) {
  static int sms[64] = {};
  if (dev < 0 || dev >= 64) dev = 0;
  if (!sms[dev]) cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
  return sms[dev];
}

// Validate the complete input list before allocating outputs or staging descriptors.
void check_xs(const std::vector<torch::Tensor>& xs, torch::Device dev,
              const std::vector<double>& scale, double eps) {
  int64_t rows = 0;
  TORCH_CHECK(xs.size() <= INT_MAX && std::isfinite(eps) && eps > 0, "normweight: invalid descriptor count / epsilon");
  for (size_t i = 0; i < xs.size(); ++i) {
    const auto& x = xs[i];
    TORCH_CHECK(x.is_cuda() && x.device() == dev && x.scalar_type() == torch::kFloat && x.dim() == 2 && x.is_contiguous(),
                "normweight: original weights must be contiguous fp32 CUDA matrices on ", dev);
    TORCH_CHECK(x.size(0) > 0 && x.size(1) > 0 && x.size(0) <= INT_MAX / 3 && x.size(1) <= INT_MAX - 255,
                "normweight: row statistics or thread-strided width exceed int32 indexing");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.const_data_ptr()) % 4 == 0, "normweight: unaligned fp32 weight");
    TORCH_CHECK(std::isfinite(scale[i]), "normweight: scale must be finite");
    rows += x.size(0);
    TORCH_CHECK(rows <= INT_MAX / 3, "normweight: aggregate statistics exceed int32 indexing");
  }
}

// xs: list of fp32 contiguous [R_i, K_i] (2-D views); returns (outs, stats) lists.
std::vector<std::vector<torch::Tensor>> fwd(std::vector<torch::Tensor> xs, std::vector<int64_t> centered,
                                            std::vector<double> scale, bool out_bf16, double eps) {
  TORCH_CHECK(!xs.empty() && xs.size() == centered.size() && xs.size() == scale.size());
  auto dev = xs[0].device();
  check_xs(xs, dev, scale, eps);
  const at::cuda::CUDAGuard guard(dev);
  std::vector<NwDesc> h(xs.size());
  std::vector<torch::Tensor> outs, stats;
  int row0 = 0;
  for (size_t i = 0; i < xs.size(); ++i) {
    auto& x = xs[i];
    TORCH_CHECK(x.is_cuda() && x.device() == dev && x.scalar_type() == torch::kFloat && x.dim() == 2 && x.is_contiguous());
    auto o = torch::empty_like(x, x.options().dtype(out_bf16 ? torch::kBFloat16 : torch::kFloat));
    auto s = torch::empty({x.size(0), 3}, x.options());
    h[i] = NwDesc{x.const_data_ptr<float>(), o.mutable_data_ptr(), s.mutable_data_ptr<float>(), nullptr, nullptr,
                  (int)x.size(0), (int)x.size(1), (int)centered[i], out_bf16 ? 1 : 0, (float)scale[i], (float)eps, row0};
    row0 += (int)x.size(0);
    outs.push_back(o); stats.push_back(s);
  }
  int rc;
  int max_k = 0; for (auto& d : h) max_k = std::max(max_k, d.K);
  if (h.size() == 1) {
    rc = normweight_run1(0, &h[0], sms_of(dev.index()), at::cuda::getCurrentCUDAStream().stream(), nw_fast());
  } else {
    auto dt = stage_table(h, dev);
    rc = normweight_run(0, dt.const_data_ptr(), (int)h.size(), row0, sms_of(dev.index()), at::cuda::getCurrentCUDAStream().stream(), max_k, nw_fast());
  }
  TORCH_CHECK(rc == 0, "normweight fwd failed: ", cudaGetErrorString((cudaError_t)rc));
  return {outs, stats};
}

std::vector<torch::Tensor> bwd(std::vector<torch::Tensor> xs, std::vector<torch::Tensor> stats, std::vector<torch::Tensor> gs,
                               std::vector<int64_t> centered, std::vector<double> scale, bool out_bf16, double eps) {
  TORCH_CHECK(!xs.empty() && xs.size() == stats.size() && xs.size() == gs.size(), "normweight bwd: xs / stats / gs must have the same length");
  TORCH_CHECK(xs.size() == centered.size() && xs.size() == scale.size(), "normweight bwd: one centered flag and one scale per tensor");
  auto dev = xs[0].device();
  check_xs(xs, dev, scale, eps);
  const at::cuda::CUDAGuard guard(dev);
  std::vector<NwDesc> h(xs.size());
  std::vector<torch::Tensor> gxs;
  int row0 = 0;
  for (size_t i = 0; i < xs.size(); ++i) {
    auto& x = xs[i]; auto& g = gs[i];
    TORCH_CHECK(x.is_cuda() && x.device() == dev && x.scalar_type() == torch::kFloat && x.dim() == 2 && x.is_contiguous(), "normweight bwd: x on ", dev);
    TORCH_CHECK(g.is_cuda() && g.device() == dev && g.sizes() == x.sizes() && g.is_contiguous() && g.scalar_type() == (out_bf16 ? torch::kBFloat16 : torch::kFloat), "normweight bwd: g on ", dev);
    TORCH_CHECK(stats[i].is_cuda() && stats[i].device() == dev && stats[i].is_contiguous() && stats[i].scalar_type() == torch::kFloat
                && stats[i].dim() == 2 && stats[i].size(0) == x.size(0) && stats[i].size(1) == 3,
                "normweight bwd: stats[", i, "] must be contiguous fp32 [", x.size(0), ", 3] on ", dev, " (the forward's stats for this tensor)");
  }
  for (size_t i = 0; i < xs.size(); ++i) {
    auto& x = xs[i]; auto& g = gs[i];
    auto gx = torch::empty_like(x);
    h[i] = NwDesc{x.const_data_ptr<float>(), nullptr, stats[i].mutable_data_ptr<float>(), g.const_data_ptr(), gx.mutable_data_ptr<float>(),
                  (int)x.size(0), (int)x.size(1), (int)centered[i], out_bf16 ? 1 : 0, (float)scale[i], (float)eps, row0};
    row0 += (int)x.size(0);
    gxs.push_back(gx);
  }
  int rc;
  if (h.size() == 1) {
    rc = normweight_run1(1, &h[0], sms_of(dev.index()), at::cuda::getCurrentCUDAStream().stream(), 0);
  } else {
    auto dt = stage_table(h, dev);
    rc = normweight_run(1, dt.const_data_ptr(), (int)h.size(), row0, sms_of(dev.index()), at::cuda::getCurrentCUDAStream().stream(), 0, 0);
  }
  TORCH_CHECK(rc == 0, "normweight bwd failed: ", cudaGetErrorString((cudaError_t)rc));
  return gxs;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fwd", &fwd, "fused EffectiveWeight forward (multi-tensor)");
  m.def("bwd", &bwd, "fused EffectiveWeight backward (multi-tensor)");
}
