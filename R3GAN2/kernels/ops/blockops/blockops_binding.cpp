// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// FFN block operand pack binding (see blockops_kernel.cu).  Every operand is validated HERE, before any launch:
// an out-of-contract operand raises (TORCH_CHECK -> RuntimeError in Python) and
// nothing runs; there is no substitute route, no cast, no copy.  The Python module (ops/blockops/__init__.py) checks
// the cotangents' dtype / layout / element count before this binding is reached; the checks below stand on their
// own.
//
// Admissibility is a GENERAL rule on the actual dimensions, never a list of shapes:
//   * W1 / W2 / W3: CUDA fp32, 2-D [R, K], contiguous, on W1's device, R >= 1, rows_supported(K) (1 <= K <= INT32_MAX),
//     element count R * K <= INT32_MAX (the descriptor carries 32-bit extents; the count bound implies every extent,
//     the flat row count and the launch grids fit -- see blockops.h);
//   * K1 == cin + (has_noise ? 2 : 1) with cin >= 1 (the bias / noise columns are the LAST columns of W1);
//   * ig, when given: contiguous fp32 [cin]; rg, when given: contiguous fp32 [R3];
//   * stats (backward): contiguous fp32 [R1 + R2 + R3, 3] from the forward, 3 * (R1 + R2 + R3) <= INT32_MAX;
//   * cotangents (backward): contiguous fp32 g_w1k [R1, cin], g_w2k = W2's shape, g_w3k = W3's shape, g_b1 / g_s1
//     [R1] when given, g_s1 only on a noise block.
// There is NO row-length limit: the kernel serves every admissible K (register-resident rows up to kmax(), the
// generic strided row beyond, chosen per section inside the same launch).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstdint>
#include <climits>
#include "blockops.h"

namespace {

using OptT = c10::optional<torch::Tensor>;

bool given(const OptT& t) { return t.has_value() && t->defined(); }

// The row rule of this binding: a weight row of K elements is served for every 1 <= K <= INT32_MAX (the extent is a
// 32-bit field of the descriptor; K >= 1 because a row without elements has no normalization).  The Python module
// states the same rule and asserts the two agree when the extension loads.
bool rows_supported(int64_t K) { return K >= 1 && K <= (int64_t)INT_MAX; }

// the element-count rule: every tensor the launch touches has at most INT32_MAX elements
void check_count(int64_t n, const char* nm) {
  TORCH_CHECK(n <= (int64_t)INT_MAX, nm, ": ", n, " elements exceed the pack's 32-bit extent limit INT32_MAX = ", INT_MAX,
              " (the launch descriptor carries 32-bit extents; a tensor of more elements is not representable)");
}

// a required operand: contiguous 2-D [rows, K] of `st` on W1's device, rows >= 1, rows_supported(K), count <= INT32_MAX
void check_mat(const torch::Tensor& t, const torch::Tensor& ref, const char* nm, torch::ScalarType st) {
  TORCH_CHECK(t.defined() && t.is_cuda(), nm, ": a CUDA tensor is required");
  TORCH_CHECK(t.device() == ref.device(), nm, ": expected a tensor on ", ref.device(), ", got ", t.device());
  TORCH_CHECK(t.dim() == 2, nm, ": a 2-D [rows, K] view is required, got ", t.sizes());
  TORCH_CHECK(t.scalar_type() == st, nm, ": dtype ", st, " required, got ", t.scalar_type());
  TORCH_CHECK(t.is_contiguous(), nm, ": a contiguous tensor is required, got strides ", t.strides());
  TORCH_CHECK(t.size(0) >= 1, nm, ": at least one row is required (an empty tensor is not a weight), got ", t.sizes());
  TORCH_CHECK(rows_supported(t.size(1)), nm, ": rows of ", t.size(1), " elements are outside the row rule 1 <= K <= INT32_MAX (",
              INT_MAX, "), got ", t.sizes());
  check_count(t.numel(), nm);
}

// an optional vector operand: when given, contiguous fp32 [n] on W1's device
void check_vec(const OptT& t, const torch::Tensor& ref, int64_t n, const char* nm) {
  if (!given(t)) return;
  TORCH_CHECK(t->is_cuda() && t->device() == ref.device(), nm, ": expected a tensor on ", ref.device(), ", got ", t->device());
  TORCH_CHECK(t->scalar_type() == torch::kFloat32, nm, ": dtype Float required, got ", t->scalar_type());
  TORCH_CHECK(t->dim() == 1 && t->size(0) == n, nm, ": fp32 vector of ", n, " elements expected, got ", t->sizes());
  TORCH_CHECK(t->is_contiguous(), nm, ": a contiguous vector is required");
}

const float* fptr(const OptT& t) { return given(t) ? t->data_ptr<float>() : nullptr; }

void fill_common(BopDesc& d, const torch::Tensor& W1, const torch::Tensor& W2, const torch::Tensor& W3, int64_t cin,
                 bool has_noise, const std::vector<int64_t>& centered, const std::vector<double>& scales, double gain2,
                 double eps, const OptT& ig, const OptT& rg) {
  d.W1 = W1.data_ptr<float>(); d.W2 = W2.data_ptr<float>(); d.W3 = W3.data_ptr<float>();
  d.R1 = (int)W1.size(0); d.K1 = (int)W1.size(1); d.Cin = (int)cin;
  d.R2 = (int)W2.size(0); d.K2 = (int)W2.size(1); d.R3 = (int)W3.size(0); d.K3 = (int)W3.size(1);
  d.centered1 = (int)centered[0]; d.centered2 = (int)centered[1]; d.centered3 = (int)centered[2];
  d.has_noise = has_noise ? 1 : 0;
  d.scale1 = (float)scales[0]; d.scale2 = (float)scales[1]; d.scale3 = (float)scales[2];
  d.gain2 = (float)gain2; d.eps = (float)eps;
  d.ig = fptr(ig); d.rg = fptr(rg);
}

// the checks shared by both entries: the three weights, cin / noise geometry, the flat row count, the gains
void check_weights(const torch::Tensor& W1, const torch::Tensor& W2, const torch::Tensor& W3, int64_t cin, bool has_noise,
                   const std::vector<int64_t>& centered, const std::vector<double>& scales, const OptT& ig, const OptT& rg) {
  TORCH_CHECK(W1.defined() && W1.is_cuda(), "W1: a CUDA tensor is required");
  check_mat(W1, W1, "W1", torch::kFloat32); check_mat(W2, W1, "W2", torch::kFloat32); check_mat(W3, W1, "W3", torch::kFloat32);
  TORCH_CHECK(cin >= 1, "cin: must be >= 1, got ", cin);
  const int64_t K1 = W1.size(1), want = cin + (has_noise ? 2 : 1);
  TORCH_CHECK(K1 == want, "W1: ", K1, " columns, but a ", has_noise ? "noise" : "no-noise", " block needs cin + ",
              has_noise ? 2 : 1, " = ", want, " (cin ", cin, ")");
  check_count(3 * (W1.size(0) + W2.size(0) + W3.size(0)), "stats [R1+R2+R3, 3]");   // the flat row count / launch grid
  TORCH_CHECK(centered.size() == 3 && scales.size() == 3, "centered / scales: 3 entries required, got ",
              centered.size(), " / ", scales.size());
  check_vec(ig, W1, cin, "ig"); check_vec(rg, W1, W3.size(0), "rg");
}

// forward: returns (w1k [R1, cin] bf16, b1 [R1] fp32, s1 [R1] fp32 | empty, w2k [R2, K2] bf16, w3k [R3, K3] bf16,
// stats [R1+R2+R3, 3] fp32)
std::vector<torch::Tensor> fwd(torch::Tensor W1, torch::Tensor W2, torch::Tensor W3, int64_t cin, bool has_noise,
                               std::vector<int64_t> centered, std::vector<double> scales, double gain2, double eps,
                               OptT ig, OptT rg) {
  check_weights(W1, W2, W3, cin, has_noise, centered, scales, ig, rg);
  const c10::cuda::CUDAGuard guard(W1.device());
  const int64_t R1 = W1.size(0), R2 = W2.size(0), K2 = W2.size(1), R3 = W3.size(0), K3 = W3.size(1);
  auto bf = W1.options().dtype(torch::kBFloat16);
  auto w1k = torch::empty({R1, cin}, bf), w2k = torch::empty({R2, K2}, bf), w3k = torch::empty({R3, K3}, bf);
  auto b1 = torch::empty({R1}, W1.options());
  auto s1 = has_noise ? torch::empty({R1}, W1.options()) : torch::empty({0}, W1.options());
  auto stats = torch::empty({R1 + R2 + R3, 3}, W1.options());
  BopDesc d{};
  fill_common(d, W1, W2, W3, cin, has_noise, centered, scales, gain2, eps, ig, rg);
  d.w1k = reinterpret_cast<__nv_bfloat16*>(w1k.data_ptr()); d.b1 = b1.data_ptr<float>();
  d.s1 = has_noise ? s1.data_ptr<float>() : nullptr;
  d.w2k = reinterpret_cast<__nv_bfloat16*>(w2k.data_ptr()); d.w3k = reinterpret_cast<__nv_bfloat16*>(w3k.data_ptr());
  d.stats = stats.data_ptr<float>();
  const int rc = bop_run_fwd(&d, at::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(rc == 0, "blockops fwd launch failed: cudaError ", rc);
  return {w1k, b1, s1, w2k, w3k, stats};
}

// backward: returns (gW1 [R1, K1], gW2 [R2, K2], gW3 [R3, K3] fp32, dig [cin] | empty, drg [R3] | empty)
std::vector<torch::Tensor> bwd(torch::Tensor W1, torch::Tensor W2, torch::Tensor W3, torch::Tensor stats, int64_t cin,
                               bool has_noise, std::vector<int64_t> centered, std::vector<double> scales, double gain2,
                               double eps, OptT ig, OptT rg, torch::Tensor g1, OptT gb1, OptT gs1, torch::Tensor g2,
                               torch::Tensor g3, bool want_dig, bool want_drg) {
  check_weights(W1, W2, W3, cin, has_noise, centered, scales, ig, rg);
  const int64_t R1 = W1.size(0), R2 = W2.size(0), R3 = W3.size(0);
  TORCH_CHECK(stats.defined() && stats.is_cuda() && stats.device() == W1.device(), "stats: expected a tensor on ", W1.device());
  TORCH_CHECK(stats.scalar_type() == torch::kFloat32 && stats.is_contiguous() && stats.dim() == 2
              && stats.size(0) == R1 + R2 + R3 && stats.size(1) == 3,
              "stats: contiguous fp32 [R1+R2+R3, 3] = [", R1 + R2 + R3, ", 3] from pack_fwd expected, got ",
              stats.sizes(), " ", stats.scalar_type());
  check_mat(g1, W1, "g_w1k", torch::kFloat32); check_mat(g2, W1, "g_w2k", torch::kFloat32); check_mat(g3, W1, "g_w3k", torch::kFloat32);
  TORCH_CHECK(g1.size(0) == R1 && g1.size(1) == cin, "g_w1k: [R1, cin] = [", R1, ", ", cin, "] expected, got ", g1.sizes());
  TORCH_CHECK(g2.sizes() == W2.sizes(), "g_w2k: W2's shape ", W2.sizes(), " expected, got ", g2.sizes());
  TORCH_CHECK(g3.sizes() == W3.sizes(), "g_w3k: W3's shape ", W3.sizes(), " expected, got ", g3.sizes());
  check_vec(gb1, W1, R1, "g_b1"); check_vec(gs1, W1, R1, "g_s1");
  TORCH_CHECK(!given(gs1) || has_noise, "g_s1: a no-noise block has no noise-scale column, so no s1 cotangent");
  const c10::cuda::CUDAGuard guard(W1.device());
  auto gW1 = torch::empty_like(W1), gW2 = torch::empty_like(W2), gW3 = torch::empty_like(W3);
  auto sc = want_dig ? torch::empty({R1, cin}, W1.options()) : torch::empty({0}, W1.options());   // [R1, cin] <= W1's count
  auto dig = want_dig ? torch::empty({cin}, W1.options()) : torch::empty({0}, W1.options());
  auto drg = want_drg ? torch::empty({R3}, W1.options()) : torch::empty({0}, W1.options());
  BopDesc d{};
  fill_common(d, W1, W2, W3, cin, has_noise, centered, scales, gain2, eps, ig, rg);
  d.stats = stats.data_ptr<float>();
  d.g1 = g1.data_ptr<float>(); d.gb1 = fptr(gb1); d.gs1 = fptr(gs1); d.g2 = g2.data_ptr<float>(); d.g3 = g3.data_ptr<float>();
  d.gW1 = gW1.data_ptr<float>(); d.gW2 = gW2.data_ptr<float>(); d.gW3 = gW3.data_ptr<float>();
  d.dig_scratch = want_dig ? sc.data_ptr<float>() : nullptr; d.drg = want_drg ? drg.data_ptr<float>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  int rc = bop_run_bwd(&d, stream);
  TORCH_CHECK(rc == 0, "blockops bwd launch failed: cudaError ", rc);
  if (want_dig) {
    rc = bop_run_colsum(sc.data_ptr<float>(), dig.data_ptr<float>(), (int)R1, (int)cin, stream);
    TORCH_CHECK(rc == 0, "blockops colsum launch failed: cudaError ", rc);
  }
  return {gW1, gW2, gW3, dig, drg};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("kmax", []() -> int64_t { return bop_kmax(); },
        "the register-resident row capacity of the pack forward (informational: rows up to it take the one-read register "
        "path, longer rows the generic strided row of the same launch; NOT an admissibility limit)");
  m.def("rows_supported", [](int64_t K) -> bool { return rows_supported(K); },
        "the binding's row rule: true for every 1 <= K <= INT32_MAX (every such row length is served)");
  m.def("fwd", &fwd, "block operand pack forward: (w1k, b1, s1, w2k, w3k, stats)");
  m.def("bwd", &bwd, "block operand pack backward: (gW1, gW2, gW3, dig | empty, drg | empty)");
}
