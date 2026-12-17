// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// =============================================================================
//  sm90/gemm_forward_kernel.cuh
//  Forward 1x1-conv FFN GEMM (L1, L1N, L3) -- SM90 / Hopper (H100, H200).
//  CUTLASS 4.6 collective GEMM (CollectiveBuilder mainloop + epilogue, TMA +
//  WGMMA, warp-specialized cooperative or ping-pong schedule, persistent tile
//  scheduler) + EVT epilogue (bias, noise-scale, LeakyReLU, residual fused).
//  bf16 I/O, fp32 accumulate.
//  Build: nvcc -gencode arch=compute_90a,code=sm_90a -std=c++17 -O3 -DGEMM_BF16
// =============================================================================
//
// Port of sm100/gemm_forward_kernel.cuh back to Hopper. Same problem mapping,
// same EVT trees, same launch-path caching and entry signature -- only the
// arch-specific collective wiring changes:
//
//   * ArchTag = Sm90; the mainloop/epilogue CollectiveBuilders take a CTA
//     tile (TileShape) plus a cluster shape. There is no 1SM/2SM notion: a
//     cluster of Shape<2,1,1> is two Hopper CTAs sharing (multicasting) the B
//     operand, each still owning its own TileShape output tile.
//   * The schedule is explicit and part of the config: cooperative (two
//     consumer warp groups split one 128/256-row tile; TileShape M % 128 == 0)
//     or ping-pong (each consumer warp group owns a whole 64-row tile and the
//     two alternate mainloop/epilogue; TileShape M == 64).
//   * The epilogue's per-CTA tile IS TileShape, so the Sm90 row/col-broadcast
//     EVT leaves are templated on TileShape directly.
//
// A 1x1 convolution over [N, H, W, Cin] with weight [Cout, Cin] is a single
// GEMM with M = N*H*W, N = Cout, K = Cin: A = flattened input (row-major MxK),
// B = weight (column-major NxK, i.e. K-contiguous). Three fused variants:
//
//   L1   D = LeakyReLU(A@B + bias)
//   L1N  D = LeakyReLU(A@B + bias + noise * scale)
//   L3   D = A@B + residual                  (residual enters as source C)
//
// bias and scale broadcast per output channel (row vectors of length Cout);
// noise broadcasts per pixel (a column vector of length M). All three
// auxiliary tensors are fp32 regardless of the I/O element type.
//
// Each instantiation TU pins one (tile, cluster, schedule) and exports a
// symbol (gemm_ffn_<name>) with the uniform GEMM_FFN_SIG signature; the Python
// side scans the configs file, binds every symbol and autotunes per shape.
// Within a config, repeat same-shape calls take the lightweight update() path
// under the persistent scheduler.
//
// Build: -DGEMM_BF16 for bf16 I/O (fp32 accumulate); default is TF32.
//        -DGEMM_FFN_LIGHT_UPDATE=0 to always initialize() (fallback).

#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

#include <map>
#include <mutex>
#include <memory>
#include <tuple>
#include <type_traits>

#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/kernel_hardware_info.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/functional.h>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp>
#include <cutlass/util/packed_stride.hpp>

using namespace cute;

#ifndef GEMM_FFN_LIGHT_UPDATE
#define GEMM_FFN_LIGHT_UPDATE 1
#endif

#ifndef CUTLASS_CHECK
#define CUTLASS_CHECK(status)                                                  \
  do {                                                                         \
    cutlass::Status s_ = (status);                                             \
    TORCH_CHECK(s_ == cutlass::Status::kSuccess,                               \
                "CUTLASS error: ", cutlassGetStatusString(s_));                \
  } while (0)
#endif

// Uniform entry signature shared by every configuration TU and the binding
// file. The trailing optional `out` is a caller-preallocated output tensor.
#define GEMM_FFN_SIG(NAME)                                                     \
  torch::Tensor NAME(torch::Tensor input, torch::Tensor weight,               \
                     c10::optional<torch::Tensor> bias,                       \
                     c10::optional<torch::Tensor> noise,                      \
                     c10::optional<torch::Tensor> scale,                      \
                     c10::optional<double> leaky_slope,                       \
                     c10::optional<torch::Tensor> residual,                   \
                     c10::optional<torch::Tensor> out)

namespace sm90_ffn_fwd {

#ifdef GEMM_BF16
using ElementIO = cutlass::bfloat16_t;
static constexpr int AlignIO = 8;
#else
using ElementIO = float;
static constexpr int AlignIO = 4;
#endif
using ElementA   = ElementIO;
using ElementB   = ElementIO;
using ElementOut = ElementIO;
using ElementAcc = float;
using ElementComp= float;
using LayoutA = cutlass::layout::RowMajor;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutC = cutlass::layout::RowMajor;
constexpr auto RN = cutlass::FloatRoundStyle::round_to_nearest;

using ArchTag = cutlass::arch::Sm90;

namespace fusion = cutlass::epilogue::fusion;

// Schedule tags: the config table names one of these per instantiation.
struct Cooperative {
  using Mainloop = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
  using Epilogue = cutlass::epilogue::TmaWarpSpecializedCooperative;
};
struct Pingpong {
  using Mainloop = cutlass::gemm::KernelTmaWarpSpecializedPingpong;
  using Epilogue = cutlass::epilogue::TmaWarpSpecialized;
};

// ---------------------------------------------------------------------------
// Epilogue visitor trees. CtaTile is the per-CTA tile (== TileShape on SM90):
// the row/col broadcasts partition the N/M extent a single CTA owns.
//   Acc fetches the accumulator; Src fetches source C (the residual).
//   BiasRow/ScaleRow broadcast per-N row vectors; NoiseCol broadcasts a
//   per-M column vector.
// ---------------------------------------------------------------------------
template <class CtaTile>
struct Trees {
  using Acc      = fusion::Sm90AccFetch;
  using Src      = fusion::Sm90SrcFetch<ElementOut>;
  using BiasRow  = fusion::Sm90RowBroadcast<0, CtaTile, float>;
  using ScaleRow = fusion::Sm90RowBroadcast<0, CtaTile, float>;
  using NoiseCol = fusion::Sm90ColBroadcast<0, CtaTile, float>;
  using PlusF    = fusion::Sm90Compute<cutlass::plus,       ElementComp, ElementComp, RN>;
  using MulF     = fusion::Sm90Compute<cutlass::multiplies, ElementComp, ElementComp, RN>;
  using PlusO    = fusion::Sm90Compute<cutlass::plus,       ElementOut,  ElementComp, RN>;
  using LRelu    = fusion::Sm90Compute<cutlass::epilogue::thread::LeakyReLU, ElementOut, ElementComp, RN>;

  using AccBias  = fusion::Sm90EVT<PlusF, Acc, BiasRow>;
  using NScale   = fusion::Sm90EVT<MulF,  NoiseCol, ScaleRow>;
  using PreActN  = fusion::Sm90EVT<PlusF, AccBias, NScale>;

  using L1  = fusion::Sm90EVT<LRelu, AccBias>;
  using L1N = fusion::Sm90EVT<LRelu, PreActN>;
  using L3  = fusion::Sm90EVT<PlusO, Acc, Src>;
};

// The SM count is immutable per device; query it once and cache it. The map
// is leaked deliberately so no static destructor runs after CUDA teardown.
static int cached_sm_count(int device_id) {
  static std::mutex m;
  static auto* cache = new std::map<int, int>();
  std::lock_guard<std::mutex> lk(m);
  auto it = cache->find(device_id);
  if (it != cache->end()) return it->second;
  int n = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(device_id);
  (*cache)[device_id] = n;
  return n;
}

// ---------------------------------------------------------------------------
// Builds the collective mainloop/epilogue for one (TileShape, cluster,
// schedule, EVT) combination and launches it through the cached plan.
// ---------------------------------------------------------------------------
template <class TileShape, class ClusterShape, class Sched,
          class FusionEVT, class FArgs>
static torch::Tensor run_one(torch::Tensor input, torch::Tensor weight,
                             int M, int N, int K, torch::Tensor output,
                             ElementOut* C_ptr, FArgs fargs) {
  // Descriptor encode + launches must run under the input tensor's device
  // context (multi-GPU: rank-local tensors, spawn procs).
  const c10::cuda::CUDAGuard _dev_guard(input.device());

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, cutlass::arch::OpClassTensorOp,
      TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto,
      ElementAcc, ElementComp,
      ElementOut, LayoutC, AlignIO,
      ElementOut, LayoutC, AlignIO,
      typename Sched::Epilogue, FusionEVT>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, cutlass::arch::OpClassTensorOp,
      ElementA, LayoutA, AlignIO,
      ElementB, LayoutB, AlignIO,
      ElementAcc, TileShape, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      typename Sched::Mainloop>::CollectiveOp;
  // Default tile scheduler: persistent (PersistentTileSchedulerSm90).
  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  using StrideA = typename Gemm::GemmKernel::StrideA;
  using StrideB = typename Gemm::GemmKernel::StrideB;
  using StrideC = typename Gemm::GemmKernel::StrideC;
  using StrideD = typename Gemm::GemmKernel::StrideD;
  auto sA = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(M, K, 1));
  auto sB = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(N, K, 1));
  auto sC = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(M, N, 1));
  auto sD = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(M, N, 1));

  const int dev = input.device().index();
  cutlass::KernelHardwareInfo hw;
  hw.device_id = dev;
  hw.sm_count  = cached_sm_count(dev);

  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {reinterpret_cast<ElementA*>(input.data_ptr()), sA,
       reinterpret_cast<ElementB*>(weight.data_ptr()), sB},
      {{}, C_ptr, sC, reinterpret_cast<ElementOut*>(output.data_ptr()), sD},
      hw};
  args.epilogue.thread = fargs;

  auto stream = at::cuda::getCurrentCUDAStream();

  // Cached launch plan keyed by (device, M, N, K): the operator, workspace, and
  // can_implement check are paid once.
  // The key carries the CUDA stream as well, so launches in flight on two streams never share an
  // operator / workspace (a graph capture on its own stream gets its own plan too).
  // Later same-key calls take update() (lightweight re-arg for the persistent scheduler) with the
  // retained workspace.
  struct Plan { std::unique_ptr<Gemm> op; torch::Tensor ws; bool ready = false; };
  using Key = std::tuple<int, int, int, int, cudaStream_t>;
  static std::mutex* mtx   = new std::mutex();
  static auto*       cache = new std::map<Key, Plan>();

  Key key{dev, M, N, K, stream.stream()};   // per stream too: a plan's workspace is never shared by launches in flight on two streams
  std::lock_guard<std::mutex> lock(*mtx);
  Plan& plan = (*cache)[key];

  if (!plan.ready) {
    plan.op = std::make_unique<Gemm>();
    size_t ws = Gemm::get_workspace_size(args);
    plan.ws = ws ? torch::empty({(int64_t)ws}, input.options().dtype(torch::kUInt8))
                 : torch::Tensor();
    void* wptr = ws ? plan.ws.data_ptr() : nullptr;
    CUTLASS_CHECK(plan.op->can_implement(args));
    CUTLASS_CHECK(plan.op->initialize(args, wptr, stream));
    plan.ready = true;
  } else {
    void* wptr = plan.ws.defined() ? plan.ws.data_ptr() : nullptr;
#if GEMM_FFN_LIGHT_UPDATE
    CUTLASS_CHECK(plan.op->update(args, wptr));   // the workspace travels with the re-arg (kErrorWorkspaceNull otherwise)
#else
    CUTLASS_CHECK(plan.op->initialize(args, wptr, stream));
#endif
  }
  CUTLASS_CHECK(plan.op->run(stream));
  return output;
}

// ---------------------------------------------------------------------------
// Entry point: shape/dtype checks, output allocation (or out= reuse), and
// epilogue selection from the optional arguments. Templated on the CTA tile,
// cluster and schedule.
// ---------------------------------------------------------------------------
template <class TileShape, class ClusterShape, class Sched = Cooperative>
static torch::Tensor run_gemm(torch::Tensor input, torch::Tensor weight,
                              c10::optional<torch::Tensor> bias,
                              c10::optional<torch::Tensor> noise,
                              c10::optional<torch::Tensor> scale,
                              c10::optional<double> leaky_slope,
                              c10::optional<torch::Tensor> residual,
                              c10::optional<torch::Tensor> out = c10::nullopt) {
  static constexpr int kTileM = cute::size<0>(TileShape{});
  static_assert(!std::is_same_v<Sched, Cooperative> || (kTileM % 128 == 0),
      "SM90 cooperative schedule needs TileShape M % 128 == 0 (two consumer warp groups)");
  static_assert(!std::is_same_v<Sched, Pingpong> || (kTileM == 64),
      "SM90 ping-pong schedule needs TileShape M == 64 (one warp group per tile)");

  TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "CUDA tensors required");
  {   // raw-pointer launch: every operand on input's device (the guard in run_one makes it current)
    auto dev = input.device();
    TORCH_CHECK(weight.device() == dev, "weight must be on ", dev);
    for (auto* t : {&bias, &noise, &scale, &residual, &out})
      if (t->has_value()) TORCH_CHECK((*t)->is_cuda() && (*t)->device() == dev, "every operand must be on ", dev, " (input's device)");
  }
  TORCH_CHECK(input.dim() == 4, "input must be NHWC (N,H,W,Cin)");
  TORCH_CHECK(weight.dim() == 2, "weight must be 2D (Cout,Cin)");
  TORCH_CHECK(input.is_contiguous() && weight.is_contiguous(), "contiguous required");
#ifdef GEMM_BF16
  TORCH_CHECK(input.scalar_type() == torch::kBFloat16, "bf16 build expects bf16 input/weight");
#else
  TORCH_CHECK(input.scalar_type() == torch::kFloat32, "tf32 build expects float32 input/weight");
#endif
  int Nn = input.size(0), H = input.size(1), W = input.size(2), K = input.size(3);
  int Ncout = weight.size(0);
  TORCH_CHECK(weight.size(1) == K, "weight (Cout,Cin): Cin must match input channels");
  int M = Nn * H * W;
  TORCH_CHECK(K % AlignIO == 0 && Ncout % AlignIO == 0,
              "Cin and Cout must be multiples of ", AlignIO, " (TMA alignment)");

  torch::Tensor output;
  if (out) {
    TORCH_CHECK(out->is_cuda() && out->is_contiguous()
                && out->scalar_type() == input.scalar_type()
                && out->dim() == 4 && out->size(0) == Nn && out->size(1) == H
                && out->size(2) == W && out->size(3) == Ncout,
                "out must be a contiguous CUDA NHWC tensor (N,H,W,Cout) matching input dtype");
    output = *out;
  } else {
    output = torch::empty({Nn, H, W, Ncout}, input.options());
  }

  // ---- operand validation: the launch below takes raw pointers, so a wrong dtype, size or alignment would be
  //      a silent misread or a TMA / vector-load fault -- refuse it here with a clear error instead --------------
  TORCH_CHECK(weight.scalar_type() == input.scalar_type(), "weight must have input's dtype (", input.scalar_type(), "), got ", weight.scalar_type());
  TORCH_CHECK(K % AlignIO == 0 && Ncout % AlignIO == 0, "Cin and Cout must be multiples of ", AlignIO, " (TMA alignment)");
  auto aligned16 = [](void const* ptr) { return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0; };
  TORCH_CHECK(aligned16(input.data_ptr()) && aligned16(weight.data_ptr()) && aligned16(output.data_ptr()),
              "input / weight / out storage must be 16-byte aligned (TMA operands)");
  auto check_vec = [&](c10::optional<torch::Tensor> const& t, int64_t n, char const* name) {
    if (!t) return;
    TORCH_CHECK(t->scalar_type() == torch::kFloat32 && t->is_contiguous() && t->numel() == n,
                name, " must be a contiguous fp32 vector of ", n, " elements, got ", t->sizes(), " ", t->scalar_type());
    TORCH_CHECK(aligned16(t->data_ptr()), name, " storage must be 16-byte aligned (vectorized epilogue broadcast loads)");
  };
  check_vec(bias, Ncout, "bias"); check_vec(scale, Ncout, "scale"); check_vec(noise, M, "noise");
  if (residual)
    TORCH_CHECK(residual->is_contiguous() && residual->scalar_type() == input.scalar_type()
                && residual->sizes() == output.sizes() && aligned16(residual->data_ptr()),
                "residual must be a contiguous (N,H,W,Cout) tensor of input's dtype, 16-byte aligned; got ",
                residual->sizes(), " ", residual->scalar_type());

  using T = Trees<TileShape>;
  const float slope = leaky_slope ? static_cast<float>(*leaky_slope) : 0.f;
  auto Pf = [](c10::optional<torch::Tensor>& t) { return t->data_ptr<float>(); };

  if (residual) {
    typename T::L3::Arguments a{ {}, {}, {} };
    return run_one<TileShape, ClusterShape, Sched, typename T::L3>(
        input, weight, M, Ncout, K, output,
        reinterpret_cast<ElementOut*>(residual->data_ptr()), a);
  }
  if (bias && noise && scale && leaky_slope) {
    TORCH_CHECK(bias->scalar_type() == torch::kFloat32 && noise->scalar_type() == torch::kFloat32
                && scale->scalar_type() == torch::kFloat32, "bias/noise/scale must be fp32");
    typename T::L1N::Arguments a{
        { { {}, {Pf(bias)}, {} }, { {Pf(noise)}, {Pf(scale)}, {} }, {} }, { slope } };
    return run_one<TileShape, ClusterShape, Sched, typename T::L1N>(
        input, weight, M, Ncout, K, output, nullptr, a);
  }
  if (bias && leaky_slope) {
    TORCH_CHECK(bias->scalar_type() == torch::kFloat32, "bias must be fp32");
    typename T::L1::Arguments a{ { {}, {Pf(bias)}, {} }, { slope } };
    return run_one<TileShape, ClusterShape, Sched, typename T::L1>(
        input, weight, M, Ncout, K, output, nullptr, a);
  }
  TORCH_CHECK(false, "unsupported epilogue: pass residual, or bias+leaky_slope (+noise+scale)");
}

}  // namespace sm90_ffn_fwd

using sm90_ffn_fwd::run_gemm;
using sm90_ffn_fwd::Cooperative;
using sm90_ffn_fwd::Pingpong;
