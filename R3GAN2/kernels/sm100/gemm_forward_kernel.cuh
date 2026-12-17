// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// =============================================================================
//  sm100_gemm_ffn_tma_warpspecialized_evt.cuh
//  Forward 1x1-conv FFN GEMM (L1, L3) -- SM100 / Blackwell (B200).
//  CUTLASS 4.6 collective GEMM (CollectiveBuilder mainloop + epilogue, tcgen05
//  UMMA, Auto schedules, persistent scheduler) + EVT epilogue (bias, noise-
//  scale, LeakyReLU, residual fused). bf16 I/O, fp32 accumulate.
//  Build: nvcc -gencode arch=compute_100a,code=sm_100a -std=c++17 -O3 -DGEMM_BF16
// =============================================================================
//
// Port of sm90_gemm_ffn_tma_warpspecialized_cooperative_evt.cuh to Blackwell.
// Same problem mapping, same EVT trees, same launch-path caching and entry
// signature -- only the arch-specific collective wiring changes:
//
//   * ArchTag = Sm100; the mainloop/epilogue CollectiveBuilders are driven by
//     a tcgen05 MmaTile (NOT a CTA tile) plus a cluster shape, with
//     KernelScheduleAuto / EpilogueScheduleAuto picking the 1SM vs 2SM UMMA.
//   * 2SM is selected when ClusterShape M is even (the Auto-schedule rule); the
//     UMMA M is then 256 and the two CTAs in the cluster each own M/2 = 128 of
//     the output. The epilogue's per-CTA tile is therefore (MmaM/2, N, K) in
//     2SM and MmaTile in 1SM -- this is what the Sm90 row/col-broadcast EVT
//     leaves must be templated on, since the epilogue builder passes a raw EVT
//     through verbatim (only tagged fusion::Operation types are rebuilt).
//   * Blackwell reuses the Sm90* EVT nodes (they alias to their Hopper
//     counterparts), so the Trees<> below are unchanged from SM90 apart from
//     receiving the correct per-CTA tile.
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
// Profiling sweeps: run_gemm is templated on <MmaTile, ClusterShape>; each
// instantiation TU pins one (tile, cluster) and exports a sweep symbol
// (gemm_ffn_cN), exactly as on SM90. See the recommended SM100 grid at the
// bottom of this file. Within a config, repeat same-shape calls take the
// lightweight update() path under the persistent scheduler.
//
// Build: -DGEMM_BF16 for bf16 I/O (fp32 accumulate); default is TF32.
//        -DGEMM_FFN_LIGHT_UPDATE=0 to always initialize() (fallback).

#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <cstdint>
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

#define CUTLASS_CHECK(status)                                                  \
  do {                                                                         \
    cutlass::Status s_ = (status);                                             \
    TORCH_CHECK(s_ == cutlass::Status::kSuccess,                               \
                "CUTLASS error: ", cutlassGetStatusString(s_));                \
  } while (0)

// Uniform entry signature shared by every configuration TU and the binding
// file. The trailing optional `out` is a caller-preallocated output tensor.
#define GEMM_FFN_SIG(NAME)                                                     \
  torch::Tensor NAME(torch::Tensor input, torch::Tensor weight,               \
                     c10::optional<torch::Tensor> bias,                       \
                     c10::optional<torch::Tensor> noise,                      \
                     c10::optional<torch::Tensor> scale,                      \
                     c10::optional<double> leaky_slope,                       \
                     c10::optional<torch::Tensor> residual,                   \
                     c10::optional<torch::Tensor> out,                        \
                     c10::optional<torch::Tensor> sidecar)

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

using ArchTag = cutlass::arch::Sm100;

namespace fusion = cutlass::epilogue::fusion;

// ---------------------------------------------------------------------------
// Epilogue visitor trees (identical to SM90 -- the Sm90* nodes alias on
// Blackwell). CtaTile here is the SM100 PER-CTA epilogue tile, not the MMA
// tile: the row/col broadcasts partition the N/M extent a single CTA owns.
//   Acc fetches the accumulator; Src fetches source C (the residual).
//   BiasRow/ScaleRow broadcast per-N row vectors; NoiseCol broadcasts a
//   per-M column vector.
// ---------------------------------------------------------------------------
// Sign-mask store after the LeakyReLU: bits describe the stored BF16 output,
// including signed zero. Layout: uint8 [Cout/64][M][8], two uint32 words per
// pixel and 64-channel block. In word g, channel 32*g + 8*j + b maps to bit
// 4*(2*(b & 3) + (b >> 2)) + j. Grouped-conv and GEMM slope consumers share it.
// Each fragment covers 32 or 64 channels of one pixel; narrower fragments would
// split a word between visits and are rejected by the device assertion below.
// The node passes its input through unchanged and works for every M >= 1.
struct SignSidecarStore {
  struct SharedStorage { };
  struct Arguments { uint8_t* ptr = nullptr; int N = 0; int M = 0; };
  using Params = Arguments;
  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape const&, Arguments const& args, void*) { return args; }
  template <class ProblemShape>
  static bool can_implement(ProblemShape const&, Arguments const&) { return true; }
  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&) { return 0; }
  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*, cudaStream_t,
                                              cutlass::CudaHostAdapter* = nullptr) { return cutlass::Status::kSuccess; }
  CUTLASS_HOST_DEVICE SignSidecarStore() { }
  CUTLASS_HOST_DEVICE SignSidecarStore(Params const& params, SharedStorage const&) : params_ptr(&params) { }
  Params const* params_ptr;
  CUTLASS_DEVICE bool is_producer_load_needed() const { return false; }
  CUTLASS_DEVICE bool is_C_load_needed() const { return false; }
  template <class... Args>
  CUTLASS_DEVICE auto get_producer_load_callbacks(fusion::ProducerLoadArgs<Args...> const&) {
    return fusion::EmptyProducerLoadCallbacks{};
  }
  template <class CTensor, class ResidueMN>
  struct ConsumerStoreCallbacks : fusion::EmptyConsumerStoreCallbacks {
    CUTLASS_DEVICE ConsumerStoreCallbacks(CTensor tCcD_, ResidueMN residue_, Params const* p)
      : tCcD(tCcD_), residue(residue_), params_ptr(p) {}
    CTensor tCcD; ResidueMN residue; Params const* params_ptr;
    int m_cache = 0, n_cache = 0, key_cache = -1;   // (m, n0 of fragment 0) of the current (epi_m, epi_n) subtile

    template <typename ElementAccumulator, typename ElementInput, int FragmentSize>
    CUTLASS_DEVICE auto
    visit(cutlass::Array<ElementAccumulator, FragmentSize> const&, int epi_v, int epi_m, int epi_n,
          cutlass::Array<ElementInput, FragmentSize> const& frg_input) {
      if constexpr (FragmentSize != 64 && FragmentSize != 32) {
        if (params_ptr->ptr != nullptr) __trap();          // fragment shape this node does not pack (a word per 32 channels)
      } else if (params_ptr->ptr != nullptr) {
        // tCcD holds offsets relative to this thread's first element; the absolute origin is (M,N) - residue.  The
        // layout arithmetic is ~3 % of the GEMM when done per fragment: do it once per subtile (epi_v == 0) and step
        // the N coordinate by the fragment size (this thread's fragments of a subtile are consecutive along N: lane ==
        // row for the 32dp32b TMEM loads).
        const int key = epi_m * 4096 + epi_n;
        if (epi_v == 0 || key != key_cache) {
          auto c0 = cute::coalesce(tCcD(cute::_, cute::_, cute::_, epi_m, epi_n))(epi_v * FragmentSize);
          m_cache = params_ptr->M - cute::get<0>(residue) + cute::get<0>(c0);
          n_cache = params_ptr->N - cute::get<1>(residue) + cute::get<1>(c0) - epi_v * FragmentSize;
          key_cache = key;
        }
        const int m  = m_cache;
        const int n0 = n_cache + epi_v * FragmentSize;
        // Consecutive lanes (consecutive m) write consecutive 8-B slots,
        // forming full 256-B lines per warp store. Consumers use this layout directly.
        if (m < params_ptr->M && n0 + FragmentSize <= params_ptr->N) {
          constexpr int NW = FragmentSize / 32;             // one word per 32-channel group
          uint32_t wds[NW];
          if constexpr (sizeof(ElementInput) == 2) {
            // bf16 input (node placed after the LeakyReLU): element e's sign bit is bit 15 (low half) / 31 (high half)
            // of word e / 2.  Per row j of 8 channels: two byte-permutes gather the eight high bytes (sign at bit 7),
            // masked to bits 0/8/16/24 (b = 0..3) and 4/12/20/28 (b = 4..7) = nibble n(b), shifted to bit j.
            const uint32_t* wv = reinterpret_cast<const uint32_t*>(&frg_input);
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < NW; ++k) {
              uint32_t acc = 0;
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < 4; ++j) {
                const uint32_t t = __byte_perm(wv[16 * k + 4 * j], wv[16 * k + 4 * j + 1], 0x7531u);      // b = 0..3
                const uint32_t u = __byte_perm(wv[16 * k + 4 * j + 2], wv[16 * k + 4 * j + 3], 0x7531u);  // b = 4..7
                acc |= (((t >> 7) & 0x01010101u) | ((u >> 3) & 0x10101010u)) << j;
              }
              wds[k] = acc;
            }
          } else {
            CUTLASS_PRAGMA_UNROLL
            for (int k = 0; k < NW; ++k) {
              uint32_t acc = 0;
              CUTLASS_PRAGMA_UNROLL
              for (int j = 0; j < 4; ++j) {
                uint32_t f[8];
                CUTLASS_PRAGMA_UNROLL
                for (int b = 0; b < 8; ++b) f[b] = __float_as_uint(static_cast<float>(frg_input[32 * k + 8 * j + b]));
                const uint32_t t = __byte_perm(__byte_perm(f[0], f[1], 0x0073u), __byte_perm(f[2], f[3], 0x0073u), 0x5410u);   // top bytes b = 0..3
                const uint32_t u = __byte_perm(__byte_perm(f[4], f[5], 0x0073u), __byte_perm(f[6], f[7], 0x0073u), 0x5410u);   // b = 4..7
                acc |= (((t >> 7) & 0x01010101u) | ((u >> 3) & 0x10101010u)) << j;
              }
              wds[k] = acc;
            }
          }
          const int cbi = n0 >> 6;
          uint8_t* slot = params_ptr->ptr + ((size_t)cbi * (size_t)params_ptr->M + (size_t)m) * 8u + (size_t)((n0 & 32) ? 4 : 0);
          if constexpr (NW == 2) *reinterpret_cast<uint2*>(slot) = make_uint2(wds[0], wds[1]);
          else *reinterpret_cast<uint32_t*>(slot) = wds[0];
        }
      }
      return frg_input;
    }
  };
  template <bool ReferenceSrc, class... Args>
  CUTLASS_DEVICE auto get_consumer_store_callbacks(fusion::ConsumerStoreArgs<Args...> const& args) {
    return ConsumerStoreCallbacks<cute::remove_cvref_t<decltype(args.tCcD)>, cute::remove_cvref_t<decltype(args.residue_tCcD)>>(
        args.tCcD, args.residue_tCcD, params_ptr);
  }
};

#ifndef R3GAN2_L1N_FMA
#define R3GAN2_L1N_FMA 0            // 1: z = fma(noise, scale, acc + bias) (one rounding fewer, one epilogue op fewer per element); 0: (acc + bias) + (noise * scale)
#endif
#if R3GAN2_L1N_FMA
#define PREACTN_ARGS(bias, noise, scale) { {Pf(noise)}, {Pf(scale)}, { {}, {Pf(bias)}, {} }, {} }
#else
#define PREACTN_ARGS(bias, noise, scale) { { {}, {Pf(bias)}, {} }, { {Pf(noise)}, {Pf(scale)}, {} }, {} }
#endif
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
#if R3GAN2_L1N_FMA
  using FmaF     = fusion::Sm90Compute<cutlass::multiply_add, ElementComp, ElementComp, RN>;
  using PreActN  = fusion::Sm90EVT<FmaF, NoiseCol, ScaleRow, AccBias>;
#else
  using PreActN  = fusion::Sm90EVT<PlusF, AccBias, NScale>;
#endif

  using L1  = fusion::Sm90EVT<LRelu, AccBias>;
  using L1N = fusion::Sm90EVT<LRelu, PreActN>;
  using L3  = fusion::Sm90EVT<PlusO, Acc, Src>;
  using L1S  = fusion::Sm90EVT<SignSidecarStore, L1>;
  using L1NS = fusion::Sm90EVT<SignSidecarStore, L1N>;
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
// Builds the collective mainloop/epilogue for one (MmaTile, cluster, EVT)
// combination and launches it through the cached plan. The SM100 builders take
// the MMA tile + cluster and select 1SM/2SM via the (Auto) schedule; the
// default GemmUniversal tile scheduler is persistent.
// ---------------------------------------------------------------------------
template <class MmaTile, class ClusterShape, class MainloopSched, class EpilogueSched,
          class EpiTile, bool VoidC, class FusionEVT, class FArgs>
static torch::Tensor run_one(torch::Tensor input, torch::Tensor weight,
                             int M, int N, int K, torch::Tensor output,
                             ElementOut* C_ptr, FArgs fargs) {
  // VoidC: no source-C operand at all (the L1/L1N trees never read C) -> the builder's DisableSource
  // epilogue policy (no C smem stage). EpiTile: explicit epilogue subtile (S-001: 128x32 wins for the
  // residual (L3) shape, 128x64 + VoidC for L1/L1N; EpilogueTileAuto keeps the builder's choice).
  using ElementCsel = cute::conditional_t<VoidC, void, ElementOut>;
  // footgun 31: descriptor encode + launches must run under the input
  // tensor's device context (multi-GPU: rank-local tensors, spawn procs).
  const c10::cuda::CUDAGuard _dev_guard(input.device());

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, cutlass::arch::OpClassTensorOp,
      MmaTile, ClusterShape,
      EpiTile,
      ElementAcc, ElementComp,
      ElementCsel, LayoutC, AlignIO,
      ElementOut, LayoutC, AlignIO,
      EpilogueSched, FusionEVT>::CollectiveOp;
  using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
      ArchTag, cutlass::arch::OpClassTensorOp,
      ElementA, LayoutA, AlignIO,
      ElementB, LayoutB, AlignIO,
      ElementAcc, MmaTile, ClusterShape,
      cutlass::gemm::collective::StageCountAutoCarveout<
          static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
      MainloopSched>::CollectiveOp;
  // Default (persistent) tile scheduler -- omitted, as in the Blackwell examples.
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
  // can_implement check are paid once. Later same-shape calls take update()
  // (lightweight re-arg for the persistent scheduler); the workspace handed to
  // initialize() is retained, so update() in CUTLASS 4.6 takes only `args`.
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
// epilogue selection from the optional arguments. Templated on the SM100 MMA
// tile + cluster; derives 2SM-ness and the per-CTA epilogue tile that the EVT
// broadcasts are built against.
// ---------------------------------------------------------------------------
template <class MmaTile, class ClusterShape,
          class MainloopSched = cutlass::gemm::collective::KernelScheduleAuto,
          class EpilogueSched = cutlass::epilogue::collective::EpilogueScheduleAuto,
          class EpiTile = cutlass::epilogue::collective::EpilogueTileAuto,
          bool VoidC = false>
static torch::Tensor run_gemm(torch::Tensor input, torch::Tensor weight,
                              c10::optional<torch::Tensor> bias,
                              c10::optional<torch::Tensor> noise,
                              c10::optional<torch::Tensor> scale,
                              c10::optional<double> leaky_slope,
                              c10::optional<torch::Tensor> residual,
                              c10::optional<torch::Tensor> out = c10::nullopt,
                              c10::optional<torch::Tensor> sidecar = c10::nullopt) {
  TORCH_CHECK(input.is_cuda() && weight.is_cuda(), "CUDA tensors required");
  {   // raw-pointer launch: every operand on input's device (the guard in run_one makes it current)
    auto dev = input.device();
    TORCH_CHECK(weight.device() == dev, "weight must be on ", dev);
    for (auto* t : {&bias, &noise, &scale, &residual, &out, &sidecar})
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

  // ---- SM100 tile derivation -------------------------------------------------
  // 2SM UMMA when cluster M is even (the Auto-schedule rule); UMMA M is then 256
  // and each of the 2 CTAs owns M/2 of the output, so the per-CTA epilogue tile
  // is (MmaM/2, N, K). 1SM otherwise, per-CTA tile == MmaTile. This must match
  // the epilogue builder's internal cta_tile_shape() for the broadcast leaves.
  static constexpr int  kClusterM = cute::size<0>(ClusterShape{});
  static constexpr int  kMmaM     = cute::size<0>(MmaTile{});
  static constexpr bool kUse2Sm   = (kClusterM % 2 == 0);
  static_assert(kMmaM == (kUse2Sm ? 256 : 128),
      "SM100 FFN sweep convention: MmaTile M must be 256 when ClusterShape M is even (2SM) else 128 (1SM).");
  using CtaTile = cute::conditional_t< kUse2Sm,
      cute::Shape<cute::Int<kMmaM / 2>, decltype(cute::get<1>(MmaTile{})), decltype(cute::get<2>(MmaTile{}))>,
      MmaTile >;

  using T = Trees<CtaTile>;
  const float slope = leaky_slope ? static_cast<float>(*leaky_slope) : 0.f;
  auto Pf = [](c10::optional<torch::Tensor>& t) { return t->data_ptr<float>(); };

  if (residual) {
    typename T::L3::Arguments a{ {}, {}, {} };
    return run_one<MmaTile, ClusterShape, MainloopSched, EpilogueSched, EpiTile, false, typename T::L3>(
        input, weight, M, Ncout, K, output,
        reinterpret_cast<ElementOut*>(residual->data_ptr()), a);
  }
  if (sidecar) {
    // the sign sidecar of the L1 / L1N output: uint8 [Cout/64][M][8] (grouped_conv_ws_kernel.cu MODE 3 reads it)
    TORCH_CHECK(Ncout % 64 == 0 && bias && leaky_slope, "sidecar emission needs an L1/L1N GEMM with Cout % 64 == 0");
    TORCH_CHECK(sidecar->is_cuda() && sidecar->scalar_type() == torch::kUInt8 && sidecar->is_contiguous(), "sidecar must be a contiguous CUDA uint8 tensor");
    TORCH_CHECK(sidecar->numel() >= (int64_t)(Ncout / 64) * M * 8, "sidecar buffer too small (needs Cout/64 * M * 8 B)");
    typename SignSidecarStore::Arguments sc{ sidecar->data_ptr<uint8_t>(), Ncout, M };
    if (noise && scale) {
      typename T::L1NS::Arguments a{ { PREACTN_ARGS(bias, noise, scale), { slope } }, sc };
      return run_one<MmaTile, ClusterShape, MainloopSched, EpilogueSched, EpiTile, VoidC, typename T::L1NS>(
          input, weight, M, Ncout, K, output, nullptr, a);
    }
    typename T::L1S::Arguments a{ { { {}, {Pf(bias)}, {} }, { slope } }, sc };
    return run_one<MmaTile, ClusterShape, MainloopSched, EpilogueSched, EpiTile, VoidC, typename T::L1S>(
        input, weight, M, Ncout, K, output, nullptr, a);
  }
  if (bias && noise && scale && leaky_slope) {
    typename T::L1N::Arguments a{ PREACTN_ARGS(bias, noise, scale), { slope } };
    return run_one<MmaTile, ClusterShape, MainloopSched, EpilogueSched, EpiTile, VoidC, typename T::L1N>(
        input, weight, M, Ncout, K, output, nullptr, a);
  }
  if (bias && leaky_slope) {
    typename T::L1::Arguments a{ { {}, {Pf(bias)}, {} }, { slope } };
    return run_one<MmaTile, ClusterShape, MainloopSched, EpilogueSched, EpiTile, VoidC, typename T::L1>(
        input, weight, M, Ncout, K, output, nullptr, a);
  }
  TORCH_CHECK(false, "unsupported epilogue: pass residual, or bias+leaky_slope (+noise+scale)");
}

// =============================================================================
// Recommended SM100 sweep grid (one explicit-instantiation TU each, mirroring
// the SM90 gemm_ffn_cN naming). MmaTile M is fixed by the 1SM/2SM choice:
//
//   1SM (odd cluster M):   MmaTile Shape<_128, TILE_N, _64>
//   2SM (even cluster M):  MmaTile Shape<_256, TILE_N, _64>   (per-CTA N == TILE_N)
//
//   TILE_N   in {128, 256}             (Cout-tile; 256 needs Cout % 256 padding-friendly)
//   cluster  in {1x1x1, 2x1x1, 1x2x1, 2x2x1, 4x4x1, 2x4x1, ...}
//
// Examples:
//   run_gemm<Shape<_128,_128,_64>, Shape<_1,_1,_1>>   // 1SM, no cluster
//   run_gemm<Shape<_128,_256,_64>, Shape<_1,_2,_1>>   // 1SM, wide N, N-cluster
//   run_gemm<Shape<_256,_128,_64>, Shape<_2,_1,_1>>   // 2SM
//   run_gemm<Shape<_256,_256,_64>, Shape<_2,_2,_1>>   // 2SM, wide N, 2x2 cluster
//
// For the FFN shapes (M = N*H*W large, K = Cin, N = Cout), large clusters with
// 2SM and TILE_N=256 usually win at high resolution; small M (low res) prefers
// 1SM / small clusters. Sweep, then pin per (resolution, Cin, Cout).
// =============================================================================
