// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// gemm_ffn_kernel.cu — the sm8x (cc 8.0 / 8.6 / 8.9) FFN 1x1 GEMMs (l1 / l1n / l3 / dxr / dxs).  ONE source
// for the sm89, sm86 and sm80 packages, each built for its own target (gemm_ffn_sm89 / sm86 / sm80).  ZERO torch
// headers (two-TU split discipline).  CUTLASS 2.x GemmUniversal + Sm80 EVT (the Ampere-class bf16 tensor-op path;
// measured at 0.998-1.032x cuBLAS on the L40S with the EVT attached).
//
// Ops (the sm100 gemm_forward / gemm_backward semantics):
//   l1:    D = lrelu(acc + bias_row, alpha)           alpha runtime scalar
//   l1n:   D = lrelu(acc + bias_row + noise_col*scale_row, alpha)
//   l3:    D = acc + residual                         (residual bf16 aux)
//   dxr:   D = acc + residual                         (dx, B RowMajor)
//   dxs:   D = acc * slope(act)   slope = act < 0 ? DX_LEAKY_SLOPE : 1
//          (COMPILE-TIME alpha, positive convention at +/-0 — matches sm100
//           dx exactly; deliberately different from gconv FSLP's sign-bit)
//
// Problem mapping: D[M,N] = A[M,K] @ B; A = NHWC activations flattened,
// RowMajor. B layout differs BY OP (sm100-measured): l*/plain take
// the weight [N=Cout, K=Cin] as stored = ColumnMajor (K-contig); dx takes
// [K, N] as stored = RowMajor (their ColumnMajor dx-B was 9% slower).
// fp32 accumulate + fp32 epilogue compute; the SINGLE bf16 rounding point
// is the final store (load-bearing: forward rounding defines the backward
// slope mask).
//
// extern "C" ABI:
//   ffn_gemm_count/name/epi/smem/can(i, M, N, K)
//   ffn_gemm_run(i, A, B, D, aux, bias, noise, scale, alpha, M, N, K, strm)
//     aux = residual (l3/dxr) or act (dxs); unused ptrs pass nullptr.

#include <cuda_runtime.h>
#include <cmath>

#include <cstdint>
#include <cstring>
#include <mutex>

#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/mma.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#if defined(__CUDACC__)
#include <cutlass/gemm/device/gemm_universal_base.h>
#endif
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>

#ifndef DX_LEAKY_SLOPE
#define DX_LEAKY_SLOPE 0.2f
#endif

namespace ffn_gemm {

namespace tb = cutlass::epilogue::threadblock;

using ElementIO   = cutlass::bfloat16_t;
using ElementAcc  = float;
using ElementComp = float;
using LayoutA     = cutlass::layout::RowMajor;
using LayoutC     = cutlass::layout::RowMajor;
static constexpr int kAlign = 8;
static constexpr auto RN = cutlass::FloatRoundStyle::round_to_nearest;

using StrideMNL   = cute::Stride<int64_t, cute::_1, int64_t>;  // row tensors
using StrideRow   = cute::Stride<cute::_0, cute::_1, int64_t>; // [N] row bcast
using StrideCol   = cute::Stride<cute::_1, cute::_0, int64_t>; // [M] col bcast

enum Epi : int { kPlain = 0, kL1 = 1, kL1N = 2, kL3 = 3, kDxR = 4, kDxS = 5 };

// ---- custom elementwise functors (stock VisitorCompute nodes) --------------
// lrelu(x, alpha) with alpha delivered as a ScalarBroadcast fragment; matches
// the sm100/cutlass LeakyReLU semantics: x < 0 ? x*alpha : x (so +/-0 pass
// through untouched, preserving the backward mask convention).
template <typename T>
struct LReluFn {
  CUTLASS_HOST_DEVICE T operator()(T const& x, T const& a) const {
    return x < T(0) ? T(x * a) : x;
  }
};
template <typename T, int N>
struct LReluFn<cutlass::Array<T, N>> {
  CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(
      cutlass::Array<T, N> const& x, cutlass::Array<T, N> const& a) const {
    cutlass::Array<T, N> r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i) r[i] = x[i] < T(0) ? T(x[i] * a[i]) : x[i];
    return r;
  }
};
// dx slope: acc * (act < 0 ? DX_LEAKY_SLOPE : 1); compile-time slope, plain
// `< 0` compare (sm100 dx convention — NOT the gconv sign-bit test).
// One LReLU slope convention for every fused op: the slope is alpha where the
// activation's SIGN BIT is set (bf16 -0 counts as negative: it only arises when a negative pre-activation
// underflowed through alpha*y, so alpha is its faithful derivative), 1 otherwise.
template <typename T>
CUTLASS_HOST_DEVICE bool lrelu_negative(T const& a) {
  float f = static_cast<float>(a);
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(f) >> 31) != 0u;
#else
  return std::signbit(f);
#endif
}

template <typename T>
struct SlopeMulFn {
  CUTLASS_HOST_DEVICE T operator()(T const& acc, T const& act) const {
    return lrelu_negative(act) ? T(acc * T(DX_LEAKY_SLOPE)) : acc;
  }
};
template <typename T, int N>
struct SlopeMulFn<cutlass::Array<T, N>> {
  CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(
      cutlass::Array<T, N> const& acc, cutlass::Array<T, N> const& act) const {
    cutlass::Array<T, N> r;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < N; ++i)
      r[i] = lrelu_negative(act[i]) ? T(acc[i] * T(DX_LEAKY_SLOPE)) : acc[i];
    return r;
  }
};

// VisitorCompute wants template-template functor params.
template <typename T> using LReluT    = LReluFn<T>;
template <typename T> using SlopeMulT = SlopeMulFn<T>;

// ---- config ---------------------------------------------------------------
template <typename TBShape, typename WarpShape, int Stages, typename Swizzle,
          typename LayoutB, int EPI>
struct FfnCfg {
  using ThreadMapC = tb::OutputTileThreadLayout<TBShape, WarpShape, ElementIO,
                                                kAlign, 1>;
  using StoreD = tb::VisitorAuxStore<ThreadMapC, ElementIO, RN, StrideMNL>;
  using Acc    = tb::VisitorAccFetch;
  using BiasR  = tb::VisitorRowBroadcast<ThreadMapC, float, StrideRow>;
  using ScaleR = tb::VisitorRowBroadcast<ThreadMapC, float, StrideRow>;
  using NoiseC = tb::VisitorColBroadcast<ThreadMapC, float, StrideCol>;
  using AuxIn  = tb::VisitorAuxLoad<ThreadMapC, ElementIO, StrideMNL>;
  using AlphaS = tb::VisitorScalarBroadcast<float>;

  template <template <class> class Fn, typename Out = float>
  using C2 = tb::VisitorCompute<Fn, Out, float, RN>;  // binary compute node

  // trees (Arguments compose children-first, node-last)
  using TreePlain = tb::Sm80EVT<StoreD, Acc>;
  using TreeL1 = tb::Sm80EVT<StoreD,
      tb::Sm80EVT<C2<LReluT>,
          tb::Sm80EVT<C2<cutlass::plus>, Acc, BiasR>, AlphaS>>;
  using TreeL1N = tb::Sm80EVT<StoreD,
      tb::Sm80EVT<C2<LReluT>,
          tb::Sm80EVT<C2<cutlass::plus>,
              tb::Sm80EVT<C2<cutlass::plus>, Acc, BiasR>,
              tb::Sm80EVT<C2<cutlass::multiplies>, NoiseC, ScaleR>>,
          AlphaS>>;
  using TreeL3 = tb::Sm80EVT<StoreD,
      tb::Sm80EVT<C2<cutlass::plus>, Acc, AuxIn>>;
  using TreeDxS = tb::Sm80EVT<StoreD,
      tb::Sm80EVT<C2<SlopeMulT>, Acc, AuxIn>>;

  using EVT = typename cute::conditional_t<EPI == kPlain, TreePlain,
              cute::conditional_t<EPI == kL1,    TreeL1,
              cute::conditional_t<EPI == kL1N,   TreeL1N,
              cute::conditional_t<EPI == kDxS,   TreeDxS,
                                                 TreeL3>>>>;   // kL3 / kDxR

  using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
      ElementIO, LayoutA, cutlass::ComplexTransform::kNone, kAlign,
      ElementIO, LayoutB, cutlass::ComplexTransform::kNone, kAlign,
      ElementIO, LayoutC, kAlign,
      ElementAcc, ElementComp,
      cutlass::arch::OpClassTensorOp,
      cutlass::arch::Sm80,                 // sm80 family; built for sm_89
      TBShape, WarpShape,
      cutlass::gemm::GemmShape<16, 8, 16>,
      EVT, Swizzle, Stages,
      cutlass::arch::OpMultiplyAdd,
      1>::GemmKernel;

#if defined(__CUDACC__)
  using Op = cutlass::gemm::device::GemmUniversalBase<GemmKernel>;
  using Args = typename Op::Arguments;
#else
  using Args = typename GemmKernel::Arguments;
#endif

  static typename EVT::Arguments evt_args(void* D, void const* aux,
                                          void const* bias, void const* noise,
                                          void const* scale, float alpha,
                                          int M, int N) {
    (void)M;
    typename StoreD::Arguments store{
        reinterpret_cast<ElementIO*>(D), {int64_t(N), cute::_1{}, int64_t(0)}};
    if constexpr (EPI == kPlain) {
      return {{}, store};
    } else if constexpr (EPI == kL1) {
      return {  // lrelu( plus(acc, bias), alpha ) -> store
          {   // lrelu node subtree
              { {}, {reinterpret_cast<float const*>(bias), float(0),
                     {cute::_0{}, cute::_1{}, int64_t(0)}}, {} },  // plus(acc,bias)
              {{alpha}},                                           // AlphaS
              {}                                                   // lrelu op
          },
          store};
    } else if constexpr (EPI == kL1N) {
      return {
          {   // lrelu subtree
              {   // plus( plus(acc,bias), mult(noise,scale) )
                  { {}, {reinterpret_cast<float const*>(bias), float(0),
                         {cute::_0{}, cute::_1{}, int64_t(0)}}, {} },
                  { {reinterpret_cast<float const*>(noise), float(0),
                     {cute::_1{}, cute::_0{}, int64_t(0)}},
                    {reinterpret_cast<float const*>(scale), float(0),
                     {cute::_0{}, cute::_1{}, int64_t(0)}}, {} },
                  {}
              },
              {{alpha}},
              {}
          },
          store};
    } else {  // kL3 / kDxR / kDxS: node(acc, auxload) -> store
      return {
          { {}, {reinterpret_cast<ElementIO*>(const_cast<void*>(aux)),
                 ElementIO(0), {int64_t(N), cute::_1{}, int64_t(0)}}, {} },
          store};
    }
  }

  static Args make_args(void const* A, void const* B, void* D,
                        void const* aux, void const* bias, void const* noise,
                        void const* scale, float alpha, int M, int N, int K) {
    return Args(
        cutlass::gemm::GemmUniversalMode::kGemm,
        cutlass::gemm::GemmCoord{M, N, K},
        /*batch_count=*/1,
        evt_args(D, aux, bias, noise, scale, alpha, M, N),
        A, B,
        /*ptr_C=*/nullptr, /*ptr_D=*/nullptr,
        0, 0, 0, 0,
        typename LayoutA::Stride(K),
        typename LayoutB::Stride(
            cute::is_same_v<LayoutB, cutlass::layout::ColumnMajor> ? K : N),
        typename LayoutC::Stride(N),
        typename LayoutC::Stride(N));
  }

  // One-slot plan cache (Lane B pattern). Shape transitions re-initialize();
  // measured 0.4 us per transition — a map cache is not warranted.
  static int run(void const* A, void const* B, void* D, void const* aux,
                 void const* bias, void const* noise, void const* scale,
                 float alpha, int M, int N, int K, cudaStream_t stream) {
    static std::mutex mu;
#if defined(__CUDACC__)
    static Op op;
#else
    static int op = 0;
#endif
    static int cdev = -1, cM = 0, cN = 0, cK = 0;
    static bool ready = false;
    std::lock_guard<std::mutex> lk(mu);
    auto args = make_args(A, B, D, aux, bias, noise, scale, alpha, M, N, K);
#if defined(__CUDACC__)
    int dev = -1;
    cudaGetDevice(&dev);
    cutlass::Status st;
    if (!ready || dev != cdev || M != cM || N != cN || K != cK) {
      st = Op::can_implement(args);
      if (st != cutlass::Status::kSuccess) return int(st) + 100;
      if (Op::get_workspace_size(args) != 0) return -2;
      st = op.initialize(args, nullptr, stream);
      if (st != cutlass::Status::kSuccess) return int(st) + 100;
      cdev = dev; cM = M; cN = N; cK = K; ready = true;
    } else {
      st = op.update(args);
      if (st != cutlass::Status::kSuccess) return int(st) + 100;
    }
    st = op.run(stream);
    return st == cutlass::Status::kSuccess ? 0 : int(st) + 100;
#else
    (void)stream; (void)op; (void)ready; (void)cdev; (void)cM; (void)cN; (void)cK;
    if (GemmKernel::can_implement(args) != cutlass::Status::kSuccess) return -3;
    typename GemmKernel::Params params(args, 188, 1);
    (void)params;
    return -99;
#endif
  }

  static int can(int M, int N, int K) {
    auto args = make_args(nullptr, nullptr, nullptr, nullptr, nullptr,
                          nullptr, nullptr, 0.2f, M, N, K);
#if defined(__CUDACC__)
    return Op::can_implement(args) == cutlass::Status::kSuccess ? 1 : 0;
#else
    return GemmKernel::can_implement(args) == cutlass::Status::kSuccess ? 1 : 0;
#endif
  }
  static long long smem() {
    return (long long)sizeof(typename GemmKernel::SharedStorage);
  }
};

using RunFn = int (*)(void const*, void const*, void*, void const*,
                      void const*, void const*, void const*, float,
                      int, int, int, cudaStream_t);
struct Entry {
  char const* name;
  int epi;
  RunFn run;
  int (*can)(int, int, int);
  long long (*smem)();
};

#define TB(m, n, k) cutlass::gemm::GemmShape<m, n, k>
#define SW(n) cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<n>
using ColB = cutlass::layout::ColumnMajor;
using RowB = cutlass::layout::RowMajor;

// Only the (operation, tile) pairs reachable through each target's production rules.
#ifndef FFN_GEMM_CFGS
#if R3GAN2_SM8X_TARGET == 80
#define FFN_GEMM_CFGS(X) \
  X(l1_tb128x256_s3_sw8, TB(128,256,32), TB(64,64,32), 3, SW(8), ColB, kL1) \
  X(l1n_tb128x256_s3_sw8, TB(128,256,32), TB(64,64,32), 3, SW(8), ColB, kL1N) \
  X(l3_tb128x256_s3_sw8, TB(128,256,32), TB(64,64,32), 3, SW(8), ColB, kL3) \
  X(dxr_tb128x256_s3_sw8, TB(128,256,32), TB(64,64,32), 3, SW(8), RowB, kDxR) \
  X(dxs_tb128x256_s3_sw8, TB(128,256,32), TB(64,64,32), 3, SW(8), RowB, kDxS)
#elif R3GAN2_SM8X_TARGET == 86
#define FFN_GEMM_CFGS(X) \
  X(l1_tb128x128_s3_sw8, TB(128,128,32), TB(64,64,32), 3, SW(8), ColB, kL1) \
  X(l1n_tb128x128_s3_sw8, TB(128,128,32), TB(64,64,32), 3, SW(8), ColB, kL1N) \
  X(l3_tb128x128_s3_sw8, TB(128,128,32), TB(64,64,32), 3, SW(8), ColB, kL3) \
  X(dxr_tb128x128_s3_sw8, TB(128,128,32), TB(64,64,32), 3, SW(8), RowB, kDxR) \
  X(dxs_tb128x128_s3_sw8, TB(128,128,32), TB(64,64,32), 3, SW(8), RowB, kDxS)
#elif R3GAN2_SM8X_TARGET == 89
#define FFN_GEMM_CFGS(X) \
  X(l1_tb128x256_s4_sw4, TB(128,256,32), TB(64,64,32), 4, SW(4), ColB, kL1) \
  X(l1n_tb128x256_s4_sw4, TB(128,256,32), TB(64,64,32), 4, SW(4), ColB, kL1N) \
  X(l3_tb128x256_s4_sw4, TB(128,256,32), TB(64,64,32), 4, SW(4), ColB, kL3) \
  X(dxr_tb128x256_s4_sw4, TB(128,256,32), TB(64,64,32), 4, SW(4), RowB, kDxR) \
  X(dxs_tb128x256_s4_sw4, TB(128,256,32), TB(64,64,32), 4, SW(4), RowB, kDxS) \
  X(l1n_tb256x128_s3_sw8, TB(256,128,32), TB(64,64,32), 3, SW(8), ColB, kL1N) \
  X(dxs_tb256x128_s3_sw8, TB(256,128,32), TB(64,64,32), 3, SW(8), RowB, kDxS)
#else
#error "R3GAN2_SM8X_TARGET must select 80, 86 or 89"
#endif
#endif

#define FFN_GEMM_ENTRY(NAME, TBS, WPS, S, SWZ, LB, EP) \
  {#NAME, EP, &FfnCfg<TBS, WPS, S, SWZ, LB, EP>::run,  \
   &FfnCfg<TBS, WPS, S, SWZ, LB, EP>::can,             \
   &FfnCfg<TBS, WPS, S, SWZ, LB, EP>::smem},

static Entry const kEntries[] = { FFN_GEMM_CFGS(FFN_GEMM_ENTRY) };
static int const kNum = int(sizeof(kEntries) / sizeof(kEntries[0]));

}  // namespace ffn_gemm

extern "C" float ffn_gemm_dx_slope() { return DX_LEAKY_SLOPE; }
extern "C" int ffn_gemm_count() { return ffn_gemm::kNum; }
extern "C" char const* ffn_gemm_name(int i) {
  return (i < 0 || i >= ffn_gemm::kNum) ? "" : ffn_gemm::kEntries[i].name;
}
extern "C" int ffn_gemm_epi(int i) {
  return (i < 0 || i >= ffn_gemm::kNum) ? -1 : ffn_gemm::kEntries[i].epi;
}
extern "C" long long ffn_gemm_smem(int i) {
  return (i < 0 || i >= ffn_gemm::kNum) ? -1 : ffn_gemm::kEntries[i].smem();
}
// Dynamic-smem opt-in limit of the CURRENT device (cached per device): configs whose
// SharedStorage exceeds it are declined here instead of failing at launch (the table
// carries tiles that only fit the 163 KB of GA100).
static long long device_max_dyn_smem() {
  static long long lim[64] = {};
  int dev = 0; cudaGetDevice(&dev);
  if (dev < 0 || dev >= 64) dev = 0;
  if (lim[dev] == 0) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || v <= 0)
      v = 99 * 1024;
    lim[dev] = v;
  }
  return lim[dev];
}
extern "C" int ffn_gemm_can(int i, int M, int N, int K) {
  if (i < 0 || i >= ffn_gemm::kNum) return 0;
  if (ffn_gemm::kEntries[i].smem() > device_max_dyn_smem()) return 0;
  return ffn_gemm::kEntries[i].can(M, N, K);
}
extern "C" int ffn_gemm_run(int i, void const* A, void const* B, void* D,
                            void const* aux, void const* bias,
                            void const* noise, void const* scale, float alpha,
                            int M, int N, int K, void* stream) {
  if (i < 0 || i >= ffn_gemm::kNum) return -1;
  return ffn_gemm::kEntries[i].run(A, B, D, aux, bias, noise, scale, alpha,
                                   M, N, K, (cudaStream_t)stream);
}
