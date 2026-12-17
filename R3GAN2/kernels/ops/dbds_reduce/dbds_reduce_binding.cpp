// Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
// SPDX-License-Identifier: MIT

// dbds_reduce_binding.cpp -- the two production entries of the db / ds SWEEP reduction.
//
//   reduce_dbds(dz, noise) -> fp32 [2, C]   (row 0 = db, row 1 = ds)      the noise blocks
//   reduce_db(dz)          -> fp32 [C]      (db)                          the noise-free blocks
//
// Every rule is a TORCH_CHECK BEFORE the workspace is allocated and BEFORE any launch: dz a CUDA bf16 contiguous
// 2-D [M, C] tensor with M > 0, C % 4 == 0 and 8-byte-aligned storage (the sweep reads uint2 lanes of 4 bf16);
// noise a CUDA fp32 contiguous 1-D [M] tensor on dz's device.  Nothing is cast, copied, padded or reshaped; there
// is no mode argument and no other tree (ops/dbds_reduce/__init__.py repeats the rules in Python so the message
// reaches the caller before the extension is entered).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>

extern "C" int64_t r3gan2_dbds_sweep_pelems(int C);
extern "C" int r3gan2_dbds_sweep_run(
    const void* dz,
    const float* noise,
    float* partial,
    float* out,
    int64_t M,
    int C,
    int want_ds,
    void* stream);

namespace {

void check_dz(const torch::Tensor& dz) {
    TORCH_CHECK(dz.is_cuda(), "dbds_reduce: dz must be a CUDA tensor, got device ", dz.device());
    TORCH_CHECK(dz.scalar_type() == torch::kBFloat16, "dbds_reduce: dz must be bf16, got ", dz.scalar_type(),
                " (the reduction never casts)");
    TORCH_CHECK(dz.dim() == 2, "dbds_reduce: dz must be 2-D [M, C], got ", dz.dim(), " dimensions");
    TORCH_CHECK(dz.is_contiguous(), "dbds_reduce: dz must be contiguous [M, C] (row-major), got strides ", dz.strides(),
                " (the reduction never copies)");
    TORCH_CHECK(dz.size(0) > 0, "dbds_reduce: dz must have M > 0 rows, got M = ", dz.size(0));
    TORCH_CHECK(dz.size(1) > 0 && dz.size(1) % 4 == 0,
                "dbds_reduce: dz must have C % 4 == 0 channels (the sweep reads 4 bf16 per lane), got C = ", dz.size(1));
    TORCH_CHECK(dz.size(1) <= INT32_MAX, "dbds_reduce: C = ", dz.size(1), " must fit int32");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dz.const_data_ptr()) & 7u) == 0,
                "dbds_reduce: dz storage must be 8-byte aligned (the sweep reads 8-byte lanes of 4 bf16), got an "
                "address with offset ", reinterpret_cast<uintptr_t>(dz.const_data_ptr()) & 7u, " mod 8");
}

void check_noise(const torch::Tensor& noise, const torch::Tensor& dz) {
    TORCH_CHECK(noise.is_cuda() && noise.device() == dz.device(),
                "dbds_reduce: noise must be on dz's device ", dz.device(), ", got ", noise.device());
    TORCH_CHECK(noise.scalar_type() == torch::kFloat, "dbds_reduce: noise must be fp32, got ", noise.scalar_type());
    TORCH_CHECK(noise.dim() == 1, "dbds_reduce: noise must be 1-D [M], got ", noise.dim(), " dimensions");
    TORCH_CHECK(noise.is_contiguous(), "dbds_reduce: noise must be contiguous [M], got strides ", noise.strides());
    TORCH_CHECK(noise.size(0) == dz.size(0), "dbds_reduce: noise must have M = ", dz.size(0),
                " entries (dz's row count), got ", noise.size(0));
}

torch::Tensor run(const torch::Tensor& dz, const float* noise, bool want_ds) {
    const int64_t M = dz.size(0);
    const int C = static_cast<int>(dz.size(1));
    const at::cuda::CUDAGuard guard(dz.device());
    auto f32 = torch::TensorOptions().dtype(torch::kFloat).device(dz.device());
    auto partial = torch::empty({r3gan2_dbds_sweep_pelems(C)}, f32);
    auto out = want_ds ? torch::empty({2, static_cast<int64_t>(C)}, f32) : torch::empty({static_cast<int64_t>(C)}, f32);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const int rc = r3gan2_dbds_sweep_run(
        dz.const_data_ptr(),
        noise,
        static_cast<float*>(partial.mutable_data_ptr()),
        static_cast<float*>(out.mutable_data_ptr()),
        M, C, want_ds ? 1 : 0, static_cast<void*>(stream));
    TORCH_CHECK(rc == 0, "dbds_reduce: r3gan2_dbds_sweep_run failed: ",
                cudaGetErrorString(static_cast<cudaError_t>(rc)));
    return out;
}

torch::Tensor reduce_dbds(torch::Tensor dz, torch::Tensor noise) {
    check_dz(dz);
    check_noise(noise, dz);
    return run(dz, static_cast<const float*>(noise.const_data_ptr()), true);
}

torch::Tensor reduce_db(torch::Tensor dz) {
    check_dz(dz);
    return run(dz, nullptr, false);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reduce_dbds", &reduce_dbds,
          "SWEEP tree db / ds: dz bf16 contiguous [M, C] (M > 0, C % 4 == 0), noise fp32 contiguous [M] -> fp32 [2, C]");
    m.def("reduce_db", &reduce_db,
          "SWEEP tree db only: dz bf16 contiguous [M, C] (M > 0, C % 4 == 0) -> fp32 [C]");
}
