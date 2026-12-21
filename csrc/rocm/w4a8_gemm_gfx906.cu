// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Ported from DodoidOfficial/project-906 (Apache-2.0),
// https://github.com/DodoidOfficial/project-906
//
// gfx906 W4A8 dense GEMV/GEMM for small M (1..8): GPTQ/Exllama-shuffled int4
// weights with dynamically quantised int8 activations via v_dot4_i32_i8.
// Ported to benchmark against this fork's fp16 dense path.
//
// Torch binding for the gfx906 W4A8 dense kernel (w4a8_gemm_gfx906.cuh).
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <unistd.h>
#include <cstdio>

#include "w4a8_gemm_gfx906.cuh"

torch::Tensor w4a8_dense_gfx906(torch::Tensor x, torch::Tensor wq,
                                torch::Tensor ws,
                                std::optional<torch::Tensor> wz_opt, int64_t gs,
                                int64_t ksplit) {
  TORCH_CHECK(x.is_cuda() && wq.is_cuda() && ws.is_cuda(),
              "w4a8_dense_gfx906: tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kHalf, "x must be fp16");
  TORCH_CHECK(wq.scalar_type() == torch::kInt32, "wq must be int32");
  TORCH_CHECK(ws.scalar_type() == torch::kHalf, "ws must be fp16");
  TORCH_CHECK(x.dim() == 2 && wq.dim() == 2 && ws.dim() == 2,
              "w4a8_dense_gfx906: x/wq/ws must be 2D");
  TORCH_CHECK(x.is_contiguous() && wq.is_contiguous() && ws.is_contiguous(),
              "w4a8_dense_gfx906: inputs must be contiguous");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = wq.size(1);
  TORCH_CHECK(gs == 128, "w4a8_dense_gfx906: only group size 128 supported");
  TORCH_CHECK(M >= 1 && M <= 8, "w4a8_dense_gfx906: M must be 1..8");
  TORCH_CHECK(K % gs == 0, "K must be divisible by gs");
  TORCH_CHECK(wq.size(0) == K / 8, "wq shape must be [K/8, N]");
  const int64_t groups = K / gs;
  TORCH_CHECK(ws.size(0) == groups && ws.size(1) == N,
              "ws shape must be [K/gs, N]");
  TORCH_CHECK(N % 64 == 0, "N must be a multiple of 64");
  TORCH_CHECK(ksplit >= 1 && groups % ksplit == 0 &&
                  (groups / ksplit) % 4 == 0,
              "ksplit must divide K/gs and (K/gs)/ksplit must be divisible by 4");

  const uint32_t* wz = nullptr;
  torch::Tensor wz_t;
  if (wz_opt.has_value() && wz_opt->defined()) {
    wz_t = *wz_opt;
    TORCH_CHECK(wz_t.is_cuda() && wz_t.scalar_type() == torch::kInt32 &&
                    wz_t.is_contiguous(),
                "wz must be contiguous CUDA int32");
    TORCH_CHECK(wz_t.dim() == 2 && wz_t.size(0) == groups &&
                    wz_t.size(1) == N / 8,
                "wz shape must be [K/gs, N/8]");
    wz = (const uint32_t*)wz_t.data_ptr();
  }

  static bool logged_dense = false;
  if (!logged_dense && getenv("W4A8_LOG") != nullptr) {
    logged_dense = true;
    fprintf(stderr, "[w4a8-dense] pid=%d first call M=%lld N=%lld K=%lld gs=%lld ksplit=%lld wz=%s\n",
            (int)getpid(), (long long)M, (long long)N, (long long)K,
            (long long)gs, (long long)ksplit, wz_opt.has_value() ? "yes" : "no");
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto opts = x.options();
  auto out = torch::empty({M, N}, opts);
  auto aq = torch::empty({M * K}, opts.dtype(torch::kChar));
  auto ascale = torch::empty({M * groups}, opts.dtype(torch::kFloat32));
  auto asum = torch::empty({M * groups}, opts.dtype(torch::kInt32));
  torch::Tensor partial;
  float* partial_ptr = nullptr;
  if (ksplit > 1) {
    partial = torch::empty({ksplit * M * N}, opts.dtype(torch::kFloat32));
    partial_ptr = (float*)partial.data_ptr();
  }

  const bool ok = vllm::w4a8_gfx906::w4a8_dense_launch(
      (const half*)x.data_ptr(), (const uint32_t*)wq.data_ptr(),
      (const half*)ws.data_ptr(), wz, (half*)out.data_ptr(), partial_ptr,
      (int8_t*)aq.data_ptr(), (float*)ascale.data_ptr(),
      (int32_t*)asum.data_ptr(), (int)M, (int)N, (int)K, (int)gs,
      (int)ksplit, stream.stream());
  TORCH_CHECK(ok, "w4a8_dense_gfx906: unsupported shape");
  return out;
}
