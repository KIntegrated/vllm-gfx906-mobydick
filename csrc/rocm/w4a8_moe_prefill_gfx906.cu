// SPDX-License-Identifier: Apache-2.0
// gfx906 W4A8 MoE prefill GEMM (block_size_m=8, NPT=2), sibling of
// moe_gemm_q4_prefill_noksplit_kernel_gfx906. Weights: per-expert Exllama-
// shuffled int4 [E, K/8, N]; activations dynamically quantised per
// (row, group of 128) by w4a8_gemm_gfx906.cuh's quantiser (permuted lane
// layout + per-group sum for the zero-point correction). Inner loop uses
// v_dot4_i32_i8 with ILP4 across the two columns x (lo,hi) words.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <unistd.h>
#include <cstdio>
#include <hip/hip_fp16.h>

#include "gfx906_dot4.h"

namespace vllm {
namespace w4a8_moe_gfx906 {

__device__ __forceinline__ int32_t spread_nibbles_u8(uint32_t v16) {
  uint32_t x = (v16 | (v16 << 8)) & 0x00FF00FFu;
  x = (x | (x << 4)) & 0x0F0F0F0Fu;
  return (int32_t)x;
}

__device__ __forceinline__ void unpack_w4_shuffled(uint32_t qw, int32_t& lo,
                                                   int32_t& hi) {
  lo = spread_nibbles_u8(qw & 0xFFFFu);
  hi = spread_nibbles_u8(qw >> 16);
}

// Same quantisation/layout as w4a8_gemm_gfx906.cuh's quantiser (kept local to
// avoid a duplicate __global__ definition across TUs): 4 groups per 256-thread
// CTA, wave-shuffle reductions, one barrier.
__global__ void moe_quantize_act_kernel(const half* __restrict__ x,
                                        int8_t* __restrict__ aq,
                                        float* __restrict__ ascale,
                                        int32_t* __restrict__ asum, int K,
                                        int gs, int ng, int total_mg) {
  const int wave = threadIdx.x >> 6;
  const int lane = threadIdx.x & 63;
  const int mg = blockIdx.x * 4 + wave;
  __shared__ int8_t sq[4][128];
  if (mg < total_mg) {
    const int m = mg / ng;
    const int g = mg - m * ng;
    const int64_t base = (int64_t)m * K + g * gs;
    const float v0 = __half2float(x[base + lane]);
    const float v1 = __half2float(x[base + lane + 64]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));
#pragma unroll
    for (int off = 32; off > 0; off >>= 1)
      amax = fmaxf(amax, __shfl_xor(amax, off));
    const float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q0 = (int)rintf(v0 * inv);
    int q1 = (int)rintf(v1 * inv);
    q0 = q0 > 127 ? 127 : (q0 < -127 ? -127 : q0);
    q1 = q1 > 127 ? 127 : (q1 < -127 ? -127 : q1);
    sq[wave][lane] = (int8_t)q0;
    sq[wave][lane + 64] = (int8_t)q1;
    float sum = (float)(q0 + q1);
#pragma unroll
    for (int off = 32; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
    if (lane == 0) {
      ascale[mg] = amax * (1.f / 127.f);
      asum[mg] = (int)sum;
    }
  }
  __syncthreads();
  if (mg < total_mg && lane < 32) {
    const int m = mg / ng;
    const int g = mg - m * ng;
    const int64_t base = (int64_t)m * K + g * gs;
    const int w = lane >> 1;
    const int off = lane & 1;
    const int8_t b0 = sq[wave][8 * w + 0 + off];
    const int8_t b1 = sq[wave][8 * w + 2 + off];
    const int8_t b2 = sq[wave][8 * w + 4 + off];
    const int8_t b3 = sq[wave][8 * w + 6 + off];
    *(int32_t*)(aq + base + 8 * w + 4 * off) =
        gfx906_pack4_i8((int32_t)b0, (int32_t)b1, (int32_t)b2, (int32_t)b3);
  }
}

__forceinline__ __device__ void atomic_add_pk2_f16(half* addr, half2 v01) {
  unsigned* addr_u = reinterpret_cast<unsigned*>(addr);
  unsigned old = *addr_u;
  while (true) {
    union {
      unsigned u;
      half2 h;
    } cur, sum;
    cur.u = old;
    sum.h = __hadd2(cur.h, v01);
    unsigned prev = atomicCAS(addr_u, old, sum.u);
    if (prev == old) break;
    old = prev;
  }
}

template <int BM, int NPT>
__global__ void __launch_bounds__(256) w4a8_moe_prefill_kernel(
    const int8_t* __restrict__ aq, const float* __restrict__ ascale,
    const int32_t* __restrict__ asum, const uint32_t* __restrict__ b_q_weight,
    const half* __restrict__ b_scales, const uint32_t* __restrict__ b_qzeros,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded, half* __restrict__ c,
    const int size_m, const int size_n, const int size_k, const int groups,
    const int top_k, const int expert_weight_stride,
    const int expert_scales_stride, const int expert_zeros_stride,
    const bool mul_topk_weight, const int output_topk,
    const int zero_offset) {
  static_assert(BM == 8 && NPT == 2, "specialised for BM=8 NPT=2");
  constexpr int GS = 128;
  constexpr int BLOCK_COLS = 256 * NPT;  // 512
  const int t = threadIdx.x;             // 0..255
  const int token_block = blockIdx.x;
  const int offset_n = blockIdx.y * BLOCK_COLS;
  const int n = offset_n + t * NPT;

  if (token_block * BM >= num_tokens_post_padded[0]) return;
  const int expert_id = expert_ids[token_block];
  if (expert_id == -1) return;

  const uint32_t* expert_weights =
      b_q_weight + (int64_t)expert_id * expert_weight_stride;
  const half* expert_scales =
      b_scales + (int64_t)expert_id * expert_scales_stride;
  const uint32_t* expert_qzeros =
      b_qzeros ? b_qzeros + (int64_t)expert_id * expert_zeros_stride : nullptr;

  __shared__ int32_t act_s[BM][32];
  __shared__ float as_s[BM];
  __shared__ int32_t asum_s[BM];
  __shared__ int32_t token_id_s[BM];

  const int offset_m_base = token_block * BM;
  if (t < BM) {
    const int32_t tid = sorted_token_ids[offset_m_base + t];
    token_id_s[t] = tid;
  }
  __syncthreads();

  float block_c[BM][NPT];
#pragma unroll
  for (int m = 0; m < BM; ++m)
#pragma unroll
    for (int i = 0; i < NPT; ++i) block_c[m][i] = 0.f;

  const bool active_n = (n + 1 < size_n);
  int z[NPT];
  float sw[NPT];

  for (int g = 0; g < groups; ++g) {
    const int base_k = g * GS;
    // Stage the quantised activation for all BM slots of this expert block.
    for (int idx = t; idx < BM * 32; idx += 256) {
      const int m = idx >> 5;
      const int w = idx & 31;
      const int32_t tid = token_id_s[m];
      const int token_row = tid / top_k;
      int32_t v = 0;
      if (token_row < size_m) {
        v = ((const int32_t*)(aq + (size_t)token_row * size_k + base_k))[w];
      }
      act_s[m][w] = v;
    }
    if (t < BM) {
      const int32_t tid = token_id_s[t];
      const int token_row = tid / top_k;
      if (token_row < size_m) {
        as_s[t] = ascale[(size_t)token_row * groups + g];
        asum_s[t] = asum[(size_t)token_row * groups + g];
      } else {
        as_s[t] = 0.f;
        asum_s[t] = 0;
      }
    }
    // Per-column zero point and weight scale for this group.
    if (t < 256) {
      const half* sc_row = expert_scales + (size_t)g * size_n;
#pragma unroll
      for (int i = 0; i < NPT; ++i) {
        const int col = n + i;
        if (col < size_n) {
          sw[i] = __half2float(sc_row[col]);
          if (expert_qzeros != nullptr) {
            const uint32_t* qz_row =
                expert_qzeros + (size_t)g * (size_n / 8);
            const uint32_t d = qz_row[col >> 3] >> ((col & 7) * 4);
            z[i] = (int)(d & 0xF) + zero_offset;
          } else {
            z[i] = 8 + zero_offset;
          }
        } else {
          sw[i] = 0.f;
          z[i] = 8;
        }
      }
    }
    __syncthreads();

    int32_t acc[BM][4];
#pragma unroll
    for (int m = 0; m < BM; ++m)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[m][c] = 0;

    if (active_n) {
      // Batch four 8-k weight words (32 k) per iteration: issue the four
      // independent uint2 loads before unpacking, matching the shipped
      // noksplit kernel's memory-level parallelism.
#pragma unroll 1
      for (int kk = 0; kk < GS; kk += 32) {
        const int kw0 = (base_k + kk) >> 3;
        uint2 qt[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          qt[j] = *(const uint2*)(expert_weights + (size_t)(kw0 + j) * size_n + n);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int32_t w0lo, w0hi, w1lo, w1hi;
          unpack_w4_shuffled(qt[j].x, w0lo, w0hi);
          unpack_w4_shuffled(qt[j].y, w1lo, w1hi);
          const int aw = (kk + 8 * j) >> 2;
#pragma unroll
          for (int m = 0; m < BM; ++m) {
            const int32_t a0 = act_s[m][aw + 0];
            const int32_t a1 = act_s[m][aw + 1];
            gfx906_dot4_i8_ilp4_acc(w0lo, a0, w0hi, a1, w1lo, a0, w1hi, a1,
                                acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
          }
        }
      }
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float sa = as_s[m];
      const int32_t sq = asum_s[m];
#pragma unroll
      for (int i = 0; i < NPT; ++i) {
        const int32_t isum =
            (i == 0 ? (acc[m][0] + acc[m][1]) : (acc[m][2] + acc[m][3])) -
            z[i] * sq;
        block_c[m][i] += (float)isum * sa * sw[i];
      }
    }
    __syncthreads();
  }

  if (!active_n) return;

#pragma unroll
  for (int m = 0; m < BM; ++m) {
    const int32_t token_id = token_id_s[m];
    const int token_row = token_id / top_k;
    if (token_row >= size_m) continue;

    if (mul_topk_weight && topk_weights != nullptr) {
      const float tw = topk_weights[token_id];
#pragma unroll
      for (int i = 0; i < NPT; ++i) block_c[m][i] *= tw;
    }
    const int64_t out_row =
        (output_topk > 0) ? (int64_t)(token_id / output_topk) : (int64_t)token_id;
    half* out = c + out_row * size_n + n;
    half2 r01 = __halves2half2(__float2half_rn(block_c[m][0]),
                               __float2half_rn(block_c[m][1]));
    if (output_topk == 0) {
      *(half2*)out = r01;
    } else {
      atomic_add_pk2_f16(out, r01);
    }
  }
}

}  // namespace w4a8_moe_gfx906
}  // namespace vllm

void moe_gptq_gemm_w4a8_gfx906(torch::Tensor a, torch::Tensor c,
                               torch::Tensor b_q_weight,
                               torch::Tensor b_scales, torch::Tensor b_qzeros,
                               torch::Tensor topk_weights,
                               torch::Tensor sorted_token_ids,
                               torch::Tensor expert_ids,
                               torch::Tensor num_tokens_post_padded,
                               int64_t top_k, int64_t block_size_m,
                               bool mul_topk_weight, int64_t output_topk,
                               int64_t zero_offset) {
  TORCH_CHECK(a.is_cuda() && c.is_cuda() && b_q_weight.is_cuda());
  TORCH_CHECK(a.dim() == 2 && c.dim() == 2 && b_q_weight.dim() == 3);
  TORCH_CHECK(a.scalar_type() == torch::kHalf && c.scalar_type() == torch::kHalf);
  TORCH_CHECK(b_q_weight.scalar_type() == torch::kInt32);
  TORCH_CHECK(b_scales.scalar_type() == torch::kHalf);
  TORCH_CHECK(block_size_m == 8, "w4a8 moe prefill: block_size_m must be 8");
  TORCH_CHECK(top_k > 0, "top_k must be positive");
  const int size_m = (int)a.size(0);
  const int size_k = (int)a.size(1);
  const int size_n = (int)b_q_weight.size(2);
  const int groups = (int)b_scales.size(1);
  TORCH_CHECK(size_k % 128 == 0 && size_k / groups == 128,
              "w4a8 moe prefill: group size must be 128");
  TORCH_CHECK(size_n % 512 == 0, "w4a8 moe prefill: N must be multiple of 512");
  TORCH_CHECK(b_q_weight.size(1) * 8 == size_k, "qweight K mismatch");
  TORCH_CHECK(b_scales.size(0) == b_q_weight.size(0) &&
                  b_scales.size(2) == size_n,
              "scales shape mismatch");
  const bool has_zp = b_qzeros.numel() > 0;
  if (has_zp) {
    TORCH_CHECK(b_qzeros.dim() == 3 && b_qzeros.scalar_type() == torch::kInt32 &&
                    b_qzeros.size(0) == b_q_weight.size(0) &&
                    b_qzeros.size(1) == groups &&
                    b_qzeros.size(2) * 8 == size_n,
                "qzeros shape mismatch");
  }
  TORCH_CHECK(sorted_token_ids.dim() == 1 &&
                  sorted_token_ids.size(0) % block_size_m == 0,
              "sorted_token_ids shape");
  const int num_token_blocks = (int)(sorted_token_ids.size(0) / block_size_m);

  static bool logged_moe = false;
  if (!logged_moe && getenv("W4A8_LOG") != nullptr) {
    logged_moe = true;
    fprintf(stderr, "[w4a8-moe] pid=%d first call size_m=%d K=%d N=%d groups=%d block_m=%lld topk=%lld out_topk=%lld\n",
            (int)getpid(), size_m, size_k, size_n, groups,
            (long long)block_size_m, (long long)top_k, (long long)output_topk);
  }
  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto opts = a.options();
  auto aq = torch::empty({(int64_t)size_m * size_k}, opts.dtype(torch::kChar));
  auto ascale = torch::empty({(int64_t)size_m * groups}, opts.dtype(torch::kFloat32));
  auto asum = torch::empty({(int64_t)size_m * groups}, opts.dtype(torch::kInt32));

  const int total_mg = size_m * groups;
  vllm::w4a8_moe_gfx906::moe_quantize_act_kernel<<<(total_mg + 3) / 4, 256, 0,
                                                  stream>>>(
      (const half*)a.data_ptr(), (int8_t*)aq.data_ptr(),
      (float*)ascale.data_ptr(), (int32_t*)asum.data_ptr(), size_k, 128,
      groups, total_mg);

  const int ew_stride = (int)(b_q_weight.size(1) * b_q_weight.size(2));
  const int es_stride = (int)(b_scales.size(1) * b_scales.size(2));
  const int ez_stride =
      has_zp ? (int)(b_qzeros.size(1) * b_qzeros.size(2)) : 0;
  dim3 grid(num_token_blocks, size_n / 512);
  vllm::w4a8_moe_gfx906::w4a8_moe_prefill_kernel<8, 2><<<grid, 256, 0, stream>>>(
      (const int8_t*)aq.data_ptr(), (const float*)ascale.data_ptr(),
      (const int32_t*)asum.data_ptr(),
      (const uint32_t*)b_q_weight.data_ptr<int32_t>(),
      (const half*)b_scales.data_ptr(),
      has_zp ? (const uint32_t*)b_qzeros.data_ptr<int32_t>() : nullptr,
      topk_weights.numel() > 0 ? topk_weights.data_ptr<float>() : nullptr,
      sorted_token_ids.data_ptr<int32_t>(), expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(), (half*)c.data_ptr(), size_m,
      size_n, size_k, groups, (int)top_k, ew_stride, es_stride, ez_stride,
      mul_topk_weight, (int)output_topk, (int)zero_offset);
}
