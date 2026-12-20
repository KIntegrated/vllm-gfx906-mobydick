// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Ported from DodoidOfficial/project-906 (Apache-2.0),
// https://github.com/DodoidOfficial/project-906
//
// Stage-2 native gfx906 (MI50/MI60, wave64, no MFMA) MXFP4 MoE HIP kernels
// for Mistral Large 5 / NemoChonk-Nano-95B-A7B-Preview.
//
// Format (OCP MXFP4, non-gated MoE):
//   w1:   [E, N, K/2]   uint8 (low nibble = elem 2*j, high nibble = elem 2*j+1)
//   w1_s: [E, N, K/32]  uint8 (E8M0 exponent, biased by 127)
//   w2:   [E, K, N/2]   uint8
//   w2_s: [E, K, N/32]  uint8
//   activation: clamped_relu2(x) = relu(clamp_scale * tanh(x / clamp_scale))^2
//
// Two paths:
//   1. mxfp4_moe_decode_gfx906 (W4A16, low-M direct-topk):
//        - Kernel 1: W1 + clamped_relu2 -> inter [M, top_k, N] (FP16)
//        - Kernel 2: W2 + router weight * reduce -> out [M, K] (FP16)
//        256-entry half2 LDS LUT + __ockl_fdot2 (v_dot2_f32_f16).
//        No moe_align_block_size, no zero memset, HIP-graph capture safe.
//
//   2. mxfp4_moe_prefill_w4a8_gfx906 (W4A8, grouped BM=8, v_dot4_i32_i8):
//        - Quantize activations per block of 32 to int8 [-127, 127],
//          baking 0.5f into ascale to cancel the exact 2x E2M1 -> int8 LUT
//          (2 * E2M1 in [-12, 12], zero quantization error on weights!).
//        - Grouped BM=8 kernel loads each packed weight block ONCE for 8
//          tokens and uses gfx906_dot4_i8_ilp4_acc.

#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPGuard.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

#include <cmath>
#include <cstdint>

#include "gfx906_dot4.h"

namespace vllm {
namespace mxfp4_moe_gfx906 {

namespace {

// Exact OCP FP4 E2M1 decode for a 4-bit code in [0..15].
__device__ __forceinline__ float e2m1_decode_f32(uint32_t code) {
  static constexpr float kTable[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
      -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
  };
  return kTable[code & 0xFu];
}

// Exact 2 * E2M1 signed int8 representation in [-12, 12].
__device__ __forceinline__ int8_t e2m1_x2_i8(uint32_t code) {
  static constexpr int8_t kTable[16] = {
      0, 1, 2, 3, 4, 6, 8, 12,
      0, -1, -2, -3, -4, -6, -8, -12,
  };
  return kTable[code & 0xFu];
}

// OCP E8M0 unsigned byte exponent -> exact FP32 power of two.
__device__ __forceinline__ float decode_e8m0(uint8_t e) {
  if (e == 0) {
    return 5.877471754111438e-39f;  // 2^-127
  }
  return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale) {
  float c = clamp_scale * tanhf(x * (1.0f / clamp_scale));
  return c > 0.0f ? c * c : 0.0f;
}

// 256-entry LUT mapping packed byte (lo=elem 2j, hi=elem 2j+1) -> half2.
// Caller must invoke with 256 threads.
__device__ __forceinline__ void init_lut256_h2(__shared__ half2* lut) {
  uint32_t b = threadIdx.x;
  half lo = __float2half_rn(e2m1_decode_f32(b & 0xFu));
  half hi = __float2half_rn(e2m1_decode_f32(b >> 4));
  lut[b] = __halves2half2(lo, hi);
}

// 256-entry LUT mapping packed byte (lo, hi) -> two packed int8 (2*E2M1).
// Little-endian: bits 0..7 = lo, bits 8..15 = hi.
__device__ __forceinline__ void init_lut256_i8x2(__shared__ uint16_t* lut) {
  uint32_t b = threadIdx.x;
  uint16_t lo = static_cast<uint8_t>(e2m1_x2_i8(b & 0xFu));
  uint16_t hi = static_cast<uint8_t>(e2m1_x2_i8(b >> 4));
  lut[b] = static_cast<uint16_t>(lo | (hi << 8));
}

// Dot 32 elements (16 packed MXFP4 bytes) against 16 half2 activations.
__device__ __forceinline__ float dot_blk32_mxfp4_h2(
    const uint4 wpack, const half2* __restrict__ a_h2,
    const __shared__ half2* lut256) {
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wpack);
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 av = *reinterpret_cast<const uint4*>(a_h2 + i * 4);
    const half2* ah = reinterpret_cast<const half2*>(&av);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      half2 w = lut256[wb[i * 4 + j]];
      acc = __ockl_fdot2(w, ah[j], acc, true);
    }
  }
  return acc;
}

// ---------------------------------------------------------------------------
// Path 1: Decode / Low-M Direct-TopK W4A16
// ---------------------------------------------------------------------------

// Block: 256 threads = 32 output rows x 8 K-lanes.
// Grid:  (cdiv(N, 32), top_k, M).
// Dynamic LDS: 256 * sizeof(half2) + K * sizeof(half).
__global__ __launch_bounds__(256) void mxfp4_moe_w1_act_w4a16_kernel(
    const half* __restrict__ x,
    const uint8_t* __restrict__ w1,
    const uint8_t* __restrict__ w1_s,
    const int32_t* __restrict__ topk_ids,
    half* __restrict__ inter,
    int E, int K, int N, int top_k, float clamp_scale) {
  extern __shared__ char smem_raw[];
  half2* lut256 = reinterpret_cast<half2*>(smem_raw);
  half* x_lds = reinterpret_cast<half*>(lut256 + 256);

  const int tid = threadIdx.x;
  const int sublane = tid & 7;
  const int row_in_cta = tid >> 3;
  const int n = static_cast<int>(blockIdx.x) * 32 + row_in_cta;
  const int slot = static_cast<int>(blockIdx.y);
  const int m = static_cast<int>(blockIdx.z);
  const int e = topk_ids[m * top_k + slot];

  if (e < 0 || e >= E) {
    if (sublane == 0 && n < N) {
      inter[(static_cast<int64_t>(m) * top_k + slot) * N + n] =
          __float2half_rn(0.0f);
    }
    return;
  }

  init_lut256_h2(lut256);

  // Cooperatively load x[m, 0..K-1] into LDS (uint4 = 8 halves).
  const int k_vec = K >> 3;
  const uint4* x_row_v = reinterpret_cast<const uint4*>(
      x + static_cast<int64_t>(m) * K);
  uint4* x_lds_v = reinterpret_cast<uint4*>(x_lds);
  for (int i = tid; i < k_vec; i += 256) {
    x_lds_v[i] = x_row_v[i];
  }
  __syncthreads();

  float row_acc = 0.0f;
  if (n < N) {
    const int k_blocks = K >> 5;  // K / 32
    const int64_t w_row_off =
        (static_cast<int64_t>(e) * N + n) * (K >> 1);
    const int64_t s_row_off =
        (static_cast<int64_t>(e) * N + n) * k_blocks;
    const uint4* w_row = reinterpret_cast<const uint4*>(w1 + w_row_off);
    const uint8_t* s_row = w1_s + s_row_off;
    const half2* x_lds_h2 = reinterpret_cast<const half2*>(x_lds);

    for (int b = sublane; b < k_blocks; b += 8) {
      uint4 wpack = w_row[b];
      uint8_t es = s_row[b];
      float blk_acc = dot_blk32_mxfp4_h2(wpack, x_lds_h2 + (b << 4), lut256);
      row_acc += blk_acc * decode_e8m0(es);
    }
  }

  // 8-lane butterfly reduction within the wave.
  row_acc += __shfl_xor(row_acc, 4);
  row_acc += __shfl_xor(row_acc, 2);
  row_acc += __shfl_xor(row_acc, 1);

  if (sublane == 0 && n < N) {
    float act = clamped_relu2_f32(row_acc, clamp_scale);
    inter[(static_cast<int64_t>(m) * top_k + slot) * N + n] =
        __float2half_rn(act);
  }
}

// Block: 256 threads = 4 waves (1 output row k per wave).
// Grid:  (cdiv(K, 4), M).
// Static LDS: lut256 (1 KiB).
__global__ __launch_bounds__(256) void mxfp4_moe_w2_reduce_w4a16_kernel(
    const half* __restrict__ inter,
    const uint8_t* __restrict__ w2,
    const uint8_t* __restrict__ w2_s,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    half* __restrict__ out,
    int E, int K, int N, int top_k) {
  __shared__ half2 lut256[256];
  init_lut256_h2(lut256);
  __syncthreads();

  const int tid = threadIdx.x;
  const int wave = tid >> 6;
  const int lane = tid & 63;
  const int k = static_cast<int>(blockIdx.x) * 4 + wave;
  const int m = static_cast<int>(blockIdx.y);
  if (k >= K) return;

  const int n_blocks = N >> 5;  // N / 32
  const int total_work = top_k * n_blocks;
  const int32_t* ids_m = topk_ids + static_cast<int64_t>(m) * top_k;
  const float* tw_m = topk_weights + static_cast<int64_t>(m) * top_k;
  const half* inter_m = inter + static_cast<int64_t>(m) * top_k * N;

  float acc = 0.0f;
  for (int idx = lane; idx < total_work; idx += 64) {
    const int slot = idx / n_blocks;
    const int b = idx - slot * n_blocks;
    const int e = ids_m[slot];
    if (e < 0 || e >= E) continue;

    const int64_t w_off =
        (static_cast<int64_t>(e) * K + k) * (N >> 1) + (b << 4);
    const int64_t s_off =
        (static_cast<int64_t>(e) * K + k) * n_blocks + b;
    const uint4 wpack = *reinterpret_cast<const uint4*>(w2 + w_off);
    const uint8_t es = w2_s[s_off];
    const half2* a_h2 = reinterpret_cast<const half2*>(
        inter_m + static_cast<int64_t>(slot) * N + (b << 5));

    float blk_acc = dot_blk32_mxfp4_h2(wpack, a_h2, lut256);
    acc += blk_acc * (decode_e8m0(es) * tw_m[slot]);
  }

  // Wave64 reduction.
  acc += __shfl_xor(acc, 32);
  acc += __shfl_xor(acc, 16);
  acc += __shfl_xor(acc, 8);
  acc += __shfl_xor(acc, 4);
  acc += __shfl_xor(acc, 2);
  acc += __shfl_xor(acc, 1);

  if (lane == 0) {
    out[static_cast<int64_t>(m) * K + k] = __float2half_rn(acc);
  }
}

// ---------------------------------------------------------------------------
// Path 2: Prefill / Large-M Grouped W4A8 (BM=8, v_dot4_i32_i8)
// ---------------------------------------------------------------------------

// Block: 256 threads = 8 blocks of 32 elements.
// Quantizes x [rows, K] FP16 -> aq [rows, K] int8, ascale [rows, K/32] fp32.
// Bakes 0.5f into ascale to cancel the exact 2x E2M1 integer LUT scale.
__global__ __launch_bounds__(256) void mxfp4_quantize_act_i8_blk32_kernel(
    const half* __restrict__ x,
    int8_t* __restrict__ aq,
    float* __restrict__ ascale,
    int total_blocks) {
  const int tid = threadIdx.x;
  const int grp = tid >> 5;
  const int lane32 = tid & 31;
  const int blk = static_cast<int>(blockIdx.x) * 8 + grp;
  if (blk >= total_blocks) return;

  const int64_t offset = (static_cast<int64_t>(blk) << 5) + lane32;
  float v = __half2float(x[offset]);
  float amax = fabsf(v);
  amax = fmaxf(amax, __shfl_xor(amax, 16));
  amax = fmaxf(amax, __shfl_xor(amax, 8));
  amax = fmaxf(amax, __shfl_xor(amax, 4));
  amax = fmaxf(amax, __shfl_xor(amax, 2));
  amax = fmaxf(amax, __shfl_xor(amax, 1));

  float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q = static_cast<int>(rintf(v * inv));
  q = q > 127 ? 127 : (q < -127 ? -127 : q);
  aq[offset] = static_cast<int8_t>(q);
  if (lane32 == 0) {
    // 0.5f cancels the 2x factor in e2m1_x2_i8.
    ascale[blk] = amax * (0.5f / 127.0f);
  }
}

// Grouped BM=8 W4A8 GEMM for both W1 (IS_W1=true) and W2 (IS_W1=false).
// Block: 256 threads = 32 output rows x 8 K-lanes.
// Grid:  (num_token_blocks, cdiv(N_out, 32)).
template <bool IS_W1>
__global__ __launch_bounds__(256) void mxfp4_moe_grouped_w4a8_kernel(
    const int8_t* __restrict__ aq,
    const float* __restrict__ ascale,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ w_s,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_token_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_tokens_post_padded,
    half* __restrict__ inter_out,
    float* __restrict__ out_f32,
    int E, int K_in, int N_out, int M_tokens, int top_k,
    float clamp_scale) {
  constexpr int BM = 8;
  const int token_block = static_cast<int>(blockIdx.x);
  if (token_block * BM >= num_tokens_post_padded[0]) return;

  const int e = expert_ids[token_block];
  if (e < 0 || e >= E) return;

  __shared__ uint16_t lut_i8x2[256];
  __shared__ int32_t tok_s[BM];
  __shared__ float tw_s[BM];
  // 8 tokens x 8 blk32 super-blocks x 8 int32 words (= 32 int8 elems)
  __shared__ int32_t aq_s[BM][64];
  __shared__ float ascale_s[BM][8];

  const int tid = threadIdx.x;
  const int row_in_cta = tid >> 3;
  const int sublane = tid & 7;
  const int n = static_cast<int>(blockIdx.y) * 32 + row_in_cta;
  const int max_slots = M_tokens * top_k;

  init_lut256_i8x2(lut_i8x2);
  if (tid < BM) {
    int32_t slot_idx = sorted_token_ids[token_block * BM + tid];
    tok_s[tid] = slot_idx;
    if (!IS_W1) {
      tw_s[tid] = (slot_idx >= 0 && slot_idx < max_slots)
                      ? topk_weights[slot_idx]
                      : 0.0f;
    }
  }
  __syncthreads();

  const int k_blocks = K_in >> 5;  // K_in / 32
  const uint4* w_row = nullptr;
  const uint8_t* s_row = nullptr;
  if (n < N_out) {
    w_row = reinterpret_cast<const uint4*>(
        w + (static_cast<int64_t>(e) * N_out + n) * (K_in >> 1));
    s_row = w_s + (static_cast<int64_t>(e) * N_out + n) * k_blocks;
  }

  float acc[BM];
#pragma unroll
  for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

  const int32_t* aq_i32 = reinterpret_cast<const int32_t*>(aq);
  const int k_words = K_in >> 2;  // int32 words per row

  for (int bg = 0; bg < k_blocks; bg += 8) {
    // Cooperatively load aq_s[8][64] (512 words / 256 threads = 2 words each)
    for (int i = tid; i < BM * 64; i += 256) {
      int m = i >> 6;
      int local_w = i & 63;
      int local_b = local_w >> 3;
      int b = bg + local_b;
      int32_t slot_idx = tok_s[m];
      int32_t val = 0;
      if (b < k_blocks && slot_idx >= 0 && slot_idx < max_slots) {
        int src_row = IS_W1 ? (slot_idx / top_k) : slot_idx;
        val = aq_i32[static_cast<int64_t>(src_row) * k_words +
                     (bg << 3) + local_w];
      }
      aq_s[m][local_w] = val;
    }
    if (tid < BM * 8) {
      int m = tid >> 3;
      int local_b = tid & 7;
      int b = bg + local_b;
      int32_t slot_idx = tok_s[m];
      float sc = 0.0f;
      if (b < k_blocks && slot_idx >= 0 && slot_idx < max_slots) {
        int src_row = IS_W1 ? (slot_idx / top_k) : slot_idx;
        sc = ascale[static_cast<int64_t>(src_row) * k_blocks + b];
      }
      ascale_s[m][local_b] = sc;
    }
    __syncthreads();

    const int b = bg + sublane;
    if (n < N_out && b < k_blocks) {
      // Load one 16-byte MXFP4 block (32 weights) and reuse across all 8 tokens.
      uint4 wpack = w_row[b];
      uint8_t es = s_row[b];
      float ws = decode_e8m0(es);
      const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wpack);

      int32_t wi[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        uint32_t lo = lut_i8x2[wb[j * 2]];
        uint32_t hi = lut_i8x2[wb[j * 2 + 1]];
        wi[j] = static_cast<int32_t>(lo | (hi << 16));
      }

      int32_t d[BM] = {0, 0, 0, 0, 0, 0, 0, 0};
      const int a_base = sublane << 3;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int32_t wj = wi[j];
        gfx906_dot4_i8_ilp4_acc(
            wj, aq_s[0][a_base + j],
            wj, aq_s[1][a_base + j],
            wj, aq_s[2][a_base + j],
            wj, aq_s[3][a_base + j],
            d[0], d[1], d[2], d[3]);
        gfx906_dot4_i8_ilp4_acc(
            wj, aq_s[4][a_base + j],
            wj, aq_s[5][a_base + j],
            wj, aq_s[6][a_base + j],
            wj, aq_s[7][a_base + j],
            d[4], d[5], d[6], d[7]);
      }

#pragma unroll
      for (int m = 0; m < BM; ++m) {
        acc[m] += static_cast<float>(d[m]) * (ws * ascale_s[m][sublane]);
      }
    }
    __syncthreads();
  }

  // 8-lane butterfly reduction for each of the 8 token slots.
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    acc[m] += __shfl_xor(acc[m], 4);
    acc[m] += __shfl_xor(acc[m], 2);
    acc[m] += __shfl_xor(acc[m], 1);
  }

  if (sublane == 0 && n < N_out) {
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      int32_t slot_idx = tok_s[m];
      if (slot_idx < 0 || slot_idx >= max_slots) continue;
      if (IS_W1) {
        float act = clamped_relu2_f32(acc[m], clamp_scale);
        inter_out[static_cast<int64_t>(slot_idx) * N_out + n] =
            __float2half_rn(act);
      } else {
        int tok_idx = slot_idx / top_k;
        atomicAdd(&out_f32[static_cast<int64_t>(tok_idx) * N_out + n],
                  acc[m] * tw_s[m]);
      }
    }
  }
}

}  // namespace

}  // namespace mxfp4_moe_gfx906
}  // namespace vllm

torch::Tensor mxfp4_moe_decode_gfx906(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w1_s,
    torch::Tensor w2,
    torch::Tensor w2_s,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights,
    double clamp_scale) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 &&
                  x.is_contiguous() && x.dim() == 2,
              "x must be contiguous CUDA float16 [M, K]");
  TORCH_CHECK(w1.is_cuda() && w1.scalar_type() == torch::kUInt8 &&
                  w1.is_contiguous() && w1.dim() == 3,
              "w1 must be contiguous CUDA uint8 [E, N, K/2]");
  TORCH_CHECK(w1_s.is_cuda() && w1_s.scalar_type() == torch::kUInt8 &&
                  w1_s.is_contiguous() && w1_s.dim() == 3,
              "w1_s must be contiguous CUDA uint8 [E, N, K/32]");
  TORCH_CHECK(w2.is_cuda() && w2.scalar_type() == torch::kUInt8 &&
                  w2.is_contiguous() && w2.dim() == 3,
              "w2 must be contiguous CUDA uint8 [E, K, N/2]");
  TORCH_CHECK(w2_s.is_cuda() && w2_s.scalar_type() == torch::kUInt8 &&
                  w2_s.is_contiguous() && w2_s.dim() == 3,
              "w2_s must be contiguous CUDA uint8 [E, K, N/32]");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.scalar_type() == torch::kInt32 &&
                  topk_ids.is_contiguous() && topk_ids.dim() == 2,
              "topk_ids must be contiguous CUDA int32 [M, top_k]");
  TORCH_CHECK(topk_weights.is_cuda() &&
                  topk_weights.scalar_type() == torch::kFloat32 &&
                  topk_weights.is_contiguous() && topk_weights.dim() == 2,
              "topk_weights must be contiguous CUDA float32 [M, top_k]");

  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w1.size(0));
  const int N = static_cast<int>(w1.size(1));
  const int top_k = static_cast<int>(topk_ids.size(1));

  TORCH_CHECK(K % 32 == 0 && N % 32 == 0, "K and N must be multiples of 32");
  TORCH_CHECK(w1.size(2) == K / 2 && w1_s.size(2) == K / 32,
              "w1/w1_s shape mismatch");
  TORCH_CHECK(w2.size(0) == E && w2.size(1) == K && w2.size(2) == N / 2 &&
                  w2_s.size(2) == N / 32,
              "w2/w2_s shape mismatch");

  auto out = torch::empty({M, K}, x.options());
  if (M == 0) return out;

  auto inter = torch::empty({M, top_k, N}, x.options());

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  hipStream_t stream = at::hip::getCurrentHIPStream();

  const size_t lds_w1 =
      256 * sizeof(half2) + static_cast<size_t>(K) * sizeof(half);
  dim3 grid_w1((N + 31) / 32, top_k, M);
  hipLaunchKernelGGL(
      vllm::mxfp4_moe_gfx906::mxfp4_moe_w1_act_w4a16_kernel,
      grid_w1, dim3(256), lds_w1, stream,
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      w1.data_ptr<uint8_t>(), w1_s.data_ptr<uint8_t>(),
      topk_ids.data_ptr<int32_t>(),
      reinterpret_cast<half*>(inter.data_ptr<at::Half>()),
      E, K, N, top_k, static_cast<float>(clamp_scale));

  dim3 grid_w2((K + 3) / 4, M);
  hipLaunchKernelGGL(
      vllm::mxfp4_moe_gfx906::mxfp4_moe_w2_reduce_w4a16_kernel,
      grid_w2, dim3(256), 0, stream,
      reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
      w2.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(),
      topk_ids.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<half*>(out.data_ptr<at::Half>()),
      E, K, N, top_k);

  return out;
}

torch::Tensor mxfp4_moe_prefill_w4a8_gfx906(
    torch::Tensor x,
    torch::Tensor w1,
    torch::Tensor w1_s,
    torch::Tensor w2,
    torch::Tensor w2_s,
    torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded,
    int64_t top_k_i64,
    int64_t block_size_m,
    double clamp_scale) {
  TORCH_CHECK(block_size_m == 8,
              "mxfp4_moe_prefill_w4a8_gfx906 requires block_size_m == 8");
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == torch::kFloat16 &&
                  x.is_contiguous() && x.dim() == 2,
              "x must be contiguous CUDA float16 [M, K]");
  TORCH_CHECK(w1.is_cuda() && w1.scalar_type() == torch::kUInt8 &&
                  w1.is_contiguous() && w1.dim() == 3,
              "w1 must be contiguous CUDA uint8 [E, N, K/2]");
  TORCH_CHECK(w1_s.is_cuda() && w1_s.scalar_type() == torch::kUInt8 &&
                  w1_s.is_contiguous() && w1_s.dim() == 3,
              "w1_s must be contiguous CUDA uint8 [E, N, K/32]");
  TORCH_CHECK(w2.is_cuda() && w2.scalar_type() == torch::kUInt8 &&
                  w2.is_contiguous() && w2.dim() == 3,
              "w2 must be contiguous CUDA uint8 [E, K, N/2]");
  TORCH_CHECK(w2_s.is_cuda() && w2_s.scalar_type() == torch::kUInt8 &&
                  w2_s.is_contiguous() && w2_s.dim() == 3,
              "w2_s must be contiguous CUDA uint8 [E, K, N/32]");
  TORCH_CHECK(topk_weights.is_cuda() &&
                  topk_weights.scalar_type() == torch::kFloat32 &&
                  topk_weights.is_contiguous(),
              "topk_weights must be contiguous CUDA float32");
  TORCH_CHECK(sorted_token_ids.is_cuda() &&
                  sorted_token_ids.scalar_type() == torch::kInt32 &&
                  sorted_token_ids.is_contiguous(),
              "sorted_token_ids must be contiguous CUDA int32");
  TORCH_CHECK(expert_ids.is_cuda() &&
                  expert_ids.scalar_type() == torch::kInt32 &&
                  expert_ids.is_contiguous(),
              "expert_ids must be contiguous CUDA int32");
  TORCH_CHECK(num_tokens_post_padded.is_cuda() &&
                  num_tokens_post_padded.scalar_type() == torch::kInt32 &&
                  num_tokens_post_padded.is_contiguous(),
              "num_tokens_post_padded must be contiguous CUDA int32");

  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int E = static_cast<int>(w1.size(0));
  const int N = static_cast<int>(w1.size(1));
  const int top_k = static_cast<int>(top_k_i64);
  const int num_blocks = static_cast<int>(expert_ids.size(0));

  TORCH_CHECK(K % 32 == 0 && N % 32 == 0, "K and N must be multiples of 32");

  if (M == 0 || num_blocks == 0) {
    return torch::zeros({M, K}, x.options());
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  hipStream_t stream = at::hip::getCurrentHIPStream();

  // 1. Quantize x [M, K] -> int8 per block of 32.
  auto aq1 = torch::empty({M, K}, x.options().dtype(torch::kInt8));
  auto as1 = torch::empty({M, K / 32}, x.options().dtype(torch::kFloat32));
  int total_blk1 = M * (K / 32);
  hipLaunchKernelGGL(
      vllm::mxfp4_moe_gfx906::mxfp4_quantize_act_i8_blk32_kernel,
      dim3((total_blk1 + 7) / 8), dim3(256), 0, stream,
      reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
      aq1.data_ptr<int8_t>(), as1.data_ptr<float>(), total_blk1);

  // 2. W1 grouped W4A8 + clamped_relu2 -> inter [M * top_k, N] FP16.
  auto inter = torch::empty({M * top_k, N}, x.options());
  dim3 grid_w1(num_blocks, (N + 31) / 32);
  hipLaunchKernelGGL(
      (vllm::mxfp4_moe_gfx906::mxfp4_moe_grouped_w4a8_kernel<true>),
      grid_w1, dim3(256), 0, stream,
      aq1.data_ptr<int8_t>(), as1.data_ptr<float>(),
      w1.data_ptr<uint8_t>(), w1_s.data_ptr<uint8_t>(),
      topk_weights.data_ptr<float>(),
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(),
      reinterpret_cast<half*>(inter.data_ptr<at::Half>()),
      nullptr,
      E, K, N, M, top_k, static_cast<float>(clamp_scale));

  // 3. Quantize inter [M * top_k, N] -> int8 per block of 32.
  auto aq2 = torch::empty({M * top_k, N}, x.options().dtype(torch::kInt8));
  auto as2 =
      torch::empty({M * top_k, N / 32}, x.options().dtype(torch::kFloat32));
  int total_blk2 = M * top_k * (N / 32);
  hipLaunchKernelGGL(
      vllm::mxfp4_moe_gfx906::mxfp4_quantize_act_i8_blk32_kernel,
      dim3((total_blk2 + 7) / 8), dim3(256), 0, stream,
      reinterpret_cast<const half*>(inter.data_ptr<at::Half>()),
      aq2.data_ptr<int8_t>(), as2.data_ptr<float>(), total_blk2);

  // 4. W2 grouped W4A8 + router weight * atomicAdd -> out_f32 [M, K].
  auto out_f32 = torch::zeros({M, K}, x.options().dtype(torch::kFloat32));
  dim3 grid_w2(num_blocks, (K + 31) / 32);
  hipLaunchKernelGGL(
      (vllm::mxfp4_moe_gfx906::mxfp4_moe_grouped_w4a8_kernel<false>),
      grid_w2, dim3(256), 0, stream,
      aq2.data_ptr<int8_t>(), as2.data_ptr<float>(),
      w2.data_ptr<uint8_t>(), w2_s.data_ptr<uint8_t>(),
      topk_weights.data_ptr<float>(),
      sorted_token_ids.data_ptr<int32_t>(),
      expert_ids.data_ptr<int32_t>(),
      num_tokens_post_padded.data_ptr<int32_t>(),
      nullptr,
      out_f32.data_ptr<float>(),
      E, N, K, M, top_k, static_cast<float>(clamp_scale));

  return out_f32.to(x.scalar_type());
}
