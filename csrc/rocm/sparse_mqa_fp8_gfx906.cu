// SPDX-License-Identifier: MIT
// Ported from DodoidOfficial/project-906 (MIT),
// https://github.com/DodoidOfficial/project-906
//
// Native gfx906 (MI50 / wave64) FP8 sparse MQA decode kernel for
// Mistral Large 5 / NemoChonk 256-dim fp8_ds_mla KV cache (528-byte rows).
//
// Row layout (528 bytes):
//   [0..127]   K0 (128 x OCP e4m3fn)
//   [128..255] K1 (128 x OCP e4m3fn)
//   [256..383] V0 (128 x OCP e4m3fn)
//   [384..511] V1 (128 x OCP e4m3fn)
//   [512..515] sk0 (float32, scale for K0)
//   [516..519] sk1 (float32, scale for K1)
//   [520..523] sv0 (float32, scale for V0)
//   [524..527] sv1 (float32, scale for V1)
//
// Output contract (matches sparse_mqa_triton.py & MLADCPManager):
//   Valid row: max_logits = e_max_log2 * ln(2),
//              lse        = (e_max_log2 + log2(e_sum)) * ln(2)
//   Empty row: out = 0, max_logits = -INFINITY, lse = +INFINITY
//
// All launches are plain stream launches with dynamic on-device split
// partitioning (no host sync, no cooperative launch): fully HIP-graph safe.

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <tuple>

namespace {

constexpr int kHeadDim = 256;
constexpr int kRowBytes = 528;
constexpr int kWaveSize = 64;
constexpr int kNumWaves = 4;
constexpr int kThreads = kWaveSize * kNumWaves;  // 256
constexpr int kMaxSplits = 16;
constexpr float kLog2E = 1.4426950408889634074f;
constexpr float kLogE2 = 0.69314718055994530942f;

// OCP E4M3FN byte -> IEEE FP16 bit pattern (bit-exact for all 256 values).
__device__ __forceinline__ uint16_t e4m3fn_to_fp16_bits(uint8_t x) {
  const uint32_t s = (x >> 7) & 1u;
  const uint32_t e = (x >> 3) & 15u;
  const uint32_t m = x & 7u;
  if (e == 15u && m == 7u) {
    return static_cast<uint16_t>((s << 15) | 0x7e00u);  // signed qNaN
  }
  if (e == 0u) {
    if (m == 0u) {
      return static_cast<uint16_t>(s << 15);  // +/- 0
    }
    // Subnormal: (-1)^s * m * 2^-9, exact in FP16.
    const float val = (s ? -1.0f : 1.0f) * static_cast<float>(m) * (1.0f / 512.0f);
    return __half_as_ushort(__float2half_rn(val));
  }
  return static_cast<uint16_t>((s << 15) | ((e + 8u) << 10) | (m << 7));
}

__device__ __forceinline__ uint32_t pack_f16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float f16x2_dot2(uint32_t a, uint32_t b, float acc) {
#if defined(__gfx906__)
  float r;
  asm("v_dot2_f32_f16 %0, %1, %2, %3"
      : "=v"(r)
      : "v"(a), "v"(b), "v"(acc));
  return r;
#else
  const half2 ha = *reinterpret_cast<const half2*>(&a);
  const half2 hb = *reinterpret_cast<const half2*>(&b);
  const float2 fa = __half22float2(ha);
  const float2 fb = __half22float2(hb);
  return acc + fa.x * fb.x + fa.y * fb.y;
#endif
}

__device__ __forceinline__ float wave_sum64(float x) {
  x += __shfl_xor(x, 32, 64);
  x += __shfl_xor(x, 16, 64);
  x += __shfl_xor(x, 8, 64);
  x += __shfl_xor(x, 4, 64);
  x += __shfl_xor(x, 2, 64);
  x += __shfl_xor(x, 1, 64);
  return x;
}

template <int HG, bool SINGLE_SPLIT>
__global__ __launch_bounds__(kThreads) void sparse_mqa_fp8_decode_kernel(
    const uint16_t* __restrict__ q,          // [s_q, h_q, 256] fp16 bits
    const uint8_t* __restrict__ kv,          // [seq_kv, 1, 528] uint8
    const int32_t* __restrict__ indices,     // [s_q, 1, index_topk] int32
    const int32_t* __restrict__ topk_len,    // [s_q] int32 or nullptr
    uint16_t* __restrict__ out,              // [s_q, h_q, 256] fp16 bits (SINGLE_SPLIT)
    float* __restrict__ max_logits_out,      // [s_q, h_q] fp32 (SINGLE_SPLIT)
    float* __restrict__ lse_out,             // [s_q, h_q] fp32 (SINGLE_SPLIT)
    float* __restrict__ tmp_out,             // [s_q, h_q, num_splits, 256] fp32 (!SINGLE_SPLIT)
    float* __restrict__ tmp_max,             // [s_q, h_q, num_splits] fp32 (!SINGLE_SPLIT)
    float* __restrict__ tmp_sum,             // [s_q, h_q, num_splits] fp32 (!SINGLE_SPLIT)
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t kv_stride_s,
    int64_t idx_stride_s,
    int64_t out_stride_s,
    int64_t out_stride_h,
    int64_t seq_kv,
    int32_t h_q,
    int32_t index_topk,
    int32_t num_splits,
    float sm_scale_log2) {
  __shared__ uint16_t s_lut[256];
  __shared__ float s_wmax[kNumWaves];
  __shared__ float s_wsum[kNumWaves];
  __shared__ float s_wacc[kNumWaves][kWaveSize][4];

  const uint32_t tid = threadIdx.x;
  const uint32_t w = tid >> 6;    // 0..3
  const uint32_t tl = tid & 63;   // 0..63
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h_base = static_cast<int32_t>(blockIdx.y) * HG;
  const int32_t split_idx = SINGLE_SPLIT ? 0 : static_cast<int32_t>(blockIdx.z);

  // Populate 256-entry E4M3FN -> FP16 LUT (1 entry per thread).
  s_lut[tid] = e4m3fn_to_fp16_bits(static_cast<uint8_t>(tid));
  __syncthreads();

  int32_t loop_end = index_topk;
  if (topk_len != nullptr) {
    const int32_t tl_val = topk_len[t];
    loop_end = tl_val < 0 ? 0 : (tl_val < index_topk ? tl_val : index_topk);
  }

  int32_t split_start = 0;
  int32_t split_end = loop_end;
  if (!SINGLE_SPLIT) {
    const int32_t chunk = (loop_end + num_splits - 1) / num_splits;
    split_start = split_idx * chunk;
    split_end = split_start + chunk;
    if (split_end > loop_end) {
      split_end = loop_end;
    }
  }

  // Empty split / empty query early exit (HIP-graph safe).
  if (loop_end <= 0 || split_start >= loop_end) {
    if (w == 0) {
      #pragma unroll
      for (int h = 0; h < HG; ++h) {
        const int32_t h_idx = h_base + h;
        if (h_idx < h_q) {
          if constexpr (SINGLE_SPLIT) {
            uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                              static_cast<int64_t>(h_idx) * out_stride_h +
                              tl * 4;
            *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
            if (tl == 0) {
              const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
              max_logits_out[oh] = -INFINITY;
              lse_out[oh] = INFINITY;
            }
          } else {
            if (tl == 0) {
              const int64_t s_off =
                  (static_cast<int64_t>(t) * h_q + h_idx) * num_splits + split_idx;
              tmp_max[s_off] = -INFINITY;
              tmp_sum[s_off] = 0.0f;
            }
          }
        }
      }
    }
    return;
  }

  // Load query elements for this lane: tl*4 .. tl*4+3 (2 x half2).
  uint32_t q_u0[HG];
  uint32_t q_u1[HG];
  #pragma unroll
  for (int h = 0; h < HG; ++h) {
    const int32_t h_idx = h_base + h;
    if (h_idx < h_q) {
      const uint32_t* qp = reinterpret_cast<const uint32_t*>(
          q + static_cast<int64_t>(t) * q_stride_s +
          static_cast<int64_t>(h_idx) * q_stride_h + tl * 4);
      q_u0[h] = qp[0];
      q_u1[h] = qp[1];
    } else {
      q_u0[h] = 0u;
      q_u1[h] = 0u;
    }
  }

  float m_max[HG];
  float l_sum[HG];
  float acc[HG][4];
  #pragma unroll
  for (int h = 0; h < HG; ++h) {
    m_max[h] = -INFINITY;
    l_sum[h] = 0.0f;
    acc[h][0] = 0.0f;
    acc[h][1] = 0.0f;
    acc[h][2] = 0.0f;
    acc[h][3] = 0.0f;
  }

  const uint32_t half_id = tl >> 5;  // 0 for lanes 0..31, 1 for lanes 32..63
  const int64_t kv_k_off = static_cast<int64_t>(tl) * 4;
  const int64_t kv_v_off = 256 + kv_k_off;
  const int64_t sk_off = 512 + static_cast<int64_t>(half_id) * 4;
  const int64_t sv_off = 520 + static_cast<int64_t>(half_id) * 4;
  const int32_t* idx_row = indices + static_cast<int64_t>(t) * idx_stride_s;

  // Main KV loop: zero __syncthreads(), wave-local online softmax.
  for (int32_t pos = split_start + static_cast<int32_t>(w); pos < split_end;
       pos += kNumWaves) {
    const int32_t row_idx = idx_row[pos];
    if (row_idx < 0 || static_cast<int64_t>(row_idx) >= seq_kv) {
      continue;
    }

    const uint8_t* row_ptr = kv + static_cast<int64_t>(row_idx) * kv_stride_s;
    const uint32_t k_packed =
        *reinterpret_cast<const uint32_t*>(row_ptr + kv_k_off);
    const uint32_t v_packed =
        *reinterpret_cast<const uint32_t*>(row_ptr + kv_v_off);
    const float sk = *reinterpret_cast<const float*>(row_ptr + sk_off);
    const float sv = *reinterpret_cast<const float*>(row_ptr + sv_off);

    const uint16_t k0 = s_lut[k_packed & 0xffu];
    const uint16_t k1 = s_lut[(k_packed >> 8) & 0xffu];
    const uint16_t k2 = s_lut[(k_packed >> 16) & 0xffu];
    const uint16_t k3 = s_lut[(k_packed >> 24) & 0xffu];
    const uint32_t k_u0 = pack_f16x2(k0, k1);
    const uint32_t k_u1 = pack_f16x2(k2, k3);

    const float v0 = __half2float(__ushort_as_half(s_lut[v_packed & 0xffu]));
    const float v1 =
        __half2float(__ushort_as_half(s_lut[(v_packed >> 8) & 0xffu]));
    const float v2 =
        __half2float(__ushort_as_half(s_lut[(v_packed >> 16) & 0xffu]));
    const float v3 =
        __half2float(__ushort_as_half(s_lut[(v_packed >> 24) & 0xffu]));

    #pragma unroll
    for (int h = 0; h < HG; ++h) {
      float dot = f16x2_dot2(q_u0[h], k_u0, 0.0f);
      dot = f16x2_dot2(q_u1[h], k_u1, dot);
      const float logit_log2 = wave_sum64(dot * sk) * sm_scale_log2;

      const float new_max = logit_log2 > m_max[h] ? logit_log2 : m_max[h];
      const float alpha = exp2f(m_max[h] - new_max);
      const float p = exp2f(logit_log2 - new_max);
      l_sum[h] = l_sum[h] * alpha + p;
      m_max[h] = new_max;

      const float pv = p * sv;
      acc[h][0] = acc[h][0] * alpha + pv * v0;
      acc[h][1] = acc[h][1] * alpha + pv * v1;
      acc[h][2] = acc[h][2] * alpha + pv * v2;
      acc[h][3] = acc[h][3] * alpha + pv * v3;
    }
  }

  // Cross-wave reduction one head at a time (keeps LDS < 5 KiB).
  #pragma unroll
  for (int h = 0; h < HG; ++h) {
    if (tl == 0) {
      s_wmax[w] = m_max[h];
      s_wsum[w] = l_sum[h];
    }
    s_wacc[w][tl][0] = acc[h][0];
    s_wacc[w][tl][1] = acc[h][1];
    s_wacc[w][tl][2] = acc[h][2];
    s_wacc[w][tl][3] = acc[h][3];
    __syncthreads();

    if (w == 0) {
      const int32_t h_idx = h_base + h;
      if (h_idx < h_q) {
        float gmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < kNumWaves; ++i) {
          gmax = s_wmax[i] > gmax ? s_wmax[i] : gmax;
        }

        if (!isfinite(gmax)) {
          if constexpr (SINGLE_SPLIT) {
            uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                              static_cast<int64_t>(h_idx) * out_stride_h +
                              tl * 4;
            *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
            if (tl == 0) {
              const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
              max_logits_out[oh] = -INFINITY;
              lse_out[oh] = INFINITY;
            }
          } else {
            if (tl == 0) {
              const int64_t s_off =
                  (static_cast<int64_t>(t) * h_q + h_idx) * num_splits + split_idx;
              tmp_max[s_off] = -INFINITY;
              tmp_sum[s_off] = 0.0f;
            }
          }
        } else {
          float w_scale[kNumWaves];
          float gsum = 0.0f;
          #pragma unroll
          for (int i = 0; i < kNumWaves; ++i) {
            const float si = s_wsum[i];
            const float wi = si > 0.0f ? exp2f(s_wmax[i] - gmax) : 0.0f;
            w_scale[i] = wi;
            gsum += wi * si;
          }

          float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
          #pragma unroll
          for (int i = 0; i < kNumWaves; ++i) {
            const float wi = w_scale[i];
            o0 += wi * s_wacc[i][tl][0];
            o1 += wi * s_wacc[i][tl][1];
            o2 += wi * s_wacc[i][tl][2];
            o3 += wi * s_wacc[i][tl][3];
          }

          if constexpr (SINGLE_SPLIT) {
            if (!(gsum > 0.0f)) {
              uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                                static_cast<int64_t>(h_idx) * out_stride_h +
                                tl * 4;
              *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
              if (tl == 0) {
                const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
                max_logits_out[oh] = -INFINITY;
                lse_out[oh] = INFINITY;
              }
            } else {
              const float inv = 1.0f / gsum;
              uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                                static_cast<int64_t>(h_idx) * out_stride_h +
                                tl * 4;
              const uint32_t p0 = pack_f16x2(
                  __half_as_ushort(__float2half_rn(o0 * inv)),
                  __half_as_ushort(__float2half_rn(o1 * inv)));
              const uint32_t p1 = pack_f16x2(
                  __half_as_ushort(__float2half_rn(o2 * inv)),
                  __half_as_ushort(__float2half_rn(o3 * inv)));
              *reinterpret_cast<uint2*>(o_ptr) = make_uint2(p0, p1);
              if (tl == 0) {
                const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
                max_logits_out[oh] = gmax * kLogE2;
                lse_out[oh] = (gmax + log2f(gsum)) * kLogE2;
              }
            }
          } else {
            const int64_t s_off =
                (static_cast<int64_t>(t) * h_q + h_idx) * num_splits + split_idx;
            float* to_ptr = tmp_out + s_off * kHeadDim + tl * 4;
            *reinterpret_cast<float4*>(to_ptr) = make_float4(o0, o1, o2, o3);
            if (tl == 0) {
              tmp_max[s_off] = gmax;
              tmp_sum[s_off] = gsum;
            }
          }
        }
      }
    }
    if constexpr (HG > 1) {
      if (h + 1 < HG) {
        __syncthreads();
      }
    }
  }
}

__global__ __launch_bounds__(kWaveSize) void sparse_mqa_fp8_merge_kernel(
    const float* __restrict__ tmp_out,   // [s_q, h_q, num_splits, 256]
    const float* __restrict__ tmp_max,   // [s_q, h_q, num_splits]
    const float* __restrict__ tmp_sum,   // [s_q, h_q, num_splits]
    uint16_t* __restrict__ out,          // [s_q, h_q, 256] fp16 bits
    float* __restrict__ max_logits_out,  // [s_q, h_q] fp32
    float* __restrict__ lse_out,         // [s_q, h_q] fp32
    int64_t out_stride_s,
    int64_t out_stride_h,
    int32_t h_q,
    int32_t num_splits) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h_idx = static_cast<int32_t>(blockIdx.y);
  const uint32_t tl = threadIdx.x;  // 0..63
  const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
  const int64_t base_s = oh * num_splits;

  float gmax = -INFINITY;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float ms = tmp_max[base_s + s];
    gmax = ms > gmax ? ms : gmax;
  }

  uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                    static_cast<int64_t>(h_idx) * out_stride_h + tl * 4;

  if (!isfinite(gmax)) {
    *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
    if (tl == 0) {
      max_logits_out[oh] = -INFINITY;
      lse_out[oh] = INFINITY;
    }
    return;
  }

  float gsum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (int32_t s = 0; s < num_splits; ++s) {
    const float ss = tmp_sum[base_s + s];
    if (ss > 0.0f) {
      const float ws = exp2f(tmp_max[base_s + s] - gmax);
      gsum += ws * ss;
      const float4 v = *reinterpret_cast<const float4*>(
          tmp_out + (base_s + s) * kHeadDim + tl * 4);
      o0 += ws * v.x;
      o1 += ws * v.y;
      o2 += ws * v.z;
      o3 += ws * v.w;
    }
  }

  if (!(gsum > 0.0f)) {
    *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
    if (tl == 0) {
      max_logits_out[oh] = -INFINITY;
      lse_out[oh] = INFINITY;
    }
    return;
  }

  const float inv = 1.0f / gsum;
  const uint32_t p0 = pack_f16x2(
      __half_as_ushort(__float2half_rn(o0 * inv)),
      __half_as_ushort(__float2half_rn(o1 * inv)));
  const uint32_t p1 = pack_f16x2(
      __half_as_ushort(__float2half_rn(o2 * inv)),
      __half_as_ushort(__float2half_rn(o3 * inv)));
  *reinterpret_cast<uint2*>(o_ptr) = make_uint2(p0, p1);
  if (tl == 0) {
    max_logits_out[oh] = gmax * kLogE2;
    lse_out[oh] = (gmax + log2f(gsum)) * kLogE2;
  }
}

template <int HG>
void launch_decode_dispatch(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& indices,
    const int32_t* topk_len_ptr,
    torch::Tensor& out,
    torch::Tensor& max_logits,
    torch::Tensor& lse,
    int32_t num_splits,
    float sm_scale_log2,
    hipStream_t stream) {
  const int32_t s_q = static_cast<int32_t>(q.size(0));
  const int32_t h_q = static_cast<int32_t>(q.size(1));
  const int32_t index_topk = static_cast<int32_t>(indices.size(2));
  const int32_t num_head_groups = (h_q + HG - 1) / HG;
  const int64_t seq_kv = kv.size(0);

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const uint8_t* kv_ptr = kv.data_ptr<uint8_t>();
  const int32_t* idx_ptr = indices.data_ptr<int32_t>();
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  float* max_ptr = max_logits.data_ptr<float>();
  float* lse_ptr = lse.data_ptr<float>();

  if (num_splits == 1) {
    dim3 grid(s_q, num_head_groups, 1);
    dim3 block(kThreads);
    sparse_mqa_fp8_decode_kernel<HG, true><<<grid, block, 0, stream>>>(
        q_ptr, kv_ptr, idx_ptr, topk_len_ptr,
        out_ptr, max_ptr, lse_ptr,
        nullptr, nullptr, nullptr,
        q.stride(0), q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0), out.stride(1),
        seq_kv, h_q, index_topk, 1, sm_scale_log2);
  } else {
    auto f32_opts = q.options().dtype(torch::kFloat32);
    torch::Tensor tmp_out = torch::empty({s_q, h_q, num_splits, kHeadDim}, f32_opts);
    torch::Tensor tmp_max = torch::empty({s_q, h_q, num_splits}, f32_opts);
    torch::Tensor tmp_sum = torch::empty({s_q, h_q, num_splits}, f32_opts);

    dim3 grid(s_q, num_head_groups, num_splits);
    dim3 block(kThreads);
    sparse_mqa_fp8_decode_kernel<HG, false><<<grid, block, 0, stream>>>(
        q_ptr, kv_ptr, idx_ptr, topk_len_ptr,
        out_ptr, max_ptr, lse_ptr,
        tmp_out.data_ptr<float>(),
        tmp_max.data_ptr<float>(),
        tmp_sum.data_ptr<float>(),
        q.stride(0), q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0), out.stride(1),
        seq_kv, h_q, index_topk, num_splits, sm_scale_log2);

    dim3 mgrid(s_q, h_q, 1);
    dim3 mblock(kWaveSize);
    sparse_mqa_fp8_merge_kernel<<<mgrid, mblock, 0, stream>>>(
        tmp_out.data_ptr<float>(),
        tmp_max.data_ptr<float>(),
        tmp_sum.data_ptr<float>(),
        out_ptr, max_ptr, lse_ptr,
        out.stride(0), out.stride(1),
        h_q, num_splits);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_mqa_fp8_decode_gfx906(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor indices,
    double sm_scale,
    std::optional<torch::Tensor> topk_length_opt,
    std::optional<torch::Tensor> out_opt) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA/HIP tensor");
  TORCH_CHECK(kv.is_cuda(), "kv must be a CUDA/HIP tensor");
  TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA/HIP tensor");
  TORCH_CHECK(q.scalar_type() == torch::kFloat16,
              "sparse_mqa_fp8_decode_gfx906 requires float16 q");
  TORCH_CHECK(kv.scalar_type() == torch::kUInt8,
              "sparse_mqa_fp8_decode_gfx906 requires uint8 kv");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32,
              "sparse_mqa_fp8_decode_gfx906 requires int32 indices");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kHeadDim,
              "q must have shape [s_q, h_q, 256]");
  TORCH_CHECK(kv.dim() == 3 && kv.size(1) == 1 && kv.size(2) == kRowBytes,
              "kv must have shape [seq_kv, 1, 528]");
  TORCH_CHECK(indices.dim() == 3 && indices.size(1) == 1 &&
                  indices.size(0) == q.size(0),
              "indices must have shape [s_q, 1, index_topk]");
  TORCH_CHECK(q.stride(2) == 1, "q must be contiguous along last dim");
  TORCH_CHECK(kv.stride(2) == 1, "kv must be contiguous along last dim");
  TORCH_CHECK(kv.stride(0) % 4 == 0,
              "kv stride(0) must be a multiple of 4 bytes");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(kv.data_ptr()) & 3u) == 0u,
              "kv base pointer must be 4-byte aligned");
  TORCH_CHECK(indices.stride(2) == 1,
              "indices must be contiguous along last dim");

  const int64_t s_q = q.size(0);
  const int64_t h_q = q.size(1);
  const int64_t index_topk = indices.size(2);
  TORCH_CHECK(h_q >= 1 && h_q <= 128, "h_q must be in [1, 128]");

  const int32_t* topk_len_ptr = nullptr;
  if (topk_length_opt.has_value() && topk_length_opt->defined()) {
    const torch::Tensor& tl = *topk_length_opt;
    TORCH_CHECK(tl.is_cuda() && tl.scalar_type() == torch::kInt32 &&
                    tl.dim() == 1 && tl.size(0) == s_q && tl.is_contiguous(),
                "topk_length must be contiguous int32 [s_q] on device");
    topk_len_ptr = tl.data_ptr<int32_t>();
  }

  torch::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat16 &&
                    out.dim() == 3 && out.size(0) == s_q && out.size(1) == h_q &&
                    out.size(2) == kHeadDim && out.stride(2) == 1,
                "out must have shape [s_q, h_q, 256] float16 with stride(2)==1");
  } else {
    out = torch::empty({s_q, h_q, kHeadDim}, q.options());
  }

  auto f32_opts = q.options().dtype(torch::kFloat32);
  torch::Tensor max_logits = torch::empty({s_q, h_q}, f32_opts);
  torch::Tensor lse = torch::empty({s_q, h_q}, f32_opts);

  if (s_q == 0) {
    return {out, max_logits, lse};
  }

  const at::cuda::OptionalCUDAGuard device_guard(q.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const float sm_scale_log2 = static_cast<float>(sm_scale) * kLog2E;

  if (h_q % 4 == 0) {
    const int64_t total_groups = s_q * (h_q / 4);
    const int32_t num_splits =
        (index_topk <= 64 || total_groups >= 32)
            ? 1
            : std::max(1, std::min(kMaxSplits, static_cast<int>(60 / total_groups)));
    launch_decode_dispatch<4>(q, kv, indices, topk_len_ptr, out, max_logits, lse,
                              num_splits, sm_scale_log2, stream);
  } else if (h_q % 2 == 0) {
    const int64_t total_groups = s_q * (h_q / 2);
    const int32_t num_splits =
        (index_topk <= 64 || total_groups >= 32)
            ? 1
            : std::max(1, std::min(kMaxSplits, static_cast<int>(60 / total_groups)));
    launch_decode_dispatch<2>(q, kv, indices, topk_len_ptr, out, max_logits, lse,
                              num_splits, sm_scale_log2, stream);
  } else {
    const int64_t total_groups = s_q * h_q;
    const int32_t num_splits =
        (index_topk <= 64 || total_groups >= 32)
            ? 1
            : std::max(1, std::min(kMaxSplits, static_cast<int>(60 / total_groups)));
    launch_decode_dispatch<1>(q, kv, indices, topk_len_ptr, out, max_logits, lse,
                              num_splits, sm_scale_log2, stream);
  }

  return {out, max_logits, lse};
}

namespace {

template <int HG, bool SINGLE_SPLIT>
__global__ __launch_bounds__(kThreads) void sparse_mqa_fp16_decode_kernel(
    const uint16_t* __restrict__ q,          // [s_q, h_q, 256] fp16 bits
    const uint16_t* __restrict__ kv,         // [seq_kv, 1, 512] fp16 bits (K | V)
    const int32_t* __restrict__ indices,     // [s_q, 1, index_topk] int32
    const int32_t* __restrict__ topk_len,    // [s_q] int32 or nullptr
    uint16_t* __restrict__ out,              // [s_q, h_q, 256] fp16 bits (SINGLE_SPLIT)
    float* __restrict__ max_logits_out,      // [s_q, h_q] fp32 (SINGLE_SPLIT)
    float* __restrict__ lse_out,             // [s_q, h_q] fp32 (SINGLE_SPLIT)
    float* __restrict__ tmp_out,             // [s_q, h_q, num_splits, 256] fp32 (!SINGLE_SPLIT)
    float* __restrict__ tmp_max,             // [s_q, h_q, num_splits] fp32 (!SINGLE_SPLIT)
    float* __restrict__ tmp_sum,             // [s_q, h_q, num_splits] fp32 (!SINGLE_SPLIT)
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t kv_stride_s,
    int64_t idx_stride_s,
    int64_t out_stride_s,
    int64_t out_stride_h,
    int64_t seq_kv,
    int32_t h_q,
    int32_t index_topk,
    int32_t num_splits,
    float sm_scale_log2) {
  __shared__ float s_wmax[kNumWaves];
  __shared__ float s_wsum[kNumWaves];
  __shared__ float s_wacc[kNumWaves][kWaveSize][4];

  const uint32_t tid = threadIdx.x;
  const uint32_t w = tid >> 6;    // 0..3
  const uint32_t tl = tid & 63;   // 0..63
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h_base = static_cast<int32_t>(blockIdx.y) * HG;
  const int32_t split_idx = SINGLE_SPLIT ? 0 : static_cast<int32_t>(blockIdx.z);

  int32_t loop_end = index_topk;
  if (topk_len != nullptr) {
    const int32_t tl_val = topk_len[t];
    loop_end = tl_val < 0 ? 0 : (tl_val < index_topk ? tl_val : index_topk);
  }

  int32_t split_start = 0;
  int32_t split_end = loop_end;
  if (!SINGLE_SPLIT) {
    const int32_t chunk = (loop_end + num_splits - 1) / num_splits;
    split_start = split_idx * chunk;
    split_end = split_start + chunk;
    if (split_end > loop_end) {
      split_end = loop_end;
    }
  }

  if (loop_end <= 0 || split_start >= loop_end) {
    if (w == 0) {
      #pragma unroll
      for (int h = 0; h < HG; ++h) {
        const int32_t h_idx = h_base + h;
        if (h_idx < h_q) {
          if constexpr (SINGLE_SPLIT) {
            uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                              static_cast<int64_t>(h_idx) * out_stride_h +
                              tl * 4;
            *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
            if (tl == 0) {
              const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
              max_logits_out[oh] = -INFINITY;
              lse_out[oh] = INFINITY;
            }
          } else {
            if (tl == 0) {
              const int64_t s_off =
                  (static_cast<int64_t>(t) * h_q + h_idx) * num_splits + split_idx;
              tmp_max[s_off] = -INFINITY;
              tmp_sum[s_off] = 0.0f;
            }
          }
        }
      }
    }
    return;
  }

  uint32_t q_u0[HG];
  uint32_t q_u1[HG];
  #pragma unroll
  for (int h = 0; h < HG; ++h) {
    const int32_t h_idx = h_base + h;
    if (h_idx < h_q) {
      const uint32_t* qp = reinterpret_cast<const uint32_t*>(
          q + static_cast<int64_t>(t) * q_stride_s +
          static_cast<int64_t>(h_idx) * q_stride_h + tl * 4);
      q_u0[h] = qp[0];
      q_u1[h] = qp[1];
    } else {
      q_u0[h] = 0u;
      q_u1[h] = 0u;
    }
  }

  float m_max[HG];
  float l_sum[HG];
  float acc[HG][4];
  #pragma unroll
  for (int h = 0; h < HG; ++h) {
    m_max[h] = -INFINITY;
    l_sum[h] = 0.0f;
    acc[h][0] = 0.0f;
    acc[h][1] = 0.0f;
    acc[h][2] = 0.0f;
    acc[h][3] = 0.0f;
  }

  const int64_t kv_k_off = static_cast<int64_t>(tl) * 4;
  const int64_t kv_v_off = 256 + kv_k_off;
  const int32_t* idx_row = indices + static_cast<int64_t>(t) * idx_stride_s;

  for (int32_t pos = split_start + static_cast<int32_t>(w); pos < split_end;
       pos += kNumWaves) {
    const int32_t row_idx = idx_row[pos];
    if (row_idx < 0 || static_cast<int64_t>(row_idx) >= seq_kv) {
      continue;
    }

    const uint16_t* row_ptr = kv + static_cast<int64_t>(row_idx) * kv_stride_s;
    const uint2 kp = *reinterpret_cast<const uint2*>(row_ptr + kv_k_off);
    const uint2 vp = *reinterpret_cast<const uint2*>(row_ptr + kv_v_off);

    const float2 vf0 = __half22float2(*reinterpret_cast<const half2*>(&vp.x));
    const float2 vf1 = __half22float2(*reinterpret_cast<const half2*>(&vp.y));

    #pragma unroll
    for (int h = 0; h < HG; ++h) {
      float dot = f16x2_dot2(q_u0[h], kp.x, 0.0f);
      dot = f16x2_dot2(q_u1[h], kp.y, dot);
      const float logit_log2 = wave_sum64(dot) * sm_scale_log2;

      const float new_max = logit_log2 > m_max[h] ? logit_log2 : m_max[h];
      const float alpha = exp2f(m_max[h] - new_max);
      const float p = exp2f(logit_log2 - new_max);
      l_sum[h] = l_sum[h] * alpha + p;
      m_max[h] = new_max;

      acc[h][0] = acc[h][0] * alpha + p * vf0.x;
      acc[h][1] = acc[h][1] * alpha + p * vf0.y;
      acc[h][2] = acc[h][2] * alpha + p * vf1.x;
      acc[h][3] = acc[h][3] * alpha + p * vf1.y;
    }
  }

  #pragma unroll
  for (int h = 0; h < HG; ++h) {
    if (tl == 0) {
      s_wmax[w] = m_max[h];
      s_wsum[w] = l_sum[h];
    }
    s_wacc[w][tl][0] = acc[h][0];
    s_wacc[w][tl][1] = acc[h][1];
    s_wacc[w][tl][2] = acc[h][2];
    s_wacc[w][tl][3] = acc[h][3];
    __syncthreads();

    if (w == 0) {
      const int32_t h_idx = h_base + h;
      if (h_idx < h_q) {
        float gmax = s_wmax[0];
        #pragma unroll
        for (int i = 1; i < kNumWaves; ++i) {
          gmax = s_wmax[i] > gmax ? s_wmax[i] : gmax;
        }

        if (!isfinite(gmax)) {
          if constexpr (SINGLE_SPLIT) {
            uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                              static_cast<int64_t>(h_idx) * out_stride_h +
                              tl * 4;
            *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
            if (tl == 0) {
              const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
              max_logits_out[oh] = -INFINITY;
              lse_out[oh] = INFINITY;
            }
          } else {
            if (tl == 0) {
              const int64_t s_off =
                  (static_cast<int64_t>(t) * h_q + h_idx) * num_splits + split_idx;
              tmp_max[s_off] = -INFINITY;
              tmp_sum[s_off] = 0.0f;
            }
          }
        } else {
          float w_scale[kNumWaves];
          float gsum = 0.0f;
          #pragma unroll
          for (int i = 0; i < kNumWaves; ++i) {
            const float si = s_wsum[i];
            const float wi = si > 0.0f ? exp2f(s_wmax[i] - gmax) : 0.0f;
            w_scale[i] = wi;
            gsum += wi * si;
          }

          float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
          #pragma unroll
          for (int i = 0; i < kNumWaves; ++i) {
            const float wi = w_scale[i];
            o0 += wi * s_wacc[i][tl][0];
            o1 += wi * s_wacc[i][tl][1];
            o2 += wi * s_wacc[i][tl][2];
            o3 += wi * s_wacc[i][tl][3];
          }

          if constexpr (SINGLE_SPLIT) {
            if (!(gsum > 0.0f)) {
              uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                                static_cast<int64_t>(h_idx) * out_stride_h +
                                tl * 4;
              *reinterpret_cast<uint2*>(o_ptr) = make_uint2(0u, 0u);
              if (tl == 0) {
                const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
                max_logits_out[oh] = -INFINITY;
                lse_out[oh] = INFINITY;
              }
            } else {
              const float inv = 1.0f / gsum;
              uint16_t* o_ptr = out + static_cast<int64_t>(t) * out_stride_s +
                                static_cast<int64_t>(h_idx) * out_stride_h +
                                tl * 4;
              const uint32_t p0 = pack_f16x2(
                  __half_as_ushort(__float2half_rn(o0 * inv)),
                  __half_as_ushort(__float2half_rn(o1 * inv)));
              const uint32_t p1 = pack_f16x2(
                  __half_as_ushort(__float2half_rn(o2 * inv)),
                  __half_as_ushort(__float2half_rn(o3 * inv)));
              *reinterpret_cast<uint2*>(o_ptr) = make_uint2(p0, p1);
              if (tl == 0) {
                const int64_t oh = static_cast<int64_t>(t) * h_q + h_idx;
                max_logits_out[oh] = gmax * kLogE2;
                lse_out[oh] = (gmax + log2f(gsum)) * kLogE2;
              }
            }
          } else {
            const int64_t s_off =
                (static_cast<int64_t>(t) * h_q + h_idx) * num_splits + split_idx;
            float* to_ptr = tmp_out + s_off * kHeadDim + tl * 4;
            *reinterpret_cast<float4*>(to_ptr) = make_float4(o0, o1, o2, o3);
            if (tl == 0) {
              tmp_max[s_off] = gmax;
              tmp_sum[s_off] = gsum;
            }
          }
        }
      }
    }
    if constexpr (HG > 1) {
      if (h + 1 < HG) {
        __syncthreads();
      }
    }
  }
}

template <int HG>
void launch_fp16_decode_dispatch(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& indices,
    const int32_t* topk_len_ptr,
    torch::Tensor& out,
    torch::Tensor& max_logits,
    torch::Tensor& lse,
    int32_t num_splits,
    float sm_scale_log2,
    hipStream_t stream) {
  const int32_t s_q = static_cast<int32_t>(q.size(0));
  const int32_t h_q = static_cast<int32_t>(q.size(1));
  const int32_t index_topk = static_cast<int32_t>(indices.size(2));
  const int32_t num_head_groups = (h_q + HG - 1) / HG;
  const int64_t seq_kv = kv.size(0);

  const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q.data_ptr());
  const uint16_t* kv_ptr = reinterpret_cast<const uint16_t*>(kv.data_ptr());
  const int32_t* idx_ptr = indices.data_ptr<int32_t>();
  uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());
  float* max_ptr = max_logits.data_ptr<float>();
  float* lse_ptr = lse.data_ptr<float>();

  if (num_splits == 1) {
    dim3 grid(s_q, num_head_groups, 1);
    dim3 block(kThreads);
    sparse_mqa_fp16_decode_kernel<HG, true><<<grid, block, 0, stream>>>(
        q_ptr, kv_ptr, idx_ptr, topk_len_ptr,
        out_ptr, max_ptr, lse_ptr,
        nullptr, nullptr, nullptr,
        q.stride(0), q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0), out.stride(1),
        seq_kv, h_q, index_topk, 1, sm_scale_log2);
  } else {
    auto f32_opts = q.options().dtype(torch::kFloat32);
    torch::Tensor tmp_out = torch::empty({s_q, h_q, num_splits, kHeadDim}, f32_opts);
    torch::Tensor tmp_max = torch::empty({s_q, h_q, num_splits}, f32_opts);
    torch::Tensor tmp_sum = torch::empty({s_q, h_q, num_splits}, f32_opts);

    dim3 grid(s_q, num_head_groups, num_splits);
    dim3 block(kThreads);
    sparse_mqa_fp16_decode_kernel<HG, false><<<grid, block, 0, stream>>>(
        q_ptr, kv_ptr, idx_ptr, topk_len_ptr,
        out_ptr, max_ptr, lse_ptr,
        tmp_out.data_ptr<float>(),
        tmp_max.data_ptr<float>(),
        tmp_sum.data_ptr<float>(),
        q.stride(0), q.stride(1),
        kv.stride(0),
        indices.stride(0),
        out.stride(0), out.stride(1),
        seq_kv, h_q, index_topk, num_splits, sm_scale_log2);

    dim3 mgrid(s_q, h_q, 1);
    dim3 mblock(kWaveSize);
    sparse_mqa_fp8_merge_kernel<<<mgrid, mblock, 0, stream>>>(
        tmp_out.data_ptr<float>(),
        tmp_max.data_ptr<float>(),
        tmp_sum.data_ptr<float>(),
        out_ptr, max_ptr, lse_ptr,
        out.stride(0), out.stride(1),
        h_q, num_splits);
  }
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_mqa_fp16_decode_gfx906(
    torch::Tensor q,
    torch::Tensor kv,
    torch::Tensor indices,
    double sm_scale,
    std::optional<torch::Tensor> topk_length_opt,
    std::optional<torch::Tensor> out_opt) {
  TORCH_CHECK(q.is_cuda(), "q must be a CUDA/HIP tensor");
  TORCH_CHECK(kv.is_cuda(), "kv must be a CUDA/HIP tensor");
  TORCH_CHECK(indices.is_cuda(), "indices must be a CUDA/HIP tensor");
  TORCH_CHECK(q.scalar_type() == torch::kFloat16,
              "sparse_mqa_fp16_decode_gfx906 requires float16 q");
  TORCH_CHECK(kv.scalar_type() == torch::kFloat16,
              "sparse_mqa_fp16_decode_gfx906 requires float16 kv");
  TORCH_CHECK(indices.scalar_type() == torch::kInt32,
              "sparse_mqa_fp16_decode_gfx906 requires int32 indices");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kHeadDim,
              "q must have shape [s_q, h_q, 256]");
  TORCH_CHECK(kv.dim() == 3 && kv.size(1) == 1 && kv.size(2) == 2 * kHeadDim,
              "kv must have shape [seq_kv, 1, 512]");
  TORCH_CHECK(indices.dim() == 3 && indices.size(1) == 1 &&
                  indices.size(0) == q.size(0),
              "indices must have shape [s_q, 1, index_topk]");
  TORCH_CHECK(q.stride(2) == 1, "q must be contiguous along last dim");
  TORCH_CHECK(kv.stride(2) == 1, "kv must be contiguous along last dim");
  TORCH_CHECK(kv.stride(0) % 2 == 0,
              "kv stride(0) must be a multiple of 2 fp16 elements (4 bytes)");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(kv.data_ptr()) & 3u) == 0u,
              "kv base pointer must be 4-byte aligned");
  TORCH_CHECK(indices.stride(2) == 1,
              "indices must be contiguous along last dim");

  const int64_t s_q = q.size(0);
  const int64_t h_q = q.size(1);
  const int64_t index_topk = indices.size(2);
  TORCH_CHECK(h_q >= 1 && h_q <= 128, "h_q must be in [1, 128]");

  const int32_t* topk_len_ptr = nullptr;
  if (topk_length_opt.has_value() && topk_length_opt->defined()) {
    const torch::Tensor& tl = *topk_length_opt;
    TORCH_CHECK(tl.is_cuda() && tl.scalar_type() == torch::kInt32 &&
                    tl.dim() == 1 && tl.size(0) == s_q && tl.is_contiguous(),
                "topk_length must be contiguous int32 [s_q] on device");
    topk_len_ptr = tl.data_ptr<int32_t>();
  }

  torch::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = *out_opt;
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kFloat16 &&
                    out.dim() == 3 && out.size(0) == s_q && out.size(1) == h_q &&
                    out.size(2) == kHeadDim && out.stride(2) == 1,
                "out must have shape [s_q, h_q, 256] float16 with stride(2)==1");
  } else {
    out = torch::empty({s_q, h_q, kHeadDim}, q.options());
  }

  auto f32_opts = q.options().dtype(torch::kFloat32);
  torch::Tensor max_logits = torch::empty({s_q, h_q}, f32_opts);
  torch::Tensor lse = torch::empty({s_q, h_q}, f32_opts);

  if (s_q == 0) {
    return {out, max_logits, lse};
  }

  const at::cuda::OptionalCUDAGuard device_guard(q.device());
  hipStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  const float sm_scale_log2 = static_cast<float>(sm_scale) * kLog2E;

  if (h_q % 4 == 0) {
    const int64_t total_groups = s_q * (h_q / 4);
    const int32_t num_splits =
        (index_topk <= 64 || total_groups >= 32)
            ? 1
            : std::max(1, std::min(kMaxSplits, static_cast<int>(60 / total_groups)));
    launch_fp16_decode_dispatch<4>(q, kv, indices, topk_len_ptr, out, max_logits, lse,
                                   num_splits, sm_scale_log2, stream);
  } else if (h_q % 2 == 0) {
    const int64_t total_groups = s_q * (h_q / 2);
    const int32_t num_splits =
        (index_topk <= 64 || total_groups >= 32)
            ? 1
            : std::max(1, std::min(kMaxSplits, static_cast<int>(60 / total_groups)));
    launch_fp16_decode_dispatch<2>(q, kv, indices, topk_len_ptr, out, max_logits, lse,
                                   num_splits, sm_scale_log2, stream);
  } else {
    const int64_t total_groups = s_q * h_q;
    const int32_t num_splits =
        (index_topk <= 64 || total_groups >= 32)
            ? 1
            : std::max(1, std::min(kMaxSplits, static_cast<int>(60 / total_groups)));
    launch_fp16_decode_dispatch<1>(q, kv, indices, topk_len_ptr, out, max_logits, lse,
                                   num_splits, sm_scale_log2, stream);
  }

  return {out, max_logits, lse};
}
