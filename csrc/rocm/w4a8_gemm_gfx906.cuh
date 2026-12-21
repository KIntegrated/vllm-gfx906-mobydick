// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Ported from DodoidOfficial/project-906 (Apache-2.0),
// https://github.com/DodoidOfficial/project-906
//
// gfx906 W4A8 dense GEMV/GEMM for small M (1..8): GPTQ/Exllama-shuffled int4
// weights with dynamically quantised int8 activations via v_dot4_i32_i8.
// Ported to benchmark against this fork's fp16 dense path.
//
// gfx906 W4A8 dense GEMV/GEMM (group size 128, GPTQ/Exllama-shuffled int4
// weights, dynamically quantised int8 activations) using v_dot4_i32_i8.
//
// Pure HIP (no torch) so it can be compiled standalone and from a torch TU.
//
// Weight layout (Exllama-shuffled GPTQ):
//   wq: [K/8, N] uint32, 8 k values for one column n per word. The shuffled
//     word has k0,k2,k4,k6 nibbles in the low 16 bits and k1,k3,k5,k7 in the
//     high 16 bits.
//   ws: [K/gs, N] fp16 scales.
//   wz: [K/gs, N/8] uint32 packed 4-bit zero points (8 columns/word), or null
//     for symmetric zero=8.
// Activations x [M,K] fp16 are dynamically quantised per (token, group 128):
//   q_a = clamp(rint(x * 127/amax), -127, 127), a_scale = amax/127.
//
// Trick that removes the per-byte zero-point subtract from the weight unpack:
// unpack the nibbles as UNSIGNED int8 0..15, accumulate sum(q_w * q_a), and
// subtract z * sum(q_a) once per group using a precomputed sum_q per
// (token, group). That is exactly sum((q_w - z) * q_a) and reduces the unpack
// to two SWAR nibble-to-byte spreads (~12 VALU ops/word instead of ~18).

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

#include "gfx906_dot4.h"

namespace vllm {
namespace w4a8_gfx906 {

// Spread four packed nibbles (low 16 bits) into four bytes (unsigned 0..15).
__device__ __forceinline__ int32_t spread_nibbles_u8(uint32_t v16) {
  uint32_t x = (v16 | (v16 << 8)) & 0x00FF00FFu;
  x = (x | (x << 4)) & 0x0F0F0F0Fu;
  return (int32_t)x;
}

// Unpack one Exllama-shuffled word into two int8 dot4 operands (unsigned
// nibble values, permuted lane order k0,k2,k4,k6 / k1,k3,k5,k7). The
// activation quantiser writes the same permuted lane order.
__device__ __forceinline__ void unpack_w4_shuffled(uint32_t qw, int32_t& lo,
                                                   int32_t& hi) {
  lo = spread_nibbles_u8(qw & 0xFFFFu);
  hi = spread_nibbles_u8(qw >> 16);
}

// Dynamic int8 activation quantisation + per-group sum of q_a. Four groups
// per 256-thread CTA (one 64-lane wave per group), wave-shuffle reductions,
// one CTA barrier. aq is written in the weight-unpack lane order.
static __global__ void w4a8_quantize_act_kernel(const half* __restrict__ x,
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
    const int base = m * K + g * gs;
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
    const int base = m * K + g * gs;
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

// Dense W4A8 kernel. Each CTA covers BLOCK_COLS = 64*NPT output columns; its
// WAVES waves each own a disjoint subset of the K groups in this CTA's group
// chunk (grid.y = ksplit splits the group range across CTAs). Requires
// (groups / ksplit) % WAVES == 0 so all waves execute the same group
// iterations and the per-group LDS activation staging barriers are safe.
template <int M, int NPT, int WAVES>
__global__ void __launch_bounds__(64 * WAVES) w4a8_dense_kernel(
    const int8_t* __restrict__ aq, const float* __restrict__ ascale,
    const int32_t* __restrict__ asum, const uint32_t* __restrict__ wq,
    const half* __restrict__ ws, const uint32_t* __restrict__ wz,
    float* __restrict__ partial, half* __restrict__ out, int N, int K,
    int groups, int gs, int ksplit) {
  static_assert(NPT == 1 || NPT == 2 || NPT == 4, "NPT must be 1, 2 or 4");
  constexpr int BLOCK_COLS = 64 * NPT;
  constexpr int GS = 128;
  (void)gs;
  const int t = threadIdx.x;
  const int lane = t & 63;
  const int wave = t >> 6;
  const int n0 = blockIdx.x * BLOCK_COLS + lane * NPT;
  const int chunk_groups = groups / ksplit;
  const int g0 = blockIdx.y * chunk_groups;
  const int n8 = N / 8;

  // 128 int8 activations per (token, group) = 32 int32 words, staged in LDS
  // per wave instead of issuing uniform global loads in the inner loop.
  __shared__ int32_t act_s[WAVES][M][32];

  float facc[M][NPT];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int i = 0; i < NPT; ++i) facc[m][i] = 0.f;

  for (int g = g0 + wave; g < g0 + chunk_groups; g += WAVES) {
    int z[NPT];
    float sw[NPT];
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      const int n = n0 + i;
      if (n < N) {
        if (wz != nullptr) {
          const uint32_t zw = wz[(size_t)g * n8 + (n >> 3)];
          z[i] = (int)((zw >> (4 * (n & 7))) & 0xF);
        } else {
          z[i] = 8;
        }
        sw[i] = __half2float(ws[(size_t)g * N + n]);
      } else {
        z[i] = 8;
        sw[i] = 0.f;
      }
    }

    const int base_k = g * GS;
    for (int idx = lane; idx < M * 32; idx += 64) {
      const int m = idx >> 5;
      const int w = idx & 31;
      act_s[wave][m][w] =
          ((const int32_t*)(aq + (size_t)m * K + base_k))[w];
    }
    __syncthreads();

    if constexpr (NPT == 4) {
      int32_t acc[M][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[m][c] = 0;
      const bool active4 = (n0 + 3 < N);
#pragma unroll 1
      for (int kk = 0; kk < GS; kk += 8) {
        const int kw = (base_k + kk) >> 3;
        int32_t lo[4], hi[4];
        if (active4) {
          const uint4 v = *(const uint4*)(wq + (size_t)kw * N + n0);
          unpack_w4_shuffled(v.x, lo[0], hi[0]);
          unpack_w4_shuffled(v.y, lo[1], hi[1]);
          unpack_w4_shuffled(v.z, lo[2], hi[2]);
          unpack_w4_shuffled(v.w, lo[3], hi[3]);
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) lo[i] = hi[i] = 0;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const int w = kk >> 2;
          const int32_t a0 = act_s[wave][m][w + 0];
          const int32_t a1 = act_s[wave][m][w + 1];
          gfx906_dot4_i8_ilp4_acc(lo[0], a0, lo[1], a0, lo[2], a0, lo[3], a0,
                              acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
          gfx906_dot4_i8_ilp4_acc(hi[0], a1, hi[1], a1, hi[2], a1, hi[3], a1,
                              acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        }
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float sa = ascale[(size_t)m * groups + g];
        const int32_t sq = asum[(size_t)m * groups + g];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          facc[m][i] +=
              (float)(acc[m][i] - z[i] * sq) * sa * sw[i];
      }
    } else {
      int32_t acc[M][NPT][4];
#pragma unroll
      for (int m = 0; m < M; ++m)
#pragma unroll
        for (int i = 0; i < NPT; ++i)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[m][i][c] = 0;
#pragma unroll 1
      for (int kk = 0; kk < GS; kk += 16) {
        const int kw0 = (base_k + kk) >> 3;
        const int kw1 = kw0 + 1;
        int32_t w0lo[NPT], w0hi[NPT], w1lo[NPT], w1hi[NPT];
        if constexpr (NPT == 2) {
          if (n0 + 1 < N) {
            const uint2 q0 = *(const uint2*)(wq + (size_t)kw0 * N + n0);
            const uint2 q1 = *(const uint2*)(wq + (size_t)kw1 * N + n0);
            unpack_w4_shuffled(q0.x, w0lo[0], w0hi[0]);
            unpack_w4_shuffled(q0.y, w0lo[1], w0hi[1]);
            unpack_w4_shuffled(q1.x, w1lo[0], w1hi[0]);
            unpack_w4_shuffled(q1.y, w1lo[1], w1hi[1]);
          } else {
#pragma unroll
            for (int i = 0; i < 2; ++i)
              w0lo[i] = w0hi[i] = w1lo[i] = w1hi[i] = 0;
          }
        } else {
          if (n0 < N) {
            const uint32_t q0 = wq[(size_t)kw0 * N + n0];
            const uint32_t q1 = wq[(size_t)kw1 * N + n0];
            unpack_w4_shuffled(q0, w0lo[0], w0hi[0]);
            unpack_w4_shuffled(q1, w1lo[0], w1hi[0]);
          } else {
            w0lo[0] = w0hi[0] = w1lo[0] = w1hi[0] = 0;
          }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const int w = kk >> 2;
          const int32_t a0 = act_s[wave][m][w + 0];
          const int32_t a1 = act_s[wave][m][w + 1];
          const int32_t a2 = act_s[wave][m][w + 2];
          const int32_t a3 = act_s[wave][m][w + 3];
#pragma unroll
          for (int i = 0; i < NPT; ++i) {
            gfx906_dot4_i8_ilp4_acc(w0lo[i], a0, w0hi[i], a1, w1lo[i], a2,
                                w1hi[i], a3, acc[m][i][0], acc[m][i][1],
                                acc[m][i][2], acc[m][i][3]);
          }
        }
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float sa = ascale[(size_t)m * groups + g];
        const int32_t sq = asum[(size_t)m * groups + g];
#pragma unroll
        for (int i = 0; i < NPT; ++i) {
          const int32_t isum = acc[m][i][0] + acc[m][i][1] + acc[m][i][2] +
                               acc[m][i][3];
          facc[m][i] += (float)(isum - z[i] * sq) * sa * sw[i];
        }
      }
    }
    __syncthreads();
  }

  __shared__ float red[WAVES][64][M][NPT];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int i = 0; i < NPT; ++i) red[wave][lane][m][i] = facc[m][i];
  __syncthreads();
  if (wave != 0) return;

#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int i = 0; i < NPT; ++i) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WAVES; ++w) sum += red[w][lane][m][i];
      const int n = n0 + i;
      if (n < N) {
        if (ksplit > 1) {
          partial[((size_t)blockIdx.y * M + m) * N + n] = sum;
        } else {
          out[(size_t)m * N + n] = __float2half_rn(sum);
        }
      }
    }
  }
}

static __global__ void w4a8_reduce_kernel(const float* __restrict__ partial,
                                   half* __restrict__ out, int MN, int ksplit) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= MN) return;
  float s = 0.f;
  for (int k = 0; k < ksplit; ++k) s += partial[(size_t)k * MN + idx];
  out[idx] = __float2half_rn(s);
}

inline bool shape_ok(int M, int N, int K, int gs, int ksplit) {
  if (gs != 128) return false;
  if (K % gs != 0) return false;
  if (N % 64 != 0) return false;
  const int groups = K / gs;
  if (ksplit <= 0 || groups % ksplit != 0) return false;
  // All launched kernels use WAVES=4; the per-group LDS staging barrier needs
  // every wave to execute the same number of group iterations.
  if ((groups / ksplit) % 4 != 0) return false;
  if (M < 1 || M > 8) return false;
  return true;
}

template <int M, int NPT, int WAVES>
inline void launch_dense_impl(const int8_t* aq, const float* ascale,
                              const int32_t* asum, const uint32_t* wq,
                              const half* ws, const uint32_t* wz,
                              float* partial, half* out, int N, int K, int gs,
                              int ksplit, hipStream_t stream) {
  const int groups = K / gs;
  dim3 grid((N + 64 * NPT - 1) / (64 * NPT), ksplit);
  w4a8_dense_kernel<M, NPT, WAVES><<<grid, 64 * WAVES, 0, stream>>>(
      aq, ascale, asum, wq, ws, wz, partial, out, N, K, groups, gs, ksplit);
}

template <int M>
inline void dispatch_m(const int8_t* aq, const float* ascale,
                       const int32_t* asum, const uint32_t* wq, const half* ws,
                       const uint32_t* wz, float* partial, half* out, int N,
                       int K, int gs, int ksplit, hipStream_t stream) {
  if (N >= 8192)
    launch_dense_impl<M, 4, 4>(aq, ascale, asum, wq, ws, wz, partial, out, N,
                               K, gs, ksplit, stream);
  else if (N % 128 == 0)
    launch_dense_impl<M, 2, 4>(aq, ascale, asum, wq, ws, wz, partial, out, N,
                               K, gs, ksplit, stream);
  else
    launch_dense_impl<M, 1, 4>(aq, ascale, asum, wq, ws, wz, partial, out, N,
                               K, gs, ksplit, stream);
}

inline bool w4a8_dense_prequant_launch(
    const int8_t* aq, const float* ascale, const int32_t* asum,
    const uint32_t* wq, const half* ws, const uint32_t* wz, half* out,
    float* partial, int M, int N, int K, int gs, int ksplit,
    hipStream_t stream) {
  if (!shape_ok(M, N, K, gs, ksplit)) return false;
  switch (M) {
    case 1: dispatch_m<1>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 2: dispatch_m<2>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 3: dispatch_m<3>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 4: dispatch_m<4>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 5: dispatch_m<5>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 6: dispatch_m<6>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 7: dispatch_m<7>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    case 8: dispatch_m<8>(aq, ascale, asum, wq, ws, wz, partial, out, N, K, gs, ksplit, stream); break;
    default: return false;
  }
  if (ksplit > 1) {
    const int MN = M * N;
    w4a8_reduce_kernel<<<(MN + 255) / 256, 256, 0, stream>>>(partial, out, MN,
                                                             ksplit);
  }
  return true;
}

inline bool w4a8_dense_launch(const half* x, const uint32_t* wq,
                              const half* ws, const uint32_t* wz, half* out,
                              float* partial, int8_t* aq, float* ascale,
                              int32_t* asum, int M, int N, int K, int gs,
                              int ksplit, hipStream_t stream) {
  if (!shape_ok(M, N, K, gs, ksplit)) return false;
  const int groups = K / gs;
  const int M_groups = M * groups;
  w4a8_quantize_act_kernel<<<(M_groups + 3) / 4, 256, 0, stream>>>(
      x, aq, ascale, asum, K, gs, groups, M_groups);
  return w4a8_dense_prequant_launch(aq, ascale, asum, wq, ws, wz, out, partial,
                                    M, N, K, gs, ksplit, stream);
}

}  // namespace w4a8_gfx906
}  // namespace vllm
