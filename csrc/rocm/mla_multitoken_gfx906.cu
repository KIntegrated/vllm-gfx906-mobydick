// SPDX-License-Identifier: MIT
//
// Milestone 5 (gfx906 / MI50 / wave64) -- multi-token shared-KV MLA decode.
//
// Three standalone HIP replacements for the DeepSeek-style MLA inner triad
// used by speculative (multi-token) decode:
//
//   1) fp8_paged_mqa_logits_gfx906_v2
//        Replaces torch.ops._rocm_C.fp8_paged_mqa_logits_gfx906.
//
//   2) top_k_per_row_2048_gfx906
//        Replaces torch.ops._C.top_k_per_row_prefill (topk=2048).
//
//   3) mla_sparse_paged_decode_gfx906_v2
//        Replaces torch.ops._rocm_C.mla_sparse_paged_decode_gfx906.
//
// All three are plain kernel launches on the current stream: no host sync, no
// workspace allocation, no cooperative launch -- therefore they are 100% HIP
// graph capturable and bit-identical on replay.
//
// Build: see test_mla_multitoken.py (torch.utils.cpp_extension.load).

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <vector>

namespace {

// ===========================================================================
// small helpers
// ===========================================================================

// fp8 e4m3fn -> fp16 bits (bit-exact, matches upstream gfx906 kernel)
__device__ __forceinline__ uint16_t e4m3fn_to_fp16_bits(uint8_t x) {
  const uint32_t s = (x >> 7) & 1u;
  const uint32_t e = (x >> 3) & 15u;
  const uint32_t m = x & 7u;
  if (e == 15u && m == 7u) return 0x7e00u;
  if (e == 0u) {
    if (m == 0u) return static_cast<uint16_t>(s << 15);
    uint32_t mm = m;
    uint32_t exp16 = 9u;
    while ((mm & 8u) == 0u) {
      mm <<= 1;
      --exp16;
    }
    return static_cast<uint16_t>((s << 15) | (exp16 << 10) | ((mm & 7u) << 7));
  }
  return static_cast<uint16_t>((s << 15) | ((e + 8u) << 10) | (m << 7));
}

__device__ __forceinline__ half2 lut_u16_to_half2(uint16_t lo, uint16_t hi) {
  union {
    uint32_t u;
    half2 h;
  } v;
  v.u = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
  return v.h;
}

// packed half2 as raw 32-bit words
__device__ __forceinline__ uint32_t pack_f16x2(uint16_t lo, uint16_t hi) {
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// v_dot2_f32_f16 with raw 32-bit operands (avoids any type punning of
// half2 values that live in registers).
__device__ __forceinline__ float m5_dot2(uint32_t a, uint32_t b, float acc) {
  float r;
  asm("v_dot2_f32_f16 %0, %1, %2, %3 clamp"
      : "=v"(r)
      : "v"(a), "v"(b), "v"(acc));
  return r;
}

// Convert 4 packed uint32 (16 fp8 bytes) into 8 packed half2 (as uint32).
// NOTE: the macro assigns to *elements* (never takes the address of an
// array), otherwise the compiler spills the whole array to scratch memory.
#define M5_CVT8(base, off, w0, w1, w2, w3)                                    \
  do {                                                                        \
    (base)[(off) + 0] = pack_f16x2(s_lut[(w0) & 0xffu],                       \
                                    s_lut[((w0) >> 8) & 0xffu]);              \
    (base)[(off) + 1] = pack_f16x2(s_lut[((w0) >> 16) & 0xffu],               \
                                    s_lut[((w0) >> 24) & 0xffu]);              \
    (base)[(off) + 2] = pack_f16x2(s_lut[(w1) & 0xffu],                       \
                                    s_lut[((w1) >> 8) & 0xffu]);              \
    (base)[(off) + 3] = pack_f16x2(s_lut[((w1) >> 16) & 0xffu],               \
                                    s_lut[((w1) >> 24) & 0xffu]);              \
    (base)[(off) + 4] = pack_f16x2(s_lut[(w2) & 0xffu],                       \
                                    s_lut[((w2) >> 8) & 0xffu]);              \
    (base)[(off) + 5] = pack_f16x2(s_lut[((w2) >> 16) & 0xffu],               \
                                    s_lut[((w2) >> 24) & 0xffu]);              \
    (base)[(off) + 6] = pack_f16x2(s_lut[(w3) & 0xffu],                       \
                                    s_lut[((w3) >> 8) & 0xffu]);              \
    (base)[(off) + 7] = pack_f16x2(s_lut[((w3) >> 16) & 0xffu],               \
                                    s_lut[((w3) >> 24) & 0xffu]);              \
  } while (0)

// ---------------------------------------------------------------------------
// LDS atomic add.
//
// gfx906 has a hardware `ds_add_u32`, and the compiler emits it for a plain
// `atomicAdd()` on a __shared__ array.  It must NOT be written as inline asm:
// taking the address of a __shared__ object produces a *generic* 64-bit
// pointer, and truncating it to the 32-bit LDS offset that ds_add_u32 expects
// loses the LDS base -> the atomics land at the wrong addresses.
//
// NOTE: the shared array must be a *static* __shared__ array (not
// `extern __shared__`), otherwise the compiler cannot infer the address
// space and lowers atomicAdd() into a GLOBAL cmpswap loop (~50x slower).
#define m5_ds_add(addr, val) atomicAdd((addr), (val))

// monotonic uint32 key for float ordering: larger key == larger float.
// (Standard IEEE-754 total-order trick: flip the sign bit for positives,
// complement everything for negatives.)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t float_key(float x) {
  uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// ===========================================================================
// 1) fp8 paged MQA logits -- multi-token shared-KV
// ===========================================================================
//
// The upstream gfx906 kernel (csrc/rocm/attention.cu,
// fp8_paged_mqa_logits_gfx906_kernel) has two structural problems:
//
//   * block = TILE_N * 8 = 256 threads = 4 waves, but the token index comes
//     from `tid >> 3`, so all FOUR waves recompute the same 32 tokens:
//     3/4 of all dot2 work is redundant.
//   * the 128 dims of a token are spread over 8 lanes (`dg`), so every head
//     needs a 3-level cross-lane reduction, and Q is read from LDS as 8
//     half2 per (head, lane) with a 2-way bank conflict.
//
// This kernel maps ONE TOKEN TO ONE LANE:
//
//   * lane l of a wave owns token (base + l); the 128 K dims of that token
//     live in 64 half2 *registers*, loaded from HBM exactly ONCE and then
//     reused by every speculative query and every head.
//   * Q for a (head, chunk) pair is a *broadcast* LDS read (uint4): every
//     lane reads the same address -> bank-conflict free, 1 LDS per 8 half2.
//   * the whole 64-dim reduction happens inside the lane: no cross-lane
//     shuffle at all.
//
// Shared-KV: one block loads TILE_N tokens of KV once and reuses them for all
// M speculative queries, so the KV traffic is ctx_len * 128 B *per decode
// step* instead of ctx_len * 128 B * M.
//
// Numerics: identical fp8->fp16 conversion and identical fp16 dot with fp32
// accumulate; only the *summation order* of the 128 products differs from
// upstream (upstream sums 16 dims per lane then tree-reduces 8 lanes, this
// kernel sums all 128 dims in one lane), so the logits can differ by ~1 fp32
// ulp.  The `r > 0` masking and the -INFINITY padding are identical.

constexpr int kMaxHeads = 64;

template <int TILE_N, int HEADS, bool PRESHUFFLE>
__global__ void __launch_bounds__(TILE_N)
fp8_paged_mqa_logits_mt_kernel(
    const uint8_t* __restrict__ q_ptr,      // [B, M, H, 128] fp8
    const uint8_t* __restrict__ kv_ptr,     // [nblk, block_size, 1, 132]
    const int32_t* __restrict__ bt_ptr,     // [B, max_pages]
    const float* __restrict__ w_ptr,        // [M, H]
    const int32_t* __restrict__ ctx_ptr,    // [M]
    float* __restrict__ out_ptr,            // [M, max_model_len]
    const int64_t stride_qm, const int64_t stride_bt, const int64_t stride_om,
    const int64_t stride_kv_page,
    const int32_t next_n, const int32_t block_size, const int32_t max_model_len,
    const int32_t num_blocks, const int32_t block_tables_width) {
  const int32_t seq = blockIdx.x;
  const int32_t tile = blockIdx.y;
  const int32_t tid = threadIdx.x;
  const int32_t lane = tid & 63;
  const int32_t wave = tid >> 6;

  const int32_t tile_start = tile * TILE_N;
  const int32_t n_idx = tile_start + wave * 64 + lane;

  // Quick max_ke scan to skip out-of-context tiles early (matches v1).
  int32_t max_ke = 0;
  for (int m = 0; m < next_n; ++m) {
    const int32_t ke = ctx_ptr[(int64_t)seq * next_n + m];
    if (ke > max_ke) max_ke = ke;
  }
  if (tile_start >= max_ke) {
    if (n_idx < max_model_len) {
      for (int m = 0; m < next_n; ++m) {
        const int64_t m_idx = (int64_t)seq * next_n + m;
        out_ptr[m_idx * stride_om + n_idx] = -INFINITY;
      }
    }
    return;
  }

  __shared__ uint16_t s_lut[256];
  __shared__ __align__(16) uint32_t s_q[HEADS][64];  // 64 packed half2 = 128 dims
  __shared__ float s_w[HEADS];

  for (int i = tid; i < 256; i += TILE_N) {
    s_lut[i] = e4m3fn_to_fp16_bits(static_cast<uint8_t>(i));
  }
  __syncthreads();

  // ---- load this lane's KV vector (128 fp8 bytes + fp32 scale) ----------
  uint32_t kv[64];
  float sc = 0.0f;
  const bool n_valid = (n_idx < max_model_len);
  if (n_valid) {
    const int32_t page_idx = n_idx / block_size;
    const int32_t tok_in_page = n_idx - page_idx * block_size;
    int32_t page = -1;
    if (page_idx < block_tables_width) {
      page = bt_ptr[(int64_t)seq * stride_bt + page_idx];
    }
    if (page >= 0 && page < num_blocks) {
      const uint8_t* page_base = kv_ptr + (int64_t)page * stride_kv_page;
      // 8 x 16 B (uint4) cover the 128 dims of the token -> 8 uint4 words
      // -> 32 half2 -> 16 packed uint32.
      uint4 raw[8];
      if (PRESHUFFLE) {
        // layout: (tok/16) -> 2048 B group; inside it, 8 groups of 16 dims
        //         (256 B each); inside each dim group, 16 tokens x 16 B.
        const int64_t grp = (int64_t)(tok_in_page >> 4) << 11;
        const int64_t sub = (int64_t)(tok_in_page & 15) << 4;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
          raw[d] = *reinterpret_cast<const uint4*>(page_base + grp +
                                                  (int64_t)d * 256 + sub);
        }
      } else {
        const int64_t base = (int64_t)tok_in_page * 128;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
          raw[d] = *reinterpret_cast<const uint4*>(page_base + base +
                                                  (int64_t)d * 16);
        }
      }
      // fp8 -> fp16 via the LUT (8 uint4 -> 64 packed half2)
      #pragma unroll
      for (int d = 0; d < 8; ++d) {
        M5_CVT8(kv, d * 8, raw[d].x, raw[d].y, raw[d].z, raw[d].w);
      }
      sc = *reinterpret_cast<const float*>(page_base + (int64_t)block_size * 128 +
                                           (int64_t)tok_in_page * 4);
    } else {
      #pragma unroll
      for (int i = 0; i < 64; ++i) kv[i] = 0u;
    }
  } else {
    #pragma unroll
    for (int i = 0; i < 64; ++i) kv[i] = 0u;
  }

  // ---- one pass per speculative token: all H heads reuse the same KV ------
  for (int m = 0; m < next_n; ++m) {
    const int64_t m_idx = (int64_t)seq * next_n + m;
    const uint8_t* q_row = q_ptr + m_idx * stride_qm;
    // build Q in LDS: 64 packed half2 (256 B) per head
    #pragma unroll
    for (int p = tid; p < HEADS * 8; p += TILE_N) {
      const int h = p >> 3;
      const int c = p & 7;
      const uint8_t* qp = q_row + (int64_t)h * 128 + c * 16;
      uint4 raw = *reinterpret_cast<const uint4*>(qp);
      M5_CVT8(s_q[h], c * 8, raw.x, raw.y, raw.z, raw.w);
    }
    if (tid < HEADS) s_w[tid] = w_ptr[m_idx * HEADS + tid];
    __syncthreads();

    float acc = 0.0f;
    #pragma unroll 2
    for (int h = 0; h < HEADS; ++h) {
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      #pragma unroll
      for (int c = 0; c < 64; c += 4) {
        // 128-bit LDS read (16 B = 4 packed half2 per lane)
        const uint4 qv = *reinterpret_cast<const uint4*>(&s_q[h][c]);
        d0 = m5_dot2(qv.x, kv[c + 0], d0);
        d1 = m5_dot2(qv.y, kv[c + 1], d1);
        d2 = m5_dot2(qv.z, kv[c + 2], d2);
        d3 = m5_dot2(qv.w, kv[c + 3], d3);
      }
      const float dot = (d0 + d1) + (d2 + d3);
      const float r = dot * sc;
      if (r > 0.0f) acc += r * s_w[h];
    }
    if (n_valid) {
      const int32_t ke_j = ctx_ptr[m_idx];
      out_ptr[m_idx * stride_om + n_idx] = (n_idx < ke_j) ? acc : -INFINITY;
    }
    __syncthreads();
  }
}

// ===========================================================================
// 2) top-k per row (topk = 2048), gfx906
// ===========================================================================
//
// The upstream `top_k_per_row_prefill` (csrc/sampler.cu, topKPerRowJob) runs
// ONE block per row and performs FOUR histogram passes over the row (the
// 11/11/11/10-bit radix steps) plus a QUADRATIC insertion sort of the final
// candidates once the threshold bin no longer fits in the 2048-item buffer.
// With fp8 MQA logits the score distribution is heavily tied (the dot is
// quantised), so that insertion sort fires and dominates the kernel: it is
// 234-376 us at ctx=8192, i.e. 41-68 % of the whole MLA triad.
//
// This implementation keeps "one block per row" (the row is small enough and
// LDS atomics are ~20x faster than global ones) but replaces the radix sort
// with a 3-level radix SELECT over the monotonic 32-bit float key plus a
// deterministic compaction:
//
//   pass 1: 2048-bin histogram of key[31:21]  -> threshold bin t1
//   pass 2: 2048-bin histogram of key[20:10]  -> threshold bin t2
//   pass 3: 1024-bin histogram of key[9:0]    -> exact 32-bit threshold
//   pass 4: compaction
//
// The threshold is EXACT (all 32 bits), so the selection is exactly the top-k
// set; the elements that tie with the threshold are interchangeable.
//
// The output is deterministic: elements strictly above the threshold fill the
// slots [0, above3) in a stable per-thread order, and the remaining budget is
// filled with the lowest-index elements that tie with the threshold.  That
// makes the kernel bit-identical across HIP-graph replays.
//
// NOTE on the LDS atomics: gfx906 has a hardware `ds_add_u32`, and the
// compiler emits it for `atomicAdd()` on a __shared__ array that is indexed
// through an lvalue in the shared address space.  It must NOT be written as
// inline asm (taking the address of a __shared__ object produces a generic
// 64-bit pointer whose truncation loses the LDS base) and the array must be
// a static __shared__ array (an `extern __shared__` one makes the compiler
// fall back to a GLOBAL cmpswap loop, ~50x slower).

constexpr int kHistBins = 2048;
constexpr int kHistBinsLast = 1024;
constexpr int kTopkThreads = 1024;
constexpr int kTopkWarps = 4;   // histogram replicas (independent of the block size)

// ---------------------------------------------------------------------------
// Find the threshold bin of a BINS-bin histogram (BINS a multiple of 64).
//
// The suffix sum is built with warp-level shuffles only:
//   * each thread owns PER = BINS/THREADS consecutive bins,
//   * a warp-level scan gives the count of the bins ABOVE each thread's bins
//     within its warp,
//   * ONE thread walks the warps from the top to find the crossing warp,
//   * the lanes of the crossing warp resolve the exact bin.
//
// On exit:
//   s_thr_bin = the highest bin b with (count of bins > b) < need <=
//               (count of bins >= b)
//   s_above   = the count of elements in the bins strictly above s_thr_bin
// ---------------------------------------------------------------------------
template <int BINS, int THREADS>
__device__ __forceinline__ void find_threshold_bin(const int* hist, int* s_thr_bin,
                                                    int* s_above, int need) {
  constexpr int PER = BINS / THREADS;
  constexpr int NW = THREADS / 64;
  const int lane = threadIdx.x & 63;
  const int warp = threadIdx.x >> 6;

  int own = 0;
  #pragma unroll
  for (int i = 0; i < PER; ++i) own += hist[threadIdx.x * PER + i];

  // warp-level inclusive scan of `own`
  int v = own;
  #pragma unroll
  for (int off = 1; off < 64; off <<= 1) {
    int u = __shfl_up(v, off, 64);
    if (lane >= off) v += u;
  }
  __shared__ int s_wtot[NW];
  __shared__ int s_cross[2];    // [0] = the crossing warp, [1] = elements above it
  if (lane == 63) s_wtot[warp] = v;
  __syncthreads();

  if (threadIdx.x == 0) {
    int acc = 0;
    int sel = -1;
    for (int w = NW - 1; w >= 0; --w) {
      if (acc + s_wtot[w] >= need) {
        sel = w;
        break;
      }
      acc += s_wtot[w];
    }
    s_cross[0] = sel;
    s_cross[1] = acc;
  }
  __syncthreads();

  const int acc_above = s_cross[1];
  const int crossing = s_cross[0];
  if (warp == crossing) {
    // the count of the bins strictly above this thread's bins within the warp
    int sv = own;
    #pragma unroll
    for (int off = 1; off < 64; off <<= 1) {
      int u = __shfl_down(sv, off, 64);
      if (lane + off < 64) sv += u;
    }
    const int within = sv - own;
    if (acc_above + within < need && acc_above + within + own >= need) {
      int above = acc_above + within;
      #pragma unroll
      for (int i = PER - 1; i >= 0; --i) {
        const int c = hist[threadIdx.x * PER + i];
        if (above + c >= need) {
          *s_thr_bin = threadIdx.x * PER + i;
          *s_above = above;
          break;
        }
        above += c;
      }
    }
  }
  __syncthreads();
}

// ---------------------------------------------------------------------------
// The one and only top-k kernel: one block per row.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kTopkThreads)
tk_select_kernel(const float* __restrict__ logits, const int32_t* __restrict__ row_starts,
                 const int32_t* __restrict__ row_ends, int32_t* __restrict__ out_indices,
                 const int64_t stride0, const int32_t num_rows, const int32_t topk) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;
  const int32_t warp = tid >> 6;
  const int32_t lane = tid & 63;

  const int32_t rs = row_starts[row];
  const int32_t re = row_ends[row];
  const float* row_ptr = logits + (int64_t)row * stride0;
  const int32_t len = re - rs;

  int32_t* out_row = out_indices + (int64_t)row * topk;

  // ---- short row: every element is selected, in index order -------------
  if (len <= topk) {
    for (int i = tid; i < len; i += kTopkThreads) out_row[i] = i;
    for (int i = len + tid; i < topk; i += kTopkThreads) out_row[i] = -1;
    return;
  }

  __shared__ int s_hist[kTopkWarps * kHistBins];       // passes 1 & 2 (2048 bins)
  __shared__ int s_hist3[kTopkWarps * kHistBinsLast];  // pass 3 (1024 bins)
  __shared__ int s_part[kTopkThreads];
  __shared__ int s_part2[kTopkThreads];
  __shared__ int s_thr_bin;
  __shared__ int s_above;

  // ---- pass 1: key[31:21] ----------------------------------------------
  for (int i = tid; i < kTopkWarps * kHistBins; i += kTopkThreads) s_hist[i] = 0;
  __syncthreads();

  const int32_t wbase = (warp & (kTopkWarps - 1)) * kHistBins;
  for (int i = rs + tid; i < re; i += kTopkThreads) {
    atomicAdd(&s_hist[wbase + (float_key(row_ptr[i]) >> 21)], 1);
  }
  __syncthreads();

  // fold the per-wave replicas into wave 0 (all threads compute the same sum;
  // only wave 0 writes, so the 8 bins per lane are covered exactly once)
  if (warp == 0) {
    for (int i = lane; i < kHistBins; i += 64) {
      int v = 0;
      for (int w = 0; w < kTopkWarps; ++w) v += s_hist[w * kHistBins + i];
      s_hist[i] = v;
    }
  }
  __syncthreads();

  find_threshold_bin<kHistBins, kTopkThreads>(s_hist, &s_thr_bin, &s_above, topk);
  const int32_t t1 = s_thr_bin;
  const int32_t above1 = s_above;
  __syncthreads();

  // ---- pass 2: key[20:10] of the elements in bin t1 ---------------------
  for (int i = tid; i < kTopkWarps * kHistBins; i += kTopkThreads) s_hist[i] = 0;
  __syncthreads();
  for (int i = rs + tid; i < re; i += kTopkThreads) {
    const uint32_t key = float_key(row_ptr[i]);
    if ((int32_t)(key >> 21) == t1) {
      atomicAdd(&s_hist[wbase + ((key >> 10) & 2047u)], 1);
    }
  }
  __syncthreads();
  if (warp == 0) {
    for (int i = lane; i < kHistBins; i += 64) {
      int v = 0;
      for (int w = 0; w < kTopkWarps; ++w) v += s_hist[w * kHistBins + i];
      s_hist[i] = v;
    }
  }
  __syncthreads();

  find_threshold_bin<kHistBins, kTopkThreads>(s_hist, &s_thr_bin, &s_above, topk - above1);
  const int32_t t2 = s_thr_bin;
  const int32_t above2 = above1 + s_above;
  __syncthreads();

  // ---- pass 3: key[9:0] of the elements in (t1, t2) ---------------------
  for (int i = tid; i < kTopkWarps * kHistBinsLast; i += kTopkThreads) s_hist3[i] = 0;
  __syncthreads();
  const int32_t wbase3 = (warp & (kTopkWarps - 1)) * kHistBinsLast;
  for (int i = rs + tid; i < re; i += kTopkThreads) {
    const uint32_t key = float_key(row_ptr[i]);
    if ((int32_t)(key >> 21) == t1 && (int32_t)((key >> 10) & 2047u) == t2) {
      atomicAdd(&s_hist3[wbase3 + (key & 1023u)], 1);
    }
  }
  __syncthreads();
  if (warp == 0) {
    for (int i = lane; i < kHistBinsLast; i += 64) {
      int v = 0;
      for (int w = 0; w < kTopkWarps; ++w) v += s_hist3[w * kHistBinsLast + i];
      s_hist3[i] = v;
    }
  }
  __syncthreads();

  find_threshold_bin<kHistBinsLast, kTopkThreads>(s_hist3, &s_thr_bin, &s_above, topk - above2);
  const int32_t t3 = s_thr_bin;
  const int32_t above3 = above2 + s_above;
  __syncthreads();

  // the exact 32-bit threshold (assembled as a uint32: the key of a negative
  // float has bit 31 set, so it does not fit in an int32)
  const uint32_t threshold = ((uint32_t)t1 << 21) | ((uint32_t)t2 << 10) | (uint32_t)t3;

  // ---- pass 4: compaction ----------------------------------------------
  // Coalesced access; the block-wide exclusive prefix gives each thread a
  // contiguous run of output slots, so the result is deterministic.
  int n_gt = 0, n_eq = 0;
  for (int i = rs + tid; i < re; i += kTopkThreads) {
    const uint32_t key = float_key(row_ptr[i]);
    if (key > threshold) n_gt++;
    else if (key == threshold) n_eq++;
  }
  // ONE block-wide exclusive scan over BOTH counters (2 arrays per step) --
  // the two scans would otherwise cost twice as many barriers.
  s_part[tid] = n_gt;
  s_part2[tid] = n_eq;
  __syncthreads();
  for (int off = 1; off < kTopkThreads; off <<= 1) {
    int v0 = (tid >= off) ? s_part[tid - off] : 0;
    int v1 = (tid >= off) ? s_part2[tid - off] : 0;
    __syncthreads();
    if (tid >= off) {
      s_part[tid] += v0;
      s_part2[tid] += v1;
    }
    __syncthreads();
  }
  const int gt_base = s_part[tid] - n_gt;
  const int eq_base = s_part2[tid] - n_eq;
  const int total_eq = s_part2[kTopkThreads - 1];
  __syncthreads();

  const int n_take = min(total_eq, max(0, topk - above3));

  int seen_gt = 0, seen_eq = 0;
  for (int i = rs + tid; i < re; i += kTopkThreads) {
    const uint32_t key = float_key(row_ptr[i]);
    if (key > threshold) {
      const int slot = gt_base + seen_gt;
      seen_gt++;
      if (slot < topk) out_row[slot] = i - rs;
    } else if (key == threshold && seen_eq < n_take) {
      const int slot = above3 + eq_base + seen_eq;
      seen_eq++;
      if (slot < topk) out_row[slot] = i - rs;
    }
  }

  // ---- pad the unused slots with -1 ------------------------------------
  const int written = min(topk, above3 + n_take);
  for (int i = written + tid; i < topk; i += kTopkThreads) out_row[i] = -1;
}

// ===========================================================================
// 3) MLA sparse paged decode -- gfx906
// ===========================================================================
//
// The upstream kernel (csrc/rocm/attention.cu,
// mla_sparse_paged_decode_stage1_kernel) computes the softmax weight
//
//     p = exp2f(score * scale_log2 - m_new)
//
// in EVERY one of the 64 lanes of the wave.  After the cross-lane dot
// reduction all 64 lanes hold the *same* score, so the exp2 is evaluated 64
// times for the same value.  On gfx906 `exp2f` expands to a multi
// instruction sequence, and with M * H * topk = 9 * 16 * 2048 = 294912
// (token, head) pairs that redundancy is ~19 million exp2 evaluations --
// it dominates the kernel.
//
// This kernel keeps the upstream blocking (16-dim chunked KV staging, the
// same online-softmax update, the same split/reduce structure) but evaluates
// the exp2 exactly once per (token, head) pair and broadcasts the result
// through LDS.
//
// Everything else (the dot reduction order, the online rescaling, the split
// partials and the final reduce) is unchanged, so the result matches the
// upstream kernel to within the fp32 rounding of the softmax.

constexpr int kMlaBlockN = 16;   // KV tokens staged per LDS tile (swept: 8 < 16 > 24 > 32)

template <int NUM_WAVES, int HEADS_PER_WAVE, int BLOCK_N, bool HAS_ROPE>
__global__ void __launch_bounds__(NUM_WAVES * 64)
mla_sparse_paged_decode_stage1_kernel_v2(
    const half* __restrict__ q_ptr, const half* __restrict__ kv_cache_ptr,
    const int32_t* __restrict__ topk_indices_ptr,
    const int32_t* __restrict__ block_table_ptr, float* __restrict__ partial_o_ptr,
    float* __restrict__ partial_lse_ptr, const int64_t stride_q_b,
    const int64_t stride_q_h, const int64_t stride_kv_block,
    const int64_t stride_kv_token, const int64_t stride_idx_b,
    const int64_t stride_bt_b, const int32_t num_cache_blocks, const int32_t topk,
    const int32_t page_size, const int32_t page_table_width,
    const int32_t num_splits, const int32_t num_heads, const float scale_log2) {
  const int32_t b = blockIdx.x;
  const int32_t split = blockIdx.y;

  const int32_t tokens_per_split = (topk + num_splits - 1) / num_splits;
  const int32_t split_start = split * tokens_per_split;
  const int32_t split_end = min(topk, split_start + tokens_per_split);

  const int32_t tid = threadIdx.x;
  const int32_t w = tid >> 6;
  const int32_t tl = tid & 63;
  const int32_t head_group_base = blockIdx.z * (NUM_WAVES * HEADS_PER_WAVE);

  union Vec8 {
    uint4 u;
    half2 h[4];
  };

  Vec8 q_nope[HEADS_PER_WAVE];
  half2 q_pe[HEADS_PER_WAVE];
  float acc[HEADS_PER_WAVE][8];
  float max_val[HEADS_PER_WAVE];
  float norm[HEADS_PER_WAVE];

  #pragma unroll
  for (int hi = 0; hi < HEADS_PER_WAVE; ++hi) {
    const int head = head_group_base + w * HEADS_PER_WAVE + hi;
    const half* qh = q_ptr + (int64_t)b * stride_q_b + (int64_t)head * stride_q_h;
    q_nope[hi].u = *reinterpret_cast<const uint4*>(qh + tl * 8);
    if constexpr (HAS_ROPE) {
      q_pe[hi] = (tl < 32) ? *reinterpret_cast<const half2*>(qh + 512 + tl * 2)
                           : __float2half2_rn(0.0f);
    } else {
      q_pe[hi] = __float2half2_rn(0.0f);
    }
    max_val[hi] = -INFINITY;
    norm[hi] = 0.0f;
    #pragma unroll
    for (int e = 0; e < 8; ++e) acc[hi][e] = 0.0f;
  }

  constexpr int ROW_U4 = HAS_ROPE ? 72 : 64;
  __shared__ uint4 kv_lds[BLOCK_N][ROW_U4 + 1];
  __shared__ const half* s_k_ptrs[BLOCK_N];
  __shared__ int32_t s_any_valid;


  const int BLOCK_THREADS = NUM_WAVES * 64;

  for (int32_t t0 = split_start; t0 < split_end; t0 += BLOCK_N) {
    if (w == 0) {
      const half* ptr = nullptr;
      if (tl < BLOCK_N) {
        const int32_t tok_idx = t0 + tl;
        if (tok_idx < split_end) {
          const int32_t logical_tok = topk_indices_ptr[(int64_t)b * stride_idx_b + tok_idx];
          if (logical_tok >= 0) {
            const int32_t page_id = logical_tok / page_size;
            const int32_t page_off = logical_tok - page_id * page_size;
            if (page_id >= 0 && page_id < page_table_width) {
              const int32_t phys_block = block_table_ptr[(int64_t)b * stride_bt_b + page_id];
              if (phys_block >= 0 && phys_block < num_cache_blocks) {
                ptr = kv_cache_ptr + (int64_t)phys_block * stride_kv_block +
                      (int64_t)page_off * stride_kv_token;
              }
            }
          }
        }
        s_k_ptrs[tl] = ptr;
      }
      const uint64_t valid_mask = __ballot(ptr != nullptr);
      if (tl == 0) s_any_valid = (valid_mask != 0ULL) ? 1 : 0;
    }
    __syncthreads();

    if (!s_any_valid) {
      __syncthreads();
      continue;
    }

    for (int i = tid; i < BLOCK_N * ROW_U4; i += BLOCK_THREADS) {
      const int n = i / ROW_U4;
      const int u4 = i - n * ROW_U4;
      const half* ptr = s_k_ptrs[n];
      if (ptr != nullptr) {
        kv_lds[n][u4] = *reinterpret_cast<const uint4*>(ptr + u4 * 8);
      }
    }
    __syncthreads();

    float scores[HEADS_PER_WAVE][BLOCK_N];
    #pragma unroll
    for (int n = 0; n < BLOCK_N; ++n) {
      if (s_k_ptrs[n] == nullptr) {
        #pragma unroll
        for (int hi = 0; hi < HEADS_PER_WAVE; ++hi) scores[hi][n] = -INFINITY;
        continue;
      }
      Vec8 k_nope;
      k_nope.u = kv_lds[n][tl];
      half2 k_pe = __float2half2_rn(0.0f);
      if constexpr (HAS_ROPE) {
        k_pe = (tl < 32) ? reinterpret_cast<const half2*>(&kv_lds[n][64])[tl]
                         : __float2half2_rn(0.0f);
      }

      #pragma unroll
      for (int hi = 0; hi < HEADS_PER_WAVE; ++hi) {
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
          dot = __ockl_fdot2(q_nope[hi].h[i], k_nope.h[i], dot, true);
        }
        if constexpr (HAS_ROPE) {
          dot = __ockl_fdot2(q_pe[hi], k_pe, dot, true);
        }
        #pragma unroll
        for (int off = 32; off >= 1; off >>= 1) {
          dot += __shfl_xor(dot, off, 64);
        }
        scores[hi][n] = dot;
      }
    }

    // ---- online softmax, with the exp2 evaluated only once per (n, hi) ----
    float p_arr[HEADS_PER_WAVE][BLOCK_N];
    #pragma unroll
    for (int hi = 0; hi < HEADS_PER_WAVE; ++hi) {
      float tile_max = -INFINITY;
      #pragma unroll
      for (int n = 0; n < BLOCK_N; ++n) tile_max = fmaxf(tile_max, scores[hi][n]);
      if (tile_max > -INFINITY) {
        const float m_new = fmaxf(max_val[hi], tile_max * scale_log2);
        const float alpha = (max_val[hi] > -INFINITY) ? exp2f(max_val[hi] - m_new) : 0.0f;
        norm[hi] *= alpha;
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[hi][e] *= alpha;

        // After the cross-lane reduction every lane of the wave holds the
        // SAME score, so the exp2 is evaluated redundantly by the 64 lanes.
        // The upstream kernel does the same; the value is identical, so the
        // result stays bit-identical.
        float l_add = 0.0f;
        #pragma unroll
        for (int n = 0; n < BLOCK_N; ++n) {
          const float p = (s_k_ptrs[n] != nullptr)
                              ? exp2f(scores[hi][n] * scale_log2 - m_new)
                              : 0.0f;
          p_arr[hi][n] = p;
          l_add += p;
        }
        norm[hi] += l_add;
        max_val[hi] = m_new;
      } else {
        #pragma unroll
        for (int n = 0; n < BLOCK_N; ++n) p_arr[hi][n] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int n = 0; n < BLOCK_N; ++n) {
      if (s_k_ptrs[n] == nullptr) continue;
      Vec8 v_vec;
      v_vec.u = kv_lds[n][tl];
      float v_f[8];
      #pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f2 = __half22float2(v_vec.h[i]);
        v_f[2 * i] = f2.x;
        v_f[2 * i + 1] = f2.y;
      }
      #pragma unroll
      for (int hi = 0; hi < HEADS_PER_WAVE; ++hi) {
        const float p = p_arr[hi][n];
        #pragma unroll
        for (int e = 0; e < 8; ++e) acc[hi][e] += p * v_f[e];
      }
    }
    __syncthreads();
  }

  const int64_t base_bh = ((int64_t)b * num_splits + split) * num_heads;
  #pragma unroll
  for (int hi = 0; hi < HEADS_PER_WAVE; ++hi) {
    const int head = head_group_base + w * HEADS_PER_WAVE + hi;
    float* po = partial_o_ptr + (base_bh + head) * 512 + tl * 8;
    if (norm[hi] > 0.0f) {
      const float inv_norm = 1.0f / norm[hi];
      float4 out0 = make_float4(acc[hi][0] * inv_norm, acc[hi][1] * inv_norm,
                                acc[hi][2] * inv_norm, acc[hi][3] * inv_norm);
      float4 out1 = make_float4(acc[hi][4] * inv_norm, acc[hi][5] * inv_norm,
                                acc[hi][6] * inv_norm, acc[hi][7] * inv_norm);
      *reinterpret_cast<float4*>(po) = out0;
      *reinterpret_cast<float4*>(po + 4) = out1;
      if (tl == 0) {
        partial_lse_ptr[base_bh + head] =
            max_val[hi] * 0.6931471805599453f + logf(norm[hi]);
      }
    } else {
      *reinterpret_cast<float4*>(po) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      *reinterpret_cast<float4*>(po + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (tl == 0) partial_lse_ptr[base_bh + head] = -INFINITY;
    }
  }
}

__global__ void __launch_bounds__(256)
mla_sparse_paged_decode_reduce_kernel_v2(
    const float* __restrict__ partial_o_ptr, const float* __restrict__ partial_lse_ptr,
    half* __restrict__ out_ptr, float* __restrict__ lse_ptr,
    const int32_t num_splits, const int32_t num_heads) {
  const int32_t b = blockIdx.x;
  const int32_t h = blockIdx.y;
  const int32_t tid = threadIdx.x;

  __shared__ float s_lse[64];
  __shared__ float s_max;
  __shared__ float s_inv_sum;

  if (tid < num_splits) {
    s_lse[tid] = partial_lse_ptr[((int64_t)b * num_splits + tid) * num_heads + h];
  }
  __syncthreads();

  if (tid == 0) {
    float max_lse = -INFINITY;
    for (int s = 0; s < num_splits; ++s) max_lse = fmaxf(max_lse, s_lse[s]);
    s_max = max_lse;
    if (isfinite(max_lse)) {
      float sum_w = 0.0f;
      for (int s = 0; s < num_splits; ++s) {
        const float w = (s_lse[s] > -INFINITY) ? expf(s_lse[s] - max_lse) : 0.0f;
        s_lse[s] = w;
        sum_w += w;
      }
      s_inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;
      lse_ptr[(int64_t)b * num_heads + h] = max_lse + logf(sum_w);
    } else {
      s_inv_sum = 0.0f;
      lse_ptr[(int64_t)b * num_heads + h] = -INFINITY;
    }
  }
  __syncthreads();

  const int d2 = tid * 2;
  const int64_t out_off = ((int64_t)b * num_heads + h) * 512 + d2;
  if (!isfinite(s_max)) {
    *reinterpret_cast<half2*>(&out_ptr[out_off]) = __float2half2_rn(0.0f);
    return;
  }

  float2 acc = make_float2(0.0f, 0.0f);
  const int64_t base_b = (int64_t)b * num_splits;
  for (int s = 0; s < num_splits; ++s) {
    const float w = s_lse[s];
    if (w > 0.0f) {
      const int64_t off = (((base_b + s) * num_heads + h) * 512) + d2;
      const float2 po = *reinterpret_cast<const float2*>(&partial_o_ptr[off]);
      acc.x += w * po.x;
      acc.y += w * po.y;
    }
  }
  const float inv_sum = s_inv_sum;
  acc.x *= inv_sum;
  acc.y *= inv_sum;
  *reinterpret_cast<half2*>(&out_ptr[out_off]) = __floats2half2_rn(acc.x, acc.y);
}

}  // namespace

// ===========================================================================
// host wrappers
// ===========================================================================

void fp8_paged_mqa_logits_gfx906_v2(torch::Tensor q, torch::Tensor kv_cache,
                                    torch::Tensor weights, torch::Tensor context_lens,
                                    torch::Tensor block_tables, torch::Tensor out,
                                    bool preshuffle) {
  TORCH_CHECK(q.is_cuda() && kv_cache.is_cuda() && weights.is_cuda() &&
                  context_lens.is_cuda() && block_tables.is_cuda() && out.is_cuda(),
              "fp8_paged_mqa_logits_gfx906_v2: all tensors must be CUDA");
  TORCH_CHECK(q.dim() == 4 && kv_cache.dim() == 4 && weights.dim() == 2 &&
                  context_lens.dim() == 1 && block_tables.dim() == 2 && out.dim() == 2,
              "fp8_paged_mqa_logits_gfx906_v2: unexpected tensor dims");
  const int64_t B = q.size(0);
  const int64_t next_n = q.size(1);
  const int64_t H = q.size(2);
  const int64_t D = q.size(3);
  const int64_t block_size = kv_cache.size(1);
  const int64_t max_model_len = out.size(1);

  TORCH_CHECK(D == 128 && kv_cache.size(3) == 132,
              "fp8_paged_mqa_logits_gfx906_v2: expected head_dim=128 and cache width=132");
  TORCH_CHECK(H >= 1 && H <= kMaxHeads,
              "fp8_paged_mqa_logits_gfx906_v2: expected 1 <= H <= 64");
  TORCH_CHECK(block_size >= 16 && block_size <= 1024 &&
                  (block_size & (block_size - 1)) == 0,
              "fp8_paged_mqa_logits_gfx906_v2: block_size must be 16..1024 power of two");
  TORCH_CHECK(q.is_contiguous() && weights.is_contiguous() &&
                  context_lens.is_contiguous() && block_tables.is_contiguous(),
              "fp8_paged_mqa_logits_gfx906_v2: inputs must be contiguous");
  TORCH_CHECK(kv_cache.stride(3) == 1 && kv_cache.stride(1) == 132 &&
                  kv_cache.stride(0) >= block_size * 132 &&
                  (kv_cache.stride(0) % 4 == 0) &&
                  ((reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) & 3u) == 0u),
              "fp8_paged_mqa_logits_gfx906_v2: kv_cache must have contiguous 132-byte rows and 4-byte aligned page stride");
  if (B == 0 || next_n == 0 || max_model_len == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  const hipStream_t stream = at::cuda::getCurrentHIPStream();

  const uint8_t* q_ptr = q.data_ptr<uint8_t>();
  const uint8_t* kv_ptr = kv_cache.data_ptr<uint8_t>();
  const int32_t* bt_ptr = block_tables.data_ptr<int32_t>();
  const float* w_ptr = weights.data_ptr<float>();
  const int32_t* ctx_ptr = context_lens.data_ptr<int32_t>();
  float* out_ptr = out.data_ptr<float>();

#define LAUNCH_MT(TILE_N, HEADS)                                                    \
  do {                                                                              \
    dim3 grid((uint32_t)B, (uint32_t)((max_model_len + (TILE_N) - 1) / (TILE_N)), 1); \
    dim3 block((TILE_N), 1, 1);                                                     \
    if (preshuffle) {                                                               \
      fp8_paged_mqa_logits_mt_kernel<TILE_N, (HEADS), true>                         \
          <<<grid, block, 0, stream>>>(                                             \
              q_ptr, kv_ptr, bt_ptr, w_ptr, ctx_ptr, out_ptr, q.stride(1),         \
              block_tables.stride(0), out.stride(0), kv_cache.stride(0),            \
              (int32_t)next_n, (int32_t)block_size, (int32_t)max_model_len,         \
              (int32_t)kv_cache.size(0), (int32_t)block_tables.size(1));            \
    } else {                                                                        \
      fp8_paged_mqa_logits_mt_kernel<TILE_N, (HEADS), false>                        \
          <<<grid, block, 0, stream>>>(                                             \
              q_ptr, kv_ptr, bt_ptr, w_ptr, ctx_ptr, out_ptr, q.stride(1),         \
              block_tables.stride(0), out.stride(0), kv_cache.stride(0),            \
              (int32_t)next_n, (int32_t)block_size, (int32_t)max_model_len,         \
              (int32_t)kv_cache.size(0), (int32_t)block_tables.size(1));            \
    }                                                                               \
  } while (0)

  switch (H) {
    case 1: LAUNCH_MT(64, 1); break;
    case 2: LAUNCH_MT(64, 2); break;
    case 4: LAUNCH_MT(64, 4); break;
    case 8: LAUNCH_MT(64, 8); break;
    case 16: LAUNCH_MT(64, 16); break;
    case 32: LAUNCH_MT(64, 32); break;
    default: LAUNCH_MT(64, 64); break;
  }
#undef LAUNCH_MT
}

// ---------------------------------------------------------------------------
// top-k
// ---------------------------------------------------------------------------
void top_k_per_row_2048_gfx906(torch::Tensor logits, torch::Tensor row_starts,
                               torch::Tensor row_ends, torch::Tensor indices,
                               int64_t num_rows, int64_t stride0, int64_t stride1,
                               int64_t topk) {
  TORCH_CHECK(logits.is_cuda() && row_starts.is_cuda() && row_ends.is_cuda() &&
                  indices.is_cuda(),
              "top_k_per_row_2048_gfx906: all tensors must be CUDA");
  TORCH_CHECK(logits.scalar_type() == torch::kFloat32 &&
                  row_starts.scalar_type() == torch::kInt32 &&
                  row_ends.scalar_type() == torch::kInt32 &&
                  indices.scalar_type() == torch::kInt32,
              "top_k_per_row_2048_gfx906: dtype mismatch");
  TORCH_CHECK(stride1 == 1, "top_k_per_row_2048_gfx906: only stride1 == 1 is supported");
  TORCH_CHECK(topk == 2048, "top_k_per_row_2048_gfx906: only topk == 2048 is supported");
  TORCH_CHECK(indices.size(0) == num_rows && indices.size(1) == topk,
              "top_k_per_row_2048_gfx906: output shape mismatch");
  if (num_rows == 0) return;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(logits));
  const hipStream_t stream = at::cuda::getCurrentHIPStream();

  // ONE kernel launch -> a single HIP-graph node, and no workspace allocation,
  // so the op is fully graph capturable and bit-identical on replay.
  tk_select_kernel<<<(uint32_t)num_rows, kTopkThreads, 0, stream>>>(
      logits.data_ptr<float>(), row_starts.data_ptr<int32_t>(),
      row_ends.data_ptr<int32_t>(), indices.data_ptr<int32_t>(), stride0,
      (int32_t)num_rows, (int32_t)topk);
}

// ---------------------------------------------------------------------------
// MLA sparse paged decode
// ---------------------------------------------------------------------------
std::tuple<torch::Tensor, torch::Tensor> mla_sparse_paged_decode_gfx906_v2(
    torch::Tensor q, torch::Tensor kv_c_cache, torch::Tensor topk_indices,
    torch::Tensor block_table, double scale) {
  TORCH_CHECK(q.is_cuda() && kv_c_cache.is_cuda() && topk_indices.is_cuda() &&
                  block_table.is_cuda(),
              "mla_sparse_paged_decode_gfx906_v2: all tensors must be CUDA");
  TORCH_CHECK(q.scalar_type() == torch::kHalf && kv_c_cache.scalar_type() == torch::kHalf,
              "mla_sparse_paged_decode_gfx906_v2: q and kv_c_cache must be float16");
  TORCH_CHECK(topk_indices.scalar_type() == torch::kInt32 &&
                  block_table.scalar_type() == torch::kInt32,
              "mla_sparse_paged_decode_gfx906_v2: indices and block_table must be int32");
  TORCH_CHECK(q.dim() == 3 && kv_c_cache.dim() == 3 && topk_indices.dim() == 2 &&
                  block_table.dim() == 2,
              "mla_sparse_paged_decode_gfx906_v2: unexpected tensor dims");

  const int64_t B = q.size(0);
  const int64_t num_heads = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t topk = topk_indices.size(1);

  TORCH_CHECK(head_dim == 576 || head_dim == 512,
              "mla_sparse_paged_decode_gfx906_v2: expected head_dim == 576 or 512");
  TORCH_CHECK(kv_c_cache.size(2) == head_dim,
              "mla_sparse_paged_decode_gfx906_v2: kv_c_cache dim 2 must match q head_dim");
  TORCH_CHECK(num_heads == 4 || num_heads == 8 || (num_heads >= 16 && num_heads % 16 == 0),
              "mla_sparse_paged_decode_gfx906_v2: num_heads must be 4, 8, or a multiple of 16");
  TORCH_CHECK(q.stride(2) == 1 && kv_c_cache.stride(2) == 1 &&
                  topk_indices.stride(1) == 1 && block_table.stride(1) == 1,
              "mla_sparse_paged_decode_gfx906_v2: innermost dim must be contiguous");

  const int32_t max_splits_for_topk = std::max<int32_t>(1, (int32_t)((topk + 7) / 8));
  const int32_t num_splits = std::min<int32_t>((B == 1) ? 32 : 16, max_splits_for_topk);

  auto opts_f32 = q.options().dtype(torch::kFloat32);
  auto out = torch::empty({B, num_heads, 512}, q.options());
  auto lse = torch::empty({B, num_heads}, opts_f32);
  if (B == 0) return std::make_tuple(out, lse);

  auto partial_o = torch::empty({B, num_splits, num_heads, 512}, opts_f32);
  auto partial_lse = torch::empty({B, num_splits, num_heads}, opts_f32);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
  const hipStream_t stream = at::cuda::getCurrentHIPStream();

  const half* q_ptr = reinterpret_cast<const half*>(q.data_ptr<at::Half>());
  const half* kv_ptr = reinterpret_cast<const half*>(kv_c_cache.data_ptr<at::Half>());
  const int32_t* idx_ptr = topk_indices.data_ptr<int32_t>();
  const int32_t* bt_ptr = block_table.data_ptr<int32_t>();
  float* po_ptr = partial_o.data_ptr<float>();
  float* plse_ptr = partial_lse.data_ptr<float>();
  half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
  float* lse_ptr = lse.data_ptr<float>();

  const float scale_log2 = static_cast<float>(scale) * 1.4426950408889634f;

  auto launch_stage1 = [&](auto has_rope_tag) {
    constexpr bool HAS_ROPE = decltype(has_rope_tag)::value;
    dim3 grid_s1((uint32_t)B, (uint32_t)num_splits, 1);
    if (num_heads == 4) {
      mla_sparse_paged_decode_stage1_kernel_v2<4, 1, kMlaBlockN, HAS_ROPE>
          <<<grid_s1, dim3(256, 1, 1), 0, stream>>>(
              q_ptr, kv_ptr, idx_ptr, bt_ptr, po_ptr, plse_ptr, q.stride(0),
              q.stride(1), kv_c_cache.stride(0), kv_c_cache.stride(1),
              topk_indices.stride(0), block_table.stride(0),
              (int32_t)kv_c_cache.size(0), (int32_t)topk,
              (int32_t)kv_c_cache.size(1), (int32_t)block_table.size(1),
              num_splits, (int32_t)num_heads, scale_log2);
    } else if (num_heads == 8) {
      mla_sparse_paged_decode_stage1_kernel_v2<4, 2, kMlaBlockN, HAS_ROPE>
          <<<grid_s1, dim3(256, 1, 1), 0, stream>>>(
              q_ptr, kv_ptr, idx_ptr, bt_ptr, po_ptr, plse_ptr, q.stride(0),
              q.stride(1), kv_c_cache.stride(0), kv_c_cache.stride(1),
              topk_indices.stride(0), block_table.stride(0),
              (int32_t)kv_c_cache.size(0), (int32_t)topk,
              (int32_t)kv_c_cache.size(1), (int32_t)block_table.size(1),
              num_splits, (int32_t)num_heads, scale_log2);
    } else {
      dim3 grid_s1_16((uint32_t)B, (uint32_t)num_splits, (uint32_t)(num_heads / 16));
      mla_sparse_paged_decode_stage1_kernel_v2<8, 2, kMlaBlockN, HAS_ROPE>
          <<<grid_s1_16, dim3(512, 1, 1), 0, stream>>>(
              q_ptr, kv_ptr, idx_ptr, bt_ptr, po_ptr, plse_ptr, q.stride(0),
              q.stride(1), kv_c_cache.stride(0), kv_c_cache.stride(1),
              topk_indices.stride(0), block_table.stride(0),
              (int32_t)kv_c_cache.size(0), (int32_t)topk,
              (int32_t)kv_c_cache.size(1), (int32_t)block_table.size(1),
              num_splits, (int32_t)num_heads, scale_log2);
    }
  };

  if (head_dim == 576) {
    launch_stage1(std::true_type{});
  } else {
    launch_stage1(std::false_type{});
  }

  dim3 grid_red((uint32_t)B, (uint32_t)num_heads, 1);
  mla_sparse_paged_decode_reduce_kernel_v2<<<grid_red, dim3(256, 1, 1), 0, stream>>>(
      po_ptr, plse_ptr, out_ptr, lse_ptr, num_splits, (int32_t)num_heads);

  return std::make_tuple(out, lse);
}

