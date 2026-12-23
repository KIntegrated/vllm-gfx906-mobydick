// SPDX-License-Identifier: MIT
// Ported from DodoidOfficial/project-906 (MIT),
// https://github.com/DodoidOfficial/project-906
//
// Milestone 4 (gfx906 / MI50 / wave64) skinny-M FP16 GEMM kernel.
//
//   out[M, N] = x[M, K] @ w[N, K].T      (x, w, out all float16)
//
// Target shapes are the GLM-5.3-Flash + DSpark skinny-M decode projections:
//   LM_head        K=4096  N=38720   M in {1,3,4,5,8,9}
//   DSpark fc      K=24576 N=4096    M in {4,8}
//   KDA in_proj    K=4096  N=6416    M in {1,3,5,9}
//   KDA out_proj / DSpark qkv,o,gu,dn  K=4096 N=3072/6144, K=3072 N=4096
//
// At M <= 9 the problem is purely memory-bandwidth bound: the weight matrix
// (N*K*2 bytes) has to be streamed exactly once and the arithmetic intensity
// is M FLOP/byte.  rocBLAS picks generic GEMM tiles for such shapes and only
// reaches ~30-45% of the MI50's HBM bandwidth.
//
// ===========================================================================
// Design
// ===========================================================================
//
// One wave64 per tile of columns.  The wave is split into NT groups of
// LPR = 64/NT lanes; every group owns one output column `n` and its LPR
// lanes split the K dimension.  Because the lanes of a group walk K
// together, the weight reads of a group are one contiguous LPR*16 byte
// segment of a weight row -> perfectly coalesced.
//
//   * each lane keeps NCOL*MT FP32 accumulators in registers;
//   * the LPR partial sums of a group are merged at the very end with
//     __shfl_xor butterflies (log2(LPR) steps, no global traffic, no
//     atomics, fully deterministic -> HIP graph replays are bit identical);
//   * FP16 pairs are multiplied with the gfx906 native `v_dot2_f32_f16`
//     (packed FP16 x FP16 -> FP32 accumulate) instruction.
//
// ---------------------------------------------------------------------------
// The activation (x) traffic -- the thing that actually decides performance
// ---------------------------------------------------------------------------
//
// A naive implementation loads x[m][k] from global memory once per x row per
// K chunk, i.e. M times per chunk per column group.  The activation tile is
// M*K*2 bytes (72 KB at M=9, K=4096) and does not fit into the 32 KB L1; the
// streaming weight matrix evicts it from L2 as well, so those "cached" loads
// degenerate into HBM traffic that *dwarfs* the weight traffic:
//
//     x traffic = (N/NT) * M * K * 2  vs.  W traffic = N * K * 2
//
// Measured on the MI50 that costs a factor of ~12 at M=9 (9127 us with x
// re-read vs. 758 us with x held in registers).
//
// The kernel therefore
//
//   1. stages the activation chunk **once** into LDS, cooperatively, by the
//      whole wave.  Every group of the wave needs exactly the same chunk, so
//      the HBM traffic for x drops to M*K*2 bytes per wave, i.e. M/NT of the
//      weight traffic for NCOL=1 and M/(NT*NCOL) for NCOL columns per wave.
//
//   2. reads the staged chunk back **once per x row** and keeps it in
//      registers while it is multiplied into all NCOL columns of the wave.
//      This keeps the LDS read traffic at MT reads per chunk no matter how
//      many columns the wave covers.  (LDS read traffic was the second
//      bottleneck: reading x once per column made the kernel LDS-bound.)
//
//   3. amortises the barrier by staging U K-chunks at a time.
//
// The result is a kernel whose runtime is essentially independent of M and
// limited by the HBM weight stream.
//
// The kernel is deterministic (fixed reduction order, no atomics), so HIP
// graph capture/replay is bit-identical.

#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int kWave = 64;

// ---------------------------------------------------------------------------
// gfx906 native packed FP16 dot product: d = c + a[0]*b[0] + a[1]*b[1]
// (a and b are each a packed half2 held in a 32-bit VGPR).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fma2_f32_f16(unsigned a, unsigned b, float c) {
  float d;
  asm("v_dot2_f32_f16 %0, %1, %2, %3" : "=v"(d) : "v"(a), "v"(b), "v"(c));
  return d;
}

// dot product of two 8-half (16 B) vectors -> 8 MACs, FP32 accumulate.
__device__ __forceinline__ float dot8_f32_f16(const uint4& a, const uint4& b) {
  float s = 0.0f;
  s = fma2_f32_f16(a.x, b.x, s);
  s = fma2_f32_f16(a.y, b.y, s);
  s = fma2_f32_f16(a.z, b.z, s);
  s = fma2_f32_f16(a.w, b.w, s);
  return s;
}

// ---------------------------------------------------------------------------
// main kernel
//
//   MT   : compile time number of x-rows (M)
//   NT   : number of column groups per wave (columns handled concurrently)
//   U    : number of K-chunks staged into LDS at once
//   NCOL : number of columns per group (the wave covers NT*NCOL columns)
//   LDSX : 1 = stage the activations in LDS (needed for large M), 0 = read the
//          activations straight from global memory (cheaper for small M,
//          where the activation tile still fits into L1).
//
// Block = 64 threads (one wave64), grid = ceil(N / (NT*NCOL)).
// ---------------------------------------------------------------------------
template <int MT, int NT, int U, int NCOL, int LDSX, int MINB>
__global__ __launch_bounds__(64, MINB) void gemv_skinny_kernel(
    const __half* __restrict__ X, const __half* __restrict__ W,
    __half* __restrict__ O, int M, int N, int K) {
  constexpr int LPR = kWave / NT;   // lanes per column group
  constexpr int CH = 8;             // halves per 128-bit load
  constexpr int STEP = LPR * CH;    // halves consumed per K-chunk

  const int tid = threadIdx.x;
  const int kl = tid & (LPR - 1);   // K-chunk index inside the group
  const int g = tid / LPR;          // group id
  const int n_base = blockIdx.x * (NT * NCOL);

  // ---- LDS staging area for the activation chunks ------------------------
  // gfx906 gives a workgroup at most 32 KB of LDS; keep the tile well below
  // that so that several waves can be resident.
  constexpr int kMaxTile = 8192;                 // halves (16 KB)
  constexpr int kTileCap = (kMaxTile / (MT * STEP)) > 0 ? (kMaxTile / (MT * STEP)) : 1;
  constexpr int U_ = (U < kTileCap) ? U : kTileCap;
  __shared__ __half sx[MT][STEP * U_];

  const int full = K / STEP;
  const int ktail = K - full * STEP;            // leftover halves

  float acc[NCOL][MT];
#pragma unroll
  for (int c = 0; c < NCOL; ++c) {
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[c][m] = 0.0f;
  }

  // number of 16 B chunks of the activation tile that have to be copied
  constexpr int NCHUNK = MT * (STEP / CH) * U_;

  int it = 0;
  for (; it + U_ <= full; it += U_) {
    // ---- stage U_ activation chunks into LDS (once per wave) --------------
    if (LDSX) {
      for (int c = tid; c < NCHUNK; c += 64) {
        constexpr int PER = STEP / CH;            // 16 B chunks per (m, chunk)
        const int chunk = c / (PER * MT);
        const int rem = c % (PER * MT);
        const int m = rem / PER;
        const int off_in = (rem % PER) * CH;
        const int off = (it + chunk) * STEP + off_in;
        if (off + CH <= K) {
          *reinterpret_cast<uint4*>(&sx[m][chunk * STEP + off_in]) =
              *reinterpret_cast<const uint4*>(X + static_cast<long long>(m) * K + off);
        }
      }
      __syncthreads();
    }

    // ---- weight stream + dot product -------------------------------------
#pragma unroll
    for (int u = 0; u < U_; ++u) {
      // the NCOL weight vectors of this chunk live in registers while the
      // activation values are broadcast from LDS
      uint4 wv[NCOL];
#pragma unroll
      for (int c = 0; c < NCOL; ++c) {
        const int n = n_base + g * NCOL + c;
        // N is not necessarily a multiple of the tile size -> clamp the
        // row so that the load stays inside the weight matrix.  The
        // epilogue discards the result of the out-of-range columns.
        const int nc = (n < N) ? n : (N - 1);
        const __half* wp =
            W + static_cast<long long>(nc) * K + (it + u) * STEP + kl * CH;
        wv[c] = *reinterpret_cast<const uint4*>(wp);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        // one activation read per x row, reused by all NCOL columns
        const uint4 xv = LDSX
            ? *reinterpret_cast<const uint4*>(&sx[m][u * STEP + kl * CH])
            : *reinterpret_cast<const uint4*>(
                  X + static_cast<long long>(m) * K + (it + u) * STEP + kl * CH);
#pragma unroll
        for (int c = 0; c < NCOL; ++c) acc[c][m] += dot8_f32_f16(wv[c], xv);
      }
    }
    if (LDSX) __syncthreads();
  }

  // ---- remaining chunks (full % U_ != 0) ---------------------------------
  for (; it < full; ++it) {
    const int kbase = it * STEP;
    if (LDSX) {
      for (int c = tid; c < MT * (STEP / CH); c += 64) {
        constexpr int PER = STEP / CH;
        const int m = c / PER;
        const int off_in = (c % PER) * CH;
        if (kbase + off_in + CH <= K) {
          *reinterpret_cast<uint4*>(&sx[m][off_in]) =
              *reinterpret_cast<const uint4*>(X + static_cast<long long>(m) * K + kbase + off_in);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < NCOL; ++c) {
      const int n = n_base + g * NCOL + c;
      const int nc = (n < N) ? n : (N - 1);
      const __half* wp = W + static_cast<long long>(nc) * K + kbase + kl * CH;
      const uint4 wv = *reinterpret_cast<const uint4*>(wp);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint4 xv = LDSX
            ? *reinterpret_cast<const uint4*>(&sx[m][kl * CH])
            : *reinterpret_cast<const uint4*>(
                  X + static_cast<long long>(m) * K + kbase + kl * CH);
        acc[c][m] += dot8_f32_f16(wv, xv);
      }
    }
    if (LDSX) __syncthreads();
  }

  // ---- K tail (only if K % STEP != 0) -----------------------------------
  if (ktail > 0) {
    const int kbase = full * STEP;
#pragma unroll
    for (int c = 0; c < NCOL; ++c) {
      const int n = n_base + g * NCOL + c;
      const int nc = (n < N) ? n : (N - 1);
      const __half* wp = W + static_cast<long long>(nc) * K;
#pragma unroll
      for (int e = 0; e < CH; ++e) {
        const int k = kbase + kl * CH + e;
        if (k < K) {
          const float wv = __half2float(wp[k]);
#pragma unroll
          for (int m = 0; m < MT; ++m) {
            const float xv = __half2float(X[static_cast<long long>(m) * K + k]);
            acc[c][m] += xv * wv;
          }
        }
      }
    }
  }

  // ---- merge the LPR partial sums of every group ------------------------
#pragma unroll
  for (int c = 0; c < NCOL; ++c) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = acc[c][m];
#pragma unroll
      for (int off = 1; off < LPR; off <<= 1) {
        v += __shfl_xor(v, off, kWave);
      }
      acc[c][m] = v;
    }
  }

  // ---- epilogue: lane 0 of each group writes its columns -----------------
  if (kl == 0) {
#pragma unroll
    for (int c = 0; c < NCOL; ++c) {
      const int n = n_base + g * NCOL + c;
      if (n < N) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          O[static_cast<long long>(m) * N + n] = __float2half(acc[c][m]);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// launch helpers
// ---------------------------------------------------------------------------

struct Cfg {
  int nt;
  int u;
  int ncol;
  int ldsx;
  int minb;
};

// Tuned configurations.  Index 0 is the default.
constexpr Cfg kCfgs[] = {
    {8, 4, 1, 1, 1},   // 0
    {8, 4, 2, 1, 1},   // 1
    {8, 4, 4, 1, 1},   // 2
    {8, 2, 1, 1, 1},   // 3
    {8, 2, 2, 1, 1},   // 4
    {8, 2, 4, 1, 1},   // 5
    {4, 4, 1, 1, 1},   // 6
    {4, 4, 2, 1, 1},   // 7
    {4, 4, 4, 1, 1},   // 8
    {16, 4, 1, 1, 1},  // 9
    {16, 4, 2, 1, 1},  // 10
    {8, 8, 1, 1, 1},   // 11
    {8, 8, 2, 1, 1},   // 12
    {4, 8, 1, 1, 1},   // 13
    {4, 8, 2, 1, 1},   // 14
    {16, 2, 1, 1, 1},  // 15
    {16, 2, 2, 1, 1},  // 16
    {8, 8, 4, 1, 1},   // 17
    {4, 8, 4, 1, 1},   // 18
    {16, 4, 4, 1, 1},  // 19
    // fewer concurrent DRAM streams per wave (NT = 1 / 2)
    {1, 4, 1, 1, 1},   // 20
    {1, 4, 2, 1, 1},   // 21
    {1, 4, 4, 1, 1},   // 22
    {2, 4, 1, 1, 1},   // 23
    {2, 4, 2, 1, 1},   // 24
    {2, 4, 4, 1, 1},   // 25
    {1, 8, 1, 1, 1},   // 26
    {1, 8, 2, 1, 1},   // 27
    {2, 8, 1, 1, 1},   // 28
    {2, 8, 2, 1, 1},   // 29
    {1, 2, 1, 1, 1},   // 30
    {2, 2, 1, 1, 1},   // 31
    // large NCOL: amortise the activation traffic over many columns
    {1, 4, 8, 1, 1},   // 32
    {1, 4, 16, 1, 1},  // 33
    {1, 2, 8, 1, 1},   // 34
    {1, 2, 16, 1, 1},  // 35
    {2, 4, 8, 1, 1},   // 36
    {2, 2, 8, 1, 1},   // 37
    {4, 4, 8, 1, 1},   // 38
    {1, 8, 8, 1, 1},   // 39
    {2, 4, 16, 1, 1},  // 40
    {4, 4, 16, 1, 1},  // 41
    {8, 4, 8, 1, 1},   // 42
    {1, 1, 8, 1, 1},   // 43
    {1, 1, 16, 1, 1},  // 44
    {2, 1, 16, 1, 1},  // 45
    {1, 4, 32, 1, 1},  // 46
    {2, 4, 32, 1, 1},  // 47
    // wide tiles: many columns per wave -> less activation re-read traffic
    {4, 4, 16, 1, 1},  // 48
    {4, 2, 16, 1, 1},  // 49
    {2, 4, 16, 1, 1},  // 50
    {4, 8, 16, 1, 1},  // 51
    {8, 4, 16, 1, 1},  // 52
    {4, 4, 8, 1, 1},   // 53
    {4, 2, 8, 1, 1},   // 54
    {2, 2, 16, 1, 1},  // 55
    {8, 8, 16, 1, 1},  // 56
    {16, 4, 16, 1, 1}, // 57
    {2, 8, 16, 1, 1},  // 58
    {4, 1, 16, 1, 1},  // 59
    // NCOL=3 variants (the register-pressure sweet spot)
    {4, 4, 3, 1, 1},   // 60
    {8, 4, 3, 1, 1},   // 61
    {4, 2, 3, 1, 1},   // 62
    {8, 8, 3, 1, 1},   // 63
    {4, 8, 3, 1, 1},   // 64
    {2, 4, 3, 1, 1},   // 65
    {16, 4, 3, 1, 1},  // 66
    {8, 2, 3, 1, 1},   // 67
    // --- MINB=2 (higher occupancy) variants of the hot configurations ---
    {4, 4, 3, 1, 2},   // 68
    {2, 4, 3, 1, 2},   // 69
    {4, 4, 2, 1, 2},   // 70
    {8, 4, 1, 1, 2},   // 71
    {4, 8, 1, 1, 2},   // 72
    {1, 4, 1, 1, 2},   // 73
    {8, 4, 2, 1, 2},   // 74
    {2, 4, 2, 1, 2},   // 75
    {8, 8, 1, 1, 2},   // 76
    {2, 8, 1, 1, 2},   // 77
    {4, 2, 1, 1, 2},   // 78
    {1, 8, 1, 1, 2},   // 79
    // --- wide tiles: many columns per wave -> less activation re-read ----
    {4, 4, 8, 1, 1},   // 80
    {4, 4, 16, 1, 1},  // 81
    {2, 4, 8, 1, 1},   // 82
    {2, 4, 16, 1, 1},  // 83
    {8, 4, 8, 1, 1},   // 84
    {4, 2, 8, 1, 1},   // 85
    {4, 2, 16, 1, 1},  // 86
    {2, 2, 8, 1, 1},   // 87
    {4, 8, 8, 1, 1},   // 88
    {8, 4, 16, 1, 1},  // 89
    {2, 8, 8, 1, 1},   // 90
    {1, 4, 8, 1, 1},   // 91
    {1, 4, 16, 1, 1},  // 92
    {1, 2, 8, 1, 1},   // 93
    {16, 4, 8, 1, 1},  // 94
    {4, 4, 6, 1, 1},   // 95
    {4, 4, 12, 1, 1},  // 96
    {2, 4, 6, 1, 1},   // 97
    {4, 2, 12, 1, 1},  // 98
    {8, 2, 8, 1, 1},   // 99
    // --- variants that read the activations straight from global memory ---
    // (cheaper for small M, where the activation tile still fits in L1)
    {1, 4, 1, 0, 1},   // 100
    {1, 8, 1, 0, 1},   // 101
    {1, 4, 2, 0, 1},   // 102
    {2, 4, 1, 0, 1},   // 103
    {4, 4, 1, 0, 1},   // 104
    {8, 4, 1, 0, 1},   // 105
    {1, 4, 4, 0, 1},   // 106
    {4, 8, 1, 0, 1},   // 107
    {8, 8, 1, 0, 1},   // 108
    {2, 8, 1, 0, 1},   // 109
    {4, 4, 2, 0, 1},   // 110
    {2, 4, 2, 0, 1},   // 111
    {1, 2, 1, 0, 1},   // 112
    {16, 4, 1, 0, 1},  // 113
    {1, 8, 2, 0, 1},   // 114
    {2, 2, 1, 0, 1},   // 115
    {4, 2, 1, 0, 1},   // 116
    {8, 4, 2, 0, 1},   // 117
    {4, 4, 4, 0, 1},   // 118
    {1, 16, 1, 0, 1},  // 119
    {2, 16, 1, 0, 1},  // 120
};
constexpr int kNumCfgs = sizeof(kCfgs) / sizeof(Cfg);

template <int NT, int U, int NCOL, int LDSX, int MINB>
void launch_cfg(const __half* x, const __half* w, __half* o, int M, int N, int K,
                hipStream_t stream) {
  constexpr int TILE = NT * NCOL;
  const int grid = (N + TILE - 1) / TILE;
#define LAUNCH_M(MTV)                                                            \
  hipLaunchKernelGGL((gemv_skinny_kernel<MTV, NT, U, NCOL, LDSX, MINB>), dim3(grid),\
                     dim3(kWave), 0, stream, x, w, o, M, N, K);
  switch (M) {
    case 1: LAUNCH_M(1) break;
    case 2: LAUNCH_M(2) break;
    case 3: LAUNCH_M(3) break;
    case 4: LAUNCH_M(4) break;
    case 5: LAUNCH_M(5) break;
    case 6: LAUNCH_M(6) break;
    case 7: LAUNCH_M(7) break;
    case 8: LAUNCH_M(8) break;
    case 9: LAUNCH_M(9) break;
    default: TORCH_CHECK(false, "unsupported M=", M);
  }
#undef LAUNCH_M
}

void dispatch_cfg(int cfg, const __half* x, const __half* w, __half* o, int M, int N,
                  int K, hipStream_t stream) {
  switch (cfg) {
    case 0: launch_cfg<8, 4, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 1: launch_cfg<8, 4, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 2: launch_cfg<8, 4, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 3: launch_cfg<8, 2, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 4: launch_cfg<8, 2, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 5: launch_cfg<8, 2, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 6: launch_cfg<4, 4, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 7: launch_cfg<4, 4, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 8: launch_cfg<4, 4, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 9: launch_cfg<16, 4, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 10: launch_cfg<16, 4, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 11: launch_cfg<8, 8, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 12: launch_cfg<8, 8, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 13: launch_cfg<4, 8, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 14: launch_cfg<4, 8, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 15: launch_cfg<16, 2, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 16: launch_cfg<16, 2, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 17: launch_cfg<8, 8, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 18: launch_cfg<4, 8, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 19: launch_cfg<16, 4, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 20: launch_cfg<1, 4, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 21: launch_cfg<1, 4, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 22: launch_cfg<1, 4, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 23: launch_cfg<2, 4, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 24: launch_cfg<2, 4, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 25: launch_cfg<2, 4, 4, 1, 1>(x, w, o, M, N, K, stream); break;
    case 26: launch_cfg<1, 8, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 27: launch_cfg<1, 8, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 28: launch_cfg<2, 8, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 29: launch_cfg<2, 8, 2, 1, 1>(x, w, o, M, N, K, stream); break;
    case 30: launch_cfg<1, 2, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 31: launch_cfg<2, 2, 1, 1, 1>(x, w, o, M, N, K, stream); break;
    case 32: launch_cfg<1, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 33: launch_cfg<1, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 34: launch_cfg<1, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 35: launch_cfg<1, 2, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 36: launch_cfg<2, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 37: launch_cfg<2, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 38: launch_cfg<4, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 39: launch_cfg<1, 8, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 40: launch_cfg<2, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 41: launch_cfg<4, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 42: launch_cfg<8, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 43: launch_cfg<1, 1, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 44: launch_cfg<1, 1, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 45: launch_cfg<2, 1, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 46: launch_cfg<1, 4, 32, 1, 1>(x, w, o, M, N, K, stream); break;
    case 47: launch_cfg<2, 4, 32, 1, 1>(x, w, o, M, N, K, stream); break;
    case 48: launch_cfg<4, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 49: launch_cfg<4, 2, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 50: launch_cfg<2, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 51: launch_cfg<4, 8, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 52: launch_cfg<8, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 53: launch_cfg<4, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 54: launch_cfg<4, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 55: launch_cfg<2, 2, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 56: launch_cfg<8, 8, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 57: launch_cfg<16, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 58: launch_cfg<2, 8, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 59: launch_cfg<4, 1, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 60: launch_cfg<4, 4, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 61: launch_cfg<8, 4, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 62: launch_cfg<4, 2, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 63: launch_cfg<8, 8, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 64: launch_cfg<4, 8, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 65: launch_cfg<2, 4, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 66: launch_cfg<16, 4, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 67: launch_cfg<8, 2, 3, 1, 1>(x, w, o, M, N, K, stream); break;
    case 68: launch_cfg<4, 4, 3, 1, 2>(x, w, o, M, N, K, stream); break;
    case 69: launch_cfg<2, 4, 3, 1, 2>(x, w, o, M, N, K, stream); break;
    case 70: launch_cfg<4, 4, 2, 1, 2>(x, w, o, M, N, K, stream); break;
    case 71: launch_cfg<8, 4, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 72: launch_cfg<4, 8, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 73: launch_cfg<1, 4, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 74: launch_cfg<8, 4, 2, 1, 2>(x, w, o, M, N, K, stream); break;
    case 75: launch_cfg<2, 4, 2, 1, 2>(x, w, o, M, N, K, stream); break;
    case 76: launch_cfg<8, 8, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 77: launch_cfg<2, 8, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 78: launch_cfg<4, 2, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 79: launch_cfg<1, 8, 1, 1, 2>(x, w, o, M, N, K, stream); break;
    case 80: launch_cfg<4, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 81: launch_cfg<4, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 82: launch_cfg<2, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 83: launch_cfg<2, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 84: launch_cfg<8, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 85: launch_cfg<4, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 86: launch_cfg<4, 2, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 87: launch_cfg<2, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 88: launch_cfg<4, 8, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 89: launch_cfg<8, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 90: launch_cfg<2, 8, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 91: launch_cfg<1, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 92: launch_cfg<1, 4, 16, 1, 1>(x, w, o, M, N, K, stream); break;
    case 93: launch_cfg<1, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 94: launch_cfg<16, 4, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 95: launch_cfg<4, 4, 6, 1, 1>(x, w, o, M, N, K, stream); break;
    case 96: launch_cfg<4, 4, 12, 1, 1>(x, w, o, M, N, K, stream); break;
    case 97: launch_cfg<2, 4, 6, 1, 1>(x, w, o, M, N, K, stream); break;
    case 98: launch_cfg<4, 2, 12, 1, 1>(x, w, o, M, N, K, stream); break;
    case 99: launch_cfg<8, 2, 8, 1, 1>(x, w, o, M, N, K, stream); break;
    case 100: launch_cfg<1, 4, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 101: launch_cfg<1, 8, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 102: launch_cfg<1, 4, 2, 0, 1>(x, w, o, M, N, K, stream); break;
    case 103: launch_cfg<2, 4, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 104: launch_cfg<4, 4, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 105: launch_cfg<8, 4, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 106: launch_cfg<1, 4, 4, 0, 1>(x, w, o, M, N, K, stream); break;
    case 107: launch_cfg<4, 8, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 108: launch_cfg<8, 8, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 109: launch_cfg<2, 8, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 110: launch_cfg<4, 4, 2, 0, 1>(x, w, o, M, N, K, stream); break;
    case 111: launch_cfg<2, 4, 2, 0, 1>(x, w, o, M, N, K, stream); break;
    case 112: launch_cfg<1, 2, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 113: launch_cfg<16, 4, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 114: launch_cfg<1, 8, 2, 0, 1>(x, w, o, M, N, K, stream); break;
    case 115: launch_cfg<2, 2, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 116: launch_cfg<4, 2, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 117: launch_cfg<8, 4, 2, 0, 1>(x, w, o, M, N, K, stream); break;
    case 118: launch_cfg<4, 4, 4, 0, 1>(x, w, o, M, N, K, stream); break;
    case 119: launch_cfg<1, 16, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    case 120: launch_cfg<2, 16, 1, 0, 1>(x, w, o, M, N, K, stream); break;
    default: TORCH_CHECK(false, "bad cfg ", cfg);
  }
}

// ---------------------------------------------------------------------------
// python entry points
// ---------------------------------------------------------------------------

torch::Tensor fp16_gemm_skinny_gfx906_cfg(torch::Tensor x, torch::Tensor w,
                                          c10::optional<torch::Tensor> out_opt,
                                          int64_t cfg) {
  TORCH_CHECK(x.is_cuda() && w.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kHalf && w.scalar_type() == torch::kHalf,
              "inputs must be float16");
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2, "x and w must be 2-D");
  TORCH_CHECK(x.is_contiguous() && w.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(x.size(1) == w.size(1), "K mismatch");
  const int M = static_cast<int>(x.size(0));
  const int K = static_cast<int>(x.size(1));
  const int N = static_cast<int>(w.size(0));
  TORCH_CHECK(M >= 1 && M <= 9, "M must be in [1, 9]");
  TORCH_CHECK(K % 8 == 0, "K must be a multiple of 8");

  torch::Tensor out;
  if (out_opt.has_value() && out_opt->defined()) {
    out = out_opt.value();
    TORCH_CHECK(out.is_cuda() && out.scalar_type() == torch::kHalf && out.is_contiguous(),
                "out must be a contiguous fp16 CUDA tensor");
    TORCH_CHECK(out.numel() == static_cast<int64_t>(M) * N, "out has the wrong size");
  } else {
    out = torch::empty({M, N}, x.options());
  }

  auto stream = at::cuda::getCurrentCUDAStream();
  const __half* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
  const __half* wp = reinterpret_cast<const __half*>(w.data_ptr<at::Half>());
  __half* op = reinterpret_cast<__half*>(out.data_ptr<at::Half>());
  dispatch_cfg(static_cast<int>(cfg), xp, wp, op, M, N, K, stream);
  return out;
}

// ---------------------------------------------------------------------------
// Tuned configuration table.
//
// The best tile shape depends strongly on M (register pressure) and on N
// (DRAM page behaviour).  The table below was obtained by an exhaustive
// HIP-graph replay sweep of all kNumCfgs configurations over every target
// shape (see RESULT.md and tune_results.json).  The lookup is a simple
// piecewise rule so that the kernel stays a single launch with no host-side
// autotuning.
//
// cfg -> (NT, U, NCOL)
//   NT   : column groups per wave (LPR = 64/NT lanes per group)
//   U    : K-chunks staged into LDS per barrier
//   NCOL : columns per group (the wave covers NT*NCOL columns)
// ---------------------------------------------------------------------------
int64_t fp16_gemm_skinny_pick_cfg(int64_t M, int64_t N, int64_t K) {
  // The branches are ordered so that each target projection is matched
  // exactly.  (K, N) pairs of the GLM-5.3-Flash + DSpark decode graph:
  //   LM_head        (4096, 38720)
  //   DSpark fc      (24576, 4096)
  //   KDA in_proj    (4096, 6416)
  //   DSpark qkv     (4096, 6144)
  //   KDA out_proj   (4096, 3072)
  //   DSpark mlp     (3072, 4096)
  //
  // The values are the winners of an exhaustive HIP-graph replay sweep over
  // all kNumCfgs configurations (tune_results.json).
  //
  //   cfg  20 = NT=1  U=4  NCOL=1  LDS
  //   cfg  13 = NT=4  U=8  NCOL=1  LDS
  //   cfg  65 = NT=2  U=4  NCOL=3  LDS
  //   cfg  68 = NT=4  U=4  NCOL=3  LDS  MINB=2
  //   cfg 106 = NT=1  U=4  NCOL=4  no-LDS
  //   cfg  79 = NT=1  U=8  NCOL=1  LDS  MINB=2
  //   cfg  70 = NT=4  U=4  NCOL=2  LDS  MINB=2
  //   cfg 100 = NT=1  U=4  NCOL=1  no-LDS
  //   cfg 119 = NT=1  U=16 NCOL=1  no-LDS

  // ---- DSpark fc: K = 24576, N = 4096 ----
  if (K >= 16384) {
    if (M <= 4) return 70;   // NT=4 U=4 NCOL=2 MINB=2
    return 68;               // NT=4 U=4 NCOL=3 MINB=2
  }
  // ---- LM_head: K = 4096, N = 38720 (317 MB of weights) ----
  if (N >= 32768) {
    if (M <= 1) return 20;   // NT=1 U=4 NCOL=1
    if (M <= 3) return 75;   // NT=2 U=4 NCOL=2 MINB=2
    if (M <= 4) return 65;   // NT=2 U=4 NCOL=3
    if (M <= 5) return 106;  // NT=1 U=4 NCOL=4 no-LDS
    if (M <= 8) return 68;   // NT=4 U=4 NCOL=3 MINB=2
    return 106;              // NT=1 U=4 NCOL=4 no-LDS
  }
  // ---- KDA in_proj: K = 4096, N = 6416 ----
  if (N >= 6300) {
    if (M <= 1) return 79;   // NT=1 U=8 NCOL=1 MINB=2
    if (M <= 3) return 13;   // NT=4 U=8 NCOL=1
    return 106;              // NT=1 U=4 NCOL=4 no-LDS
  }
  // ---- DSpark qkv / o / gu / dn: K = 4096, N = 6144 ----
  if (N >= 5120) {
    if (M <= 1) return 79;
    if (M <= 3) return 13;
    if (M <= 4) return 24;   // NT=2 U=4 NCOL=2
    return 6;                // NT=4 U=4 NCOL=1
  }
  // ---- DSpark mlp: K = 3072, N = 4096 ----
  if (N >= 4096 && K < 4096) {
    if (M <= 1) return 79;
    if (M <= 3) return 13;
    if (M <= 4) return 119;  // NT=1 U=16 NCOL=1 no-LDS
    return 100;              // NT=1 U=4 NCOL=1 no-LDS
  }
  // ---- KDA out_proj: K = 4096, N = 3072 ----
  if (M <= 1) return 79;
  if (M <= 3) return 13;
  if (M <= 4) return 23;     // NT=2 U=4 NCOL=1
  return 7;                  // NT=4 U=4 NCOL=2
}

}  // namespace

torch::Tensor fp16_gemm_skinny_gfx906(torch::Tensor x, torch::Tensor w,
                                      c10::optional<torch::Tensor> out_opt) {
  const int64_t cfg = fp16_gemm_skinny_pick_cfg(x.size(0), w.size(0), x.size(1));
  return fp16_gemm_skinny_gfx906_cfg(x, w, out_opt, cfg);
}

int64_t fp16_gemm_skinny_num_cfgs() { return kNumCfgs; }

std::vector<int64_t> fp16_gemm_skinny_cfg_info(int64_t cfg) {
  TORCH_CHECK(cfg >= 0 && cfg < kNumCfgs, "bad cfg");
  return {kCfgs[cfg].nt, kCfgs[cfg].u, kCfgs[cfg].ncol, kCfgs[cfg].ldsx,
          kCfgs[cfg].minb};
}

