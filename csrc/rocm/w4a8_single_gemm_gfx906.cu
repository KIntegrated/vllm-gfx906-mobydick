// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Ported from DodoidOfficial/project-906 (Apache-2.0),
// https://github.com/DodoidOfficial/project-906
//
// gfx906 W4A8 dense GEMV/GEMM for small M (1..8): GPTQ/Exllama-shuffled int4
// weights with dynamically quantised int8 activations via v_dot4_i32_i8.
// Ported to benchmark against this fork's fp16 dense path.
//
// Single-layout W4A8 dense GEMV/GEMM for gfx906 (bradgharrison/mi50-vllm
// layout port, tied inline-asm v_dot4_i32_i8).
//
// Weight layout: tile [K/32, N, 16] uint8 (16 bytes per 32 K-nibbles per column)
// plus per-128-group fp16 scale [K/128, N]. Activations are fp16 [M,K] and are
// dynamically quantised to int8 per token (one scale per row, per-128-group
// rowsum correction). Returns fp16 [M,N].

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <unistd.h>

namespace {

#define LO_NIB 0x0F0F0F0Fu

__device__ __forceinline__ int32_t dot4_acc(int32_t a, int32_t b, int32_t acc) {
  asm("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
  return acc;
}

__device__ __forceinline__ void expand_u4_to_u8(uint32_t w4, uint32_t& lo, uint32_t& hi) {
  lo = w4 & 0x0F0F0F0Fu;
  hi = (w4 >> 4) & 0x0F0F0F0Fu;
}

template <int M>
__device__ __forceinline__ void chunk_step(int (&acc)[M], const uint4 b_w4,
                                           const int* __restrict__ A32, int Kq, int kq,
                                           int active) {
  uint32_t l0,h0,l1,h1,l2,h2,l3,h3;
  expand_u4_to_u8(b_w4.x,l0,h0); expand_u4_to_u8(b_w4.y,l1,h1);
  expand_u4_to_u8(b_w4.z,l2,h2); expand_u4_to_u8(b_w4.w,l3,h3);
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if (m < active) {
      const int4 a0 = *reinterpret_cast<const int4*>(A32 + m * Kq + kq);
      const int4 a1 = *reinterpret_cast<const int4*>(A32 + m * Kq + kq + 4);
      acc[m] = dot4_acc(a0.x, (int32_t)l0, acc[m]);
      acc[m] = dot4_acc(a0.y, (int32_t)h0, acc[m]);
      acc[m] = dot4_acc(a0.z, (int32_t)l1, acc[m]);
      acc[m] = dot4_acc(a0.w, (int32_t)h1, acc[m]);
      acc[m] = dot4_acc(a1.x, (int32_t)l2, acc[m]);
      acc[m] = dot4_acc(a1.y, (int32_t)h2, acc[m]);
      acc[m] = dot4_acc(a1.z, (int32_t)l3, acc[m]);
      acc[m] = dot4_acc(a1.w, (int32_t)h3, acc[m]);
    }
  }
}

// ---- natural-order activation quantiser + per-128-group rowsum (port) ----
__global__ void actquant_rsg_k(const __half* __restrict__ X, int8_t* __restrict__ AQ,
                               __half* __restrict__ AS, int* __restrict__ RSG, int M, int K) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const __half* xrow = X + (long)m * K;
  int8_t* arow = AQ + (long)m * K;
  const int tx = threadIdx.x;
  const int K8 = K >> 3, NG = K >> 7;
  float rmax = 0.f;
  for (int i = tx; i < K8; i += 256) {
    const float4 v = *(const float4*)(xrow + i * 8);
    const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
    const __half2 h45 = *reinterpret_cast<const __half2*>(&v.z);
    const __half2 h67 = *reinterpret_cast<const __half2*>(&v.w);
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))));
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23))));
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h45)), fabsf(__high2float(h45))));
    rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h67)), fabsf(__high2float(h67))));
  }
  __shared__ float part[256];
  __shared__ float wsum[4];
  part[tx] = rmax;
  __syncthreads();
  if (tx < 4) { float v=0.f; for(int j=tx;j<256;j+=4) v=fmaxf(v,part[j]); wsum[tx]=v; }
  __syncthreads();
  if (tx == 0) wsum[0] = fmaxf(fmaxf(wsum[0],wsum[1]), fmaxf(wsum[2],wsum[3]));
  __syncthreads();
  const float rmax_all = wsum[0];
  const float scale_f = (rmax_all > 0.f) ? rmax_all / 127.f : 1.f;
  // Quantise against the fp16-rounded scale that is also used to dequantise
  // the output (avoids a ~0.2% scale mismatch between AQ and AS).
  const __half scale_h = __float2half(scale_f);
  const float scale = __half2float(scale_h);
  const float inv = 1.f / scale;
  if (tx == 0) AS[m] = scale_h;
  __shared__ int gpart[256];
  for (int g = tx; g < NG; g += 256) gpart[g] = 0;
  __syncthreads();
  for (int i = tx; i < K8; i += 256) {
    const float4 v = *(const float4*)(xrow + i * 8);
    const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
    const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
    const __half2 h45 = *reinterpret_cast<const __half2*>(&v.z);
    const __half2 h67 = *reinterpret_cast<const __half2*>(&v.w);
    int32_t q[2]; int8_t* pq = (int8_t*)q;
    pq[0]=(int8_t)__float2int_rn(__low2float(h01)*inv);
    pq[1]=(int8_t)__float2int_rn(__high2float(h01)*inv);
    pq[2]=(int8_t)__float2int_rn(__low2float(h23)*inv);
    pq[3]=(int8_t)__float2int_rn(__high2float(h23)*inv);
    pq[4]=(int8_t)__float2int_rn(__low2float(h45)*inv);
    pq[5]=(int8_t)__float2int_rn(__high2float(h45)*inv);
    pq[6]=(int8_t)__float2int_rn(__low2float(h67)*inv);
    pq[7]=(int8_t)__float2int_rn(__high2float(h67)*inv);
    *(int2*)(arow + i * 8) = *(const int2*)q;
    const int s8 = pq[0]+pq[1]+pq[2]+pq[3]+pq[4]+pq[5]+pq[6]+pq[7];
    atomicAdd(&gpart[i >> 4], s8);
  }
  __syncthreads();
  for (int g = tx; g < NG; g += 256) RSG[(long)m * NG + g] = gpart[g];
}

// ---- lane-per-column GEMV, gs128 (M exact template) ----
template <int M, int W>
__global__ void __launch_bounds__(64 * W)
gemv_lc_gs_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
             const __half* __restrict__ As,
             const __half* __restrict__ Ws, const int* __restrict__ rsg,
             __half* __restrict__ C, int Mact, int N, int K) {
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int n = blockIdx.x * 64 + lane;
  const int nchunk = K / (32 * W);
  const int kc0 = wave * nchunk;
  const int Kq = K >> 2, NG = K >> 7;
  const int nl = (n < N) ? n : 0;
  const uint4* bp = B + (long)kc0 * N + nl;
  int acc[M]; float accf[M];
#pragma unroll
  for (int m = 0; m < M; ++m) { acc[m]=0; accf[m]=0.f; }
  for (int c = 0; c + 4 <= nchunk; c += 4) {
    uint4 b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
#pragma unroll
    for (int u = 0; u < 4; ++u)
      chunk_step<M>(acc, b[u], reinterpret_cast<const int*>(A), Kq, 8 * (kc0 + c + u), M);
    const int g = (kc0 + c) >> 2;
    const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
    for (int m = 0; m < M; ++m) {
      accf[m] += (float)(acc[m] - 8 * rsg[m * NG + g]) * wsv;
      acc[m] = 0;
    }
  }
  __shared__ float sred[W][M][64];
#pragma unroll
  for (int m = 0; m < M; ++m) sred[wave][m][lane] = accf[m];
  __syncthreads();
  for (int o = threadIdx.x; o < M * 64; o += 64 * W) {
    const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
    float sf = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) sf += sred[w][m][l];
    if (nn < N && m < Mact)
      C[(long)m * N + nn] = __float2half(sf * __half2float(As[m]));
  }
}

// ---- M=1 fused quant+GEMV (port) ----
template <int W>
__global__ void __launch_bounds__(64 * W)
gemv_1_fq_k(const __half* __restrict__ X, const uint4* __restrict__ B,
            const __half* __restrict__ Ws,
            __half* __restrict__ C, int N, int K) {
  const int tid = threadIdx.x, lane = tid & 63;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
  const int n = blockIdx.x * 64 + lane;
  const int nchunk = K / (32 * W), kc0 = wave * nchunk;
  const int nl = (n < N) ? n : 0;
  extern __shared__ int8_t smem[];
  int8_t* saq = smem; int* sg = reinterpret_cast<int*>(smem + K);
  {
    const int K8 = K >> 3; float rmax = 0.f;
    for (int i = tid; i < K8; i += 64 * W) {
      const float4 v = *(const float4*)(X + i * 8);
      const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
      const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
      const __half2 h45 = *reinterpret_cast<const __half2*>(&v.z);
      const __half2 h67 = *reinterpret_cast<const __half2*>(&v.w);
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h01)), fabsf(__high2float(h01))));
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h23)), fabsf(__high2float(h23))));
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h45)), fabsf(__high2float(h45))));
      rmax = fmaxf(rmax, fmaxf(fabsf(__low2float(h67)), fabsf(__high2float(h67))));
    }
    __shared__ float part[64 * 16]; __shared__ float wsum[64];
    part[tid] = rmax; __syncthreads();
    if (tid < 64) { float v=0.f; for(int j=tid;j<64*W;j+=64) v=fmaxf(v,part[j]); wsum[tid]=v; }
    __syncthreads();
    if (tid == 0) { float v=0.f; for(int j=0;j<64;++j) v=fmaxf(v,wsum[j]); wsum[0]=v; }
    __syncthreads();
    const float scale = (wsum[0] > 0.f) ? wsum[0] / 127.f : 1.f;
    const float inv = 1.f / scale;
    int8_t* myaq = saq + kc0 * 32;
    const int elems = nchunk * 32;
    for (int i4 = lane * 4; i4 < elems; i4 += 64 * 4) {
      const float2 v = *(const float2*)(X + kc0 * 32 + i4);
      const __half2 h01 = *reinterpret_cast<const __half2*>(&v.x);
      const __half2 h23 = *reinterpret_cast<const __half2*>(&v.y);
      int32_t q; int8_t* pq = (int8_t*)&q;
      pq[0]=(int8_t)__float2int_rn(__low2float(h01)*inv);
      pq[1]=(int8_t)__float2int_rn(__high2float(h01)*inv);
      pq[2]=(int8_t)__float2int_rn(__low2float(h23)*inv);
      pq[3]=(int8_t)__float2int_rn(__high2float(h23)*inv);
      *(int32_t*)(myaq + i4) = q;
    }
    __syncthreads();
    const int ng_w = nchunk >> 2;
    int* mysg = sg + (kc0 >> 2);
    for (int g = lane; g < ng_w; g += 64) {
      int s = 0; const int8_t* p = myaq + g * 128;
#pragma unroll
      for (int i = 0; i < 128; ++i) s += (int)p[i];
      mysg[g] = s;
    }
    __syncthreads();
    int acc = 0; float accf = 0.f;
    const uint4* bp = B + (long)kc0 * N + nl;
    for (int c = 0; c + 4 <= nchunk; c += 4) {
      uint4 b[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
      const int* A32 = reinterpret_cast<const int*>(myaq + c * 32);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int4 a0 = *reinterpret_cast<const int4*>(A32 + u * 8);
        const int4 a1 = *reinterpret_cast<const int4*>(A32 + u * 8 + 4);
        uint32_t l0,h0,l1,h1,l2,h2,l3,h3;
        expand_u4_to_u8(b[u].x,l0,h0); expand_u4_to_u8(b[u].y,l1,h1);
        expand_u4_to_u8(b[u].z,l2,h2); expand_u4_to_u8(b[u].w,l3,h3);
        acc = dot4_acc(a0.x,(int32_t)l0,acc);
        acc = dot4_acc(a0.y,(int32_t)h0,acc);
        acc = dot4_acc(a0.z,(int32_t)l1,acc);
        acc = dot4_acc(a0.w,(int32_t)h1,acc);
        acc = dot4_acc(a1.x,(int32_t)l2,acc);
        acc = dot4_acc(a1.y,(int32_t)h2,acc);
        acc = dot4_acc(a1.z,(int32_t)l3,acc);
        acc = dot4_acc(a1.w,(int32_t)h3,acc);
      }
      const int gl = c >> 2;
      const float wsv = __half2float(Ws[(long)((kc0 >> 2) + gl) * N + nl]);
      accf += (float)(acc - 8 * mysg[gl]) * wsv;
      acc = 0;
    }
    __shared__ float sred[W][64];
    sred[wave][lane] = accf;
    __syncthreads();
    if (tid < 64) {
      float sf = 0.f;
#pragma unroll
      for (int w = 0; w < W; ++w) sf += sred[w][tid];
      const int nn = blockIdx.x * 64 + tid;
      if (nn < N) C[nn] = __float2half(sf * scale);
    }
  }
}

// ---- BM=8 row-tiled GEMV (M=9..64) ----
template <int BM, int W>
__global__ void __launch_bounds__(64 * W)
gemv_rows_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
            const __half* __restrict__ As,
            const __half* __restrict__ Ws, const int* __restrict__ rsg,
            __half* __restrict__ C, int Mact, int N, int K) {
  const int row0 = blockIdx.y * BM;
  if (row0 >= Mact) return;
  const int active = (Mact - row0 < BM) ? (Mact - row0) : BM;
  const int lane = threadIdx.x & 63;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
  const int n = blockIdx.x * 64 + lane;
  const int nchunk = K / (32 * W), kc0 = wave * nchunk;
  const int Kq = K >> 2, NG = K >> 7;
  const int nl = (n < N) ? n : 0;
  const uint4* bp = B + (long)kc0 * N + nl;
  const int8_t* Ar = A + (long)row0 * K;
  const int* rs = rsg + (long)row0 * NG;
  const __half* as = As + row0;
  __half* Cr = C + (long)row0 * N;
  int acc[BM]; float accf[BM];
#pragma unroll
  for (int m = 0; m < BM; ++m) { acc[m]=0; accf[m]=0.f; }
  for (int c = 0; c + 4 <= nchunk; c += 4) {
    uint4 b[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) { b[u] = *bp; bp += N; }
#pragma unroll
    for (int u = 0; u < 4; ++u)
      chunk_step<BM>(acc, b[u], reinterpret_cast<const int*>(Ar), Kq, 8 * (kc0 + c + u), active);
    const int g = (kc0 + c) >> 2;
    const float wsv = __half2float(Ws[(long)g * N + nl]);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < active) accf[m] += (float)(acc[m] - 8 * rs[m * NG + g]) * wsv;
      acc[m] = 0;
    }
  }
  __shared__ float sred[W][BM][64];
#pragma unroll
  for (int m = 0; m < BM; ++m) sred[wave][m][lane] = accf[m];
  __syncthreads();
  for (int o = threadIdx.x; o < BM * 64; o += 64 * W) {
    const int m = o >> 6, l = o & 63, nn = blockIdx.x * 64 + l;
    float sf = 0.f;
#pragma unroll
    for (int w = 0; w < W; ++w) sf += sred[w][m][l];
    if (nn < N && m < active)
      Cr[(long)m * N + nn] = __float2half(sf * __half2float(as[m]));
  }
}

// ---- per-group staging GEMM <4,4> (port; tied asm + launch_bounds minBlocks=2) ----
template <int TM, int TN, int WPB>
__global__ void __launch_bounds__(256, WPB)
pg44_k(const int8_t* __restrict__ A, const uint4* __restrict__ B,
       const __half* __restrict__ As,
       const __half* __restrict__ Ws, const int* __restrict__ rsg,
       __half* __restrict__ C, int M, int N, int K) {
  const int CM = 16 * TM, CN = 16 * TN;
  constexpr int CNSH = (TN == 4) ? 6 : 7;
  const int bm = blockIdx.x * CM, bn = blockIdx.y * CN;
  const int tx = threadIdx.x, tm = tx >> 4, tn = tx & 15;
  __shared__ int sA[CM * 33], sB[CN * 33];
  const int Kq = K >> 2, G = K >> 7;
  const int32_t* A32 = reinterpret_cast<const int32_t*>(A);
  int acc[TM][TN]; float part[TM][TN];
#pragma unroll
  for (int i=0;i<TM;i++)
#pragma unroll
    for (int j=0;j<TN;j++) part[i][j]=0.f;
  int areg[TM], breg[TN], areg_n[TM], breg_n[TN];
  for (int g = 0; g < G; g++) {
    const int kt = g * 32;
    __syncthreads();
    for (int idx = tx; idx < ((CM > CN ? CM : CN) * 8); idx += 256) {
      int r = idx >> 3, q4 = (idx & 7) * 4;
      if (r < CM) {
        int row = bm + r;
        if (row < M) *(int4*)&sA[r * 33 + q4] = *(const int4*)&A32[(long)row * Kq + kt + q4];
        else *(int4*)&sA[r * 33 + q4] = make_int4(0,0,0,0);
      }
    }
    for (int idx = tx; idx < CN * 4; idx += 256) {
      const int r = idx & (CN - 1), c4 = idx >> CNSH, col = bn + r;
      uint4 p = (col < N) ? B[(long)(g * 4 + c4) * N + col] : make_uint4(0,0,0,0);
      int* dst = &sB[r * 33 + c4 * 8];
      dst[0]=(int)( p.x      & LO_NIB); dst[1]=(int)((p.x>>4)&LO_NIB);
      dst[2]=(int)( p.y      & LO_NIB); dst[3]=(int)((p.y>>4)&LO_NIB);
      dst[4]=(int)( p.z      & LO_NIB); dst[5]=(int)((p.z>>4)&LO_NIB);
      dst[6]=(int)( p.w      & LO_NIB); dst[7]=(int)((p.w>>4)&LO_NIB);
    }
    __syncthreads();
#pragma unroll
    for (int i=0;i<TM;i++)
#pragma unroll
      for (int j=0;j<TN;j++) acc[i][j]=0;
#pragma unroll
    for (int i=0;i<TM;i++) areg_n[i] = sA[(tm*TM+i)*33+0];
#pragma unroll
    for (int j=0;j<TN;j++) breg_n[j] = sB[(tn*TN+j)*33+0];
#pragma unroll 16
    for (int kk = 0; kk < 32; kk++) {
#pragma unroll
      for (int i=0;i<TM;i++) areg[i]=areg_n[i];
#pragma unroll
      for (int j=0;j<TN;j++) breg[j]=breg_n[j];
      if (kk+1<32) {
#pragma unroll
        for (int i=0;i<TM;i++) areg_n[i]=sA[(tm*TM+i)*33+kk+1];
#pragma unroll
        for (int j=0;j<TN;j++) breg_n[j]=sB[(tn*TN+j)*33+kk+1];
      }
#pragma unroll
      for (int i=0;i<TM;i++)
#pragma unroll
        for (int j=0;j<TN;j++) acc[i][j]=dot4_acc(areg[i],breg[j],acc[i][j]);
    }
#pragma unroll
    for (int i=0;i<TM;i++) {
      const int mr = bm + tm*TM + i;
      if (mr >= M) break;
      const int rgs = rsg[(long)mr * G + g];
#pragma unroll
      for (int j=0;j<TN;j++) {
        const int nc = bn + tn*TN + j;
        if (nc >= N) break;
        part[i][j] += (float)(acc[i][j] - 8 * rgs) * __half2float(Ws[(long)g * N + nc]);
      }
    }
  }
  const int m0 = bm + tm*TM, n0 = bn + tn*TN;
#pragma unroll
  for (int i=0;i<TM;i++) {
    if (m0+i >= M) break;
    const float asi = __half2float(As[m0+i]);
#pragma unroll
    for (int j=0;j<TN;j++) {
      if (n0+j >= N) break;
      C[(long)(m0+i)*N + n0+j] = __float2half(part[i][j] * asi);
    }
  }
}


// ---- launch helpers ----
int pick_W(int K, int N) {
  (void)N;
  static const int cand[6] = {16, 12, 10, 8, 5, 4};
  for (int i = 0; i < 6; i++) {
    int W = cand[i];
    if (64 * W > 1024) continue;
    if (K % (32 * W)) continue;
    int nchunk = K / (32 * W);
    if (nchunk % 4) continue;
    return W;
  }
  return 4;
}

template <int M>
void launch_gemv(const int8_t* A, const uint4* B, const __half* As,
                 const __half* Ws, const int* rsg, __half* C,
                 int Mact, int N, int K, hipStream_t s) {
  const int W = pick_W(K, N);
  dim3 g((N + 63) / 64), b(64 * W);
#define LW(WW) gemv_lc_gs_k<M, WW><<<g, b, 0, s>>>(A, B, As, Ws, rsg, C, Mact, N, K)
  switch (W) {
    case 16: LW(16); break;
    case 12: LW(12); break;
    case 10: LW(10); break;
    case 8: LW(8); break;
    case 5: LW(5); break;
    default: LW(4); break;
  }
#undef LW
}

void launch_rows8(const int8_t* A, const uint4* B, const __half* As,
                  const __half* Ws, const int* rsg, __half* C,
                  int Mact, int N, int K, hipStream_t s) {
  const int W = 4;
  dim3 g((N + 63) / 64, (Mact + 7) / 8), b(64 * W);
  gemv_rows_k<8, W><<<g, b, 0, s>>>(A, B, As, Ws, rsg, C, Mact, N, K);
}

void launch_pg(const int8_t* A, const uint4* B, const __half* As,
               const __half* Ws, const int* rsg, __half* C,
               int M, int N, int K, hipStream_t s) {
  dim3 g((M + 63) / 64, (N + 63) / 64), b(256);
  pg44_k<4, 4, 2><<<g, b, 0, s>>>(A, B, As, Ws, rsg, C, M, N, K);
}

}  // namespace

torch::Tensor w4a8_single_gemm_gfx906(torch::Tensor weight_tile,
                                      torch::Tensor weight_scale,
                                      torch::Tensor x) {
  TORCH_CHECK(x.is_cuda() && weight_tile.is_cuda() && weight_scale.is_cuda(),
              "w4a8_single_gemm_gfx906: tensors must be CUDA");
  TORCH_CHECK(x.scalar_type() == torch::kHalf, "w4a8_single_gemm_gfx906: x must be fp16");
  TORCH_CHECK(weight_tile.scalar_type() == torch::kByte,
              "w4a8_single_gemm_gfx906: weight_tile must be uint8");
  TORCH_CHECK(weight_scale.scalar_type() == torch::kHalf,
              "w4a8_single_gemm_gfx906: weight_scale must be fp16");
  TORCH_CHECK(weight_tile.is_contiguous() && weight_scale.is_contiguous() &&
                  x.is_contiguous(),
              "w4a8_single_gemm_gfx906: inputs must be contiguous");
  TORCH_CHECK(x.dim() == 2 && weight_scale.dim() == 2,
              "w4a8_single_gemm_gfx906: x/scale must be 2D");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = weight_scale.size(1);
  const int64_t G = weight_scale.size(0);
  TORCH_CHECK(M >= 1, "w4a8_single_gemm_gfx906: M must be >= 1");
  TORCH_CHECK(K % 512 == 0, "w4a8_single_gemm_gfx906: K must be a multiple of 512 (got ", K, ")");
  TORCH_CHECK(G == K / 128, "w4a8_single_gemm_gfx906: scale rows must be K/128");
  TORCH_CHECK(weight_tile.numel() == (K / 32) * N * 16,
              "w4a8_single_gemm_gfx906: weight_tile numel mismatch");
  TORCH_CHECK(N >= 1, "w4a8_single_gemm_gfx906: N must be >= 1");
  TORCH_CHECK(weight_tile.data_ptr() != nullptr && weight_scale.data_ptr() != nullptr,
              "w4a8_single_gemm_gfx906: null data");

  static bool logged = false;
  if (!logged && getenv("W4A8_SINGLE_LOG") != nullptr) {
    logged = true;
    fprintf(stderr, "[w4a8-single] pid=%d first call M=%lld N=%lld K=%lld\n",
            (int)getpid(), (long long)M, (long long)N, (long long)K);
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  auto opts = x.options();
  auto out = torch::empty({M, N}, opts);

  const uint4* B = reinterpret_cast<const uint4*>(weight_tile.data_ptr());
  const __half* Ws = (const __half*)weight_scale.data_ptr();
  const __half* X = (const __half*)x.data_ptr();
  __half* C = (__half*)out.data_ptr();

  if (M == 1) {
    const int W = pick_W((int)K, (int)N);
    const size_t shmem = (size_t)K + (size_t)G * sizeof(int);
    dim3 g((N + 63) / 64), b(64 * W);
#define L1(WW) gemv_1_fq_k<WW><<<g, b, shmem, stream>>>(X, B, Ws, C, (int)N, (int)K)
    switch (W) {
      case 16: L1(16); break;
      case 12: L1(12); break;
      case 10: L1(10); break;
      case 8: L1(8); break;
      case 5: L1(5); break;
      default: L1(4); break;
    }
#undef L1
    return out;
  }

  auto aq = torch::empty({M, K}, opts.dtype(torch::kChar));
  auto as = torch::empty({M}, opts);
  auto rsg = torch::empty({M, G}, opts.dtype(torch::kInt32));
  actquant_rsg_k<<<(int)M, 256, 0, stream>>>(
      X, (int8_t*)aq.data_ptr(), (__half*)as.data_ptr(),
      (int32_t*)rsg.data_ptr(), (int)M, (int)K);

  const int8_t* A = (const int8_t*)aq.data_ptr();
  const __half* As = (const __half*)as.data_ptr();
  const int32_t* RSG = (const int32_t*)rsg.data_ptr();
  if (M <= 8) {
    switch (M) {
      case 2: launch_gemv<2>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
      case 3: launch_gemv<3>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
      case 4: launch_gemv<4>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
      case 5: launch_gemv<5>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
      case 6: launch_gemv<6>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
      case 7: launch_gemv<7>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
      case 8: launch_gemv<8>(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream); break;
    }
  } else if (M <= 64) {
    launch_rows8(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream);
  } else {
    launch_pg(A, B, As, Ws, RSG, C, (int)M, (int)N, (int)K, stream);
  }
  return out;
}
