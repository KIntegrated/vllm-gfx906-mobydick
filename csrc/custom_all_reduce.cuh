// Ported from DodoidOfficial/project-906 (Apache-2.0),
// https://github.com/DodoidOfficial/project-906
#pragma once

#include "custom_collective_common.cuh"

namespace vllm {

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  // note: we don't reorder the address so the accumulation order is the same
  // for all ranks, ensuring bitwise identical results
  auto dp = *_dp;
  barrier_at_start<ngpus>(sg, self_sg, rank);
  // do the actual reduction
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < size;
       idx += gridDim.x * blockDim.x) {
    ((P*)result)[idx] = packed_reduce<P, ngpus, A>((const P**)&dp.ptrs[0], idx);
  }
  barrier_at_end<ngpus, true>(sg, self_sg, rank);
}

template <typename P>
DINLINE P* get_tmp_buf(Signal* sg) {
  return (P*)(((Signal*)sg) + 1);
}

/**
 * gfx906 one-shot all-reduce, pull model. Built for a PCIe-only 8xMI50 mesh,
 * where the kernel above cannot be used: it reads peer *inputs* and synchronises
 * with a push-shaped counter mesh in which every rank writes into every peer's
 * Signal. Writing across this link is exactly what the fabric cannot order -- 61
 * orderings lost in 24000 checks, docs/gfx906/glm53-flash.md -- and
 * nothing in that path publishes payload with a system-scope release, so it also
 * assumes coherence that PCIe hops do not provide. Here a rank only ever writes
 * its own memory and peers read it, the direction that measured zero violations.
 *
 * Per block b, with blocks fully independent (a block's strided slice is the
 * same index set on every rank, so there is no grid-wide barrier and no coupling
 * between blocks or between ranks beyond the slot itself):
 *
 *   1. copy my slice into MY OWN slot at parity (seq & 1);
 *   2. __threadfence_system(), then release-publish seq into MY pull_seq[b];
 *   3. one thread per peer acquire-spins until that peer's pull_seq[b] >= seq;
 *   4. read every peer's slot for my slice, accumulate in fp32, write result.
 *
 * seq comes from a device-resident counter (Signal::pull_ctr), not from the
 * host: kernel arguments are frozen at CUDA-graph capture, so a host-supplied
 * sequence would replay as a constant forever. Two slots are sufficient despite
 * arbitrary skew between ranks: overwriting parity(seq) happens at seq+2, which
 * needs this rank to have consumed seq+1, which needs every peer to have
 * published seq+1, which by program order means each peer already finished the
 * kernel that read my slot for seq.
 *
 * Peers are accumulated in ascending rank order with fp32 adds, identically on
 * every rank, so all ranks get bitwise identical results -- the property the
 * 1-stage kernel above documents and depends on.
 *
 * The spin is deliberately unbounded. A bounded spin would have to return a
 * partial sum -- a silent wrong answer, the one failure mode this design exists
 * to avoid -- or fall back mid-kernel, which a captured graph cannot do. A stuck
 * collective surfaces as vLLM's execute-model timeout rather than as bad tokens.
 */

// gfx906 pull-model SPIN COUNTER (opt-in: a null pointer compiles the writes out, so the
// shipping path pays nothing). See docs/gfx906/glm53-flash.md for why this exists and
// what each field means. clock64() on gfx9+ is s_memrealtime (HW_REG_GLOBAL_TIMER):
// nanoseconds, and SYSTEM-WIDE -- the same clock on all eight cards and the CPU, which is
// what makes a cross-rank arrival spread meaningful. Stamps are taken by thread 0 of each
// block, so "peer wait" is what the BLOCK observed (publish -> __syncthreads release),
// including its own rendezvous latency, which is part of what a barrier costs.
enum PullStatField : int {
  PSTAT_A_LAUNCH = 0, PSTAT_A_PREP, PSTAT_A_PEERWAIT, PSTAT_A_REDUCE,
  PSTAT_B_LAUNCH, PSTAT_B_PEERWAIT, PSTAT_B_GATHER,
  PSTAT_C_LAUNCH, PSTAT_C_PREP, PSTAT_C_PEERWAIT, PSTAT_C_REDUCE,
  PSTAT_BLOCKS, PSTAT_PAYLOAD_BYTES,
  // Counting/units fixes from window 20261127-2109. (a) The *_LAUNCH fields count BLOCK
  // launches, and blocks = min(36, ceil(packs/512)) is 1..6 at decode sizes, so per-step
  // figures derived from them carry that factor. With it measured (~4 at the observed size),
  // the counter's ~292 block-launches/step becomes ~73 collectives/step, which agrees with
  // the model's out_proj+down_proj row-parallel sites (~90) and with the ATT census bound
  // (~500 kernel launches/step total, which cannot contain 584 AR launches). (b) PAYLOAD_BYTES
  // multiplied PACKS by sizeof(T) instead of sizeof(P), under-reporting payload by the packing
  // factor (4x for fp16): the reported 3.2 KiB was really ~12.9 KiB, which is why it looked
  // like the wrong collective was being measured. Both are fixed explicitly rather than
  // corrected in prose.
  PSTAT_A_COLLECTIVES, PSTAT_B_COLLECTIVES, PSTAT_C_COLLECTIVES,
  PSTAT_NFIELDS
};
struct PullStats { unsigned long long f[PSTAT_NFIELDS]; };
__device__ __forceinline__ unsigned long long pull_now_ns() {
  return (unsigned long long) clock64();
}
__device__ __forceinline__ void pull_stat_add(PullStats* st, int field,
                                              unsigned long long v) {
  if (st != nullptr) atomicAdd(&st->f[field], v);
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_1stage_pull(RankData* _dp, RankSignals sg,
                                    Signal* self_sg, T* __restrict__ result,
                                    int rank, int size, PullData pd, PullStats* st) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  constexpr int64_t kSlotPacks = kPullSlotBytes / sizeof(P);
  const int offset = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const RankData dp = *_dp;
  const uint32_t seq = self_sg->pull_ctr[blockIdx.x] + 1;
  unsigned long long t0 = 0, t_run = 0;
  if (st != nullptr && threadIdx.x == 0) t0 = pull_now_ns();
  // Payload comes from pd (cached); the sequence numbers come from sg/self_sg
  // (uncached). See PullData for why those two cannot share an allocation.
  P* const parity = reinterpret_cast<P*>(pd.ptrs[rank]) + (seq & 1) * kSlotPacks;

  // 1-2. publish. Nothing here is written by a peer.
  const P* input = reinterpret_cast<const P*>(dp.ptrs[rank]);
  for (int idx = offset; idx < size; idx += stride) parity[idx] = input[idx];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    pull_publish(&self_sg->pull_seq[blockIdx.x], seq);
  }
  if (st != nullptr && threadIdx.x == 0) t_run = pull_now_ns();

  // 3. wait for this same seq from every peer. One thread per peer so the waits
  // overlap; my own publish is already visible by construction.
  if (threadIdx.x < ngpus && threadIdx.x != rank) {
    const uint32_t* peer_seq = &sg.signals[threadIdx.x]->pull_seq[blockIdx.x];
    while (pull_poll(peer_seq) < seq) {
    }
  }
  __syncthreads();
  if (st != nullptr && threadIdx.x == 0) {
    const unsigned long long t = pull_now_ns();
    pull_stat_add(st, PSTAT_C_PREP, t_run - t0);
    pull_stat_add(st, PSTAT_C_PEERWAIT, t - t_run);
    t_run = t;
  }

  // 4. reduce.
  for (int idx = offset; idx < size; idx += stride) {
    A acc{};
#pragma unroll
    for (int p = 0; p < ngpus; p++) {
      const P* src = p == rank
                         ? parity
                         : reinterpret_cast<P*>(pd.ptrs[p]) +
                               (seq & 1) * kSlotPacks;
      acc = packed_assign_add(acc, upcast<T, P::size>(src[idx]));
    }
    ((P*)result)[idx] = downcast<P>(acc);
  }

  // Advance this block's private counter. Safe here: pull_ctr is single-writer
  // (this rank, this block) and every peer read finished above.
  __syncthreads();
  if (threadIdx.x == 0) {
    if (st != nullptr) {
      const unsigned long long t = pull_now_ns();
      pull_stat_add(st, PSTAT_C_REDUCE, t - t_run);
      pull_stat_add(st, PSTAT_C_LAUNCH, 1);
      if (blockIdx.x == 0) pull_stat_add(st, PSTAT_C_COLLECTIVES, 1);
      pull_stat_add(st, PSTAT_BLOCKS, 1);
      pull_stat_add(st, PSTAT_PAYLOAD_BYTES,
                      (unsigned long long) ((int64_t) size * (int64_t) sizeof(P)));
    }
    self_sg->pull_ctr[blockIdx.x] = seq;
  }
}

/*
 * gfx906 two-shot all-reduce, phase 1: reduce-scatter.
 *
 * Why a two-shot at all: one-shot moves (W-1) x payload across a fabric that delivers
 * about 0.73 GB/s on cross-link reads, which is what makes it lose above ~30 kB. This
 * moves about 1.75 x payload by splitting the reduction into a scatter (each rank
 * reduces only ITS chunk) and a gather (each rank collects the W reduced chunks), and
 * pays one extra kernel launch instead of a grid barrier.
 *
 * Block independence is preserved the way the one-shot does it: block b's slice is the
 * same set of global pack indices on every rank. So a consumer block reads exactly the
 * packs its producer block wrote, and waits on exactly that producer block's sequence
 * number. No grid barrier, no cross-block coupling, nothing that has to survive a grid
 * size that differs between eager calls and captured graphs.
 *
 * Layout: A = each rank's raw payload (published in full, because every peer needs a
 * different 1/W slice of it), B = the reduced chunk, which is the only thing phase 2
 * reads. Both parity double-buffered. Traffic across the link here is (W-1)/W per
 * phase, not (W-1).
 *
 * Accumulation is fp32 in ascending rank order, identically on every rank, so all ranks
 * get bitwise identical results -- and the same numbers the one-shot produces.
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage_scatter(RankData* _dp, RankSignals sg,
                                       Signal* self_sg, T* __restrict__ result,
                                       int rank, int size, PullData pd, PullStats* st) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  constexpr int64_t kRegionPacks = kPullSlotBytes / sizeof(P);
  const RankData dp = *_dp;
  const int b = blockIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t first = (int64_t)b * blockDim.x + threadIdx.x;
  const uint32_t seq = self_sg->pull_ctr[b] + 1;
  unsigned long long t0 = 0, t_run = 0;
  if (st != nullptr && threadIdx.x == 0) t0 = pull_now_ns();
  // An inter-collective IDLE field was tried here and removed before ever being reported. It
  // stamped the interval from this block's previous collective exit to its next entry, but the
  // exit stamp is only written by the pull phases, so a stale stamp paired with a later entry and
  // the resulting intervals overlapped: gap_count came back ~20 against ~380 collectives, gaps up
  // to 139 ms, and the sum EXCEEDED the pass wall time -- a provable bound its own gate caught.
  // Idle time inside a decode step is a real open question (~50 ms of a ~73 ms step has neither
  // kernel work nor measured spin in it), but it needs an instrument that can be checked against
  // wall time, not one that violates it.
  P* const a = reinterpret_cast<P*>(pd.ptrs[rank]) + (seq & 1) * kRegionPacks;
  const int64_t chunk = ((int64_t)size + ngpus - 1) / ngpus;
  const int64_t lo = (int64_t)rank * chunk;
  const int64_t hi = std::min((int64_t)(rank + 1) * chunk, (int64_t)size);

  // Publish my full payload into my own A region. Peers each read only the slice
  // they need, so the link carries 1/W of this per peer, not all of it.
  const P* input = reinterpret_cast<const P*>(dp.ptrs[rank]);
  for (int64_t i = first; i < size; i += stride) a[i] = input[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    pull_publish(&self_sg->pull2_a_seq[b], seq);
  }
  if (st != nullptr && threadIdx.x == 0) t_run = pull_now_ns();

  // Reduce only MY chunk: peers' A slices intersected with my block's slice.
  if (threadIdx.x < ngpus && threadIdx.x != rank) {
    const uint32_t* peer_seq = &sg.signals[threadIdx.x]->pull2_a_seq[b];
    while (pull_poll(peer_seq) < seq) {
    }
  }
  __syncthreads();
  if (st != nullptr && threadIdx.x == 0) {
    const unsigned long long t = pull_now_ns();
    pull_stat_add(st, PSTAT_A_PREP, t_run - t0);
    pull_stat_add(st, PSTAT_A_PEERWAIT, t - t_run);
    t_run = t;
  }
  P* const bb = reinterpret_cast<P*>(pd.ptrs[rank]) +
                (2 + (seq & 1)) * kRegionPacks;
  for (int64_t i = first; i < size; i += stride) {
    if (i < lo || i >= hi) continue;
    A acc{};
#pragma unroll
    for (int p = 0; p < ngpus; p++) {
      const P* src = p == rank
                         ? a
                         : reinterpret_cast<P*>(pd.ptrs[p]) +
                               (seq & 1) * kRegionPacks;
      acc = packed_assign_add(acc, upcast<T, P::size>(src[i]));
    }
    bb[i - lo] = downcast<P>(acc);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    pull_publish(&self_sg->pull2_b_seq[b], seq);
    if (st != nullptr) {
      const unsigned long long t = pull_now_ns();
      pull_stat_add(st, PSTAT_A_REDUCE, t - t_run);
      pull_stat_add(st, PSTAT_A_LAUNCH, 1);
      if (blockIdx.x == 0) pull_stat_add(st, PSTAT_A_COLLECTIVES, 1);
      pull_stat_add(st, PSTAT_BLOCKS, 1);
      pull_stat_add(st, PSTAT_PAYLOAD_BYTES,
                      (unsigned long long) ((int64_t) size * (int64_t) sizeof(P)));
    }
  }
}

/*
 * gfx906 two-shot phase 2: all-gather of the reduced chunks.
 *
 * Element g belongs to chunk g / chunk, which was reduced by rank (g / chunk) and
 * lives in that rank's B region at the chunk-local offset. My own chunk comes from my
 * own B (written by this same block in phase 1, and phase 2 is a separate launch in the
 * same stream, so it is already visible). Nothing here writes peer memory, and the
 * sequence number still comes from a device-resident counter: this launch's arguments
 * are frozen at capture exactly like every other.
 *
 * The call's counter advances here and only here: one increment per collective, not per
 * kernel, or the two phases of the next call would disagree about which slot is live.
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage_gather(RankData* _dp, RankSignals sg,
                                      Signal* self_sg, T* __restrict__ result,
                                      int rank, int size, PullData pd, PullStats* st) {
  using P = typename packed_t<T>::P;
  constexpr int64_t kRegionPacks = kPullSlotBytes / sizeof(P);
  const int b = blockIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t first = (int64_t)b * blockDim.x + threadIdx.x;
  const uint32_t seq = self_sg->pull_ctr[b] + 1;
  const int64_t chunk = ((int64_t)size + ngpus - 1) / ngpus;
  unsigned long long t0 = 0, t_run = 0;
  if (st != nullptr && threadIdx.x == 0) t0 = pull_now_ns();

  if (threadIdx.x < ngpus && threadIdx.x != rank) {
    const uint32_t* peer_seq = &sg.signals[threadIdx.x]->pull2_b_seq[b];
    while (pull_poll(peer_seq) < seq) {
    }
  }
  __syncthreads();
  if (st != nullptr && threadIdx.x == 0) {
    t_run = pull_now_ns();
    pull_stat_add(st, PSTAT_B_PEERWAIT, t_run - t0);
  }

  for (int64_t i = first; i < size; i += stride) {
    const int64_t owner = i / chunk;
    const int64_t local = i - owner * chunk;
    const P* src =
        owner == rank
            ? reinterpret_cast<P*>(pd.ptrs[rank]) + (2 + (seq & 1)) * kRegionPacks
            : reinterpret_cast<P*>(pd.ptrs[owner]) + (2 + (seq & 1)) * kRegionPacks;
    ((P*)result)[i] = src[local];
  }

  // One increment per collective (this is the second of the two launches).
  __syncthreads();
  if (threadIdx.x == 0) {
    if (st != nullptr) {
      const unsigned long long t = pull_now_ns();
      pull_stat_add(st, PSTAT_B_GATHER, t - t_run);
      pull_stat_add(st, PSTAT_B_LAUNCH, 1);
      if (blockIdx.x == 0) pull_stat_add(st, PSTAT_B_COLLECTIVES, 1);
      pull_stat_add(st, PSTAT_PAYLOAD_BYTES,
                      (unsigned long long) ((int64_t) size * (int64_t) sizeof(P)));
    }
    self_sg->pull_ctr[b] = seq;
  }
}

/*
 * gfx906 fused, wavefront-striped, rotated-load two-shot pull all-reduce.
 *
 * Replaces the contiguous chunk = ceil(size / W) split and two-launch
 * scatter+gather with:
 *   1. Wavefront-striped ownership: owner = (threadIdx.x * ngpus) / blockDim.x,
 *      so every block has all ngpus ranks active symmetrically (no idle blocks
 *      and no 2x split-block asymmetry on ranks 2 & 5).
 *   2. Single-kernel fusion: Phase B reads only indices produced by the same
 *      block b in Phase A, so one launch suffices with per-block pull2_b_seq[b].
 *   3. Rotated peer load order (p = (rank + k) % ngpus) into vals[ngpus]
 *      before fp32 accumulation (in ascending rank order for bitwise identity).
 */
template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage_pull_fused(RankData* _dp, RankSignals sg,
                                          Signal* self_sg,
                                          T* __restrict__ result, int rank,
                                          int size, PullData pd,
                                          PullStats* st) {
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  constexpr int64_t kRegionPacks = kPullSlotBytes / sizeof(P);
  const RankData dp = *_dp;
  const int b = blockIdx.x;
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  const int64_t first = (int64_t)b * blockDim.x + threadIdx.x;
  const uint32_t seq = self_sg->pull_ctr[b] + 1;
  const int owner = (threadIdx.x * ngpus) / blockDim.x;
  unsigned long long t0 = 0, t_run = 0;
  if (st != nullptr && threadIdx.x == 0) t0 = pull_now_ns();

  P* const a = reinterpret_cast<P*>(pd.ptrs[rank]) + (seq & 1) * kRegionPacks;
  const P* input = reinterpret_cast<const P*>(dp.ptrs[rank]);
  for (int64_t i = first; i < size; i += stride) a[i] = input[i];
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    pull_publish(&self_sg->pull2_a_seq[b], seq);
  }
  if (st != nullptr && threadIdx.x == 0) t_run = pull_now_ns();

  if (threadIdx.x < ngpus && threadIdx.x != rank) {
    const uint32_t* peer_seq = &sg.signals[threadIdx.x]->pull2_a_seq[b];
    while (pull_poll(peer_seq) < seq) {
    }
  }
  __syncthreads();
  if (st != nullptr && threadIdx.x == 0) {
    const unsigned long long t = pull_now_ns();
    pull_stat_add(st, PSTAT_A_PREP, t_run - t0);
    pull_stat_add(st, PSTAT_A_PEERWAIT, t - t_run);
    t_run = t;
  }

  if (owner == rank) {
    P* const bb = reinterpret_cast<P*>(pd.ptrs[rank]) +
                  (2 + (seq & 1)) * kRegionPacks;
    for (int64_t i = first; i < size; i += stride) {
      P vals[ngpus];
#pragma unroll
      for (int k = 0; k < ngpus; k++) {
        const int p = (rank + k) % ngpus;
        const P* src = p == rank
                           ? input
                           : reinterpret_cast<const P*>(pd.ptrs[p]) +
                                 (seq & 1) * kRegionPacks;
        vals[p] = src[i];
      }
      A acc{};
#pragma unroll
      for (int p = 0; p < ngpus; p++) {
        acc = packed_assign_add(acc, upcast<T, P::size>(vals[p]));
      }
      const P reduced = downcast<P>(acc);
      bb[i] = reduced;
      ((P*)result)[i] = reduced;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    pull_publish(&self_sg->pull2_b_seq[b], seq);
    if (st != nullptr) {
      const unsigned long long t = pull_now_ns();
      pull_stat_add(st, PSTAT_A_REDUCE, t - t_run);
      pull_stat_add(st, PSTAT_A_LAUNCH, 1);
      if (blockIdx.x == 0) pull_stat_add(st, PSTAT_A_COLLECTIVES, 1);
      pull_stat_add(st, PSTAT_BLOCKS, 1);
      pull_stat_add(st, PSTAT_PAYLOAD_BYTES,
                      (unsigned long long)((int64_t)size * (int64_t)sizeof(P)));
      t_run = t;
    }
  }

  if (threadIdx.x < ngpus && threadIdx.x != rank) {
    const uint32_t* peer_seq = &sg.signals[threadIdx.x]->pull2_b_seq[b];
    while (pull_poll(peer_seq) < seq) {
    }
  }
  __syncthreads();
  if (st != nullptr && threadIdx.x == 0) {
    const unsigned long long t = pull_now_ns();
    pull_stat_add(st, PSTAT_B_PEERWAIT, t - t_run);
    t_run = t;
  }

  if (owner != rank) {
    const P* src = reinterpret_cast<const P*>(pd.ptrs[owner]) +
                   (2 + (seq & 1)) * kRegionPacks;
    for (int64_t i = first; i < size; i += stride) {
      ((P*)result)[i] = src[i];
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (st != nullptr) {
      const unsigned long long t = pull_now_ns();
      pull_stat_add(st, PSTAT_B_GATHER, t - t_run);
      pull_stat_add(st, PSTAT_B_LAUNCH, 1);
      if (blockIdx.x == 0) pull_stat_add(st, PSTAT_B_COLLECTIVES, 1);
      pull_stat_add(st, PSTAT_PAYLOAD_BYTES,
                      (unsigned long long)((int64_t)size * (int64_t)sizeof(P)));
    }
    self_sg->pull_ctr[b] = seq;
  }
}

template <typename T, int ngpus>
__global__ void __launch_bounds__(512, 1)
    cross_device_reduce_2stage(RankData* _dp, RankSignals sg, Signal* self_sg,
                               T* __restrict__ result, int rank, int size) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  using P = typename packed_t<T>::P;
  using A = typename packed_t<T>::A;
  int part = size / ngpus;
  int start = rank * part;
  int end = rank == ngpus - 1 ? size : start + part;
  int largest_part = part + size % ngpus;
  const P* ptrs[ngpus];
  P* tmps[ngpus];
#pragma unroll
  for (int i = 0; i < ngpus; i++) {
    int target = (rank + i) % ngpus;
    // Absolute rank order (same as 1-stage); tmps keeps the (rank + i) rotation
    // for stage 2.
    ptrs[i] = (const P*)_dp->ptrs[i];
    tmps[i] = get_tmp_buf<P>(sg.signals[target]);
  }
  auto tmp_out = tmps[0];
  barrier_at_start<ngpus>(sg, self_sg, rank);

  // stage 1: reduce scatter
  for (int idx = start + tid; idx < end; idx += stride) {
    tmp_out[idx - start] = packed_reduce<P, ngpus, A>(ptrs, idx);
  }
  barrier_at_end<ngpus>(sg, self_sg, rank);

  // stage 2: allgather. Note: it's important to match the tid between
  // the two stages, because visibility across devices is only guaranteed
  // between threads that have the same tid. If thread i computes the sum of
  // start + i in the first stage, then thread i also gathers start + i from
  // all ranks.

  for (int idx = tid; idx < largest_part; idx += stride) {
#pragma unroll
    for (int i = 0; i < ngpus; i++) {
      int gather_from_rank = ((rank + i) % ngpus);
      if (gather_from_rank == ngpus - 1 || idx < part) {
        int dst_idx = gather_from_rank * part + idx;
        ((P*)result)[dst_idx] = tmps[i][idx];
      }
    }
  }
}

using IPC_KEY = std::array<uint8_t, sizeof(cudaIpcMemHandle_t)>;
static_assert(sizeof(IPC_KEY) == sizeof(cudaIpcMemHandle_t));
static_assert(alignof(IPC_KEY) == alignof(cudaIpcMemHandle_t));

class CustomAllreduce {
 public:
  int rank_;
  int world_size_;
  // Full NVLink or xGMI connection between GPUs.
  bool fully_connected_;

  RankSignals sg_;
  // Stores a map from a pointer to its peer pointers from all ranks.
  std::unordered_map<void*, RankData*> buffers_;
  Signal* self_sg_;

  // Stores rank data from all ranks. This is mainly for cuda graph purposes.
  // For cuda graph to work, all kernel arguments must be fixed during graph
  // capture time. However, the peer pointers are not known during graph
  // capture time. Therefore, during capture, we increment the rank data
  // pointer and use that as the argument to the kernel. The kernel arguments
  // are stored in graph_unreg_buffers_. The actual peer pointers will be
  // filled in at the memory pointed to by the pointers in
  // graph_unreg_buffers_ when the IPC handles are exchanged between ranks.
  //
  // The overall process looks like this:
  // 1. Graph capture.
  // 2. Each rank obtains the IPC handles for each addresses used during cuda
  // graph capture using get_graph_buffer_ipc_meta.
  // 3. (In Python) all gather the IPC handles.
  // 4. Obtain the peer pointers by opening the IPC handles, and store them in
  // the rank data array at corresponding positions.
  RankData *d_rank_data_base_, *d_rank_data_end_;
  std::vector<void*> graph_unreg_buffers_;
  PullData pull_data_{};
  bool pull_ready_ = false;
  // Spin-counter buffer, allocated and owned by Python; null unless
  // VLLM_GFX906_AR_SPIN_STATS asked for it. FROZEN AT GRAPH CAPTURE like the payload
  // slots, so it must be set in __init__, before capture.
  PullStats* pull_stats_ = nullptr;
  // a map from IPC handles to opened IPC pointers
  std::map<IPC_KEY, char*> ipc_handles_;

  /**
   * Signals are an array of ipc-enabled buffers from all ranks.
   * For each of the buffer, the layout is as follows:
   * | -- sizeof(Signal) -- | ------ a few MB ----- |
   * The first section is for allreduce synchronization, and the second
   * section is for storing the intermediate results required by some
   * allreduce algos.
   *
   * Note: this class does not own any device memory. Any required buffers
   * are passed in from the constructor.
   */
  CustomAllreduce(Signal** signals, void* rank_data, size_t rank_data_sz,
                  int rank, int world_size, bool fully_connected = true)
      : rank_(rank),
        world_size_(world_size),
        fully_connected_(fully_connected),
        self_sg_(signals[rank]),
        d_rank_data_base_(reinterpret_cast<RankData*>(rank_data)),
        d_rank_data_end_(d_rank_data_base_ + rank_data_sz / sizeof(RankData)) {
    for (int i = 0; i < world_size_; i++) {
      sg_.signals[i] = signals[i];
    }
  }

  /*
   * Payload slots for the pull-model kernel, one per rank, from an allocation the
   * caller chose to be CACHED. Must be called before a pull all-reduce runs; the
   * kernel takes these by value at launch, and under CUDA-graph capture that
   * snapshot is exactly what the replay uses, so these pointers must be stable for
   * the life of the communicator (Python allocates them once in __init__).
   */
  void set_pull_buffers(void* const* ptrs) {
    for (int i = 0; i < world_size_; i++) {
      if (ptrs[i] == nullptr)
        throw std::runtime_error(
            "gfx906 pull all-reduce: null payload buffer for rank " +
            std::to_string(i));
      pull_data_.ptrs[i] = ptrs[i];
    }
    pull_ready_ = true;
  }

  bool pull_buffers_ready() const { return pull_ready_; }

  // Spin counter: Python allocates one int64 tensor of PSTAT_NFIELDS entries per
  // communicator, passes the device pointer here, and reads the tensor directly -- so
  // nothing has to be marshalled back through the binding and a measuring run can zero
  // it at any point. Passing 0 disables and compiles the kernel writes out.
  void set_pull_stats(void* p) { pull_stats_ = reinterpret_cast<PullStats*>(p); }

  // Python mirrors the field order, so it asks for the count and refuses to read a layout
  // it cannot verify rather than silently mislabelling a field.
  size_t pull_stats_fields() const { return (size_t) PSTAT_NFIELDS; }

  char* open_ipc_handle(const void* ipc_handle) {
    auto [it, new_handle] =
        ipc_handles_.insert({*((IPC_KEY*)ipc_handle), nullptr});
    if (new_handle) {
      char* ipc_ptr;
      CUDACHECK(cudaIpcOpenMemHandle((void**)&ipc_ptr,
                                     *((const cudaIpcMemHandle_t*)ipc_handle),
                                     cudaIpcMemLazyEnablePeerAccess));
      it->second = ipc_ptr;
    }
    return it->second;
  }

  std::pair<std::string, std::vector<int64_t>> get_graph_buffer_ipc_meta() {
    auto num_buffers = graph_unreg_buffers_.size();
    auto handle_sz = sizeof(cudaIpcMemHandle_t);
    std::string handles(handle_sz * num_buffers, static_cast<char>(0));
    std::vector<int64_t> offsets(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto ptr = graph_unreg_buffers_[i];
      void* base_ptr;
      // note: must share the base address of each allocation, or we get wrong
      // address
      if (cuPointerGetAttribute(&base_ptr, rangeStartAddrAttr,
                                (CUdeviceptr)ptr) != CUDA_SUCCESS)
        throw std::runtime_error("failed to get pointer attr");
      CUDACHECK(cudaIpcGetMemHandle(
          (cudaIpcMemHandle_t*)&handles[i * handle_sz], base_ptr));
      offsets[i] = ((char*)ptr) - ((char*)base_ptr);
    }
    return std::make_pair(handles, offsets);
  }

  void check_rank_data_capacity(size_t num = 1) {
    if (d_rank_data_base_ + num > d_rank_data_end_)
      throw std::runtime_error(
          "Rank data buffer is overflowed by " +
          std::to_string(d_rank_data_base_ + num - d_rank_data_end_));
  }

  /**
   * Register already-shared IPC pointers.
   */
  void register_buffer(void** ptrs) {
    check_rank_data_capacity();
    RankData data;
    for (int i = 0; i < world_size_; i++) {
      data.ptrs[i] = ptrs[i];
    }
    auto d_data = d_rank_data_base_++;
    CUDACHECK(
        cudaMemcpy(d_data, &data, sizeof(RankData), cudaMemcpyHostToDevice));
    buffers_[ptrs[rank_]] = d_data;
  }

  // Note: when registering graph buffers, we intentionally choose to not
  // deduplicate the addresses. That means if the allocator reuses some
  // addresses, they will be registered again. This is to account for the
  // remote possibility of different allocation patterns between ranks. For
  // example, rank 1 may get the same input address for the second allreduce,
  // but rank 2 got a different address. IPC handles have internal reference
  // counting mechanism so overhead should be small.
  void register_graph_buffers(
      const std::vector<std::string>& handles,
      const std::vector<std::vector<int64_t>>& offsets) {
    auto num_buffers = graph_unreg_buffers_.size();
    check_rank_data_capacity(num_buffers);
    std::vector<RankData> rank_data(num_buffers);
    for (int i = 0; i < num_buffers; i++) {
      auto self_ptr = graph_unreg_buffers_[i];
      auto& rd = rank_data[i];
      for (int j = 0; j < world_size_; j++) {
        if (j != rank_) {
          char* handle =
              open_ipc_handle(&handles[j][i * sizeof(cudaIpcMemHandle_t)]);
          handle += offsets[j][i];
          rd.ptrs[j] = handle;
        } else {
          rd.ptrs[j] = self_ptr;
        }
      }
    }
    CUDACHECK(cudaMemcpy(d_rank_data_base_, rank_data.data(),
                         sizeof(RankData) * num_buffers,
                         cudaMemcpyHostToDevice));
    d_rank_data_base_ += num_buffers;
    graph_unreg_buffers_.clear();
  }

  /**
   * Performs allreduce, assuming input has already been registered.
   *
   * Block and grid default configs are results after careful grid search.
   * Using 36 blocks give the best or close to the best runtime on the devices
   * I tried: A100, A10, A30, T4, V100. You'll notice that NCCL kernels also
   * only take a small amount of SMs. Not quite sure the underlying reason,
   * but my guess is that too many SMs will cause contention on NVLink bus.
   */
  template <typename T>
  void allreduce(cudaStream_t stream, T* input, T* output, int size,
                 int threads = 512, int block_limit = defaultBlockLimit) {
    auto d = packed_t<T>::P::size;
    if (size % d != 0)
      throw std::runtime_error(
          "custom allreduce currently requires input length to be multiple "
          "of " +
          std::to_string(d));
    if (block_limit > kMaxBlocks)
      throw std::runtime_error("max supported block limit is " +
                               std::to_string(kMaxBlocks) + ". Got " +
                               std::to_string(block_limit));

    RankData* ptrs;
    cudaStreamCaptureStatus status;
    CUDACHECK(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusActive) {
      ptrs = d_rank_data_base_ + graph_unreg_buffers_.size();
      graph_unreg_buffers_.push_back(input);
    } else {
      auto it = buffers_.find(input);
      if (it == buffers_.end())
        throw std::runtime_error(
            "buffer address " +
            std::to_string(reinterpret_cast<uint64_t>(input)) +
            " is not registered!");
      ptrs = it->second;
    }

    size /= d;
    auto bytes = size * sizeof(typename packed_t<T>::P);
    int blocks = std::min(block_limit, (size + threads - 1) / threads);

    // Check environment variable once
    const char* env_algo = std::getenv("VLLM_CUSTOM_ALLREDUCE_ALGO");
    bool force_1stage = false;
    bool force_2stage = false;
    bool force_pull = false;
    bool force_twoshot = false;
    bool force_twoshot_fused = false;
    if (env_algo != nullptr) {
      if (std::strcmp(env_algo, "1stage") == 0 ||
          std::strcmp(env_algo, "oneshot") == 0) {
        force_1stage = true;
      } else if (std::strcmp(env_algo, "2stage") == 0 ||
                 std::strcmp(env_algo, "twoshot") == 0) {
        force_2stage = true;
      } else if (std::strcmp(env_algo, "1stage_pull") == 0 ||
                 std::strcmp(env_algo, "pull") == 0) {
        force_pull = true;
      } else if (std::strcmp(env_algo, "2stage_pull_fused") == 0) {
        force_twoshot_fused = true;
      } else if (std::strcmp(env_algo, "2stage_pull") == 0) {
        /* "twoshot" is deliberately NOT an alias here: it already names the
         * generic two-stage kernel above, which is the one whose push-shaped
         * sync mesh this fabric cannot order. One name, one kernel. */
        force_twoshot = true;
      } else {
        throw std::runtime_error(
            "Invalid VLLM_CUSTOM_ALLREDUCE_ALGO: " + std::string(env_algo) +
            ". Valid values: 1stage, oneshot, 2stage, twoshot, 1stage_pull, "
            "pull, 2stage_pull, 2stage_pull_fused");
      }
    }
    // The pull kernel copies its slice into a fixed-capacity slot, so unlike the
    // generic kernels it has a payload ceiling. Refuse loudly rather than walk
    // past the staging area into a peer's signals. Checked here, after the algo
    // is known, so it never constrains 1stage/2stage at sizes they already
    // handle up to max_size.
    if ((force_pull || force_twoshot || force_twoshot_fused) &&
        static_cast<int64_t>(size) * static_cast<int64_t>(sizeof(T)) >
            static_cast<int64_t>(kPullSlotBytes)) {
      throw std::runtime_error(
          "gfx906 pull all-reduce payload " +
          std::to_string(static_cast<int64_t>(size) * sizeof(T)) +
          " B exceeds the " + std::to_string(kPullSlotBytes) +
          " B staging slot. This payload must go to RCCL: unset "
          "VLLM_CUSTOM_ALLREDUCE_ALGO, or shrink the batch.");
    }
    if ((force_pull || force_twoshot || force_twoshot_fused) && !pull_ready_) {
      // Without these the kernel would dereference null peer pointers, which is a
      // segfault in a kernel and a hang in a captured graph. Refuse here instead.
      throw std::runtime_error(
          "gfx906 pull all-reduce selected but no payload buffers were "
          "registered (set_pull_buffers was never called); the staging slots "
          "must be a separate cached allocation, see "
          "docs/gfx906/glm53-flash.md");
    }

#define KL(ngpus, name)                                                       \
  name<T, ngpus><<<blocks, threads, 0, stream>>>(ptrs, sg_, self_sg_, output, \
                                                 rank_, size);
/* The pull kernel carries the payload bases the generic kernels have no use for,
 * so it needs its own launcher macro rather than an unused argument everywhere. */
#define KLP(ngpus)                                                            \
  cross_device_reduce_1stage_pull<T, ngpus><<<blocks, threads, 0, stream>>>(  \
      ptrs, sg_, self_sg_, output, rank_, size, pull_data_, pull_stats_)
/* Two-shot is two launches on one stream: the stream order replaces the barrier that
 * would otherwise be needed between scatter and gather, which is why the second kernel
 * can read what the first one wrote to my own B region. */
#define KL2(ngpus)                                                            \
  do {                                                                        \
    cross_device_reduce_2stage_scatter<T, ngpus><<<blocks, threads, 0,        \
                                                    stream>>>(                \
        ptrs, sg_, self_sg_, output, rank_, size, pull_data_, pull_stats_);                \
    cross_device_reduce_2stage_gather<T, ngpus><<<blocks, threads, 0,         \
                                                  stream>>>(                  \
        ptrs, sg_, self_sg_, output, rank_, size, pull_data_, pull_stats_);                \
  } while (0)
#define KL2F(ngpus)                                                           \
  cross_device_reduce_2stage_pull_fused<T, ngpus><<<blocks, threads, 0,       \
                                                    stream>>>(                \
      ptrs, sg_, self_sg_, output, rank_, size, pull_data_, pull_stats_)
#define REDUCE_CASE(ngpus)                              \
  case ngpus: {                                         \
    if (force_twoshot_fused) {                          \
      KL2F(ngpus);                                      \
    } else if (force_twoshot) {                         \
      KL2(ngpus);                                       \
    } else if (force_pull) {                            \
      /* First branch on purpose: on a PCIe-only mesh   \
       * fully_connected_ is false and every branch     \
       * below launches nothing, silently. The pull     \
       * kernel needs no switch fabric, only peer       \
       * readable staging, so it must be reachable      \
       * without the connectivity gate.                 \
       */                                               \
      KLP(ngpus);                                       \
    } else if (force_1stage) {                          \
      KL(ngpus, cross_device_reduce_1stage);            \
    } else if (force_2stage) {                          \
      KL(ngpus, cross_device_reduce_2stage);            \
    } else {                                            \
      if (world_size_ == 2) {                           \
        KL(ngpus, cross_device_reduce_1stage);          \
      } else if (fully_connected_) {                    \
        if ((world_size_ <= 4 && bytes < 512 * 1024) || \
            (world_size_ <= 8 && bytes < 256 * 1024)) { \
          KL(ngpus, cross_device_reduce_1stage);        \
        } else {                                        \
          KL(ngpus, cross_device_reduce_2stage);        \
        }                                               \
      }                                                 \
    }                                                   \
    break;                                              \
  }

    switch (world_size_) {
      REDUCE_CASE(2)
      REDUCE_CASE(4)
      REDUCE_CASE(6)
      REDUCE_CASE(8)
      default:
        throw std::runtime_error(
            "custom allreduce only supports num gpus in (2,4,6,8). Actual "
            "num "
            "gpus = " +
            std::to_string(world_size_));
    }
#undef REDUCE_CASE
#undef KL
#undef KLP
#undef KL2
  }

  void allgather(cudaStream_t stream, void* input, void* output, int size_bytes,
                 int threads = 512, int block_limit = defaultBlockLimit);
  template <typename T>
  void mnnvl_lamport_allgather(cudaStream_t stream, T* input, T* output,
                               void* local_buffer, void* multicast_buffer,
                               uint32_t* epochs, int size_bytes,
                               int stage_size_bytes);
  template <typename T>
  void reduce_scatter(cudaStream_t stream, T* input, T* output, int size,
                      int threads = 512, int block_limit = defaultBlockLimit);
  template <typename T>
  void mnnvl_lamport_reduce_scatter(cudaStream_t stream, T* input, T* output,
                                    void* local_buffer, uint32_t* epochs,
                                    int size, int stage_size_bytes);
  template <typename T>
  void mnnvl_multimem_reduce_scatter(cudaStream_t stream,
                                     const T* multicast_input, T* output,
                                     Signal* local_signal,
                                     Signal* multicast_signal, int size,
                                     int block_limit);

  ~CustomAllreduce() {
    for (auto [_, ptr] : ipc_handles_) {
      CUDACHECK(cudaIpcCloseMemHandle(ptr));
    }
  }
};

/**
 * To inspect PTX/SASS, copy paste this header file to compiler explorer and
 * add a template instantiation:
 * template void vllm::CustomAllreduce::allreduce<half>(cudaStream_t, half *,
 *                                                       half *, int, int, int);
 */
}  // namespace vllm
