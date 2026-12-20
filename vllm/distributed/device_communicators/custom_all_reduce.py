# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
# Ported from DodoidOfficial/project-906 (Apache-2.0),
# https://github.com/DodoidOfficial/project-906

import atexit
import os
from contextlib import contextmanager
from typing import Literal, cast

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.all_reduce_utils import (
    CUSTOM_ALL_REDUCE_MAX_SIZES,
    gpu_p2p_access_check,
)
from vllm.distributed.device_communicators.nvlink_fabric import (
    SymmetricMemoryTopology,
    get_symmetric_memory_topology,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform

try:
    ops.meta_size()
    custom_ar = True
except Exception:
    # For CPUs
    custom_ar = False

try:
    import torch.distributed._symmetric_memory as torch_symm_mem
except ImportError:
    torch_symm_mem = None

# Mirror of kPullSlotBytes in csrc/custom_collective_common.cuh. If the two
# disagree, C++ throws mid-step; keep them together when either changes.
PULL_SLOT_BYTES = 1 << 20

# Mirror of kPullRegions in csrc/custom_collective_common.cuh: A0 A1 B0 B1, i.e.
# the one-shot's double-buffered payload plus the two-shot's reduced-chunk regions.
# The one-shot uses A0/A1 only, so the extra room costs it nothing -- but both paths
# share one allocation, because the algo is chosen by env at init time while the
# buffers must outlive that choice: kernel arguments freeze at graph capture.
# Field order mirrors enum PullStatField in csrc/custom_all_reduce.cuh. The count is
# checked against the extension at construction and a mismatch is a hard error: reading a
# layout that cannot be verified would silently mislabel every field, which is worse than
# not measuring.
# *_launches are BLOCK launches (thread 0 of each block); *_collectives count one per
# all-reduce. Blocks/collectives is measured, never assumed -- at decode payloads it is ~4, and
# dividing a per-step figure by the wrong factor was exactly what made the counter and the ATT
# census disagree in window 20261127-2109.
_PSTAT_NAMES = (
    "a_launches", "a_prep", "a_peerwait", "a_reduce",
    "b_launches", "b_peerwait", "b_gather",
    "c_launches", "c_prep", "c_peerwait", "c_reduce",
    "blocks", "payload_bytes",
    "a_collectives", "b_collectives", "c_collectives",
)
# gap_sum_ns / gap_max_ns / gap_count / last_exit were added to this layout and then REMOVED, on
# both sides of the binding: the intervals overlapped (a stale exit stamp paired with a later
# entry), gap_count came back ~20 against ~380 collectives, and the idle sum EXCEEDED the pass
# wall time -- which is exactly what the gate's bound check proved. Inter-collective idle inside a
# decode step is a real open question (~50 ms of a ~73 ms step has neither kernel work nor measured
# spin in it), but any replacement must be checkable against wall time before it reports anything.
# Read docs/gfx906/glm53-flash.md before re-adding an idle field.

_PSTAT_FIELDS = len(_PSTAT_NAMES)


def _spin_stats_enabled() -> bool:
    """Opt-in device-side spin counter (VLLM_GFX906_AR_SPIN_STATS=1).

    Why a counter inside the kernel instead of trusting the ATT census: a spin is
    CU-resident, so it IS kernel time and a covered census would have to count it -- but
    the census we ran covered 4 SEs of an unknown total, dropped records at 99% buffer
    fill, and aggregates by code object (module) rather than kernel. This counter is
    immune to all three: it times inside the all-reduce kernel itself, on whichever SE ran
    it, with no trace buffer to fill and no symbol table to resolve.
    """
    return os.environ.get("VLLM_GFX906_AR_SPIN_STATS", "0").strip().lower() not in (
        "",
        "0",
        "false",
        "no",
    )


PULL_REGIONS = 4

# Largest payload the pull kernel is allowed to take, measured on this box
# (tests/gfx906_custom_ar_pull.py --bench 4000, 8 ranks, steady state, us/call):
#
#   payload    rccl    pull
#      8kB     271.9    77.4   3.5x faster   <- M=1, hidden 4096, fp16
#     16kB     344.0   143.0   2.4x faster   <- M=2 (MTP)
#     24kB     344.0   222.5   1.5x faster
#     64kB     344.9   677.7   2.0x SLOWER
#    256kB     407.9  2454.7   6.0x SLOWER
#
# One-shot costs (W-1) x payload in cross-link reads, so it is latency-bound and
# winning below ~30 kB, then strictly bandwidth-bound and losing above it. RCCL's
# ring moves the same total bytes in (W-1)/W x 2 passes. The cap is therefore not
# a safety detail: without it this path is a large regression for any batch above
# ~4 decode tokens, and prefill collectives are 256 kB+.
PULL_MAX_PAYLOAD_BYTES = 32 * 1024

# The two-shot moves (W-1)/W of the payload per phase instead of (W-1), so it is
# still winning where the one-shot has long since lost and needs its own ceiling.
# Measured on this box (8 ranks, llama.cpp co-tenant on all eight GPUs, us/call;
# 'graph' is a captured collective, 'eager' is not -- above the one-shot's ceiling
# the one-shot declines so there is nothing to capture):
#
#   payload    rccl    1stage_pull   2stage_pull   two-shot vs rccl
#      8kB      279        82.3          27.1         10.3x
#     16kB      346       147.0          32.8         10.5x
#     24kB      347       227.1          39.6          8.8x  <- conc 1 + MTP
#     64kB      354       declines       75.5 eager     4.7x
#    128kB      370       declines      128.0 eager     2.9x
#
# 128 kB is the largest payload MEASURED to win, so it is the ceiling. Beyond it we
# have no measurement, and RCCL keeps the payload: prefill collectives (256 kB+) are
# untouched rather than handed a kernel that is correct and slower. Raising this
# number requires a number, not an extrapolation.
PULL_2SHOT_MAX_PAYLOAD_BYTES = 128 * 1024

# Mirror of the C++ branch: which pull kernel the env selects.
PULL_2SHOT_ALGOS = ("2stage_pull", "2stage_pull_fused")
# ---------------------------------------------------------------------------
# The two-shot ceiling as an arm, not a constant.
#
# `PULL_2SHOT_MAX_PAYLOAD_BYTES = 128 KiB` was set because 128 KiB was the largest payload ever
# MEASURED to win -- a measurement boundary worn as a policy limit. The routing census then found that
# the two most frequent payloads declined by that limit are 144 KiB and 192 KiB, i.e. the commonest
# large collectives sit just past the edge of the old data; and bench_ar_ceiling.py measured the crossing
# point that the constant was standing in for: on TP8 with the serving model resident, the two-shot is
# 2.75x at 144 KiB, 2.44x at 192 KiB, 2.12x at 256 KiB, 1.71x at 384 KiB and still 1.39x at 512 KiB,
# numerically exact (maxdiff 0.000) at every size. No loss found below the staging slot.
#
# So the cap is env-tunable to let a served A/B test it. The staging slot remains the hard bound --
# that is where the kernel would corrupt memory rather than merely run slow -- and the resolved value is
# PRINTED, because a ceiling that silently stays at its default makes the arm inert and the window
# worthless. An earlier default-ordering bug on this path cost a whole window for exactly that reason.
# ---------------------------------------------------------------------------
PULL_2SHOT_MAX_BYTES_ENV = "VLLM_CUSTOM_ALLREDUCE_2SHOT_MAX_BYTES"
_GFX906_CEILING_RESOLVED: int | None = None


def gfx906_2shot_ceiling_bytes() -> int:
    """Resolve the two-shot payload ceiling: default 128 KiB, env may raise it, slot always caps it."""
    global _GFX906_CEILING_RESOLVED
    if _GFX906_CEILING_RESOLVED is not None:
        return _GFX906_CEILING_RESOLVED
    raw = os.environ.get(PULL_2SHOT_MAX_BYTES_ENV, "")
    cap = PULL_2SHOT_MAX_PAYLOAD_BYTES
    note = "default"
    if raw:
        try:
            cap = int(raw)
            note = f"env {PULL_2SHOT_MAX_BYTES_ENV}={raw}"
        except ValueError:
            print(f"[gfx906-ar] {PULL_2SHOT_MAX_BYTES_ENV}={raw!r} is not an integer; keeping the "
                  f"default ceiling {PULL_2SHOT_MAX_PAYLOAD_BYTES // 1024} KiB -- the arm is INERT",
                  flush=True)
            note = "env unparseable -> DEFAULT, ARM INERT"
    clamped = min(cap, PULL_SLOT_BYTES)
    if clamped != cap:
        print(f"[gfx906-ar] requested ceiling {cap // 1024} KiB exceeds the staging slot "
              f"{PULL_SLOT_BYTES // 1024} KiB: clamped. Above the slot the kernel writes out of its "
              f"buffer -- this is a memory bound, not a performance opinion.", flush=True)
        note += f" -> clamped to slot {PULL_SLOT_BYTES // 1024} KiB"
    _GFX906_CEILING_RESOLVED = clamped
    print(f"[gfx906-ar] two-shot ceiling = {clamped // 1024} KiB ({note}; slot "
          f"{PULL_SLOT_BYTES // 1024} KiB; default {PULL_2SHOT_MAX_PAYLOAD_BYTES // 1024} KiB)",
          flush=True)
    return clamped



# The pull family: nothing is ever pushed into a peer, so no cross-link store
# ordering is required -- the reason the generic kernels fail here, see
# docs/gfx906/glm53-flash.md. 1stage_pull reads every peer's full
# payload; 2stage_pull reduces each rank's own chunk and then gathers, trading one
# extra launch for (W-1)/W of the payload per phase instead of (W-1).
PULL_ALGOS = ("1stage_pull", "pull", "2stage_pull", "2stage_pull_fused")


DEFAULT_PULL_ALGO = "2stage_pull_fused"


def apply_gfx906_pull_default(enabled: bool) -> str | None:
    """Name the pull algo for a gfx906 box that did not name one. Returns what was set.

    Split out as a pure function because the alternative -- doing this inline in the
    platform hook -- is untestable without a TP8 boot, and the thing it gets wrong if
    it is wrong is the default behaviour of every collective on every future run. Three
    cases matter and all three are gated in tests/gfx906_ar_default.py:

      * unset  -> the two-shot, the kernel that won the served gate;
      * set    -> never overwritten, so `VLLM_CUSTOM_ALLREDUCE_ALGO=1stage_pull` still
        selects the one-shot and `1stage` still selects the generic kernel;
      * flag off -> nothing is set, because enabling the custom path is the caller's
        decision and VLLM_GFX906_CUSTOM_AR=0 must mean RCCL.

    Note what this does NOT do: it does not enable the generic kernels. On a 2-hop PCIe
    mesh those decline silently and the low-level all_reduce() discards the status, so a
    default that landed on one would report a huge speedup while returning zeros.
    """
    if not enabled:
        return None
    if os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO", ""):
        return None
    os.environ["VLLM_CUSTOM_ALLREDUCE_ALGO"] = DEFAULT_PULL_ALGO
    return DEFAULT_PULL_ALGO


def gfx906_pull_ar_selected() -> bool:
    """True when a gfx906 pull-model kernel, one-shot or two-shot, is selected.

    Both switches are required, deliberately. VLLM_GFX906_CUSTOM_AR says this box
    may use the custom all-reduce path at all; VLLM_CUSTOM_ALLREDUCE_ALGO must name
    the pull kernel, because that is the only custom kernel that is correct on a
    2-hop PCIe mesh (csrc/custom_all_reduce.cuh, and
    docs/gfx906/glm53-flash.md for the measurements).

    Clearing the connectivity gates below without the kernel selected is the
    mistake this function exists to prevent: the generic kernel silently declines
    on a non-fully-connected mesh and the low-level all_reduce() discards its
    status, so a microbench that did exactly that here reported 4.8 us per
    collective -- 79x faster than RCCL -- while returning all-zero sums.

    Batch-invariant mode pins VLLM_CUSTOM_ALLREDUCE_ALGO=1stage for a
    size-independent reduction order, so it never lands on this path.
    """
    return envs.VLLM_GFX906_CUSTOM_AR and os.environ.get(
        "VLLM_CUSTOM_ALLREDUCE_ALGO", ""
    ) in PULL_ALGOS

logger = init_logger(__name__)

_ReduceScatterBackend = Literal["legacy", "mnnvl_lamport", "mnnvl_multimem"]
_MNNVL_MULTIMEM_REDUCE_SCATTER_WORLD_SIZES = (2, 4, 8)


def _has_local_multicast_support(device: torch.device) -> bool:
    """Return whether this CUDA device can allocate multicast memory."""
    if torch_symm_mem is None or not current_platform.is_cuda():
        return False
    if device.index is None:
        return False

    try:
        from torch._C._autograd import DeviceType
        from torch._C._distributed_c10d import _SymmetricMemory

        return _SymmetricMemory.has_multicast_support(
            DeviceType.CUDA,
            device.index,
        )
    except Exception as error:
        logger.debug("MNNVL capability probe failed: %s", error)
        return False


def _all_ranks_true(group: ProcessGroup, local_value: bool) -> bool:
    group_value = torch.tensor(int(local_value), dtype=torch.int32, device="cpu")
    dist.all_reduce(group_value, op=dist.ReduceOp.MIN, group=group)
    return bool(group_value.item())


def _group_can_attempt_mnnvl(
    group: ProcessGroup,
    device: torch.device,
) -> bool:
    """Return whether every rank can enter the cross-node MNNVL path.

    MNNVL is available only on Blackwell-class GPUs. Local multicast support
    is necessary but does not establish that the process group spans an MNNVL
    domain; the caller performs that group-level topology check before this
    local capability probe. The CPU all-reduce keeps every rank on the same
    control-flow path for heterogeneous or partially configured groups.
    """
    device_index = device.index
    local_support = (
        device_index is not None
        and current_platform.has_device_capability(100, device_index)
        and _has_local_multicast_support(device)
    )
    return _all_ranks_true(group, local_support)


def _can_p2p(rank: int, world_size: int) -> bool:
    for i in range(world_size):
        if i == rank:
            continue
        if envs.VLLM_SKIP_P2P_CHECK:
            logger.debug("Skipping P2P check and trusting the driver's P2P report.")
            # can_device_access_peer takes visible device ordinals, while
            # rank and i are logical local IDs.
            return torch.cuda.can_device_access_peer(
                current_platform.logical_device_id_to_visible_device_id(rank),
                current_platform.logical_device_id_to_visible_device_id(i),
            )
        if not gpu_p2p_access_check(rank, i):
            return False
    return True


def _supports_mnnvl_multimem_reduce_scatter(
    device: torch.device, world_size: int
) -> bool:
    return (
        world_size in _MNNVL_MULTIMEM_REDUCE_SCATTER_WORLD_SIZES
        and device.index is not None
        and current_platform.is_device_capability_family(100, device.index)
        and _has_local_multicast_support(device)
    )


from vllm.distributed.utils import is_weak_contiguous  # noqa: E402


class CustomAllreduce:
    _SUPPORTED_WORLD_SIZES = [2, 4, 6, 8, 16]
    batch_invariant = False
    _DEFAULT_ALL_GATHER_MAX_SIZE = 2 * 1024 * 1024
    _DEFAULT_MNNVL_ALL_GATHER_MAX_SIZES = {
        2: 8 * 1024 * 1024,
        4: 4 * 1024 * 1024,
        6: 2 * 1024 * 1024,
        8: 2 * 1024 * 1024,
        16: 2 * 1024 * 1024,
    }
    _DEFAULT_REDUCE_SCATTER_MAX_SIZE = 16 * 1024 * 1024
    _DEFAULT_MNNVL_REDUCE_SCATTER_MAX_SIZE = 16 * 1024 * 1024
    _DEFAULT_MNNVL_MULTIMEM_REDUCE_SCATTER_MAX_SIZE = 64 * 1024 * 1024
    _MNNVL_MULTIMEM_REDUCE_SCATTER_BLOCKS = 8

    # max_size: max supported allreduce size
    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size=8192 * 1024,
        max_all_gather_size=_DEFAULT_ALL_GATHER_MAX_SIZE,
        max_mnnvl_all_gather_size=None,
        max_reduce_scatter_size=_DEFAULT_REDUCE_SCATTER_MAX_SIZE,
        max_mnnvl_reduce_scatter_size=_DEFAULT_MNNVL_REDUCE_SCATTER_MAX_SIZE,
        max_mnnvl_multimem_reduce_scatter_size=(
            _DEFAULT_MNNVL_MULTIMEM_REDUCE_SCATTER_MAX_SIZE
        ),
        symm_mem_enabled=False,
        *,
        register_graph_buffers: bool = True,
    ) -> None:
        """Args:
            group: the process group to work on. If None, it will use the
                default process group.
            device: the device to bind the CustomAllreduce to. If None,
                it will be bound to f"cuda:{local_rank}".
            register_graph_buffers: whether graph capture IPC-registers its buffers.
        It is the caller's responsibility to make sure each communicator
        is bound to a unique device. CUDA IPC collectives require all ranks
        to be on the same node; cross-node groups only support MNNVL
        all-gather and reduce-scatter.

        """
        self._IS_CAPTURING = False
        self._capture_registered = register_graph_buffers
        self._ptr = 0
        self.disabled = True
        self.mnnvl_buffer = None
        self.mnnvl_handle = None
        self.mnnvl_peer_buffers: list[torch.Tensor] | None = None
        self.mnnvl_multicast_ptr = 0
        self.mnnvl_buffer_size = 0
        self.mnnvl_lamport_ag_local_ptr = 0
        self.mnnvl_lamport_ag_multicast_ptr = 0
        self.mnnvl_lamport_rs_local_ptr = 0
        self.mnnvl_lamport_epochs = None
        self.mnnvl_lamport_ag_epoch_ptr = 0
        self.mnnvl_lamport_rs_epoch_ptr = 0
        self.mnnvl_multimem_rs_supported = False
        self.mnnvl_multimem_rs_initialized = False
        self.mnnvl_multimem_rs_buffer = None
        self.mnnvl_multimem_rs_handle = None
        self.mnnvl_multimem_rs_buffer_size = 0
        self.mnnvl_multimem_rs_local_ptr = 0
        self.mnnvl_multimem_rs_multicast_ptr = 0
        self.mnnvl_only = False
        self.batch_invariant = envs.VLLM_BATCH_INVARIANT

        if not custom_ar:
            # disable because of missing custom allreduce library
            # e.g. in a non-GPU environment
            logger.info_once(
                "Custom allreduce is disabled because "
                "of missing custom allreduce library"
            )
            return

        self.group = group

        assert dist.get_backend(group) != dist.Backend.NCCL, (
            "CustomAllreduce should be attached to a non-NCCL group."
        )

        topology = get_symmetric_memory_topology(group)
        same_node = topology is SymmetricMemoryTopology.INTRA_NODE
        self.mnnvl_only = not same_node

        rank = dist.get_rank(group=self.group)
        self.rank = rank
        world_size = dist.get_world_size(group=self.group)
        if world_size == 1:
            # No need to initialize custom allreduce for single GPU case.
            return

        if world_size not in CustomAllreduce._SUPPORTED_WORLD_SIZES:
            logger.warning_once(
                "Custom allreduce is disabled due to an unsupported world"
                " size: %d. Supported world sizes: %s. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly.",
                world_size,
                str(CustomAllreduce._SUPPORTED_WORLD_SIZES),
            )
            return

        if topology is SymmetricMemoryTopology.UNSUPPORTED:
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not share an NVLink fabric."
            )
            return

        if isinstance(device, int):
            device = torch.device(f"cuda:{device}")
        elif isinstance(device, str):
            device = torch.device(device)
        # now `device` is a `torch.device` object
        assert isinstance(device, torch.device)
        self.device = device
        mnnvl_multimem_rs_supported = _supports_mnnvl_multimem_reduce_scatter(
            device, world_size
        )
        if not same_node and not _group_can_attempt_mnnvl(group, device):
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not have MNNVL-capable GPUs on every rank."
            )
            return
        device_capability = current_platform.get_device_capability()
        if (
            current_platform.is_cuda()
            and symm_mem_enabled
            and device_capability is not None
        ):
            device_capability_str = device_capability.as_version_str()
            if (
                device_capability_str in CUSTOM_ALL_REDUCE_MAX_SIZES
                and world_size in CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str]
            ):
                max_size = min(
                    CUSTOM_ALL_REDUCE_MAX_SIZES[device_capability_str][world_size],
                    max_size,
                )
        # device.index is a visible ordinal, not a logical local ID.
        fully_connected = False
        if same_node:
            physical_device_id = (
                current_platform.visible_device_id_to_physical_device_id(device.index)
            )
            tensor = torch.tensor([physical_device_id], dtype=torch.int, device="cpu")
            gather_list = [
                torch.tensor([0], dtype=torch.int, device="cpu")
                for _ in range(world_size)
            ]
            dist.all_gather(gather_list, tensor, group=self.group)
            physical_device_ids = [t.item() for t in gather_list]
            assert current_platform.is_cuda_alike()
            fully_connected = current_platform.is_fully_connected(physical_device_ids)
        if (
            same_node
            and world_size > 2
            and not fully_connected
            and not gfx906_pull_ar_selected()
        ):
            # Do NOT bypass this with a flag. Measured on 8xMI50 (2-hop PCIe,
            # can_device_access_peer() == True): clearing this check makes
            # self.disabled False, but should_custom_ar() still returns False
            # (it has the same fully_connected condition) and the C++ kernel
            # declines too -- and the low-level all_reduce() IGNORES the C++
            # status, so calling it directly returns an untouched buffer. A
            # microbench that did exactly that reported 4.8 us per collective
            # (79x faster than RCCL!) while producing all-zero sums. A silent
            # zero is the worst possible failure mode for a reduction.
            #
            # Consequence: enabling custom all-reduce on this box is kernel
            # work, not configuration. See docs/gfx906/glm53-flash.md
            # for the measurements that size the prize (RCCL 353 us per 24 kB vs
            # a 28.7 us peer copy, ~92 collectives per decode step).
            logger.warning(
                "Custom allreduce is disabled because it's not supported on"
                " more than two PCIe-only GPUs. To silence this warning, "
                "specify disable_custom_all_reduce=True explicitly."
            )
            return
        # test P2P capability, this checks software/cudaruntime support
        # this is expensive to compute at the first time
        # then we cache the result
        # On AMD GPU, p2p is always enabled between XGMI connected GPUs
        if (
            same_node
            and not current_platform.is_rocm()
            and not _can_p2p(rank, world_size)
        ):
            logger.warning(
                "Custom allreduce is disabled because your platform lacks "
                "GPU P2P capability or P2P test failed. To silence this "
                "warning, specify disable_custom_all_reduce=True explicitly."
            )
            return

        self.disabled = False
        # Buffers memory are owned by this Python class and passed to C++.
        # Metadata composes of two parts: metadata for synchronization and a
        # temporary buffer for storing intermediate allreduce results.
        if same_node:
            # MUST stay uncached, including for the pull kernel. Measured
            # 2026-11-24: with uncached=False the gate deadlocked inside the first
            # collective -- a peer's spin on pull_seq[b] never observed the update.
            # Consistent with two independent records: upstream's comment that
            # buffers must be uncached "for signal on MI200", and the fence probe's
            # volatile peer spin-reads that never became visible
            # (docs/gfx906/glm53-flash.md). Leading explanation: with a cached
            # allocation the cross-link read is satisfied from local L2, which
            # nothing invalidates when the peer writes -- so the poll spins on a
            # stale line forever. Not bisected further (an L2-bypass load variant
            # was not tried), so treat it as the rule, not the mechanism.
            #
            # The payload side of that trade is real though, and it is the reason
            # for the split below: reading 24 kB x 7 peers costs 75.7 us from cached
            # registered memory (the generic 1-stage path) and 223.1 us from this
            # uncached staging -- see docs/gfx906/glm53-flash.md. The fix
            # is therefore NOT to flip this flag: keep the polled flags uncached and
            # give the pull kernel a SEPARATE cached payload allocation
            # (peer bases handed to the kernel alongside RankSignals). Until that
            # split exists, one-shot costs 1.5x rather than the ~4x the fabric
            # actually supports.
            self.meta_ptrs = self.create_shared_buffer(
                ops.meta_size() + max_size, group=group, uncached=True
            )
        else:
            meta_ptr, _ = ops.allocate_shared_buffer_and_handle(
                ops.meta_size(), True
            )
            self.meta_ptrs = [meta_ptr] * world_size
        # This is a pre-registered IPC buffer. In eager mode, input tensors
        # are first copied into this buffer before the operation is performed
        legacy_buffer_size = max(max_size, max_all_gather_size, max_reduce_scatter_size)
        if same_node:
            self.buffer_ptrs = self.create_shared_buffer(
                legacy_buffer_size,
                group=group,
            )
        else:
            buffer_ptr, _ = ops.allocate_shared_buffer_and_handle(
                legacy_buffer_size, True
            )
            self.buffer_ptrs = [buffer_ptr] * world_size
        # This stores tuples of pointers to IPC buffers from all ranks.
        # Each registered tuple contains at most 16 addresses.
        # Allocating 8MB is enough for 65536 such tuples. The largest model uses
        # fewer than 10000 registered tuples.
        self.rank_data = torch.empty(
            8 * 1024 * 1024, dtype=torch.uint8, device=self.device
        )
        self.max_size = max_size
        self.max_all_gather_size = max_all_gather_size
        if max_mnnvl_all_gather_size is None:
            max_mnnvl_all_gather_size = self._DEFAULT_MNNVL_ALL_GATHER_MAX_SIZES[
                world_size
            ]
        self.max_mnnvl_all_gather_size = max_mnnvl_all_gather_size
        self.max_reduce_scatter_size = max_reduce_scatter_size
        self.max_mnnvl_reduce_scatter_size = max_mnnvl_reduce_scatter_size
        self.max_mnnvl_multimem_reduce_scatter_size = (
            max_mnnvl_multimem_reduce_scatter_size
        )
        self.rank = rank
        self.world_size = world_size
        self.fully_connected = fully_connected
        self._ptr = ops.init_custom_ar(
            self.meta_ptrs, self.rank_data, rank, self.fully_connected
        )
        ops.register_buffer(self._ptr, self.buffer_ptrs)
        if gfx906_pull_ar_selected():
            # Payload slots for the pull kernel: a SEPARATE allocation from
            # meta_ptrs, and deliberately cached.
            #
            # meta_ptrs stays uncached because it carries the words peers poll -- a
            # cross-link spin read on a cached line is served from local L2 and never
            # observes the peer's write, which measured as a deadlock
            # (docs/gfx906/glm53-flash.md). Payload has the opposite profile:
            # read once, across the link, by seven peers, and cached reads measured 3x
            # cheaper (24 kB: 75.7 us cached vs 223.1 us uncached). No single
            # allocation serves both.
            #
            # Allocated once, never freed, never reallocated: kernel arguments are
            # snapshotted at CUDA-graph capture, so these addresses must outlive the
            # communicator's graphs.
            # Both blocks are UNCACHED, and that is not an oversight. Measured on
            # this box: with this allocation cached, the collective returns the
            # input unchanged -- every peer slot read back as the zeros this buffer
            # was memset with, i.e. the read never observed the peer's write. Same
            # fabric rule that made cached *signals* deadlock (see above). The
            # apparent reward for caching was an artefact: "3x faster cached reads"
            # is what not crossing the link costs, which is nothing. See
            # docs/gfx906/glm53-flash.md.
            self.pull_buffer_ptrs = self.create_shared_buffer(
                PULL_REGIONS * PULL_SLOT_BYTES, group=group, uncached=True
            )
            ops.set_pull_buffers(self._ptr, self.pull_buffer_ptrs)
            self.pull_stats = None
            if _spin_stats_enabled():
                # Must happen HERE, before any graph capture: the stats pointer is baked
                # into the captured launch exactly like the payload slots, so enabling it
                # after capture silently changes nothing about the replays and the counter
                # reports zero forever -- a null that looks like a clean run.
                self.pull_stats = torch.zeros(
                    _PSTAT_FIELDS, dtype=torch.int64, device=self.device
                )
                ops.set_pull_stats(self._ptr, self.pull_stats.data_ptr())
                n = int(ops.pull_stats_fields(self._ptr))
                if n != _PSTAT_FIELDS:
                    raise RuntimeError(
                        f"gfx906 AR spin counter: extension reports {n} fields but "
                        f"Python mirrors {_PSTAT_FIELDS} ({_PSTAT_NAMES}). Reading a layout "
                        "that cannot be verified would mislabel every field, so this is a "
                        "hard error rather than a warning."
                    )
                logger.info(
                    "[ar-spin] rank=%d spin counter ENABLED (%d device-side fields, ns "
                    "from the system-wide global timer; frozen at capture, so it covers "
                    "every graph this process captures)",
                    self.rank,
                    n,
                )
                atexit.register(self._report_pull_stats)
        else:
            self.pull_buffer_ptrs = None
        self._init_mnnvl_buffer(
            max(
                max_mnnvl_all_gather_size * world_size,
                max_mnnvl_reduce_scatter_size,
            )
        )
        if world_size in _MNNVL_MULTIMEM_REDUCE_SCATTER_WORLD_SIZES:
            self.mnnvl_multimem_rs_supported = _all_ranks_true(
                self.group,
                mnnvl_multimem_rs_supported and bool(self.mnnvl_multicast_ptr),
            )
        if not same_node and not self.mnnvl_multicast_ptr:
            logger.warning(
                "Custom collectives are disabled because this multi-node "
                "group does not support MNNVL multicast."
            )
            self.close()
            self.disabled = True

    def _init_mnnvl_buffer(self, stage_size: int) -> None:
        if torch_symm_mem is None or not current_platform.is_cuda():
            return
        try:
            buffer_size = stage_size * 6
            buffer = torch_symm_mem.empty(
                buffer_size, dtype=torch.uint8, device=self.device
            )
            handle = torch_symm_mem.rendezvous(buffer, self.group.group_name)
            if handle.multicast_ptr == 0:
                return
            peer_buffers = [
                handle.get_buffer(
                    peer,
                    (buffer_size,),
                    torch.uint8,
                    storage_offset=0,
                )
                for peer in range(self.world_size)
            ]
            ptrs = [peer_buffer.data_ptr() for peer_buffer in peer_buffers]
            lamport_ag_offset = 0
            lamport_rs_offset = stage_size * 3
            lamport_ag_ptrs = [ptr + lamport_ag_offset for ptr in ptrs]
            lamport_rs_ptrs = [ptr + lamport_rs_offset for ptr in ptrs]
            ops.register_buffer(self._ptr, lamport_ag_ptrs)
            ops.register_buffer(self._ptr, lamport_rs_ptrs)

            buffer.view(torch.int32).fill_(-2147483648)
            epochs = torch.zeros(
                (2, 32),
                dtype=torch.int32,
                device=self.device,
            )
            torch.accelerator.synchronize()
            dist.barrier(group=self.group)

            self.mnnvl_buffer = buffer
            self.mnnvl_handle = handle
            self.mnnvl_peer_buffers = peer_buffers
            self.mnnvl_multicast_ptr = handle.multicast_ptr
            self.mnnvl_buffer_size = stage_size
            self.mnnvl_lamport_ag_local_ptr = lamport_ag_ptrs[self.rank]
            self.mnnvl_lamport_ag_multicast_ptr = (
                handle.multicast_ptr + lamport_ag_offset
            )
            self.mnnvl_lamport_rs_local_ptr = lamport_rs_ptrs[self.rank]
            self.mnnvl_lamport_epochs = epochs
            self.mnnvl_lamport_ag_epoch_ptr = epochs[0].data_ptr()
            self.mnnvl_lamport_rs_epoch_ptr = epochs[1].data_ptr()
        except RuntimeError as error:
            logger.debug("MNNVL AG/RS initialization failed: %s", error)

    def _init_mnnvl_multimem_reduce_scatter_buffer(self) -> None:
        if self.mnnvl_multimem_rs_initialized:
            return
        self.mnnvl_multimem_rs_initialized = True
        if not self.mnnvl_multimem_rs_supported:
            return

        assert torch_symm_mem is not None
        buffer = None
        signal_size = ops.meta_size()
        try:
            buffer = torch_symm_mem.empty(
                signal_size + self.max_mnnvl_multimem_reduce_scatter_size,
                dtype=torch.uint8,
                device=self.device,
            )
        except RuntimeError as error:
            logger.debug("MNNVL multimem RS allocation failed: %s", error)
        if not _all_ranks_true(self.group, buffer is not None):
            logger.warning_once(
                "MNNVL multimem reduce-scatter symmetric-memory allocation "
                "failed on at least one rank; falling back to NCCL.",
                scope="global",
            )
            return
        assert buffer is not None

        handle = None
        try:
            handle = torch_symm_mem.rendezvous(buffer, self.group.group_name)
            if handle is not None:
                buffer[:signal_size].zero_()
                torch.accelerator.synchronize()
        except RuntimeError as error:
            logger.debug("MNNVL multimem RS rendezvous failed: %s", error)
        if not _all_ranks_true(
            self.group,
            handle is not None and bool(handle.multicast_ptr),
        ):
            logger.warning_once(
                "MNNVL multimem reduce-scatter symmetric-memory rendezvous "
                "failed on at least one rank; falling back to NCCL.",
                scope="global",
            )
            return
        assert handle is not None

        self.mnnvl_multimem_rs_buffer = buffer
        self.mnnvl_multimem_rs_handle = handle
        self.mnnvl_multimem_rs_buffer_size = self.max_mnnvl_multimem_reduce_scatter_size
        self.mnnvl_multimem_rs_local_ptr = buffer.data_ptr() + signal_size
        self.mnnvl_multimem_rs_multicast_ptr = handle.multicast_ptr + signal_size

    def pull_spin_stats(self, *, reset: bool = False) -> dict[str, int] | None:
        """Device-side timing inside the pull all-reduce, accumulated since the last reset,
        in nanoseconds. None when the counter was not enabled.

        Read straight off the device tensor the kernel atomically updates -- no C++ round
        trip, so a measuring run can zero it between arms and price one arm at a time. The
        stamps are the BLOCK's view (thread 0 across publish -> __syncthreads release),
        which includes this block's own rendezvous latency on purpose: that latency is part
        of what a barrier costs.
        """
        if getattr(self, "pull_stats", None) is None:
            return None
        raw = [int(v) for v in self.pull_stats.cpu().tolist()]
        out = dict(zip(_PSTAT_NAMES, raw))
        if reset:
            self.pull_stats.zero_()
            torch.cuda.synchronize()
        return out

    def _report_pull_stats(self) -> None:
        """Exit report, per rank. A counter that recorded nothing says so explicitly:
        'no collectives observed' and 'zero wait' are different claims and only one of
        them is a measurement."""
        try:
            st = self.pull_spin_stats()
        except Exception as e:  # noqa: BLE001 -- an exit hook must not mask a real error
            print(
                f"[ar-spin] rank={self.rank} pid={os.getpid()} stats unreadable: "
                f"{type(e).__name__}: {e}",
                flush=True,
            )
            return
        if st is None:
            return
        a, b, c = st["a_launches"], st["b_launches"], st["c_launches"]
        if a == 0 and b == 0 and c == 0:
            print(
                f"[ar-spin] rank={self.rank} pid={os.getpid()} NO COLLECTIVES RECORDED "
                "-- enabled but nothing counted. Do NOT read this as zero wait: it means "
                "the pull path never ran with the counter attached.",
                flush=True,
            )
            return
        # Per-collective means divide by COLLECTIVES (one per all-reduce), not *_launches
        # (one per block). The two differ by blocks-per-collective, ~4 at decode payloads.
        na = max(1, st["a_collectives"])
        nb = max(1, st["b_collectives"])
        nc = max(1, st["c_collectives"])
        per = lambda f, n: (st[f] / 1e3 / n) if n else float("nan")  # ns -> us
        total = (
            st["a_prep"] + st["a_peerwait"] + st["a_reduce"]
            + st["b_peerwait"] + st["b_gather"]
            + st["c_prep"] + st["c_peerwait"] + st["c_reduce"]
        )
        spin = st["a_peerwait"] + st["b_peerwait"] + st["c_peerwait"]
        line = (
            f"[ar-spin] rank={self.rank} pid={os.getpid()} "
            f"twoshot={a} phaseB={b} oneshot={c} "
            f"collectives_A={st['a_collectives']} blocks_per_collective="
            f"{(st['blocks'] / max(1, st['a_collectives'])):.2f} "
            f"bytes_per_collective={st['payload_bytes'] / max(1, a + b + c):.0f} | "
            f"phaseA us/c prep={per('a_prep', na):.1f} PEERWAIT={per('a_peerwait', na):.1f} "
            f"reduce={per('a_reduce', na):.1f} | "
            f"phaseB us/c PEERWAIT={per('b_peerwait', nb):.1f} "
            f"gather={per('b_gather', nb):.1f} | "
            f"oneshot us/c PEERWAIT={per('c_peerwait', nc):.1f}"
        )
        line += f" | spin_share={spin / total:.3f}" if total else " | total time zero"
        print(line, flush=True)

    @contextmanager
    def capture(self):
        """The main responsibility of this context manager is the
        `register_graph_buffers` call at the end of the context.
        It records all the buffer addresses used in the CUDA graph.
        """
        try:
            self._IS_CAPTURING = True
            yield
        finally:
            self._IS_CAPTURING = False
            if not self.disabled:
                self.register_graph_buffers()

    def register_graph_buffers(self):
        if self.mnnvl_only:
            # MNNVL collectives use pre-registered symmetric memory, not CUDA IPC.
            return
        handle, offset = ops.get_graph_buffer_ipc_meta(self._ptr)
        logger.debug("Registering %d cuda graph addresses", len(offset))
        # We cannot directly use `dist.all_gather_object` here
        # because it is incompatible with `gloo` backend under inference mode.
        # see https://github.com/pytorch/pytorch/issues/126032 for details.
        all_data: list[list[list[int] | None]]
        all_data = [[None, None] for _ in range(dist.get_world_size(group=self.group))]
        all_data[self.rank] = [handle, offset]
        ranks = sorted(dist.get_process_group_ranks(group=self.group))
        for i, rank in enumerate(ranks):
            dist.broadcast_object_list(
                all_data[i], src=rank, group=self.group, device="cpu"
            )
        # Unpack list of tuples to tuple of lists.
        handles = cast(list[list[int]], [d[0] for d in all_data])
        offsets = cast(list[list[int]], [d[1] for d in all_data])
        ops.register_graph_buffers(self._ptr, handles, offsets)

    def should_custom_ar(self, inp: torch.Tensor):
        if self.disabled or self.mnnvl_only or self.world_size > 8:
            return False
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return False
        inp_size = inp.numel() * inp.element_size()
        # custom allreduce requires input byte size to be multiples of 16
        if inp_size % 16 != 0:
            return False
        if not is_weak_contiguous(inp):
            return False
        # for 4 or more non NVLink-capable GPUs, custom allreduce provides
        # little performance improvement over NCCL.
        if self.world_size == 2 or self.fully_connected:
            return self.batch_invariant or inp_size < self.max_size
        if gfx906_pull_ar_selected():
            # Two independent ceilings: PULL_SLOT_BYTES is where the kernel would
            # corrupt memory, PULL_MAX_PAYLOAD_BYTES is where it stops being
            # faster. Both must send the payload to RCCL rather than run a correct
            # but slower kernel, so the comparison is <= not <.
            limit = (
                gfx906_2shot_ceiling_bytes()
                if os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO", "")
                in PULL_2SHOT_ALGOS
                else PULL_MAX_PAYLOAD_BYTES
            )
            return inp_size <= min(PULL_SLOT_BYTES, limit)
        return False

    def all_reduce(
        self, inp: torch.Tensor, *, out: torch.Tensor = None, registered: bool = False
    ):
        """Performs an out-of-place all reduce.

        If registered is True, this assumes inp's pointer is already
        IPC-registered. Otherwise, inp is first copied into a pre-registered
        buffer.
        """
        if out is None:
            out = torch.empty_like(inp)
        chunk_numel = self.max_size // inp.element_size()
        if inp.numel() <= chunk_numel:
            self._all_reduce_chunk(inp, out, registered)
            return out
        # Storage-order views: the gate only admits one contiguous block.
        flat_inp = inp.as_strided((inp.numel(),), (1,), inp.storage_offset())
        flat_out = out.as_strided((out.numel(),), (1,), out.storage_offset())
        for start in range(0, flat_inp.numel(), chunk_numel):
            end = start + chunk_numel
            self._all_reduce_chunk(flat_inp[start:end], flat_out[start:end], registered)
        return out

    def _all_reduce_chunk(
        self, inp: torch.Tensor, out: torch.Tensor, registered: bool
    ) -> None:
        if registered:
            ops.all_reduce(self._ptr, inp, out, 0, 0)
        else:
            ops.all_reduce(
                self._ptr, inp, out, self.buffer_ptrs[self.rank], self.max_size
            )

    def custom_all_reduce(self, input: torch.Tensor) -> torch.Tensor | None:
        """The main allreduce API that provides support for cuda graph."""
        # When custom allreduce is disabled, this will be None.
        if self.disabled or not self.should_custom_ar(input):
            return None
        if self._IS_CAPTURING:
            if torch.cuda.is_current_stream_capturing():
                return self.all_reduce(input, registered=self._capture_registered)
            else:
                # If warm up, mimic the allocation pattern since custom
                # allreduce is out-of-place.
                return torch.empty_like(input)
        else:
            # Note: outside of cuda graph context, custom allreduce incurs a
            # cost of cudaMemcpy, which should be small (<=1% of overall
            # latency) compared to the performance gain of using custom kernels
            return self.all_reduce(input, registered=False)

    def should_custom_all_gather(self, inp: torch.Tensor) -> bool:
        if self.disabled or not current_platform.is_cuda():
            return False
        if self.world_size == 16 and not self.mnnvl_only:
            return False
        inp_size = inp.nbytes
        if inp.dtype not in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            return False
        max_size = (
            self.max_mnnvl_all_gather_size
            if self.mnnvl_multicast_ptr
            else self.max_all_gather_size
        )
        return (
            0 < inp_size <= max_size
            and inp_size % 16 == 0
            and is_weak_contiguous(inp)
            and (self.fully_connected or bool(self.mnnvl_multicast_ptr))
        )

    def custom_all_gather(self, inp: torch.Tensor) -> torch.Tensor | None:
        if not self.should_custom_all_gather(inp):
            return None
        out_shape = (inp.shape[0] * self.world_size,) + inp.shape[1:]
        if self.mnnvl_multicast_ptr:
            logger.info_once(
                "Using the MNNVL Lamport all-gather kernel.",
                scope="global",
            )
            out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
            ops.mnnvl_lamport_all_gather(
                self._ptr,
                inp,
                out,
                self.mnnvl_lamport_ag_local_ptr,
                self.mnnvl_lamport_ag_multicast_ptr,
                self.mnnvl_lamport_ag_epoch_ptr,
                self.mnnvl_buffer_size,
            )
        else:
            out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
            ops.custom_all_gather(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_all_gather_size,
            )
        return out

    def _select_reduce_scatter_backend(
        self, inp: torch.Tensor
    ) -> _ReduceScatterBackend | None:
        if self.disabled or not current_platform.is_cuda():
            return None
        # The size gates below would switch backends per batch.
        if self.batch_invariant:
            return None
        if self.world_size == 16 and not self.mnnvl_only:
            return None
        inp_size = inp.nbytes
        if inp.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            return None
        if inp.shape[0] % self.world_size != 0:
            return None
        output_size = inp_size // self.world_size
        if inp_size <= 0 or output_size % 16 != 0 or not is_weak_contiguous(inp):
            return None

        if self.mnnvl_multicast_ptr:
            if inp_size <= self.max_mnnvl_reduce_scatter_size:
                return "mnnvl_lamport"
            if (
                (
                    self.mnnvl_multimem_rs_multicast_ptr
                    or (
                        self.mnnvl_multimem_rs_supported
                        and not self.mnnvl_multimem_rs_initialized
                    )
                )
                and not envs.VLLM_BATCH_INVARIANT
                and inp_size <= self.max_mnnvl_multimem_reduce_scatter_size
            ):
                return "mnnvl_multimem"
            return None

        if self.fully_connected and inp_size <= self.max_reduce_scatter_size:
            return "legacy"
        return None

    def should_custom_reduce_scatter(self, inp: torch.Tensor) -> bool:
        return self._select_reduce_scatter_backend(inp) is not None

    def should_mnnvl_multimem_reduce_scatter(self, inp: torch.Tensor) -> bool:
        return self._select_reduce_scatter_backend(inp) == "mnnvl_multimem"

    def custom_reduce_scatter(self, inp: torch.Tensor) -> torch.Tensor | None:
        backend = self._select_reduce_scatter_backend(inp)
        if backend is None:
            return None
        if backend == "mnnvl_multimem" and not self.mnnvl_multimem_rs_multicast_ptr:
            if self._IS_CAPTURING:
                return None
            self._init_mnnvl_multimem_reduce_scatter_buffer()
            if not self.mnnvl_multimem_rs_multicast_ptr:
                return None

        out_shape = (inp.shape[0] // self.world_size,) + inp.shape[1:]
        out = torch.empty(out_shape, dtype=inp.dtype, device=inp.device)
        if backend == "mnnvl_multimem":
            logger.info_once(
                "Using the low-SM MNNVL multimem reduce-scatter kernel.",
                scope="global",
            )
            ops.mnnvl_multimem_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.mnnvl_multimem_rs_local_ptr,
                self.mnnvl_multimem_rs_multicast_ptr,
                self.mnnvl_multimem_rs_buffer_size,
                self._MNNVL_MULTIMEM_REDUCE_SCATTER_BLOCKS,
            )
        elif backend == "mnnvl_lamport":
            logger.info_once(
                "Using the MNNVL Lamport reduce-scatter kernel.",
                scope="global",
            )
            ops.mnnvl_lamport_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.mnnvl_lamport_rs_local_ptr,
                self.mnnvl_lamport_rs_epoch_ptr,
                self.mnnvl_buffer_size,
            )
        else:
            ops.custom_reduce_scatter(
                self._ptr,
                inp,
                out,
                self.buffer_ptrs[self.rank],
                self.max_reduce_scatter_size,
            )
        return out

    def close(self):
        if not self.disabled and self._ptr:
            if ops is not None:
                ops.dispose(self._ptr)
            self._ptr = 0
            self.free_shared_buffer(self.meta_ptrs, rank=self.rank)
            self.free_shared_buffer(self.buffer_ptrs, rank=self.rank)
            self.mnnvl_peer_buffers = None
            self.mnnvl_handle = None
            self.mnnvl_buffer = None
            self.mnnvl_lamport_epochs = None
            self.mnnvl_multimem_rs_handle = None
            self.mnnvl_multimem_rs_buffer = None

    def __del__(self):
        self.close()

    @staticmethod
    def create_shared_buffer(
        size_in_bytes: int,
        group: ProcessGroup | None = None,
        uncached: bool | None = False,
    ) -> list[int]:
        pointer, handle = ops.allocate_shared_buffer_and_handle(
            size_in_bytes, bool(uncached)
        )

        world_size = dist.get_world_size(group=group)
        rank = dist.get_rank(group=group)
        handles = [None] * world_size
        dist.all_gather_object(handles, handle, group=group)

        pointers: list[int] = []
        for i, h in enumerate(handles):
            if i == rank:
                pointers.append(pointer)
            else:
                pointers.append(ops.open_mem_handle(h))
        return pointers

    @staticmethod
    def free_shared_buffer(
        pointers: list[int],
        group: ProcessGroup | None = None,
        rank: int | None = None,
    ) -> None:
        if rank is None:
            rank = dist.get_rank(group=group)
        if ops is not None:
            ops.free_shared_buffer(pointers[rank])
