# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
# Ported from DodoidOfficial/project-906 (Apache-2.0),
# https://github.com/DodoidOfficial/project-906

import importlib.metadata
import os
import platform
import threading
from datetime import timedelta
from functools import cache, lru_cache, wraps
from typing import TYPE_CHECKING

import regex as re
import torch
from torch.distributed import PrefixStore, ProcessGroup
from torch.distributed.distributed_c10d import is_nccl_available

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from . import rocm_device_memory
from .interface import DeviceCapability, Platform, PlatformEnum, in_wsl

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.config.kernel import IrOpPriorityConfig
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.attention.backends.mla.prefill.base import MLAPrefillBackend
    from vllm.v1.attention.backends.mla.prefill.selector import (
        MLAPrefillSelectorConfig,
    )
    from vllm.v1.attention.selector import AttentionSelectorConfig

logger = init_logger(__name__)

_KV_CACHE_DTYPE_REASON = "kv_cache_dtype not supported"
_TURBOQUANT_LAYOUT_REASON = "no KV cache layout in common with TURBOQUANT"
_ULTRAQUANT_LAYOUT_REASON = "no KV cache layout in common with ULTRAQUANT"

try:
    from amdsmi import (
        AmdSmiException,
        AmdSmiMemoryType,
        amdsmi_get_gpu_asic_info,
        amdsmi_get_gpu_device_uuid,
        amdsmi_get_gpu_memory_total,
        amdsmi_get_processor_handles,
        amdsmi_init,
        amdsmi_shut_down,
        amdsmi_topo_get_link_type,
        amdsmi_topo_get_numa_node_number,
    )
except ImportError as e:
    logger.warning("Failed to import from amdsmi with %r", e)

try:
    import vllm._C  # noqa: F401
except ModuleNotFoundError:
    # vllm._C only holds the Octave KV cache kernels on ROCm and is not built
    # unless gfx942 or gfx1100 is targeted.
    pass
except ImportError as e:
    logger.warning("Failed to import from vllm._C with %r", e)

# import custom ops, trigger op registration
try:
    import vllm._C_stable_libtorch  # noqa: F401
except ImportError as e:
    logger.warning("Failed to import from vllm._C_stable_libtorch with %r", e)

try:
    import vllm._rocm_C  # noqa: F401
except ImportError as e:
    logger.warning("Failed to import from vllm._rocm_C with %r", e)

# Models not supported by ROCm.
_ROCM_UNSUPPORTED_MODELS: list[str] = []

# Models partially supported by ROCm.
# Architecture -> Reason.
_ROCM_PARTIALLY_SUPPORTED_MODELS: dict[str, str] = {}
_ROCM_DEVICE_ID_NAME_MAP: dict[str, str] = {
    "0x74a0": "AMD_Instinct_MI300A",
    "0x74a1": "AMD_Instinct_MI300X",
    "0x74b5": "AMD_Instinct_MI300X",  # MI300X VF
    "0x74a2": "AMD_Instinct_MI308X",
    "0x74a5": "AMD_Instinct_MI325X",
    "0x74b9": "AMD_Instinct_MI325X",  # MI325X VF
    "0x74a9": "AMD_Instinct_MI300X_HF",
    "0x74bd": "AMD_Instinct_MI300X_HF",
    "0x744c": "AMD_Radeon_RX7900XTX",
    # RDNA 3.5 APUs (Strix Point / Strix Halo)
    "0x150e": "AMD_Radeon_890M",  # gfx1150, Strix Point
    "0x1586": "AMD_Radeon_8060S",  # gfx1151, Strix Halo
    # RDNA 4 discrete (Navi 48)
    "0x7550": "AMD_Radeon_RX9070XT",  # gfx1201
    "0x7551": "AMD_Radeon_R9700",  # gfx1201
}


@lru_cache(maxsize=8)
def _rocm_device_count_stateless(cuda_visible_devices: str | None = None) -> int:
    """Get number of ROCm devices, caching based on the value of CUDA_VISIBLE_DEVICES
    at the time of call.

    This should be used instead of torch.accelerator.device_count() unless
    CUDA_VISIBLE_DEVICES has already been set to the desired value.

    # This can be removed and simply replaced with torch.cuda.get_device_count
    # after https://github.com/pytorch/pytorch/pull/122815 is released."""
    # Note: cuda_visible_devices is not used, but we keep it as an argument for
    # LRU Cache purposes.

    # Code below is based on
    # https://github.com/pytorch/pytorch/blob/
    # c1cd946818442aca8c7f812b16d187ce1586c3bc/
    # torch/cuda/__init__.py#L831C1-L831C17
    import torch.cuda

    if not torch.cuda._is_compiled():
        return 0
    # ROCm uses amdsmi instead of nvml for stateless device count
    # This requires a sufficiently modern version of Torch 2.4.0
    raw_count = (
        torch.cuda._device_count_amdsmi()
        if (hasattr(torch.cuda, "_device_count_amdsmi"))
        else -1
    )
    r = torch._C._cuda_getDeviceCount() if raw_count < 0 else raw_count
    return r


@cache
def _get_wsl_kernel_version() -> tuple[int, ...] | None:
    try:
        release = platform.uname().release
        parts = release.split("-")[0].split(".")
        return tuple(int(part) for part in parts[:3])
    except (TypeError, ValueError):
        return None


def _sync_hip_cuda_env_vars():
    """Ensure HIP_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES are consistent.
    Treats empty string as unset. Raises on genuine conflicts."""
    hip_val = os.environ.get("HIP_VISIBLE_DEVICES") or None
    cuda_val = os.environ.get("CUDA_VISIBLE_DEVICES") or None

    if hip_val is not None and cuda_val is not None:
        if hip_val != cuda_val:
            raise ValueError(
                f"Inconsistent GPU visibility env vars: "
                f"HIP_VISIBLE_DEVICES='{hip_val}' vs "
                f"CUDA_VISIBLE_DEVICES='{cuda_val}'. "
                f"Please set only one, or ensure they match."
            )
    elif hip_val is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = hip_val


# Sync at import time - catches misconfigurations from process start.
_sync_hip_cuda_env_vars()


# AMDSMI utils
# Note that NVML is not affected by `{CUDA/HIP}_VISIBLE_DEVICES`,
# all the related functions work on real physical device ids.
# the major benefit of using AMDSMI is that it will not initialize CUDA


def _shut_down_amdsmi(query_succeeded: bool) -> None:
    # On some ROCm builds (gfx906-native ROCm 7.14) the library inits
    # "successfully" with 0 processor handles after torch import — the state
    # get_device_name's GCN-arch fallback handles — and shut_down then returns
    # AMDSMI_STATUS_NOT_INIT. A cleanup failure must never mask the wrapped
    # call's outcome: the query result/exception always wins.
    try:
        amdsmi_shut_down()
    except Exception as error:
        if query_succeeded:
            logger.warning_once(
                "amdsmi_shut_down failed after a successful query: %r",
                error,
                scope="process",
            )
        else:
            logger.debug("amdsmi_shut_down failed after a failed query: %r", error)


def with_amdsmi_context(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        amdsmi_init()
        succeeded = False
        try:
            result = fn(*args, **kwargs)
            succeeded = True
            return result
        finally:
            _shut_down_amdsmi(succeeded)

    return wrapper


@with_amdsmi_context
def _query_gcn_arch_from_amdsmi() -> str:
    """Query GCN arch from amdsmi. Raises if not available."""
    handles = amdsmi_get_processor_handles()
    if handles:
        asic_info = amdsmi_get_gpu_asic_info(handles[0])
        # Use target_graphics_version which contains the gfx name
        # e.g., 'gfx942' for MI300X/MI325X
        target_gfx = asic_info.get("target_graphics_version", "")
        if target_gfx:
            return target_gfx
    raise RuntimeError("amdsmi did not return valid GCN arch")


@with_amdsmi_context
def _query_total_memory_from_amdsmi(physical_device_id: int) -> int:
    """Query total VRAM (bytes) from amdsmi. Raises if not available."""
    handles = amdsmi_get_processor_handles()
    handle = handles[physical_device_id]
    return amdsmi_get_gpu_memory_total(handle, AmdSmiMemoryType.VRAM)


def _get_gcn_arch() -> str:
    """Get GCN arch via amdsmi (no CUDA init), fallback to torch.cuda.
    Called once at module level; result stored in _GCN_ARCH.
    """
    try:
        arch = _query_gcn_arch_from_amdsmi()
        if _capability_from_gcn_arch(arch) is not None:
            return arch
        logger.debug("amdsmi returned implausible GCN arch %r, falling back", arch)
    except Exception as e:
        logger.debug("Failed to get GCN arch via amdsmi: %s", e)
    return torch.cuda.get_device_properties("cuda").gcnArchName


# def _get_gcn_arch() -> str:
#     """
#     Get GCN arch via amdsmi (no CUDA init), fallback to torch.cuda.
#     Called once at module level; result stored in _GCN_ARCH.
#     """
#     try:
#         return _query_gcn_arch_from_amdsmi()
#     except Exception as e:
#         logger.debug("Failed to get GCN arch via amdsmi: %s", e)
#     # Ultimate fallback: use torch.cuda (will initialize CUDA)
#     return torch.cuda.get_device_properties("cuda").gcnArchName


# Resolve once at module load. Uses amdsmi (no CUDA init) so Ray workers
# can still set CUDA_VISIBLE_DEVICES after import.
# These are plain Python bools — fully torch.compile/Dynamo safe.
_GCN_ARCH = _get_gcn_arch()

_ON_GFX1X = any(arch in _GCN_ARCH for arch in ["gfx11", "gfx12"])
_ON_GFX11 = "gfx11" in _GCN_ARCH
_ON_GFX1100 = "gfx1100" in _GCN_ARCH
_ON_GFX1151 = "gfx1151" in _GCN_ARCH
_ON_GFX115X = "gfx115" in _GCN_ARCH
_ON_GFX117X = any(arch in _GCN_ARCH for arch in ["gfx1170", "gfx1171"])
_ON_GFX1201 = "gfx1201" in _GCN_ARCH
_ON_GFX12X = any(arch in _GCN_ARCH for arch in ["gfx12"])
_ON_MI3XX = any(arch in _GCN_ARCH for arch in ["gfx942", "gfx950"])
_ON_GFX9 = any(arch in _GCN_ARCH for arch in ["gfx90a", "gfx942", "gfx950"])
_ON_GFX90A = "gfx90a" in _GCN_ARCH
_ON_GFX942 = "gfx942" in _GCN_ARCH
_ON_GFX950 = "gfx950" in _GCN_ARCH
_ON_GFX906 = "gfx906" in _GCN_ARCH
_ON_GFX1250 = "gfx1250" in _GCN_ARCH

_ON_CDNA = any(arch in _GCN_ARCH for arch in ["gfx9", "gfx1250"])
# RDNA = gfx11/gfx12 minus the CDNA-classified gfx1250.
_ON_RDNA = _ON_GFX1X and not _ON_CDNA
_ON_RDNA4 = any(arch in _GCN_ARCH for arch in ["gfx1200", "gfx1201"])


def _capability_from_gcn_arch(gcn_arch: str) -> tuple[int, int] | None:
    """Parse (major, minor) from a GCN arch string, mirroring how
    HIP derives hipDeviceProp_t.major / .minor.

    Format: gfx<MAJOR><MINOR><STEPPING>
      - 1-digit major  (gfx9xx):  "gfx" + M + m + stepping
      - 2-digit major  (gfx1xxx): "gfx" + MM + m + stepping

    Examples:
      gfx90a  -> (9, 0)    gfx942  -> (9, 4)    gfx950 -> (9, 5)
      gfx1100 -> (11, 0)   gfx1101 -> (11, 0)   gfx1200 -> (12, 0)

    Returns None only when the string is not gfx-prefixed at all
    (i.e. not a ROCm arch string). Raises on any string that looks
    like a GCN arch but does not match a known layout.

    """
    m = re.match(r"gfx(\d+)", gcn_arch)
    if not m:
        # Not a gfx string at all — caller should fall back to torch.cuda
        return None

    digits = m.group(1)
    n = len(digits)

    if n < 2:
        raise ValueError(
            f"GCN arch '{gcn_arch}' has too few digits ({n}) after 'gfx' "
            f"to derive a (major, minor) capability. "
            f"Please file a vLLM issue with your GPU model."
        )

    if n in (2, 3):
        # 1-digit major: gfx9 family
        # len 2: major + minor          (e.g. gfx90 from gfx90a)
        # len 3: major + minor + step   (e.g. gfx942)
        major = int(digits[0])
        minor = int(digits[1])
    elif n == 4:
        # 2-digit major: gfx10xx, gfx11xx, gfx12xx
        # major(2) + minor(1) + stepping(1)
        major = int(digits[:2])
        minor = int(digits[2])
    elif n >= 5:
        raise ValueError(
            f"GCN arch '{gcn_arch}' has {n} digits after 'gfx', which "
            f"exceeds the known 4-digit layout (MMms). Cannot determine "
            f"major/minor split unambiguously. "
            f"Please file a vLLM issue with your GPU model."
        )

    if major < 9:
        raise ValueError(
            f"Parsed unknown ROCm architecture from GCN arch '{gcn_arch}': "
            f"major={major}, minor={minor}. "
            f"Major version < 9 is not expected for any supported AMD GPU. "
            f"Please file a vLLM issue with your GPU model."
        )

    if major > 12:
        raise ValueError(
            f"Parsed unknown ROCm architecture from GCN arch '{gcn_arch}': "
            f"major={major}, minor={minor}. "
            f"Major version > 12 is beyond currently known AMD generations. "
            f"Please file a vLLM issue with your GPU model so support "
            f"can be added."
        )

    return (major, minor)


def on_gfx1x() -> bool:
    return _ON_GFX1X and not _ON_CDNA


def on_gfx11() -> bool:
    return _ON_GFX11


def on_gfx1100() -> bool:
    return _ON_GFX1100


def on_gfx1151() -> bool:
    return _ON_GFX1151


def on_gfx115x() -> bool:
    return _ON_GFX115X


def on_gfx117x() -> bool:
    return _ON_GFX117X


def on_gfx1201() -> bool:
    return _ON_GFX1201


def on_gfx12x() -> bool:
    return _ON_GFX12X and not _ON_CDNA


def on_gfx1250() -> bool:
    return _ON_GFX1250


def on_rdna4() -> bool:
    return _ON_RDNA4


def on_mi3xx() -> bool:
    return _ON_MI3XX


def on_gfx9() -> bool:
    return _ON_GFX9


def on_gfx90a() -> bool:
    return _ON_GFX90A


def on_gfx942() -> bool:
    return _ON_GFX942


def on_gfx950() -> bool:
    return _ON_GFX950


def on_gfx906() -> bool:
    return _ON_GFX906


def on_cdna() -> bool:
    return _ON_CDNA


def on_rdna() -> bool:
    return _ON_RDNA


def get_cdna_version() -> int:
    if on_gfx90a():
        return 2
    if on_gfx942():
        return 3
    if on_gfx950():
        return 4
    if on_gfx1250():
        return 5
    return 0


def get_rdna_version() -> float:
    """RDNA generation of the current GPU: 3.5 (gfx1151), 3.0 (other gfx11),
    4.0 (gfx12) or 0.0 when the GPU is not RDNA.

    Compare against ranges, e.g. `3 <= get_rdna_version() < 4` for RDNA3 and
    RDNA3.5, not `== 3`; and do not format the value into a name, since
    `f"rdna{4.0}"` is `"rdna4.0"`.
    """
    if on_rdna4():
        return 4.0
    if on_gfx1151():
        return 3.5
    if on_gfx11():
        return 3.0
    return 0.0


def _maybe_default_dsv4_mxfp4_indexer(vllm_config: "VllmConfig") -> None:
    """Default DeepSeek-V4's sparse indexer K cache to MXFP4 on CDNA4.

    aiter's paged MXFP4 indexer is faster than FP8 on MI350/MI355 (lower
    TTFT/TPOT, ~9% more KV cache) with near-lossless accuracy. Only rewrite
    "auto" and fall back to FP8 silently when the MXFP4 path can't run, so
    configs that worked before never start failing.
    """
    hf_config = getattr(vllm_config.model_config, "hf_config", None)
    if getattr(hf_config, "model_type", None) != "deepseek_v4":
        return
    attention_config = vllm_config.attention_config
    parallel_config = vllm_config.parallel_config
    if (
        attention_config.indexer_kv_dtype != "auto"
        or attention_config.indexer_sparse_logits
        or get_cdna_version() != 4
        # The MXFP4 indexer metadata builder rejects DCP/PCP.
        or parallel_config.decode_context_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
    ):
        return
    from vllm._aiter_ops import rocm_aiter_ops

    if not rocm_aiter_ops.is_enabled():
        return
    attention_config.indexer_kv_dtype = "mxfp4"
    logger.info_once(
        "DeepSeek-V4 on ROCm CDNA4: using aiter's paged MXFP4 sparse indexer "
        "K cache by default. Pass --attention-config "
        '\'{"indexer_kv_dtype": "fp8"}\' to use the FP8 indexer cache.'
    )


@cache
def get_rocm_version() -> tuple[int, ...] | None:
    """Return the installed ROCm release as (major, minor, patch), or None."""
    # ROCm 10+ ships as the `rocm` pip SDK; older releases install to /opt/rocm.
    try:
        version = importlib.metadata.version("rocm")
    except importlib.metadata.PackageNotFoundError:
        rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
        try:
            with open(os.path.join(rocm_path, ".info", "version")) as f:
                version = f.read()
        except OSError:
            return None
    match = re.match(r"\s*(\d+)\.(\d+)(?:\.(\d+))?", version)
    if match is None:
        return None
    return tuple(int(part) for part in match.groups() if part is not None)


# Enable HIP online tuning early, before hipBLASLt initializes.
# Turn on hipBLASLt online tuning if use AITER hipBLASLt GEMM.
if (
    envs.VLLM_ROCM_USE_AITER
    and envs.VLLM_ROCM_USE_AITER_LINEAR
    and envs.VLLM_ROCM_USE_AITER_LINEAR_HIPBMM
    and get_cdna_version() > 2
):
    os.environ["HIP_ONLINE_TUNING"] = "1"

# RCCL 2.30's RAS thread can abort the process at exit ("terminate called
# without an active exception") when its shutdown notification fails.
# https://github.com/ROCm/rocm-systems/issues/13572
if torch.version.hip:
    os.environ.setdefault("NCCL_RAS_ENABLE", "0")


@cache
def use_rocm_custom_paged_attention(
    qtype: torch.dtype,
    head_size: int,
    block_size: int,
    gqa_ratio: int,
    max_seq_len: int,
    sliding_window: int,
    kv_cache_dtype: str,
    alibi_slopes: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
) -> bool:
    # custom paged attn always supported on V0. On V1, requires sliding window
    # disabled due to observed numerical discrepancy.
    #
    # gfx906 (MI50/Vega20, GCN5) is NOT CDNA even though its arch string
    # contains "gfx9". The ROCm C++ paged-attention kernel selected by the
    # CDNA branch drives the HIP runtime into an illegal state
    # (hipErrorIllegalState) when invoked from the V2 mixed prefill+decode
    # path on gfx906. Fall back to the Triton paged-attention kernel, which
    # already carries gfx906-specific launch tuning and correctly no-ops
    # prefill tokens via filter_by_query_len.
    if on_gfx906():
        return False
    if on_cdna():
        return (
            (sliding_window == 0 or sliding_window == (-1, -1))
            and (qtype == torch.half or qtype == torch.bfloat16)
            and (head_size == 64 or head_size == 128)
            and (block_size == 16 or block_size == 32)
            and (gqa_ratio >= 1 and gqa_ratio <= 16)
            and max_seq_len <= 128 * 1024
            and sinks is None
        )

    else:
        return (
            _ON_GFX1X
            and (sliding_window == 0 or sliding_window == (-1, -1))
            and (qtype == torch.half or qtype == torch.bfloat16)
            and head_size == 128
            and block_size == 16
            and (gqa_ratio >= 3 and gqa_ratio <= 16)
            and max_seq_len <= 128 * 1024
            and alibi_slopes is None
            and kv_cache_dtype == "auto"
            and sinks is None
        )


def _guard_gfx906_fa_fallback(
    attn_selector_config,
    invalid_reasons,
    selected_backend,
) -> None:
    """Fail loudly when gfx906 loses the custom FA to a fallback backend.

    A non-CUSTOM pick is a silent performance cliff: the fallback may be unable to
    use CUDA graphs and is typically several times slower per step, and gfx906 FA
    tuning does not apply to it. Warn once, or raise when
    ``VLLM_GFX906_FA_STRICT=1`` so a deployment that must not degrade quietly fails
    closed instead. See DEVLOG-fa-coverage.md.
    """
    if not on_gfx906():
        return
    custom_reasons = [
        reason
        for backend, reasons in invalid_reasons.items()
        if backend.name == AttentionBackendEnum.CUSTOM.name
        for reason in reasons
    ]
    if not custom_reasons:
        return
    hint = ""
    if any("head_size" in reason for reason in custom_reasons):
        from vllm.gfx906_fa.gfx906_fa_backend import _pad_head_dim

        if _pad_head_dim(attn_selector_config.head_size) is not None:
            hint = (
                f" This head dim ({attn_selector_config.head_size}) is pad-able: set "
                "GFX906_FA_PAD=1 to serve it with the custom FA rather than the "
                "fallback (the KV row widens to the padded dim)."
            )
    message = (
        f"gfx906: attention backend {selected_backend.name} was selected for "
        f"{attn_selector_config.attn_type}, but the custom gfx906 FA is unavailable "
        f"({'; '.join(custom_reasons)}). Expect a large per-step slowdown (the "
        "fallback may also be unable to use CUDA graphs), and note that gfx906 FA "
        "tuning does not apply to it. See docs/gfx906/DEVLOG-fa-coverage.md." + hint
    )
    if os.environ.get("VLLM_GFX906_FA_STRICT", "0") == "1":
        raise RuntimeError(message)
    logger.warning_once(message)


def _guard_gfx906_forced_backend(selected_backend, attn_selector_config) -> None:
    """Warn or fail (``VLLM_GFX906_FA_STRICT=1``) when a non-CUSTOM backend is forced.

    ``--attention-backend`` and *model config code* (e.g. Gemma-4's
    ``verify_and_update_config``, which forces TRITON_ATTN for its heterogeneous 256/512
    head dims when FA4 is unavailable) both arrive as an explicit selection, so the
    selector never sees them. Same consequence: gfx906 loses the tuned kernel and the
    step cost grows. See DEVLOG-fa-coverage.md.
    """
    if not on_gfx906():
        return
    if selected_backend.name == AttentionBackendEnum.CUSTOM.name:
        return
    message = (
        f"gfx906: attention backend {selected_backend.name} was selected explicitly "
        f"for {attn_selector_config.attn_type} instead of the custom gfx906 FA "
        "(either --attention-backend or the model's own config). Expect a large "
        "per-step slowdown, and note that gfx906 FA tuning does not apply to it. "
        "See docs/gfx906/DEVLOG-fa-coverage.md."
    )
    if os.environ.get("VLLM_GFX906_FA_STRICT", "0") == "1":
        raise RuntimeError(message)
    logger.warning_once(message)


def _get_backend_priorities(
    use_mla: bool,
    use_sparse: bool,
    use_kv_connector: bool = False,
) -> list[AttentionBackendEnum]:
    from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops

    if use_sparse:
        return [AttentionBackendEnum.ROCM_AITER_MLA_SPARSE]

    if use_mla:
        if rocm_aiter_ops.is_mla_enabled():
            return [
                AttentionBackendEnum.ROCM_AITER_MLA,
                AttentionBackendEnum.TRITON_MLA,
                AttentionBackendEnum.ROCM_AITER_TRITON_MLA,
            ]
        else:
            return [
                AttentionBackendEnum.TRITON_MLA,
            ]

    backends = []
    # On gfx906 (MI50/MI60), the vendored custom Q8 FlashAttention kernels
    # (AttentionBackendEnum.CUSTOM) are the default for dense decoder
    # attention. They only support fp16/half KV, no MLA/sparse, no sliding
    # window, so validate_configuration keeps the fallback path for anything
    # unsupported. Only include CUSTOM when it is actually registered (its
    # plugin entry point ran), otherwise it degrades to the stock backends.
    if on_gfx906() and not AttentionBackendEnum.CUSTOM.is_overridden():
        # The vllm.general_plugins entry point only resolves from installed
        # metadata; source-tree runs (PYTHONPATH) with a stale egg-info miss
        # it. Register explicitly so the default priority below sees it.
        try:
            from vllm.gfx906_fa.gfx906_fa_backend import (
                register as _register_gfx906_fa,
            )

            _register_gfx906_fa()
        except ImportError:
            logger.warning(
                "gfx906_fa extension not found; falling back to stock "
                "attention backends on gfx906."
            )
    if on_gfx906() and AttentionBackendEnum.CUSTOM.is_overridden():
        backends.append(AttentionBackendEnum.CUSTOM)
    # Keep ROCM_ATTN disabled for KV connectors until connector transfer
    # semantics are validated for its asymmetric native K/V cache views.
    if not use_kv_connector:
        backends.append(AttentionBackendEnum.ROCM_ATTN)
    if rocm_aiter_ops.is_mha_enabled():
        backends.append(AttentionBackendEnum.ROCM_AITER_FA)
    if is_aiter_found_and_supported():
        backends.append(AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN)
    if rocm_aiter_ops.is_rdna_aiter_enabled():
        if on_rdna4():
            backends.insert(0, AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN)
        else:
            backends.append(AttentionBackendEnum.ROCM_AITER_UNIFIED_ATTN)
    backends.append(AttentionBackendEnum.TRITON_ATTN)
    backends.append(AttentionBackendEnum.TURBOQUANT)
    backends.append(AttentionBackendEnum.ROCM_OCTAVE)
    backends.append(AttentionBackendEnum.ULTRAQUANT)

    return backends


def _uses_turboquant(vllm_config: "VllmConfig | None") -> bool:
    """Whether the run's KV cache dtype is one of the turboquant_* presets."""
    cache_config = getattr(vllm_config, "cache_config", None)
    return cache_config is not None and str(cache_config.cache_dtype).startswith(
        "turboquant_"
    )


def _uses_ultraquant(vllm_config: "VllmConfig | None") -> bool:
    """Whether the run's KV cache dtype is the UltraQuant 4-bit format."""
    cache_config = getattr(vllm_config, "cache_config", None)
    return (
        cache_config is not None and str(cache_config.cache_dtype) == "ultraquant_4bit"
    )


def _shares_layout_with_turboquant(backend_class: type["AttentionBackend"]) -> bool:
    """Whether this backend reads a KV cache layout TURBOQUANT reads too.

    A turboquant_* run keeps its boundary layers at the native dtype (see
    TurboQuantConfig.get_boundary_skip_layers), so those layers pick a backend of
    their own while every other layer picks TURBOQUANT. One layout has to serve
    the whole worker, and get_supported_kv_cache_layouts() turns an empty
    intersection into a hard error at engine startup.
    """
    layouts = backend_class.supported_kv_cache_layouts()
    turboquant_layouts = (
        AttentionBackendEnum.TURBOQUANT.get_class().supported_kv_cache_layouts()
    )
    if layouts is None or turboquant_layouts is None:
        return True
    return not set(layouts).isdisjoint(turboquant_layouts)


def _shares_layout_with_ultraquant(backend_class: type["AttentionBackend"]) -> bool:
    """Whether this backend reads a KV cache layout ULTRAQUANT reads too.

    Same constraint as _shares_layout_with_turboquant: an ultraquant_4bit run
    keeps its boundary layers at the native dtype, and one layout has to serve
    the whole worker.
    """
    layouts = backend_class.supported_kv_cache_layouts()
    ultraquant_layouts = (
        AttentionBackendEnum.ULTRAQUANT.get_class().supported_kv_cache_layouts()
    )
    if layouts is None or ultraquant_layouts is None:
        return True
    return not set(layouts).isdisjoint(ultraquant_layouts)


def _get_invalid_reasons(
    backend_class: type["AttentionBackend"],
    device_capability: DeviceCapability,
    attn_selector_config: "AttentionSelectorConfig",
    *,
    is_turboquant_run: bool,
    is_ultraquant_run: bool = False,
) -> list[str]:
    """Why this backend cannot serve the layer, empty when it can."""
    invalid_reasons = backend_class.validate_configuration(
        device_capability=device_capability,
        **attn_selector_config._asdict(),
    )
    if (
        not invalid_reasons
        and is_turboquant_run
        and not _shares_layout_with_turboquant(backend_class)
    ):
        invalid_reasons = [_TURBOQUANT_LAYOUT_REASON]
    if (
        not invalid_reasons
        and is_ultraquant_run
        and not _shares_layout_with_ultraquant(backend_class)
    ):
        invalid_reasons = [_ULTRAQUANT_LAYOUT_REASON]
    return invalid_reasons


class RocmPlatform(Platform):
    _enum = PlatformEnum.ROCM
    device_name: str = "rocm"
    device_type: str = "cuda"
    dispatch_key: str = "CUDA"
    ray_device_key: str = "GPU"
    dist_backend: str = "nccl"
    # rocm shares the same device control env var as CUDA
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"
    # Set in pre_register_and_update, so it exists only on the driver; Ray
    # workers are separate processes and copy env vars by allowlist.
    additional_env_vars: list[str] = ["GPU_PINNED_MIN_XFER_SIZE"]
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
    ]

    @property
    def supports_native_bf16(self) -> bool:
        # gfx906 (CDNA1/Vega20) has no native bfloat16 instructions;
        # bf16 is emulated via fp32 and the gfx906 kernel stack is
        # fp16-only, so bf16 models should run in float16 there.
        return not _ON_GFX906

    supported_quantization: list[str] = [
        "awq",
        "auto_awq",
        "awq_marlin",  # will be overwritten with awq
        "gptq",
        "auto_gptq",
        "fp8",
        "deepseek_v4_fp8",
        "compressed-tensors",
        "experts_int8",
        "fbgemm_fp8",
        "inc",
        "quark",
        "mxfp4",
        "mxfp8",
        "torchao",
        "modelopt",
        "modelopt_fp4",
        "modelopt_mxfp8",
        "modelopt_mixed",
        "modelopt_int8",
        "fp8_per_tensor",
        "fp8_per_block",
        "fp8_per_channel",
        "mxfp4_hadamard32",
        "lut_b_moe",
        "nvfp4_per_token",
        "online",
        "gpt_oss_mxfp4",
        "inkling2",
        "mistral5",
    ]

    @classmethod
    def kv_cache_transient_reserve_bytes(cls, vllm_config: "VllmConfig") -> int:
        from vllm.model_executor.amd_kernels_routes import serving_transient_bytes

        return serving_transient_bytes(vllm_config.kernel_config.amd_kernels)

    @classmethod
    def import_kernels(cls) -> None:
        """Import ROCm-specific kernels."""
        import contextlib

        # vllm._C is imported at module load, where its absence is expected.
        with contextlib.suppress(ImportError):
            import vllm._moe_C_stable_libtorch  # noqa: F401

        # Import ROCm-specific extension
        with contextlib.suppress(ImportError):
            import vllm._rocm_C  # noqa: F401

    @classmethod
    def check_runner_kv_caches_multi_layer(cls) -> None:
        pass

    @classmethod
    def get_hisparse_backend_cls(cls) -> str | None:
        return "vllm.v1.hisparse.backend.ROCmHiSparseBackend"

    @classmethod
    def is_pin_memory_available(cls) -> bool:
        if in_wsl():
            version = _get_wsl_kernel_version()
            if version is None or version < (4, 19, 121):
                # warning_once() causes a circular import on WSL, see #48397.
                logger.warning(
                    "Using 'pin_memory=False' as WSL is detected and the "
                    "WSL2 kernel version is below 4.19.121. This may slow "
                    "down performance. Please run `wsl --update`."
                )
                return False

        return True

    @classmethod
    def get_valid_backends(
        cls,
        device_capability: DeviceCapability,
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> tuple[
        list[tuple["AttentionBackendEnum", int]],
        dict["AttentionBackendEnum", list[str]],
    ]:
        valid_backends_priorities = []
        invalid_reasons = {}

        backend_priorities = _get_backend_priorities(
            attn_selector_config.use_mla,
            attn_selector_config.use_sparse,
            attn_selector_config.use_kv_connector,
        )
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        is_encoder_decoder = (
            getattr(getattr(vllm_config, "model_config", None), "attn_type", None)
            == "encoder_decoder"
        )
        # ROCM_ATTN still uses a legacy attention layout (KV is the outer
        # dimension) that is incompatible with the encoder backend layouts. The
        # encoder and decoder need the layouts to match. This is currently
        # enforced implicitly.
        # TODO: Make this explicit in the selector in a future PR.
        if is_encoder_decoder and AttentionBackendEnum.ROCM_ATTN in backend_priorities:
            backend_priorities.remove(AttentionBackendEnum.ROCM_ATTN)
        # On gfx1201 and gfx1100, prefer TRITON_ATTN over ROCM_ATTN. An
        # fp8_e5m2 KV cache keeps ROCM_ATTN: Attention rejects fp8_e5m2 for
        # backends that take an fp8 query, as TRITON_ATTN does on gfx1201.
        if (
            (on_gfx1201() or on_gfx1100())
            and AttentionBackendEnum.ROCM_ATTN in backend_priorities
            and AttentionBackendEnum.TRITON_ATTN in backend_priorities
            and attn_selector_config.kv_cache_dtype != "fp8_e5m2"
        ):
            # Swap the two so every other backend keeps its position.
            rocm_idx = backend_priorities.index(AttentionBackendEnum.ROCM_ATTN)
            triton_idx = backend_priorities.index(AttentionBackendEnum.TRITON_ATTN)
            backend_priorities[rocm_idx], backend_priorities[triton_idx] = (
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.ROCM_ATTN,
            )
        is_turboquant_run = _uses_turboquant(vllm_config)
        is_ultraquant_run = _uses_ultraquant(vllm_config)
        for priority, backend in enumerate(backend_priorities):
            try:
                invalid_reasons_i = _get_invalid_reasons(
                    backend.get_class(),
                    device_capability,
                    attn_selector_config,
                    is_turboquant_run=is_turboquant_run,
                    is_ultraquant_run=is_ultraquant_run,
                )
            except ImportError:
                invalid_reasons_i = ["ImportError"]
            if invalid_reasons_i:
                invalid_reasons[backend] = invalid_reasons_i
            else:
                valid_backends_priorities.append((backend, priority))

        return valid_backends_priorities, invalid_reasons

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend: "AttentionBackendEnum | None",
        attn_selector_config: "AttentionSelectorConfig",
        num_heads: int | None = None,
    ) -> str:
        device_capability = cls.get_device_capability()
        assert device_capability is not None

        # First try checking just the selected backend, if there is one.
        if selected_backend is not None:
            # Keep lazy: vllm.config imports current_platform during initialization.
            from vllm.config import get_current_vllm_config_or_none

            vllm_config = get_current_vllm_config_or_none()
            is_turboquant_run = _uses_turboquant(vllm_config)
            is_ultraquant_run = _uses_ultraquant(vllm_config)
            try:
                sel_invalid_reasons = _get_invalid_reasons(
                    selected_backend.get_class(),
                    device_capability,
                    attn_selector_config,
                    is_turboquant_run=is_turboquant_run,
                    is_ultraquant_run=is_ultraquant_run,
                )
            except ImportError:
                sel_invalid_reasons = ["ImportError"]
            if not sel_invalid_reasons:
                _guard_gfx906_forced_backend(selected_backend, attn_selector_config)
                logger.debug_once(
                    "Using %s backend (selected via --attention-backend).",
                    selected_backend.name,
                )
                return selected_backend.get_path()
            # Only tolerate the mismatch when turboquant or ultraquant is in play:
            # boundary layers keep the native dtype while every other layer needs
            # the packed backend, so no single --attention-backend can serve every
            # layer. For any other dtype the selection is genuinely invalid -> fail
            # loud.
            kv_dtype = attn_selector_config.kv_cache_dtype
            layer_is_turboquant = kv_dtype is not None and str(kv_dtype).startswith(
                "turboquant"
            )
            is_packed_kv_fallback = (
                is_turboquant_run or layer_is_turboquant or is_ultraquant_run
            ) and sel_invalid_reasons in (
                [_KV_CACHE_DTYPE_REASON],
                [_TURBOQUANT_LAYOUT_REASON],
                [_ULTRAQUANT_LAYOUT_REASON],
            )
            if not is_packed_kv_fallback:
                raise ValueError(
                    f"Selected backend {selected_backend} is not valid for "
                    f"this configuration. Reason: {sel_invalid_reasons}"
                )
            # NOTE: pass a str (not the list) -- info_once hashes its args.
            logger.info_once(
                "Selected backend %s is incompatible with this layer (%s) of "
                "the %s run; using the auto-selected per-layer backend. "
                "Reason: %s",
                selected_backend.name,
                attn_selector_config.attn_type,
                "ultraquant" if is_ultraquant_run else "turboquant",
                str(sel_invalid_reasons),
            )

        # No selected backend or the selected backend is invalid,
        # so we try finding a valid backend.
        valid_backends_priorities, invalid_reasons = cls.get_valid_backends(
            device_capability=device_capability,
            attn_selector_config=attn_selector_config,
            num_heads=num_heads,
        )
        reasons_str = (
            "{"
            + ", ".join(
                f"{backend.name}: [{', '.join(reasons)}]"
                for backend, reasons in invalid_reasons.items()
            )
            + "}"
        )
        config_str = attn_selector_config.__repr__()
        logger.debug_once(
            f"Some attention backends are not valid for {cls.device_name} with "
            f"{config_str}. Reasons: {reasons_str}."
        )
        if len(valid_backends_priorities) == 0:
            # If a backend rejected the requested kv-cache dtype, list the
            # dtypes it does accept so the limitation is discoverable.
            supported = sorted(
                {
                    dt
                    for backend, reasons in invalid_reasons.items()
                    if any("kv_cache_dtype" in r for r in reasons)
                    for dt in backend.get_class().supported_kv_cache_dtypes
                }
            )
            hint = (
                f" Supported kv_cache_dtype values: {', '.join(supported)}."
                if supported
                else ""
            )
            raise ValueError(
                f"No valid attention backend found for {cls.device_name} "
                f"with {config_str}. Reasons: {reasons_str}.{hint}"
            )

        # We have found some valid backends. Select the one with the
        # highest priority.
        sorted_indices = sorted(
            range(len(valid_backends_priorities)),
            key=lambda i: valid_backends_priorities[i][1],
        )
        selected_index = sorted_indices[0]
        selected_backend = valid_backends_priorities[selected_index][0]
        valid_str = (
            "[" + ", ".join(f"'{b[0].name}'" for b in valid_backends_priorities) + "]"
        )
        if invalid_reasons:
            rejected_str = ", ".join(b.name for b in invalid_reasons)
            _guard_gfx906_fa_fallback(
                attn_selector_config, invalid_reasons, selected_backend
            )
            logger.info(
                "Found incompatible backend(s) [%s] with %s. "
                "Overriding with %s out of potential backends: %s. "
                "Reasons: %s.",
                rejected_str,
                attn_selector_config.attn_type,
                selected_backend.name,
                valid_str,
                reasons_str,
            )
        else:
            logger.debug_once(
                "Using %s backend out of potential backends: %s.",
                selected_backend.name,
                valid_str,
            )

        return selected_backend.get_path()

    @classmethod
    def get_supported_vit_attn_backends(cls) -> list["AttentionBackendEnum"]:
        backends = [
            AttentionBackendEnum.FLASH_ATTN,
            AttentionBackendEnum.ROCM_AITER_FA,
            AttentionBackendEnum.TRITON_ATTN,
            AttentionBackendEnum.TORCH_SDPA,
        ]
        if on_gfx906():
            # VIT-1: the custom Q8 FA serves the ViT through its dense non-paged
            # entry (explicit opt-in via --mm-encoder-attn-backend custom).
            backends.insert(0, AttentionBackendEnum.CUSTOM)
        return backends

    @classmethod
    def get_vit_attn_backend(
        cls,
        head_size: int,
        dtype: torch.dtype,
        backend: "AttentionBackendEnum | None" = None,
    ) -> "AttentionBackendEnum":
        if backend is not None:
            assert backend in cls.get_supported_vit_attn_backends(), (
                f"Backend {backend} is not supported for vit attention. "
                f"Supported backends are: {cls.get_supported_vit_attn_backends()}"
            )
            logger.debug_once(f"Using backend {backend} for vit attention")
            return backend

        from importlib.util import find_spec

        # gfx906 (VIT-1): prefer the custom Q8 FA for the ViT. Default ON since the
        # 2026-09-15 serving gate (image-prompt TTFT -11.5 % @1024x1024, -55 s of
        # fresh-boot Triton JIT); `GFX906_FA_VIT=0` restores the upstream path and
        # `GFX906_FA_VIT_AUTO=0` opts out of auto-selection only. An explicit
        # `--mm-encoder-attn-backend custom` always works.
        if on_gfx906():
            from vllm.gfx906_fa.gfx906_fa_mm_encoder import (
                vit_auto_enabled,
                vit_enabled,
                vit_unsupported_reason,
            )

            if vit_auto_enabled():
                reason = vit_unsupported_reason(head_size, dtype)
                if reason is None:
                    logger.info_once(
                        "Using CUSTOM (gfx906 FA) backend for ViT attention."
                    )
                    return AttentionBackendEnum.CUSTOM
                # LOUD on purpose: this is a silent-loss path otherwise. The ViT
                # keeps working, but it loses the MI50-tuned kernel and pays the
                # per-boot Triton JIT; worse, depending on what is installed the
                # fall-through chain can end at TORCH_SDPA (unfused) rather than
                # flash-attn. Note `on_cdna()` is a substring test that is TRUE on
                # gfx906, so the "CDNA" branch below is the usual upstream pick.
                logger.warning_once(
                    "gfx906 CUSTOM ViT attention UNAVAILABLE (%s); falling back to "
                    "the upstream ViT backend. VIT-1's image-prompt win (-11.5 %% "
                    "TTFT at 1024x1024) and its fresh-boot saving do NOT apply to "
                    "this model. See docs/gfx906/DEVLOG-vit1.md.",
                    reason,
                )
            elif not vit_enabled():
                logger.info_once(
                    "gfx906 CUSTOM ViT attention disabled by GFX906_FA_VIT=0 "
                    "(upstream ViT path in use)."
                )
            else:
                logger.info_once(
                    "gfx906 CUSTOM ViT attention is available for head_size=%d %s "
                    "but auto-selection is off (GFX906_FA_VIT_AUTO=0); upstream "
                    "ViT path in use.",
                    head_size,
                    dtype,
                )

        from vllm._aiter_ops import rocm_aiter_ops

        if (
            rocm_aiter_ops.is_mha_enabled()
            and on_cdna()
            and (dtype == torch.float16 or dtype == torch.bfloat16)
        ):
            logger.debug_once("Using AITER Flash Attention backend for ViT model.")
            return AttentionBackendEnum.ROCM_AITER_FA

        if (
            (on_cdna() or on_gfx1x())
            and find_spec("flash_attn") is not None
            and (dtype == torch.float16 or dtype == torch.bfloat16)
        ):
            logger.debug_once("Using Flash Attention backend for ViT model.")
            return AttentionBackendEnum.FLASH_ATTN

        logger.debug_once("Using Torch SDPA backend for ViT model.")
        return AttentionBackendEnum.TORCH_SDPA

    @classmethod
    def get_mla_prefill_backend_cls(
        cls,
        mla_selector_config: "MLAPrefillSelectorConfig",
    ) -> "type[MLAPrefillBackend]":
        """On ROCm, prefer the AITER FlashAttention backend, falling back to
        FlashAttention.

        Raises:
            ValueError: If neither backend is valid for the configuration.

        """
        from vllm.v1.attention.backends.mla.prefill.registry import (
            MLAPrefillBackendEnum,
        )

        device_capability = cls.get_device_capability()
        all_invalid_reasons: dict[str, list[str]] = {}
        for backend_enum in (
            MLAPrefillBackendEnum.ROCM_AITER_FA,
            MLAPrefillBackendEnum.FLASH_ATTN,
        ):
            try:
                backend_cls = backend_enum.get_class()
                invalid_reasons = backend_cls.validate_configuration(
                    device_capability, mla_selector_config
                )
            except ImportError:
                invalid_reasons = ["ImportError"]
            if not invalid_reasons:
                return backend_cls
            all_invalid_reasons[backend_enum.name] = invalid_reasons

        reasons_str = (
            "{"
            + ", ".join(
                f"{name}: [{', '.join(reasons)}]"
                for name, reasons in all_invalid_reasons.items()
            )
            + "}"
        )
        logger.debug_once(
            "Some MLA prefill backends are not valid with %s. Reasons: %s.",
            repr(mla_selector_config),
            reasons_str,
        )
        raise ValueError(
            f"No valid MLA prefill backend found with {mla_selector_config!r}. "
            f"Reasons: {reasons_str}."
        )

    @classmethod
    def set_device(cls, device: torch.device) -> None:
        """Set the device for the current platform."""
        torch.cuda.set_device(device)

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        torch.cuda.manual_seed_all(seed)

    @classmethod
    @lru_cache(maxsize=8)
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability | None:
        cap = _capability_from_gcn_arch(_GCN_ARCH)
        if cap is not None:
            return DeviceCapability(major=cap[0], minor=cap[1])

        logger.warning_once(
            "Could not derive device capability from GCN arch '%s', "
            "falling back to torch.cuda (this will initialize CUDA).",
            _GCN_ARCH,
        )
        major, minor = torch.cuda.get_device_capability(device_id)
        return DeviceCapability(major=major, minor=minor)

    @classmethod
    @with_amdsmi_context
    def is_fully_connected(cls, physical_device_ids: list[int]) -> bool:
        """Query if the set of gpus are fully connected by xgmi (1 hop)."""
        all_handles = amdsmi_get_processor_handles()
        if len(all_handles) <= max(physical_device_ids, default=-1):
            # amdsmi can come up NOT_INIT on a degraded boot, and this is the first
            # thing the custom all-reduce queries. Without the topology there is no
            # proof of a 1-hop mesh, so decline: returning False just leaves every
            # collective on RCCL, while an IndexError kills the engine.
            return False
        handles = [all_handles[i] for i in physical_device_ids]
        for i, handle in enumerate(handles):
            for j, peer_handle in enumerate(handles):
                if i < j:
                    try:
                        link_type = amdsmi_topo_get_link_type(handle, peer_handle)
                        # type is 2 for XGMI
                        if link_type["hops"] != 1 or link_type["type"] != 2:
                            return False
                    except AmdSmiException as error:
                        logger.error("AMD 1 hop XGMI detection failed.", exc_info=error)
                        return False
        return True

    @classmethod
    @with_amdsmi_context
    @lru_cache(maxsize=8)
    def get_device_name(cls, device_id: int = 0) -> str:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        handles = amdsmi_get_processor_handles()
        if physical_device_id >= len(handles):
            # On some ROCm builds (notably gfx906-native TheRock / ROCm 7.14)
            # amdsmi returns 0 processor handles after torch import, even though
            # the GPU works. Derive a config-file-friendly name from the resolved
            # GCN arch (e.g. "gfx906" -> "AMD_GFX906"), matching the naming used
            # by the tuned-kernel config files.
            arch = _GCN_ARCH.split(":")[0].split("-")[0].strip()
            return f"AMD_{arch.upper()}"
        handle = handles[physical_device_id]
        asic_info = amdsmi_get_gpu_asic_info(handle)
        asic_info_device_id: str = asic_info["device_id"]
        if asic_info_device_id in _ROCM_DEVICE_ID_NAME_MAP:
            return _ROCM_DEVICE_ID_NAME_MAP[asic_info_device_id]
        return asic_info["market_name"]

    @classmethod
    @with_amdsmi_context
    def get_device_uuid(cls, device_id: int = 0) -> str:
        physical_device_id = cls.device_id_to_physical_device_id(device_id)
        try:
            device = amdsmi_get_processor_handles()[physical_device_id]
        except AmdSmiException as error:
            logger.error("amdsmi device query failed ", exc_info=error)
            return ""
        try:
            device_uuid = amdsmi_get_gpu_device_uuid(device)
        except AmdSmiException as error:
            logger.error("amdsmi device uuid query failed ", exc_info=error)
        return device_uuid

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        # Query total VRAM via amdsmi so we don't initialize a HIP context in
        # the calling process. torch.cuda.get_device_properties() creates a
        # HIP context, which makes vLLM fall back from `fork` to `spawn` for
        # worker processes. Keeping this query context-free preserves `fork`
        # where it is otherwise valid (e.g. out-of-tree models registered in
        # the parent process).
        try:
            physical_device_id = cls.device_id_to_physical_device_id(device_id)
            return _query_total_memory_from_amdsmi(physical_device_id)
        except Exception as e:
            logger.debug("Failed to get total memory via amdsmi: %s", e)
            logger.warning_once(
                "Failed to get total memory via amdsmi, falling back to "
                "torch.cuda. This will initialize CUDA."
            )
        return torch.cuda.get_device_properties(device_id).total_memory

    @classmethod
    def pre_register_and_update(
        cls, parser: "FlexibleArgumentParser | None" = None
    ) -> None:
        # Keep mmap'd weight pages on the HIP staging path: pin-in-place
        # registers the source of every pageable copy larger than this
        # threshold and keeps it locked, and a storm of those registrations
        # makes KFD suspend our queues (qcm fence timeout -> GPU reset). The
        # value is in MiB, so 4 TiB is above any real copy and disables
        # pin-in-place. env_override sets the same default before torch -- and
        # so before the runtime reads it -- for processes that never build an
        # engine config.
        os.environ.setdefault("GPU_PINNED_MIN_XFER_SIZE", str(4 * 1024 * 1024))

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: "VllmConfig") -> None:
        from vllm._aiter_ops import rocm_aiter_ops

        compilation_config = vllm_config.compilation_config
        use_aiter_fused_moe = rocm_aiter_ops.is_fused_moe_enabled()
        use_aiter_fp8_linear = rocm_aiter_ops.is_linear_fp8_enabled()
        use_aiter_fused_se = rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()

        if use_aiter_fp8_linear:
            compilation_config.enable_custom_op_by_default("quant_fp8")

        # Only RMSNorm's custom op reaches rms_norm_batch_invariant. Inductor
        # lowers the native one to a reduction whose block size it picks by
        # benchmarking, so the summation order varies with the batch and run.
        if envs.VLLM_BATCH_INVARIANT:
            compilation_config.enable_custom_op_by_default("rms_norm")

        if use_aiter_fused_se and "-grouped_topk" in compilation_config.custom_ops:
            logger.warning_once(
                "VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS is enabled, which "
                "requires the 'grouped_topk' custom op. Overriding the "
                "user-provided '-grouped_topk'."
            )
            compilation_config.custom_ops.remove("-grouped_topk")
        # Ensure grouped_topk is always enabled when using AITER if
        # its not disabled by user
        if use_aiter_fused_moe:
            compilation_config.enable_custom_op_by_default("grouped_topk")

        # Default dispatch to rocm's sparse_attn_indexer implementation
        compilation_config.enable_custom_op_by_default("sparse_attn_indexer")

        # Default the gated RMSNorm custom op on for unquantized models. Quantized
        # is untested in serving.
        model_config = vllm_config.model_config
        if model_config is not None and model_config.quantization is None:
            compilation_config.enable_custom_op_by_default("rms_norm_gated")

    # Packed KV pays off only when it buys *usable* KV capacity (see
    # _gfx906_packed_capacity_gain). The prediction is an upper bound - the same
    # pool quantises into whole max_model_len requests per group, so a predicted
    # +14.8 % served +7.1 % on the 16k arm - hence a threshold well above the
    # rounding noise. Our two hybrid classes sit at +0.4 % and +14.8 %, so the
    # exact value is not load-bearing for them; 5 % keeps unseen models
    # conservative.
    _GFX906_PACKED_MIN_GAIN = 0.05

    @classmethod
    def _gfx906_packed_auto_geometry(
        cls, vllm_config: "VllmConfig", packed_mode: str
    ) -> tuple[int, int | None]:
        """(scheduler block size, unified page bytes) for one KV layout.

        Dry run: the aligner writes ``block_size``/``mamba_block_size`` (and the
        page-padded hints), so those are snapshotted and restored, and the
        backend's layout resolution is reset before and after.
        """
        import copy

        from vllm.gfx906_fa import gfx906_fa_backend as fa

        # Run on copies: the aligner writes several cache_config fields based on
        # whatever it read at entry, so restoring a snapshot is not equivalent to
        # a fresh run (measured: 2672 restored vs 4192 on a dirty config).
        dry = copy.copy(vllm_config)
        dry.cache_config = copy.copy(vllm_config.cache_config)
        fa.set_packed_config_mode(packed_mode)
        fa.reset_packed_mode()
        fa.set_packed_dry_run(True)
        try:
            cls._align_hybrid_block_size(dry, fa.Gfx906FABackend)
            return (
                dry.cache_config.block_size,
                dry.cache_config.mamba_page_size_padded,
            )
        finally:
            fa.set_packed_dry_run(False)
            fa.reset_packed_mode()

    @staticmethod
    def _gfx906_packed_capacity_gain(
        off: tuple[int, int | None],
        on: tuple[int, int | None],
        max_model_len: int,
    ) -> float:
        """Predicted relative *usable* KV capacity of packed vs alias.

        A request holds ``ceil(max_model_len / block_size)`` blocks, so the pool's
        usable tokens are ``pool_bytes / page * max_model_len / blocks_per_req``:
        the per-request block rounding decides whether a smaller cell is usable
        at all. Nemotron-3.5-Lightning-30B-A3B is the worked example - packed
        gains 28 % of raw pool tokens (423,392 -> 542,416 at the same 2.02 GiB)
        but 8192/2672 and 8192/2096 both round to 4 blocks a request, so the
        usable gain is +0.4 %, which is what the served metric reports.

        Returns 0.0 when either arm has no unified page, i.e. when nothing can be
        predicted.
        """
        off_bs, off_page = off
        on_bs, on_page = on
        if not off_page or not on_page:
            return 0.0
        off_req = -(-max_model_len // off_bs)
        on_req = -(-max_model_len // on_bs)
        return (off_page * off_req) / (on_page * on_req) - 1.0

    @classmethod
    def _gfx906_publish_packed_mode(cls, vllm_config: "VllmConfig") -> None:
        """Publish CacheConfig.gfx906_fa_packed to the gfx906 FA backend.

        The backend has no vllm_config access at spec time, so the mode is
        process-global. Call this from *every* entry point that runs in the
        process resolving the KV layout: the API process builds the config
        (`__post_init__` -> check_and_update_config), but the worker resolves
        the layout later in update_block_size_for_backend(), and a config it
        receives without re-running the platform hook leaves the backend at its
        "off" default - which is how `--gfx906-fa-packed on` served the alias
        layout with no message (measured 2026-10-19).
        """
        # gfx906 custom FA: publish the KV cell layout choice for the backend,
        # which has no vllm_config access when it customizes the KV spec. Under
        # "auto" a hybrid model is decided on predicted usable capacity (LAB-9/#58
        # in the fork's roadmap: a moving block size is the mechanism, not a red
        # flag); an explicit "on"/"off" is passed through untouched.
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        # An explicit request must never be dropped silently: gfx906 detection
        # needs a device-name/props query, and a degraded boot (e.g. a broken
        # amdsmi) can fail it in the process that builds the config. Measured
        # 2026-10-19: `--gfx906-fa-packed on` served the alias layout with no
        # message from the packed layer at all.
        if (
            cache_config is not None
            and not on_gfx906()
            and getattr(cache_config, "gfx906_fa_packed", "off") == "on"
        ):
            logger.warning_once(
                "gfx906 FA: gfx906_fa_packed=on was requested but gfx906 was "
                "not detected in this process (device-name/properties query "
                "failed, e.g. a degraded amdsmi boot). The alias KV layout is "
                "used; retry on a healthy boot."
            )
        if cache_config is not None and on_gfx906():
            try:
                from vllm.gfx906_fa.gfx906_fa_backend import set_packed_config_mode
            except Exception:  # noqa: BLE001 - the custom FA may not be present
                pass
            else:
                mode = getattr(cache_config, "gfx906_fa_packed", "off")
                if (
                    mode == "auto"
                    and model_config is not None
                    and model_config.is_hybrid
                ):
                    try:
                        off_geom = cls._gfx906_packed_auto_geometry(vllm_config, "off")
                        on_geom = cls._gfx906_packed_auto_geometry(vllm_config, "on")
                    except Exception as exc:  # noqa: BLE001 - never break a boot
                        logger.warning_once(
                            "gfx906 FA: could not dry-run the hybrid block-size "
                            "aligner for the packed KV layout (%s); keeping the "
                            "alias layout.",
                            exc,
                        )
                        mode = "off"
                    else:
                        gain = cls._gfx906_packed_capacity_gain(
                            off_geom,
                            on_geom,
                            model_config.max_model_len,
                        )
                        if gain < cls._GFX906_PACKED_MIN_GAIN:
                            logger.info_once(
                                "gfx906 FA: packed KV layout left off under "
                                "gfx906_fa_packed=auto: predicted KV capacity "
                                "%+.1f %% (block %d -> %d). Pass "
                                "gfx906_fa_packed=on to force it.",
                                100 * gain,
                                off_geom[0],
                                on_geom[0],
                            )
                            mode = "off"
                        else:
                            logger.info_once(
                                "gfx906 FA: packed KV layout enabled under "
                                "gfx906_fa_packed=auto: predicted KV capacity "
                                "%+.1f %% (block %d -> %d).",
                                100 * gain,
                                off_geom[0],
                                on_geom[0],
                            )
                set_packed_config_mode(mode)

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: "VllmConfig") -> None:
        """Republish the packed-KV mode in the process that resolves the layout.

        `check_and_update_config` runs where the config is built; the worker
        resolves the layout in this call. A worker whose config arrives without
        that hook leaves the backend at its "off" default, which is how an
        explicit `--gfx906-fa-packed on` served the alias layout with no message.
        """
        cls._gfx906_publish_packed_mode(vllm_config)
        super().update_block_size_for_backend(vllm_config)

    @classmethod
    def check_and_update_config(cls, vllm_config: "VllmConfig") -> None:
        from vllm.config.compilation import CUDAGraphMode

        compilation_config = vllm_config.compilation_config
        parallel_config = vllm_config.parallel_config

        if (
            compilation_config.cudagraph_mode.has_full_cudagraphs()
            and parallel_config.prefill_context_parallel_size > 1
        ):
            # prefill context parallel do not support full cudagraphs
            logger.warning_once(
                "Prefill context parallel (PCP) is enabled, which is "
                "incompatible with full CUDA graphs. "
                "Overriding cudagraph_mode to PIECEWISE."
            )
            compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE

        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm.v1.worker.gpu_worker.Worker"

        model_config = vllm_config.model_config
        scheduler_config = vllm_config.scheduler_config

        cls._gfx906_publish_packed_mode(vllm_config)
        # Note: model_config may be None during testing
        if (
            model_config is not None
            and model_config.is_mm_prefix_lm
            and scheduler_config.is_multimodal_model
            and not scheduler_config.disable_chunked_mm_input
        ):
            logger.warning_once(
                "Forcing --disable_chunked_mm_input for models "
                "with multimodal-bidirectional attention."
            )
            scheduler_config.disable_chunked_mm_input = True

        _maybe_default_dsv4_mxfp4_indexer(vllm_config)

        if parallel_config.all2all_backend == "mori":
            from vllm.config.parallel import resolve_mori_all2all

            resolve_mori_all2all(
                parallel_config,
                model_config,
                vllm_config.kernel_config.moe_backend,
                lsa_spans_hosts=on_gfx1250(),
                sdma_picks_epv1=not on_gfx1250(),
                validated_arch=on_gfx950() or on_gfx1250(),
            )

    @classmethod
    def verify_model_arch(cls, model_arch: str) -> None:
        if model_arch in _ROCM_UNSUPPORTED_MODELS:
            raise ValueError(
                f"Model architecture '{model_arch}' is not supported by ROCm for now."
            )

        if model_arch in _ROCM_PARTIALLY_SUPPORTED_MODELS:
            msg = _ROCM_PARTIALLY_SUPPORTED_MODELS[model_arch]
            logger.warning(
                "Model architecture '%s' is partially supported by ROCm: %s",
                model_arch,
                msg,
            )

    @classmethod
    def verify_quantization(cls, quant: str) -> None:
        super().verify_quantization(quant)
        if quant == "awq" and not envs.VLLM_USE_TRITON_AWQ:
            logger.warning(
                "Using AWQ quantization with ROCm, but VLLM_USE_TRITON_AWQ"
                " is not set, enabling VLLM_USE_TRITON_AWQ."
            )
        os.environ["VLLM_USE_TRITON_AWQ"] = "1"

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.max_memory_allocated(device)

    @classmethod
    def free_device_memory(cls, device: torch.device | None = None) -> int:
        free = rocm_device_memory.exact_free_memory(device)
        return super().free_device_memory(device) if free is None else free

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return (
            "vllm.distributed.device_communicators.cuda_communicator.CudaCommunicator"  # noqa
        )

    @classmethod
    def supports_mx(cls) -> bool:
        return any(gfx in _GCN_ARCH for gfx in ["gfx95", "gfx1250"])

    @classmethod
    def supports_fp8(cls) -> bool:
        return on_cdna() or on_rdna() or on_gfx906()

    @classmethod
    def is_fp8_fnuz(cls) -> bool:
        # only device 0 is checked, this assumes MI300 platforms are homogeneous
        return "gfx94" in _GCN_ARCH

    @classmethod
    def fp8_dtype(cls) -> torch.dtype:
        if cls.is_fp8_fnuz():
            return torch.float8_e4m3fnuz
        else:
            return torch.float8_e4m3fn

    _gfx906_ar_logged = False

    @classmethod
    def use_custom_allreduce(cls) -> bool:
        # The pull-model kernels were written for exactly this topology - PCIe-only,
        # not fully connected - so a gfx906 box may take the custom path only with one
        # of them selected. Both switches are required: see gfx906_pull_ar_selected()
        # for why a half gate is worse than none.
        from vllm.distributed.device_communicators.custom_all_reduce import (
            apply_gfx906_pull_default,
            gfx906_pull_ar_selected,
        )

        # Resolve the algorithm HERE, not in check_and_update_config: ParallelConfig's
        # validator calls this method and, if it returns False, sets
        # disable_custom_all_reduce for the run - and that fires before
        # VllmConfig.__post_init__ reaches check_and_update_config. Doing it here makes
        # "is the custom path allowed" and "which kernel" one decision, whatever order
        # the callers come in. Idempotent.
        if apply_gfx906_pull_default(envs.VLLM_GFX906_CUSTOM_AR):
            logger.info_once(
                "gfx906: defaulting custom all-reduce to %s. Override with "
                "VLLM_CUSTOM_ALLREDUCE_ALGO, or put every collective back on RCCL "
                "with VLLM_GFX906_CUSTOM_AR=0.",
                os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO", ""),
            )

        if gfx906_pull_ar_selected():
            logger.info_once(
                "gfx906: custom all-reduce enabled with the pull-model kernel "
                "(VLLM_CUSTOM_ALLREDUCE_ALGO=%s).",
                os.environ.get("VLLM_CUSTOM_ALLREDUCE_ALGO", ""),
            )
            return True

        if envs.VLLM_GFX906_CUSTOM_AR and "gfx906" in _GCN_ARCH:
            # Clearing this gate alone is not enough. CustomAllreduce.__init__ and
            # should_custom_ar() apply the same fully_connected condition, and the C++
            # kernel declines as well - silently, because the low-level all_reduce()
            # discards its status. So say so rather than implying success.
            if not RocmPlatform._gfx906_ar_logged:
                RocmPlatform._gfx906_ar_logged = True
                logger.warning(
                    "gfx906: VLLM_GFX906_CUSTOM_AR=1 alone does not enable the "
                    "custom all-reduce: arch=%s is not fully connected, so "
                    "CustomAllreduce declines and every collective stays on RCCL. "
                    "The pull-model kernel it needs is selected by "
                    "VLLM_CUSTOM_ALLREDUCE_ALGO (2stage_pull = default, "
                    "1stage_pull = one-shot).",
                    _GCN_ARCH,
                )
            return False

        # We only enable custom allreduce for MI300 series
        return any(gfx in _GCN_ARCH for gfx in ["gfx94", "gfx95"])

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def is_navi(cls) -> bool:
        return "gfx1" in _GCN_ARCH

    @classmethod
    def enable_multi_stream_overlap(
        cls,
        aux_stream_list: list[torch.cuda.Stream] | None,
        attn_metadata: object,
    ) -> bool:
        """ROCm multi-stream gates: streams and capture region.

        Dict metadata marks piecewise cudagraph, whose eager breaks rebuild
        the attention inputs on the owning stream. Forking side streams
        there would rely on runtime HIP event sync, which is unreliable in
        this overlap on ROCm (event waits can hang), so multi-stream only
        runs where the fork/join becomes static graph edges: inside capture,
        or with non-dict metadata (full cudagraph or the profile run), which
        has no eager breaks.
        """
        return aux_stream_list is not None and (
            torch.cuda.is_current_stream_capturing()
            or not isinstance(attn_metadata, dict)
        )

    @classmethod
    def prepare_ubatch_streams(
        cls,
        device: torch.device,
        streams: tuple[torch.cuda.Stream, ...],
        num_threads: int,
    ) -> None:
        """Fill torch's hipBLASLt handle pool for the microbatch threads.

        hipblasLtCreate clears a new handle's Stream-K flags with a null-stream
        hipMemset that can land after a GEMM on the comm stream has started, and
        the GEMM then never finishes. Microbatch threads are new every step and
        take their per-stream handles from the pool."""
        # TODO: remove once hipblasLtCreate no longer issues a null-stream memset.
        a = torch.zeros((64, 64), dtype=torch.bfloat16, device=device)

        def touch() -> None:
            torch.accelerator.set_device_index(device.index)
            for stream in streams:
                with torch.cuda.stream(stream):
                    torch.mm(a, a, out_dtype=torch.float32)

        threads = [threading.Thread(target=touch) for _ in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        torch.accelerator.synchronize(device)

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        return "vllm.compilation.cuda_graph.CUDAGraphWrapper"

    @classmethod
    def is_current_stream_capturing(cls) -> bool:
        return torch.cuda.is_current_stream_capturing()

    @classmethod
    def stateless_init_device_torch_dist_pg(
        cls,
        backend: str,
        prefix_store: PrefixStore,
        group_rank: int,
        group_size: int,
        timeout: timedelta,
    ) -> ProcessGroup:
        assert is_nccl_available()
        pg: ProcessGroup = ProcessGroup(
            prefix_store,
            group_rank,
            group_size,
        )
        from torch.distributed.distributed_c10d import ProcessGroupNCCL

        backend_options = ProcessGroupNCCL.Options()
        backend_options._timeout = timeout

        backend_class = ProcessGroupNCCL(
            prefix_store, group_rank, group_size, backend_options
        )
        backend_type = ProcessGroup.BackendType.NCCL
        device = torch.device("cuda")
        pg._set_default_backend(backend_type)
        backend_class._set_sequence_number_for_group()

        pg._register_backend(device, backend_type, backend_class)
        return pg

    @classmethod
    def device_count(cls) -> int:
        return _rocm_device_count_stateless(getattr(envs, cls.device_control_env_var))

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype):
        if dtype == torch.bfloat16:  # noqa: SIM102
            if not cls.has_device_capability(80):
                capability = cls.get_device_capability()
                gpu_name = cls.get_device_name()

                if capability is None:
                    compute_str = "does not have a compute capability"
                else:
                    version_str = capability.as_version_str()
                    compute_str = f"has compute capability {version_str}"

                raise ValueError(
                    "Bfloat16 is only supported on GPUs "
                    "with compute capability of at least 8.0. "
                    f"Your {gpu_name} GPU {compute_str}. "
                    "You can use float16 instead by explicitly setting the "
                    "`dtype` flag in CLI, for example: --dtype=half."
                )

    @classmethod
    def insert_blocks_to_device(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from src_cache to dst_cache on GPU."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.to(dst_cache.device)

    @classmethod
    def swap_out_blocks_to_host(
        cls,
        src_cache: torch.Tensor,
        dst_cache: torch.Tensor,
        src_block_indices: torch.Tensor,
        dst_block_indices: torch.Tensor,
    ) -> None:
        """Copy blocks from GPU to host (CPU)."""
        _src_cache = src_cache[src_block_indices]
        dst_cache[dst_block_indices] = _src_cache.cpu()

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        return torch.cuda.get_device_properties(device_id).multi_processor_count

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        return True

    @classmethod
    def get_default_ir_op_priority(
        cls, vllm_config: "VllmConfig"
    ) -> "IrOpPriorityConfig":
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.config.compilation import CompilationMode, CUDAGraphMode
        from vllm.config.kernel import IrOpPriorityConfig

        # Native used by default when compiling,
        # use vllm_c kernels where available when no codegen
        # TODO(luka/TJ) use aiter, vllm_c, native by default on ROCm
        cc = vllm_config.compilation_config
        using_inductor = cc.backend == "inductor" and cc.mode != CompilationMode.NONE
        default = ["native"] if using_inductor else ["vllm_c", "native"]

        #  Aiter rms norm perform best when CUDA Graph capture is enabled.
        # TODO(Rohan138/dllehr-amd/rasmith) Change this to be an inclusive
        # check instead of exclusive check in the future.
        if (
            cc.cudagraph_mode != CUDAGraphMode.NONE
            and envs.VLLM_ROCM_USE_AITER
            and envs.VLLM_ROCM_USE_AITER_RMSNORM
            and not on_gfx90a()  # AITER not built for gfx90a, rmsnorm -> SEGV.
        ):
            rms_norm = ["aiter"] + default
        else:
            rms_norm = default

        rotary_embedding_query_only = default
        rotary_embedding = default
        if cc.uses_rope_kernel():
            rotary_embedding_query_only = [
                "vllm_c",
                *(p for p in default if p != "vllm_c"),
            ]
            rotary_embedding = rotary_embedding_query_only
            if rocm_aiter_ops.is_triton_rotary_embed_enabled():
                rotary_embedding = ["aiter", *rotary_embedding]

        return IrOpPriorityConfig.with_default(
            default,
            rms_norm=rms_norm,
            fused_add_rms_norm=rms_norm,
            gelu_and_mul_sparse=["native"],
            rotary_embedding=rotary_embedding,
            rotary_embedding_query_only=rotary_embedding_query_only,
        )

    @classmethod
    @with_amdsmi_context
    def get_all_device_numa_nodes(cls) -> list[int] | None:
        """Get NUMA nodes for all visible GPU devices."""
        try:
            handles = amdsmi_get_processor_handles()
            numa_nodes = []
            for device_id in range(cls.device_count()):
                physical_device_id = cls.device_id_to_physical_device_id(device_id)
                try:
                    numa_node = amdsmi_topo_get_numa_node_number(
                        handles[physical_device_id]
                    )
                except AmdSmiException as e:
                    logger.warning(
                        "Could not detect NUMA node for GPU %d, "
                        "disabling automatic NUMA binding: %s",
                        device_id,
                        e,
                    )
                    return None
                numa_nodes.append(numa_node)
            return numa_nodes
        except Exception as e:
            logger.warning("Failed to get NUMA nodes for GPUs: %s", e)
            return None

    @classmethod
    def get_accelerator_view_from_cpu_tensor(
        cls, cpu_tensor: torch.Tensor
    ) -> torch.Tensor:
        return torch.ops._C.get_cuda_view_from_cpu_tensor(cpu_tensor)
