# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Dry-run probe for the gfx906_fa_packed=auto capacity prediction (issue #81,
# 2026-12-23): reproduces what RocmPlatform._gfx906_packed_auto_geometry
# computes for the NemoChonk 256k boot config, in-process, without a boot.
# Prints both arms' geometry, the gain components, and the KV group layout so
# the boot-log line "predicted KV capacity +0.0 % (block X -> Y)" can be
# interpreted (measured zero gain vs the no-unified-page sentinel).
#
# Run: .venv/bin/python docs/gfx906/_packed_geom_probe.py

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms.rocm import RocmPlatform

args = EngineArgs(
    model="/biglocal/models/NemoChonk-Nano-95B-A7B-Preview",
    tokenizer_mode="mistral",
    config_format="mistral",
    load_format="mistral",
    tensor_parallel_size=4,
    dtype="float16",
    hf_overrides={"head_dtype": "float32"},
    max_model_len=262144,
    max_num_seqs=8,
    max_num_batched_tokens=2048,
    gpu_memory_utilization=0.90,
    speculative_config={
        "method": "mistral5_mtp",
        "num_speculative_tokens": 1,
        "use_local_argmax_reduction": True,
    },
    enable_prefix_caching=False,
    gfx906_fa_packed="auto",
)
cfg = args.create_engine_config()
cc = cfg.cache_config
print("max_model_len:", cfg.model_config.max_model_len)
print("is_hybrid:", cfg.model_config.is_hybrid)
print("block_size at entry:", cc.block_size)
print("mamba_page_size_padded at entry:", getattr(cc, "mamba_page_size_padded", "n/a"))

off = RocmPlatform._gfx906_packed_auto_geometry(cfg, "off")
on = RocmPlatform._gfx906_packed_auto_geometry(cfg, "on")
print("off geometry (block_size, mamba_page_padded):", off)
print("on  geometry (block_size, mamba_page_padded):", on)

gain = RocmPlatform._gfx906_packed_capacity_gain(
    off, on, cfg.model_config.max_model_len
)
print("predicted gain:", gain)
if off[1] and on[1]:
    mml = cfg.model_config.max_model_len
    off_req = -(-mml // off[0])
    on_req = -(-mml // on[0])
    print(f"blocks/req: off={off_req} on={on_req}")
    print(f"page bytes: off={off[1]} on={on[1]}")
    print(
        f"gain components: (off_page*off_req)={off[1] * off_req} "
        f"(on_page*on_req)={on[1] * on_req}"
    )
else:
    print(
        "NOTE: a None page size means the gain function returned its 0.0 "
        "sentinel ('nothing can be predicted'), not a measured zero gain."
    )
