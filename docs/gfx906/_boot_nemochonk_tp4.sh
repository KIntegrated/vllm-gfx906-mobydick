#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Boot the NemoChonk-95B production config (TP=4, MTP k=1, fp32 lm_head) with
# the gfx906 anti-wedge env and the ablation cache-hygiene discipline.
#
# Usage: _boot_nemochonk_tp4.sh [log] [extra vllm args...]
#        VLLM_GFX906_ABLATE=ar,moe_experts _boot_nemochonk_tp4.sh arm.log
#
# Cache hygiene (finding: a torch-compile cache hit replays the production
# graph and seam Python never runs -- cache-inert arms measured with the
# banner ACTIVE but span == baseline):
#   - any boot with VLLM_GFX906_ABLATE set clears the compile cache and
#     touches the marker, so its graphs are known-ablated;
#   - a production boot that finds the marker clears the cache again, so it
#     can never replay ablated graphs.
# Never hand-edit this discipline away; an arm measured on a warm cache is
# worse than no measurement.
#
# Anti-wedge env (README): NCCL_P2P_DISABLE=1 + GPU_PINNED_MIN_XFER_SIZE.
# Clocks: sample `rocm-smi --showclocks` during every bench, and pin with
# `sudo docs/gfx906/gfx906_perf.sh on` for arm sessions that compare
# against production (light-load ablated boots downclock -- see
# dvfs-mi50.md and the mi50-serving-benchmarking skill §8).

LOG=${1:-/local/tmp/boot_nemochonk.log}
shift
cd "$(dirname "$0")/../.." || exit 9

# pre-boot hygiene
rm -f /dev/shm/psm_* 2>/dev/null
if [ -n "$VLLM_GFX906_ABLATE" ]; then
  rm -rf ~/.cache/vllm/torch_compile_cache
  touch /local/tmp/ABLATION_CACHE_DIRTY
elif [ -f /local/tmp/ABLATION_CACHE_DIRTY ]; then
  rm -rf ~/.cache/vllm/torch_compile_cache
  rm -f /local/tmp/ABLATION_CACHE_DIRTY
fi
pkill -9 -f "VLLM::[E]ngineCore" 2>/dev/null
pkill -9 -f "VLLM::[W]orker" 2>/dev/null
sleep 2
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null

export HIP_VISIBLE_DEVICES=0,1,2,3
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export HF_HUB_OFFLINE=1
export TRITON_CACHE_DIR=/local/tmp/triton_cache
export GPU_PINNED_MIN_XFER_SIZE=4194304
export NCCL_P2P_DISABLE=1

# inspector tools (step timer + host timer; span= is the device metric)
export VLLM_GFX906_HOST_TIMER=1
export VLLM_GFX906_HOST_TIMER_EVERY=50
export VLLM_GFX906_STEP_TIMER=1
export VLLM_GFX906_STEP_TIMER_EVERY=20

.venv/bin/vllm serve /biglocal/models/NemoChonk-Nano-95B-A7B-Preview \
  --served-model-name nemochonk \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --tensor-parallel-size 4 --dtype float16 \
  --hf-overrides '{"head_dtype": "float32"}' \
  --max-model-len 8192 --max-num-seqs 4 --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,16]}' \
  --speculative-config '{"method":"mistral5_mtp","num_speculative_tokens":1,"use_local_argmax_reduction":true}' \
  --no-enable-prefix-caching \
  --port 8320 \
  "$@" \
  > "$LOG" 2>&1

echo "=== boot rc=$? $(date -u) ===" >> "$LOG"
