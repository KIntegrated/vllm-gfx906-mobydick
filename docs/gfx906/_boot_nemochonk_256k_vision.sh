#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# NemoChonk-95B long-context multimodal serving boot (2026-12-23):
#   - context 256k (--max-model-len 262144; model trains to 1M, no yarn needed)
#   - vision ON: automatic -- with --config-format mistral the architecture
#     resolves to the Pixtral multimodal wrapper (Mistral5ForConditionalGeneration);
#     production boots already load vision_encoder/patch_merger/vision_language_adapter
#     weights and reserve encoder-cache space for one image item (see the
#     "Raising encoder_cache_size" line in any boot log). Image requests work
#     out of the box; raise --limit-mm-per-prompt if more images per request
#     are needed.
#   - 8 parallel requests (MAX_SEQS env override; fall back to MAX_SEQS=4 if
#     the boot log shows VRAM pressure -- all 4x32 GiB are needed for weights
#     + 8x256k fp8 KV, which the engine sizes at boot)
#   - mixed prefill/decode window scheduling ON (VLLM_GFX906_MIXED_WINDOWS=1,
#     ported from dodoid D906-5): alternates prefill/decode windows by time
#     budget so decodes do not starve behind 256k prefills. Knobs (defaults
#     from vllm/v1/core/sched/scheduler.py): MIXED_PREFILL_MS=1000,
#     MIXED_DECODE_MS=1000, MIXED_WAIT_PRIORITY_MS=50 (a waiting request cuts
#     a decode window short after this), plus cost-model coefficients
#     MIXED_PREFILL_A/B and MIXED_DECODE_STEP_MS. PP_PHASE_PACK=2 is set per
#     spec but is INERT at PP=1 (guarded by pipeline_parallel_size > 1).
#   - OpenAI-style tool calls ON (--enable-auto-tool-choice
#     --tool-call-parser mistral, added 2026-12-23): without a parser the
#     model's [TOOL_CALLS]name[ARGS]{...} output comes back as raw text in
#     content with tool_calls=null; the mistral parser converts it into
#     OpenAI message.tool_calls. Verified with a get_weather probe
#     (before: content=[TOOL_CALLS]…, tool_calls=null).
#   - Reasoning extraction ON (--reasoning-parser mistral, added 2026-12-24):
#     without it the model's [THINK]…[/THINK] block (tekken special tokens
#     34/35) stays in message.content as literal text and reasoning_content
#     is empty; the mistral reasoning parser (same ParserEngine as the tool
#     parser, auto-detects the special-token encoding from the vocab) moves
#     the block into message.reasoning_content. adjust_request is guarded by
#     request._grammar_from_parser, so the two parsers do not double-inject
#     the lark grammar. Verified with text/tool/image probes (v17 boot).
#   - Prefix caching ON (--enable-prefix-caching, flipped 2026-12-24 per
#     Kevin): the flag was inherited OFF from the ablation boot recipe
#     (measurement hygiene), never justified for production. Multi-round
#     agent traffic re-sends the full conversation each turn; with caching
#     ON only the new suffix prefills. Safe for this model because the DSA
#     indexer K-cache lives in the same unified KV blocks (MLAAttentionSpec
#     packed hybrid layout, amd/indexer.py), so cached prefixes reuse
#     indexer state too. Verified v18: needle 3/3 under cache reuse,
#     repeat-prefix TTFT 57.4s -> 1.8s (32x), decode unchanged
#     (see DEVLOG-mistral5-nemochonk.md follow-up 5). Note: response
#     usage exposes no cached_tokens field on this API line; cache hits
#     are evidenced by TTFT deltas.
#
# Usage: _boot_nemochonk_256k_vision.sh [log] [extra vllm args...]
#        MAX_SEQS=4 _boot_nemochonk_256k_vision.sh   # VRAM fallback
#
# Run from the merged version branch (gfx906/v0.36.0). Anti-wedge env and
# ablation cache hygiene identical to _boot_nemochonk_tp4.sh.

LOG=${1:-/local/tmp/boot_nemochonk_256k.log}
shift
MAX_SEQS=${MAX_SEQS:-8}
cd "$(dirname "$0")/../.." || exit 9

# pre-boot hygiene (same discipline as _boot_nemochonk_tp4.sh)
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

# mixed prefill/decode window scheduling (D906-5); ms knobs overridable
export VLLM_GFX906_MIXED_WINDOWS=1
export VLLM_GFX906_MIXED_PREFILL_MS=${VLLM_GFX906_MIXED_PREFILL_MS:-1000}
export VLLM_GFX906_MIXED_DECODE_MS=${VLLM_GFX906_MIXED_DECODE_MS:-1000}
export VLLM_GFX906_MIXED_WAIT_PRIORITY_MS=${VLLM_GFX906_MIXED_WAIT_PRIORITY_MS:-50}
export VLLM_GFX906_PP_PHASE_PACK=${VLLM_GFX906_PP_PHASE_PACK:-2}  # inert at PP=1

# Dense prefill indexer scoring: tiled Triton kernel (ported from dodoid,
# 2026-12-24) instead of the pure-torch reference fallback, which materializes
# [H, M, N] fp32 with padded heads and slices into hundreds of launches at
# long context. Measured: 34k-prompt TTFT 53.5s -> 38.9s (-27%), QA 4/4,
# needle 3/3. Numerics: fp32 accumulation (more accurate than the bf16
# einsum it replaces) can flip near-tie top-k selections (~3% of positions
# offline) — revert by removing this line if that is ever unwanted.
export VLLM_GFX906_MQA_LOGITS_TILED=1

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
  --max-model-len 262144 --max-num-seqs "$MAX_SEQS" --max-num-batched-tokens 2048 \
  --gpu-memory-utilization 0.90 \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE","cudagraph_capture_sizes":[4,8,16]}' \
  --speculative-config '{"method":"mistral5_mtp","num_speculative_tokens":1,"use_local_argmax_reduction":true}' \
  --enable-auto-tool-choice --tool-call-parser mistral \
  --reasoning-parser mistral \
  --enable-prefix-caching \
  --port 8320 \
  "$@" \
  > "$LOG" 2>&1

echo "=== boot rc=$? $(date -u) ===" >> "$LOG"
