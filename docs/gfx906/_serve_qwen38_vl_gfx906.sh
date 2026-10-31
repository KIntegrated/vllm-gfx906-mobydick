#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright Kevin Read <me@kevin-read.com>
#
# Qwen3.8-27B (VL) TP=2 serving recipe — 256k context, 4 sequence slots,
# vision on, speculative decode. Validated 2026-10-30 on 2x MI50 (see the
# README.md "Validated configuration" block and CHANGELOG.md same date).
#
#   _serve_qwen38_vl_gfx906.sh start [mtp3|dflash2] [port]   # default mtp3, 8000
#   _serve_qwen38_vl_gfx906.sh wait  [port]                  # /health poll
#   _serve_qwen38_vl_gfx906.sh stop                          # SIGTERM + VRAM wait
#
# Model arms:
#   mtp3    — cyankiwi/Qwen3.8-27B-AWQ-INT4 (15 MTP tensors) + MTP k=3.
#             FASTEST of the two (46-49 t/s @1k, 42.9 @8k, 38.0 @32k,
#             73.4 aggregate at B=4) and the default.
#   dflash2 — same target + syvai/Qwen3.8-27B-DFlash2-W4A16 drafter, k=7.
#             Works end to end (text, image, 4-way, 256k) but measures
#             SLOWER on this build (26.6-40.7 t/s, 56.3 aggregate at B=4)
#             and costs KV capacity (273k vs 429k tokens). Kept for
#             re-benchmarking, not as the serving default.
#
# Why util 0.82 (not 0.92): at 256k max-model-len the multimodal encoder and
# the FA prefill transients are NOT in the decoder profile. 0.92 boots
# (350k-token pool) and then dies on the first image request; 0.87 with
# bt8192 dies on an 8k text prefill. 0.82 + bt4096 is the highest util that
# survived vision + 8k/32k prompts + B=4 here — the FA backend logs the same
# verdict itself ("long-context activation demand ... exceeds free device
# memory"). Re-check that warning in the log after any flag change.
set -u
cd /local/git/vllm-gfx906-mobydick

TGT=/local/cache/huggingface/hub/models--cyankiwi--Qwen3.8-27B-AWQ-INT4/snapshots/63768c10df38c0395e12ef49edac1bd539eaeeea
DRF=/data/cache/huggingface/hub/models--syvai--Qwen3.8-27B-DFlash2-W4A16/snapshots/4d30ec736ffc6b8688dc2ae2b502d9b48bdec279
LOGDIR=/local/tmp/qwen38_vl

case "$1" in
start)
  spec="${2:-mtp3}"; port="${3:-8000}"
  mkdir -p "$LOGDIR"
  case "$spec" in
    mtp3)
      # Verify k+1=4 divides the ladder and covers max_num_seqs x (k+1) = 16.
      SPEC_ARGS=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
      CAPTURE='{"cudagraph_capture_sizes":[4,8,12,16]}' ;;
    dflash2)
      # dflash drafts are V2-only; ladder = multiples of k+1=8 up to 4x8=32.
      SPEC_ARGS=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DRF\",\"num_speculative_tokens\":7}")
      CAPTURE='{"cudagraph_capture_sizes":[8,16,24,32]}' ;;
    *) echo "unknown spec '$spec' (mtp3|dflash2)"; exit 2 ;;
  esac
  log="$LOGDIR/server_${spec}_$(date -u +%H%M%S).log"
  echo "$log" > "$LOGDIR/last_log"
  env HIP_VISIBLE_DEVICES=0,1 \
      FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
      VLLM_USE_V2_MODEL_RUNNER=1 \
      VLLM_PLUGINS=gfx906_fa,quark_online_quant \
      HF_HUB_OFFLINE=1 \
      NCCL_ALGO=Tree NCCL_PROTO=LL \
    setsid nohup .venv/bin/vllm serve "$TGT" \
      --served-model-name qwen3.8-27b \
      --trust-remote-code \
      --tensor-parallel-size 2 --dtype float16 \
      --max-model-len 262144 \
      --max-num-seqs 4 \
      --max-num-batched-tokens 4096 \
      --gpu-memory-utilization 0.82 \
      --kv-cache-dtype float16 \
      --no-enable-prefix-caching \
      --compilation-config "$CAPTURE" \
      "${SPEC_ARGS[@]}" \
      --limit-mm-per-prompt '{"image":4,"video":1}' \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
      --disable-custom-all-reduce \
      --port "$port" \
      > "$log" 2>&1 < /dev/null &
  echo "launched $spec on :$port -> $log"
  ;;
wait)
  port="${2:-8000}"
  log=$(cat "$LOGDIR/last_log" 2>/dev/null)
  for _ in $(seq 1 180); do
    code=$(curl -s -o /dev/null -w "%{http_code}" "http://localhost:$port/health" 2>/dev/null)
    [ "$code" = "200" ] && { echo "READY :$port (log $log)"; exit 0; }
    if ! pgrep -f "vllm[ ]serve" > /dev/null; then
      echo "DIED during boot:"; tail -30 "$log"; exit 1
    fi
    sleep 5
  done
  echo "TIMEOUT waiting for :$port"; tail -20 "$log"; exit 1
  ;;
stop)
  pid=$(pgrep -f "vllm[ ]serve" | head -1)
  [ -z "$pid" ] && { echo "nothing running"; exit 0; }
  kill -TERM "$pid"
  for _ in $(seq 1 120); do pgrep -f "vllm[ ]serve" > /dev/null || break; sleep 5; done
  if pgrep -f "vllm[ ]serve" > /dev/null; then
    echo "still alive after SIGTERM wait — NOT escalating (TP=2 rule)"; exit 1
  fi
  for _ in $(seq 1 60); do
    vram=$(rocm-smi --showmeminfo vram 2>/dev/null | grep "Total Used" | awk '{print $NF}' | sort -n | tail -1)
    [ -n "${vram:-}" ] && [ "$vram" -lt 100000000 ] && break
    sleep 5
  done
  echo "torn down; max VRAM now ${vram:-?} B"
  ;;
*)
  echo "usage: $0 start [mtp3|dflash2] [port] | wait [port] | stop"; exit 2 ;;
esac
