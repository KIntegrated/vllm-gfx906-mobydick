#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Copyright Kevin Read <me@kevin-read.com>
#
# gfx906 TP=2 serve helper for bench sessions (long-context sweeps etc.).
# Runs from /local/git/vllm-gfx906-mobydick; logs to /local/tmp (persists
# across reboots).
#
#   _serve_tp2_gfx906.sh start <tag> <snap> <served-name> <max-len> <tool> <reason>
#   _serve_tp2_gfx906.sh wait <tag>                 # /health poll, ~25 min
#   _serve_tp2_gfx906.sh client <tag> <served-name> [prompt-file] [reps] [max-tokens]
#   _serve_tp2_gfx906.sh stop <tag>                 # SIGTERM + VRAM release
#
# Measure with `client`, never with a hand-rolled SSE reader. One streaming
# delta is one engine STEP, not one token: under spec decode it carries the
# k accepted tokens concatenated, so a delta counter undercounts t/s by exactly
# the acceptance length (measured TP=2 dense-27B MTP k=3: 20.8 "t/s" counted
# from deltas vs 61.96 tok/s from usage.completion_tokens - a 2.9x error that
# looked like a merge regression). `_bench_chat_serve.py` takes the count from
# `usage.completion_tokens`.
#
# Flags (the 2026-08-29 long-context recipe): TP=2, float16,
# max-num-seqs 4, max-num-batched-tokens 4096, trimmed capture [1,2,3,4],
# prefix caching OFF, generation-config auto. KV budget via KVBYTES
# (default 6 GiB; Qwen3.8-27B at 256k max-len needs >= 8.09 GiB — use
# 10737418240). No speculative config: prefill/TTFT benchmarks do not
# need it (spec only shapes decode).
#
# EXTRA_SERVE_ENV: optional space-separated VAR=val pairs prepended to the
# server env (e.g. EXTRA_SERVE_ENV="GFX906_FA_LEGACY=0" for FA A/B bakes).
set -u
cd /local/git/vllm-gfx906-mobydick

case "$1" in
start)
  tag="$2"; snap="$3"; name="$4"; maxlen="$5"; tool="$6"; reason="$7"
  # 0.35.0: Model Runner V1 is removed upstream (#63373) and upstream now
  # *hard-fails* when VLLM_USE_V2_MODEL_RUNNER is set to anything but "1"
  # (platforms/interface.py validate_environ), so the 0.29-era V1 pin is gone.
  env HIP_VISIBLE_DEVICES=0,1 FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE \
      HF_HUB_OFFLINE=1 ${EXTRA_SERVE_ENV:-} \
    setsid nohup .venv/bin/vllm serve "$snap" \
      --served-model-name "$name" \
      --tensor-parallel-size 2 --dtype float16 \
      --max-model-len "$maxlen" --max-num-seqs 4 \
      --max-num-batched-tokens 4096 \
      --kv-cache-memory-bytes "${KVBYTES:-6442450944}" \
      --compilation-config '{"cudagraph_capture_sizes":[1,2,3,4]}' \
      --no-enable-prefix-caching \
      --enable-auto-tool-choice --tool-call-parser "$tool" \
      --reasoning-parser "$reason" \
      --generation-config auto \
      > "/local/tmp/lcbench_${tag}_server.log" 2>&1 < /dev/null &
  echo "launched $tag (pid $!) -> /local/tmp/lcbench_${tag}_server.log"
  ;;
client)
  tag="$2"; name="$3"; prompt="${4:-/local/tmp/ab_prompt.txt}"
  reps="${5:-2}"; maxtok="${6:-256}"
  exec .venv/bin/python docs/gfx906/_bench_chat_serve.py \
    --url http://127.0.0.1:8000 --model "$name" --prompt-file "$prompt" \
    --reps "$reps" --max-tokens "$maxtok" --tag "$tag"
  ;;
wait)
  tag="$2"
  for i in $(seq 1 300); do
    code=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health 2>/dev/null)
    if [ "$code" = "200" ]; then echo "$tag READY after ~$((i*5))s"; exit 0; fi
    if ! pgrep -f "vllm serve" > /dev/null; then
      echo "$tag DIED during boot:"; tail -25 "/local/tmp/lcbench_${tag}_server.log"; exit 1
    fi
    sleep 5
  done
  echo "$tag TIMEOUT waiting for /health"; tail -25 "/local/tmp/lcbench_${tag}_server.log"; exit 1
  ;;
stop)
  tag="$2"
  pkill -TERM -f "vllm serve" 2>/dev/null
  for i in $(seq 1 120); do
    pgrep -f "vllm serve" > /dev/null || break
    sleep 5
  done
  if pgrep -f "vllm serve" > /dev/null; then
    echo "$tag: still alive after 10 min SIGTERM wait — NOT escalating (TP=2 rule)"; exit 1
  fi
  for i in $(seq 1 60); do
    vram=$(rocm-smi --showmeminfo vram 2>/dev/null | grep "Total Used" | awk '{print $NF}' | sort -n | tail -1)
    [ -n "$vram" ] && [ "$vram" -lt 100000000 ] && break
    sleep 5
  done
  echo "$tag torn down; max VRAM used now: ${vram:-?} B"
  rocm-smi --showuse --showmeminfo vram 2>/dev/null | grep -E "GPU use|Total Used"
  ;;
esac
