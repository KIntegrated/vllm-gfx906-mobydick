# Gemma-4 vision (VL) on the MoE checkpoint — validated on one MI50

> `gfx906/v0.32.1` · model `cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit`
> (`Gemma4ForConditionalGeneration`) · 2026-10-31 · roadmap `P5` (vision leg)

**VERDICT:** `SHIPPED`

**GATE:** serving over HTTP (`vllm serve`, TP=1, `HIP_VISIBLE_DEVICES=0`,
`--dtype float16`, `--gpu-memory-utilization 0.90`, `--max-model-len 8192`,
`--max-num-seqs 4`, graphs `[1,2,4]`, `--limit-mm-per-prompt '{"image": 2}'`)
with the model's own chat template; image prompts compared against a text-only
control and against a shapes-free control image.

---

## HYPOTHESIS

The 26B-A4B checkpoint was onboarded text-only (`DEVLOG-gemma4-onboarding.md`:
"the vision tower loads and warms up — text-only serving unaffected"), so
image prompts were never exercised on gfx906. If the vision path works, an
image description must name the drawn content exactly, and a control image
must yield a negative answer.

## What was done

- Served the local snapshot (no re-download) with MM enabled (2 images/prompt).
- Deterministic PIL test images (`/local/tmp/gemma4_vision_test.png`: red
  triangle, blue circle, green square, the number "42";
  `/local/tmp/gemma4_vision_control.png`: only the text "NO SHAPES HERE").
- Three requests at `temperature=0` through the chat template: text-only
  control, test image, control image (`/local/tmp/vision_client.py`,
  log `/local/tmp/serve_gemma4_vision.log`).

## Evidence — FOR

| request | prompt_tokens | wall | answer |
|---|---|---|---|
| text-only ("capital of France, one word") | 25 | 1.6 s | `Paris` |
| test image (+263 tokens over text control ⇒ image soft tokens present) | 288 | 2.1 s | `A red triangle, a blue circle, a green rectangle, and the number 42.` |
| control image | 288 | 1.1 s | `There are no shapes or numbers in this image.` |

- Numerals, colour and shape identity all correct; the control image is
  correctly rejected (no hallucinated shapes).
- Engine state: weights 17.37 GiB, KV pool 46,596 tokens (5.69× an 8,192-token
  request), KV groups `(16,16,16,16,16,32)`, `LBNHC` layout, init 229 s
  (109 s compilation). Attention backend: `TRITON_ATTN` (forced — see below).

## Evidence — AGAINST / caveats

- **The vision tower stays bf16.** The load log warns once per tensor:
  `Attempted to load weight vision_tower.… with dtype torch.float16 into
  parameter with dtype torch.bfloat16` — i.e. the unquantized vision tower
  params are bf16 while the text stack is fp16. gfx906 has no native bf16, so
  the encoder runs on upcast emulation. It is correct and cheap at 280
  soft tokens/image (one shot), but this is a latent latency item for many
  images/video frames, and a candidate for forcing fp16 on the tower.
- **`TRITON_ATTN` is forced for the whole model** (`Gemma4Config.
  verify_and_update_config`: heterogeneous head dims + no FA4), so this
  validation says nothing about the custom FA on the image path — the mm-prefix
  gap is tracked in issue #73 and the backend recon in
  `DEVLOG-gemma4-attn-backends.md`.
- No image-prompt quality comparison against another backend exists yet; this
  log is the baseline that the #73 gates will assert against.

## VERDICT: SHIPPED — image prompts work end-to-end on one MI50 (correct
content, control negative, 2.1 s for a 20-token answer); text-only serving is
unaffected.
