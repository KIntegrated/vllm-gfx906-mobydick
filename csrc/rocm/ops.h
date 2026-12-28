#pragma once

#include <optional>
#include <tuple>

#include <torch/all.h>

torch::Tensor mxfp4_w4a8_gemv_rdna3(const at::Tensor& a, const at::Tensor& b_q,
                                    const at::Tensor& b_scale);

torch::Tensor gptq_gemm_rdna3(torch::Tensor a, torch::Tensor b_q_weight,
                              torch::Tensor b_qzeros, torch::Tensor b_scales,
                              bool use_v2_format);

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales, bool use_v2_format);

void moe_gptq_gemm_rdna3(torch::Tensor a, torch::Tensor c,
                         torch::Tensor b_q_weight, torch::Tensor b_scales,
                         torch::Tensor b_qzeros, torch::Tensor topk_weights,
                         torch::Tensor sorted_token_ids,
                         torch::Tensor expert_ids,
                         torch::Tensor num_tokens_post_padded, int64_t top_k,
                         int64_t block_size_m, bool mul_topk_weight,
                         int64_t output_topk);

void moe_gptq_gemm_gfx906(torch::Tensor a, torch::Tensor c,
                          torch::Tensor b_q_weight, torch::Tensor b_scales,
                          torch::Tensor b_qzeros, torch::Tensor topk_weights,
                          torch::Tensor sorted_token_ids,
                          torch::Tensor expert_ids,
                          torch::Tensor num_tokens_post_padded,
                          int64_t top_k, int64_t block_size_m,
                          bool mul_topk_weight, int64_t output_topk,
                          int64_t zero_offset);

// W4A8 MoE prefill GEMM (block_size_m=8, dynamic int8 activation quant).
// Ported from DodoidOfficial/project-906 (Apache-2.0).
void moe_gptq_gemm_w4a8_gfx906(torch::Tensor a, torch::Tensor c,
                               torch::Tensor b_q_weight,
                               torch::Tensor b_scales, torch::Tensor b_qzeros,
                               torch::Tensor topk_weights,
                               torch::Tensor sorted_token_ids,
                               torch::Tensor expert_ids,
                               torch::Tensor num_tokens_post_padded,
                               int64_t top_k, int64_t block_size_m,
                               bool mul_topk_weight, int64_t output_topk,
                               int64_t zero_offset);

// Test-only: returns the M=1 gemm dispatch-path marker set by the most recent
// moe_gptq_gemm_gfx906 call (0 = legacy <1,4> gemm1 opt-out, 1 = v2 512-thread
// gemm2, 2 = legacy <1,4> gemm2 fallback, 3 = default <1,2> gemm1) and resets
// it to 0. Needed because the M=1 kernels are atomic-accumulated and therefore
// not bit-reproducible run-to-run — output comparison cannot prove which tile
// ran (see csrc/rocm/moe_q_gemm_gfx906.cu). Returns int64_t (schema "int").
int64_t take_moe_m1_dispatch_path();

// M<=4 W16A16 dense GEMM (GEMV-family) for gfx906 spec decode (L1').
torch::Tensor dense_gemv_m4_gfx906(torch::Tensor weight, torch::Tensor x,
                                   int64_t kchunk);

// M=1..4 W16A16 dense GEMM with FP32 output for gfx906 (fp32 lm_head).
// Ported from DodoidOfficial/project-906. weight [N, K] fp16 row-major,
// x [M, K] fp16, rpt 2|4. Returns out [M, N] fp32.
torch::Tensor dense_gemv_f32_m_gfx906(torch::Tensor weight, torch::Tensor x,
                                       int64_t rpt);

// Sparse MQA decode over the Mistral5 DSA KV cache, gfx906 wave64 HIP.
// Ported from DodoidOfficial/project-906 (MIT). q [s_q, h_q, 256] fp16,
// indices [s_q, 1, topk] int32 global row indices (-1 padded), topk_length
// [s_q] int32 or none. fp8 variant: kv [seq_kv, 1, 528] uint8 fp8_ds_mla
// rows; fp16 variant: kv [seq_kv, 1, 512] fp16 [K|V] rows. Returns
// (out [s_q, h_q, 256] fp16, max_logits [s_q, h_q] fp32, lse [s_q, h_q] fp32).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_mqa_fp8_decode_gfx906(torch::Tensor q, torch::Tensor kv,
                             torch::Tensor indices, double sm_scale,
                             std::optional<torch::Tensor> topk_length,
                             std::optional<torch::Tensor> out);
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
sparse_mqa_fp16_decode_gfx906(torch::Tensor q, torch::Tensor kv,
                              torch::Tensor indices, double sm_scale,
                              std::optional<torch::Tensor> topk_length,
                              std::optional<torch::Tensor> out);

// Skinny-M (1..9 rows) fp16 GEMM out[M,N] = x[M,K] @ w[N,K].T, gfx906 wave64.
// Ported from DodoidOfficial/project-906 (MIT). Weight-stream bound at small M;
// deterministic (fixed reduction order, no atomics) so graph replay is
// bit-identical. Optional out buffer.
torch::Tensor fp16_gemm_skinny_gfx906(
    torch::Tensor x, torch::Tensor w, std::optional<torch::Tensor> out_opt);

// M=1 W8A16 int8-weight dense GEMV for gfx906 (NH-2'; see
// dense_gemv_gfx906.cu). weight [N, K] row-major pre-shifted signed int8
// (CompressedTensorsW8A16ChannelDequant convention: w = weight * scale),
// scale [N] fp16 per-channel, x [K] fp16. kchunk 512|1024|2048|4096 BYTES
// of weight per thread-slice (must divide K when split; >= K means a
// single pass). K % 16 == 0 required. Returns out [1, N] fp16.
torch::Tensor dense_gemv_i8_gfx906(torch::Tensor weight, torch::Tensor scale,
                                   torch::Tensor x, int64_t kchunk);

// M<=4 W8A16 int8-weight dense GEMM (GEMV-family) for gfx906 spec decode
// (NH-2'). Same conventions as dense_gemv_i8_gfx906; x is [M, K] with
// 1 <= M <= 4. Returns out [M, N] fp16.
torch::Tensor dense_gemv_i8_m4_gfx906(torch::Tensor weight, torch::Tensor scale,
                                      torch::Tensor x, int64_t kchunk);

// MXFP4 MoE for gfx906 (Mistral 5 / NemoChonk; see mxfp4_moe_gfx906.cu).
// Weights stay in the checkpoint's packed OCP MXFP4 layout:
//   w1 [E, N, K/2] uint8 nibbles, w1_s [E, N, K/32] uint8 E8M0, and the same for
//   w2 [E, K, N/2] / w2_s [E, K, N/32]. Activation is clamped_relu2.
// decode: W4A16 (half2 LDS LUT + v_dot2_f32_f16), no align-block/graph hostile
// steps. prefill: W4A8 grouped BM=8 with v_dot4_i32_i8.
torch::Tensor mxfp4_moe_decode_gfx906(
    torch::Tensor x, torch::Tensor w1, torch::Tensor w1_s, torch::Tensor w2,
    torch::Tensor w2_s, torch::Tensor topk_ids, torch::Tensor topk_weights,
    double clamp_scale);
torch::Tensor mxfp4_moe_prefill_w4a8_gfx906(
    torch::Tensor x, torch::Tensor w1, torch::Tensor w1_s, torch::Tensor w2,
    torch::Tensor w2_s, torch::Tensor topk_weights,
    torch::Tensor sorted_token_ids, torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_padded, int64_t top_k, int64_t block_size_m,
    double clamp_scale);

// W4A8 dense GEMV/GEMM for gfx906, small M (1..8): GPTQ-shuffled int4 weights
// [N, K/2] uint8 with fp16 group-128 scales [N, K/128], dynamically quantised
// int8 activations via v_dot4_i32_i8. Ported from DodoidOfficial/project-906
// (see w4a8_gemm_gfx906.cuh); w4a8_single_gemm_gfx906 is the single-layout
// variant (see w4a8_single_gemm_gfx906.cu).
torch::Tensor w4a8_dense_gfx906(torch::Tensor x, torch::Tensor wq,
                                torch::Tensor ws,
                                std::optional<torch::Tensor> wz_opt, int64_t gs,
                                int64_t ksplit);
torch::Tensor w4a8_single_gemm_gfx906(torch::Tensor weight_tile,
                                      torch::Tensor weight_scale,
                                      torch::Tensor x);

// M=1 W16A16 dense GEMV for gfx906 (P3-2b; see dense_gemv_gfx906.cu).
// weight [N, K] row-major fp16, x [1, K] fp16, kchunk 512|1024|2048|4096 (divides K).
// Returns out [1, N] fp16.
torch::Tensor dense_gemv_gfx906(torch::Tensor weight, torch::Tensor x,
                                int64_t kchunk);

// M=1 fused moe_align_block_size + count_and_sort for gfx906, E=256,
// topk=8, block_size=1 (C1 stage 1; see moe_align_m1_gfx906.cu).
// Buffers are the wrapper-convention sizes for this shape (8 / 8 / 1).
void moe_align_block_size_m1_gfx906(torch::Tensor topk_ids,          // [1, 8] i32
                                    int64_t num_experts,             // 256
                                    int64_t block_size,              // 1
                                    torch::Tensor sorted_token_ids,  // [8] i32
                                    torch::Tensor expert_ids,        // [8] i32
                                    torch::Tensor num_tokens_post_pad);  // [1] i32
void moe_q4_wmma_gemm_rdna3(torch::Tensor a, torch::Tensor c, torch::Tensor w,
                            torch::Tensor scales, torch::Tensor qzeros,
                            torch::Tensor topk_weights,
                            torch::Tensor sorted_token_ids,
                            torch::Tensor expert_ids,
                            torch::Tensor num_tokens_post_padded, int64_t a_div,
                            int64_t output_topk, int64_t block_size_m,
                            bool use_v2_format);

void moe_w4a8_decode_rdna3(
    at::Tensor& out, const at::Tensor& x, const at::Tensor& topk_ids,
    const at::Tensor& topk_weights, const std::optional<at::Tensor>& expert_map,
    at::Tensor& workspace, const at::Tensor& w13, const at::Tensor& w13_scale,
    const std::optional<at::Tensor>& w13_zp, const at::Tensor& w2,
    const at::Tensor& w2_scale, const std::optional<at::Tensor>& w2_zp);

// RDNA3.5 decode and prefill attention: the fields of every build (none off
// gfx1151), and a launch of one build by its index.
std::vector<int64_t> rdna_decode_configs();
std::vector<int64_t> rdna_decode_batch_configs();
void rdna_decode_attn(int64_t config, torch::Tensor& q, torch::Tensor& kv_cache,
                      torch::Tensor& block_table, torch::Tensor& out,
                      torch::Tensor& acc, torch::Tensor& m, torch::Tensor& l,
                      torch::Tensor& cnt, torch::Tensor& seq_lens, double scale,
                      const std::optional<torch::Tensor>& mm_ranges,
                      bool batched);

std::vector<int64_t> rdna_prefill_configs();
std::vector<int64_t> rdna_prefill_batch_configs();
void rdna_prefill_attn(int64_t config, torch::Tensor& q,
                       torch::Tensor& kv_cache, torch::Tensor& block_table,
                       torch::Tensor& out, torch::Tensor& partial_o,
                       torch::Tensor& partial_ml, torch::Tensor& counters,
                       torch::Tensor& seq_lens, int64_t max_seq_len,
                       double scale,
                       const std::optional<torch::Tensor>& mm_ranges,
                       const std::optional<torch::Tensor>& plan,
                       const std::optional<torch::Tensor>& query_start_loc,
                       int64_t head_group);

// RDNA3.5 only: Fused Gated Delta Net prefill kernel.
// Mutates `out` and `final_state` in place.
void rdna35_gdn_chunked(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                        torch::Tensor& g, torch::Tensor& beta,
                        std::optional<torch::Tensor> initial_state,
                        torch::Tensor& cu_seqlens, torch::Tensor& out,
                        torch::Tensor& final_state, double scale);

// Dodoid port (7e9730acd5 + 700ce1e80a): gfx906 paged MQA logits HIP kernels
// and 2048-bin radix top-k. Ported from DodoidOfficial/project-906 (Apache-2.0).
void fp8_paged_mqa_logits_gfx906_v2(
    torch::Tensor q, torch::Tensor kv_cache, torch::Tensor weights,
    torch::Tensor context_lens, torch::Tensor block_tables,
    torch::Tensor out, bool preshuffle);

void top_k_per_row_2048_gfx906(
    torch::Tensor logits, torch::Tensor row_starts, torch::Tensor row_ends,
    torch::Tensor indices, int64_t num_rows, int64_t stride0, int64_t stride1,
    int64_t topk);
