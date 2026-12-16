#pragma once

#include <torch/all.h>

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block);

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount);

torch::Tensor wvSplitK_int4_g(const at::Tensor& in_a, const at::Tensor& in_b,
                              const at::Tensor& in_scale,
                              const std::optional<at::Tensor>& in_zero_points,
                              const std::optional<at::Tensor>& in_bias,
                              const int64_t CuCount, const int64_t group_size);

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount);

void wvSplitKQ(const at::Tensor& in_a, const at::Tensor& in_b,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount);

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

void paged_attention(
    torch::Tensor& out, torch::Tensor& exp_sums, torch::Tensor& max_logits,
    torch::Tensor& tmp_out, torch::Tensor& query, torch::Tensor& key_cache,
    torch::Tensor& value_cache, int64_t num_kv_heads, double scale,
    torch::Tensor& block_tables, torch::Tensor& seq_lens,
    const std::optional<torch::Tensor>& query_start_loc, int64_t block_size,
    int64_t max_seq_len, const std::optional<torch::Tensor>& alibi_slopes,
    const std::string& kv_cache_dtype, torch::Tensor& k_scale,
    torch::Tensor& v_scale, const std::optional<torch::Tensor>& fp8_out_scale,
    const std::string& mfma_type, bool use_interleaved_v_cache);

// RDNA3.5 only: Fused Gated Delta Net prefill kernel.
// Mutates `out` and `final_state` in place.
void rdna35_gdn_chunked(torch::Tensor& q, torch::Tensor& k, torch::Tensor& v,
                        torch::Tensor& g, torch::Tensor& beta,
                        std::optional<torch::Tensor> initial_state,
                        torch::Tensor& cu_seqlens, torch::Tensor& out,
                        torch::Tensor& final_state, double scale);

// HipCustomCommunicator
// (vllm/distributed/device_communicators/hip_custom_communicator.py).
namespace hip_custom_communicator {
namespace open {
std::tuple<std::optional<int64_t>, int64_t, std::string> open(
    const std::string& group, int64_t device, int64_t max_rows,
    int64_t max_cols, int64_t simple_blocks, int64_t simple_slot_bytes,
    int64_t input_table_slots, double timeout_seconds);
}  // namespace open
namespace register_graph {
std::optional<int64_t> register_graph(int64_t state, int64_t graph);
}  // namespace register_graph
namespace release_graph {
std::optional<int64_t> release_graph(int64_t state, int64_t graph);
}  // namespace release_graph
namespace close {
std::optional<int64_t> close(int64_t state, bool alone);
}  // namespace close
namespace inspect {
std::vector<torch::Tensor> inspect(int64_t state);
}  // namespace inspect
namespace all_reduce {
std::optional<int64_t> all_reduce_simple_push(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t bytes_per_inbox_tile, int64_t waves_per_eu,
    int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_simple_pull(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t bytes_per_inbox_tile, int64_t waves_per_eu,
    int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_lamport(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block, int64_t waves_per_eu,
    int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_ll(
    int64_t state, torch::Tensor& input, torch::Tensor& output,
    const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t peers_per_group, int64_t waves_per_eu, int64_t blocks_per_grid);
}  // namespace all_reduce
namespace all_reduce_add_rms_norm {
std::optional<int64_t> all_reduce_add_rms_norm_simple_push(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& residual, torch::Tensor& weight,
    torch::Tensor& output, const std::optional<torch::Tensor>& residual_output,
    double eps, const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_add_rms_norm_simple_pull(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& residual, torch::Tensor& weight,
    torch::Tensor& output, const std::optional<torch::Tensor>& residual_output,
    double eps, const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_add_rms_norm_lamport(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& residual, torch::Tensor& weight,
    torch::Tensor& output, const std::optional<torch::Tensor>& residual_output,
    double eps, const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_add_rms_norm_ll(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& residual, torch::Tensor& weight,
    torch::Tensor& output, const std::optional<torch::Tensor>& residual_output,
    double eps, const std::string& algorithm, const std::string& quantization,
    int64_t bytes_per_thread, int64_t threads_per_block,
    int64_t peers_per_group, int64_t rows_per_shared_memory_tile,
    int64_t cols_per_shared_memory_tile, int64_t waves_per_eu,
    int64_t blocks_per_grid);
}  // namespace all_reduce_add_rms_norm
namespace all_reduce_add_attn_res_rms_norm {
std::optional<int64_t> all_reduce_add_attn_res_rms_norm_simple_push(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& prefix, torch::Tensor& blocks,
    torch::Tensor& norm_weight, torch::Tensor& qk_weight,
    const std::optional<torch::Tensor>& output_norm_weight,
    torch::Tensor& prefix_output, torch::Tensor& output,
    const std::optional<torch::Tensor>& block_output, int64_t num_blocks,
    double eps, double output_eps, const std::string& algorithm,
    const std::string& quantization, int64_t bytes_per_thread,
    int64_t threads_per_block, int64_t attn_res_blocks_per_register_tile,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_add_attn_res_rms_norm_simple_pull(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& prefix, torch::Tensor& blocks,
    torch::Tensor& norm_weight, torch::Tensor& qk_weight,
    const std::optional<torch::Tensor>& output_norm_weight,
    torch::Tensor& prefix_output, torch::Tensor& output,
    const std::optional<torch::Tensor>& block_output, int64_t num_blocks,
    double eps, double output_eps, const std::string& algorithm,
    const std::string& quantization, int64_t bytes_per_thread,
    int64_t threads_per_block, int64_t attn_res_blocks_per_register_tile,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_add_attn_res_rms_norm_lamport(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& prefix, torch::Tensor& blocks,
    torch::Tensor& norm_weight, torch::Tensor& qk_weight,
    const std::optional<torch::Tensor>& output_norm_weight,
    torch::Tensor& prefix_output, torch::Tensor& output,
    const std::optional<torch::Tensor>& block_output, int64_t num_blocks,
    double eps, double output_eps, const std::string& algorithm,
    const std::string& quantization, int64_t bytes_per_thread,
    int64_t threads_per_block, int64_t attn_res_blocks_per_register_tile,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
std::optional<int64_t> all_reduce_add_attn_res_rms_norm_ll(
    int64_t state, torch::Tensor& input,
    const std::optional<torch::Tensor>& prefix, torch::Tensor& blocks,
    torch::Tensor& norm_weight, torch::Tensor& qk_weight,
    const std::optional<torch::Tensor>& output_norm_weight,
    torch::Tensor& prefix_output, torch::Tensor& output,
    const std::optional<torch::Tensor>& block_output, int64_t num_blocks,
    double eps, double output_eps, const std::string& algorithm,
    const std::string& quantization, int64_t bytes_per_thread,
    int64_t threads_per_block, int64_t peers_per_group,
    int64_t attn_res_blocks_per_register_tile,
    int64_t rows_per_shared_memory_tile, int64_t cols_per_shared_memory_tile,
    int64_t waves_per_eu, int64_t blocks_per_grid);
}  // namespace all_reduce_add_attn_res_rms_norm
}  // namespace hip_custom_communicator
