#include "core/registration.h"
#include "rocm/ops.h"

// Note on op signatures:
// The X_meta signatures are for the meta functions corresponding to op X.
// They must be kept in sync with the signature for X. Generally, only
// functions that return Tensors require a meta function.
//
// See the following links for detailed docs on op registration and function
// schemas.
// https://docs.google.com/document/d/1_W62p8WJOQQUzPsJYa7s701JXt0qf2OfLub2sbkHOaU/edit#heading=h.ptttacy8y1u9
// https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md#annotations

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, rocm_ops) {
  // vLLM custom ops for rocm

// The skinny GEMM sources (LLMM1/wvSplitK/wvSplitKrc/wvSplitKQ,
// csrc/rocm/skinny_gemms*.cu) are excluded on gfx1250 (gfx9/gfx11 ISA,
// unsupported there); skip these registrations to avoid undefined symbols. vLLM
// uses default/Triton GEMM for these ops on gfx1250.
#ifndef VLLM_SKIP_SKINNY_GEMMS
  // Custom gemm op for matrix-vector multiplication
  rocm_ops.def(
      "LLMM1(Tensor in_a, Tensor in_b, int rows_per_block) -> "
      "Tensor");
  rocm_ops.impl("LLMM1", torch::kCUDA, &LLMM1);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitK(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitK", torch::kCUDA, &wvSplitK);

  // W4A16 grouped skinny GEMM: packed int4 weights, per-group scales,
  // optional zero points [M/8, K/group_size] int32 for asymmetric
  // quantization
  rocm_ops.def(
      "wvSplitK_int4_g(Tensor in_a, Tensor in_b, Tensor in_scale, "
      "Tensor? in_zero_points, Tensor? in_bias, int CuCount, "
      "int group_size) -> Tensor");
  rocm_ops.impl("wvSplitK_int4_g", torch::kCUDA, &wvSplitK_int4_g);

  // Custom gemm op for skinny matrix-matrix multiplication
  rocm_ops.def(
      "wvSplitKrc(Tensor in_a, Tensor in_b, Tensor? in_bias, int CuCount) -> "
      "Tensor");
  rocm_ops.impl("wvSplitKrc", torch::kCUDA, &wvSplitKrc);

  // wvSplitK for fp8
  rocm_ops.def(
      "wvSplitKQ(Tensor in_a, Tensor in_b, Tensor? in_bias, Tensor! out_c, "
      "Tensor scale_a, "
      "          Tensor scale_b, int CuCount) -> ()");
  rocm_ops.impl("wvSplitKQ", torch::kCUDA, &wvSplitKQ);
#endif  // VLLM_SKIP_SKINNY_GEMMS

#ifdef VLLM_ROCM_GFX1100
  // MXFP4 weights x int8 activations GEMV for RDNA3/RDNA3.5 (gfx11) decode,
  // 1 <= M <= 8. Weights [N, K/2] uint8 E2M1, scales [N, K/32] uint8 E8M0.
  rocm_ops.def(
      "mxfp4_w4a8_gemv_rdna3(Tensor a, Tensor b_q, Tensor b_scale) -> Tensor");
  rocm_ops.impl("mxfp4_w4a8_gemv_rdna3", torch::kCUDA, &mxfp4_w4a8_gemv_rdna3);

  // W4A16 GPTQ kernels for AMD RDNA3 (gfx1100).
  rocm_ops.def(
      "gptq_gemm_rdna3(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3", torch::kCUDA, &gptq_gemm_rdna3);

  rocm_ops.def(
      "gptq_gemm_rdna3_wmma(Tensor a, Tensor b_q_weight, Tensor b_qzeros, "
      "Tensor b_scales, bool use_v2_format) -> Tensor");
  rocm_ops.impl("gptq_gemm_rdna3_wmma", torch::kCUDA, &gptq_gemm_rdna3_wmma);

  rocm_ops.def(
      "moe_gptq_gemm_rdna3(Tensor a, Tensor! c, Tensor b_q_weight, "
      "Tensor b_scales, Tensor b_qzeros, Tensor topk_weights, "
      "Tensor sorted_token_ids, Tensor expert_ids, "
      "Tensor num_tokens_post_padded, "
      "int top_k, int block_size_m, bool mul_topk_weight, "
      "int output_topk) -> ()");
  rocm_ops.impl("moe_gptq_gemm_rdna3", torch::kCUDA, &moe_gptq_gemm_rdna3);
#endif

#ifdef VLLM_ROCM_RDNA_ATTN
  // RDNA3.5 decode attention (gfx1151).
  rocm_ops.def("rdna_decode_configs() -> int[]", &rdna_decode_configs);
  rocm_ops.def("rdna_decode_batch_configs() -> int[]",
               &rdna_decode_batch_configs);
  rocm_ops.def(
      "rdna_decode_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! acc, Tensor! m, Tensor! l, "
      "Tensor! cnt, Tensor seq_lens, float scale, Tensor? mm_ranges=None, "
      "bool batched=False) -> ()");
  rocm_ops.impl("rdna_decode_attn", torch::kCUDA, &rdna_decode_attn);
  // RDNA3.5 prefill attention (gfx1151).
  rocm_ops.def("rdna_prefill_configs() -> int[]", &rdna_prefill_configs);
  rocm_ops.def("rdna_prefill_batch_configs() -> int[]",
               &rdna_prefill_batch_configs);
  rocm_ops.def(
      "rdna_prefill_attn(int config, Tensor q, Tensor kv_cache, "
      "Tensor block_table, Tensor! out, Tensor! partial_o, "
      "Tensor! partial_ml, Tensor! counters, Tensor seq_lens, "
      "int max_seq_len, float scale, Tensor? mm_ranges=None, "
      "Tensor? plan=None, Tensor? query_start_loc=None, int head_group=0) -> "
      "()");
  rocm_ops.impl("rdna_prefill_attn", torch::kCUDA, &rdna_prefill_attn);
#endif

  // Custom attention op
  // Compute the attention between an input query and the cached
  // keys/values using PagedAttention.
  rocm_ops.def(
      "paged_attention(Tensor! out, Tensor exp_sums,"
      "                Tensor max_logits, Tensor tmp_out,"
      "                Tensor query, Tensor key_cache,"
      "                Tensor value_cache, int num_kv_heads,"
      "                float scale, Tensor block_tables,"
      "                Tensor seq_lens,"
      "                Tensor? query_start_loc,"
      "                int block_size,"
      "                int max_seq_len,"
      "                Tensor? alibi_slopes,"
      "                str kv_cache_dtype,"
      "                Tensor k_scale, Tensor v_scale,"
      "                Tensor? fp8_out_scale,"
      "                str mfma_type,"
      "                bool use_interleaved_v_cache=False) -> ()");
  rocm_ops.impl("paged_attention", torch::kCUDA, &paged_attention);

#ifdef VLLM_ROCM_GFX115X
  rocm_ops.def(
      "rdna35_gdn_chunked(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, "
      "Tensor? initial_state, Tensor cu_seqlens, Tensor! out, "
      "Tensor! final_state, float scale) -> ()");
  rocm_ops.impl("rdna35_gdn_chunked", torch::kCUDA, &rdna35_gdn_chunked);
#endif

#ifndef VLLM_SKIP_HIP_CUSTOM_COMMUNICATOR
  rocm_ops.def(
      "hip_custom_communicator_open(str group, int device, int max_rows, int "
      "max_cols, int simple_blocks, int simple_slot_bytes, int "
      "input_table_slots, "
      "float timeout_seconds) -> (int?, int, str)",
      &hip_custom_communicator::open::open);
  rocm_ops.def(
      "hip_custom_communicator_register_graph(int state, int graph) -> int?",
      &hip_custom_communicator::register_graph::register_graph);
  rocm_ops.def(
      "hip_custom_communicator_release_graph(int state, int graph) -> int?",
      &hip_custom_communicator::release_graph::release_graph);
  rocm_ops.def("hip_custom_communicator_close(int state, bool alone) -> int?",
               &hip_custom_communicator::close::close);
  rocm_ops.def("hip_custom_communicator_inspect(int state) -> Tensor[]",
               &hip_custom_communicator::inspect::inspect);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_simple_push(int state, Tensor input, "
      "Tensor! output, str algorithm, str quantization, int bytes_per_thread, "
      "int threads_per_block, int bytes_per_inbox_tile, int waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_simple_push", torch::kCUDA,
                &hip_custom_communicator::all_reduce::all_reduce_simple_push);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_simple_pull(int state, Tensor input, "
      "Tensor! output, str algorithm, str quantization, int bytes_per_thread, "
      "int threads_per_block, int bytes_per_inbox_tile, int waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_simple_pull", torch::kCUDA,
                &hip_custom_communicator::all_reduce::all_reduce_simple_pull);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_lamport(int state, Tensor input, "
      "Tensor! output, str algorithm, str quantization, int bytes_per_thread, "
      "int threads_per_block, "
      "int waves_per_eu, int blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_lamport", torch::kCUDA,
                &hip_custom_communicator::all_reduce::all_reduce_lamport);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_ll(int state, Tensor input, Tensor! "
      "output, str algorithm, str quantization, int bytes_per_thread, int "
      "threads_per_block, int peers_per_group, int waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_ll", torch::kCUDA,
                &hip_custom_communicator::all_reduce::all_reduce_ll);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_rms_norm_simple_push(int state,"
      " Tensor input, Tensor? residual, Tensor weight, Tensor! output,"
      " Tensor!? residual_output, float eps, str algorithm, str quantization,"
      " int bytes_per_thread, int threads_per_block,"
      " int rows_per_shared_memory_tile, "
      "int cols_per_shared_memory_tile, int waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_add_rms_norm_simple_push",
                torch::kCUDA,
                &hip_custom_communicator::all_reduce_add_rms_norm::
                    all_reduce_add_rms_norm_simple_push);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_rms_norm_simple_pull(int state,"
      " Tensor input, Tensor? residual, Tensor weight, Tensor! output,"
      " Tensor!? residual_output, float eps, str algorithm, str quantization,"
      " int bytes_per_thread, int threads_per_block, int "
      "rows_per_shared_memory_tile, int "
      "cols_per_shared_memory_tile,"
      " int waves_per_eu, int blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_add_rms_norm_simple_pull",
                torch::kCUDA,
                &hip_custom_communicator::all_reduce_add_rms_norm::
                    all_reduce_add_rms_norm_simple_pull);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_simple_push("
      "int "
      "state, Tensor input, Tensor? prefix, Tensor blocks, Tensor norm_weight,"
      " Tensor qk_weight, Tensor? output_norm_weight, Tensor! prefix_output,"
      " Tensor! output, Tensor!? block_output, int num_blocks, float eps,"
      " float output_eps, str algorithm, str quantization,"
      " int bytes_per_thread, int threads_per_block, int"
      " attn_res_blocks_per_register_tile, int rows_per_shared_memory_tile, "
      "int cols_per_shared_memory_tile, "
      "int waves_per_eu,"
      " int blocks_per_grid) -> int?");
  rocm_ops.impl(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_simple_push",
      torch::kCUDA,
      &hip_custom_communicator::all_reduce_add_attn_res_rms_norm::
          all_reduce_add_attn_res_rms_norm_simple_push);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_simple_pull("
      "int "
      "state, Tensor input, Tensor? prefix, Tensor blocks, Tensor norm_weight,"
      " Tensor qk_weight, Tensor? output_norm_weight, Tensor! prefix_output,"
      " Tensor! output, Tensor!? block_output, int num_blocks, float eps,"
      " float output_eps, str algorithm, str quantization,"
      " int bytes_per_thread, int threads_per_block, int"
      " attn_res_blocks_per_register_tile, int rows_per_shared_memory_tile, "
      "int cols_per_shared_memory_tile, "
      "int waves_per_eu,"
      " int blocks_per_grid) -> int?");
  rocm_ops.impl(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_simple_pull",
      torch::kCUDA,
      &hip_custom_communicator::all_reduce_add_attn_res_rms_norm::
          all_reduce_add_attn_res_rms_norm_simple_pull);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_rms_norm_lamport(int state,"
      " Tensor input, Tensor? residual, Tensor weight, Tensor! output,"
      " Tensor!? residual_output, float eps, str algorithm, str quantization,"
      " int bytes_per_thread, int threads_per_block, int "
      "rows_per_shared_memory_tile, int "
      "cols_per_shared_memory_tile, int "
      "waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_add_rms_norm_lamport",
                torch::kCUDA,
                &hip_custom_communicator::all_reduce_add_rms_norm::
                    all_reduce_add_rms_norm_lamport);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_rms_norm_ll(int state,"
      " Tensor input, Tensor? residual, Tensor weight, Tensor! output,"
      " Tensor!? residual_output, float eps, str algorithm, str quantization,"
      " int bytes_per_thread, int threads_per_block, int peers_per_group,"
      " int rows_per_shared_memory_tile, "
      "int cols_per_shared_memory_tile, int waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_add_rms_norm_ll",
                torch::kCUDA,
                &hip_custom_communicator::all_reduce_add_rms_norm::
                    all_reduce_add_rms_norm_ll);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_lamport("
      "int state, Tensor input, Tensor? prefix, Tensor blocks,"
      " Tensor norm_weight, Tensor qk_weight, Tensor? output_norm_weight,"
      " Tensor! prefix_output, Tensor! output, Tensor!? block_output,"
      " int num_blocks, float eps, float output_eps, str algorithm,"
      " str quantization, int bytes_per_thread, int threads_per_block, int "
      "attn_res_blocks_per_register_tile,"
      " int rows_per_shared_memory_tile, "
      "int cols_per_shared_memory_tile, int waves_per_eu, int "
      "blocks_per_grid) -> int?");
  rocm_ops.impl(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_lamport",
      torch::kCUDA,
      &hip_custom_communicator::all_reduce_add_attn_res_rms_norm::
          all_reduce_add_attn_res_rms_norm_lamport);
  rocm_ops.def(
      "hip_custom_communicator_all_reduce_add_attn_res_rms_norm_ll("
      "int state, Tensor input, Tensor? prefix, Tensor blocks,"
      " Tensor norm_weight, Tensor qk_weight, Tensor? output_norm_weight,"
      " Tensor! prefix_output, Tensor! output, Tensor!? block_output,"
      " int num_blocks, float eps, float output_eps, str algorithm,"
      " str quantization, int bytes_per_thread, int threads_per_block,"
      " int peers_per_group, int attn_res_blocks_per_register_tile, int "
      "rows_per_shared_memory_tile, int "
      "cols_per_shared_memory_tile, "
      "int "
      "waves_per_eu,"
      " int blocks_per_grid) -> int?");
  rocm_ops.impl("hip_custom_communicator_all_reduce_add_attn_res_rms_norm_ll",
                torch::kCUDA,
                &hip_custom_communicator::all_reduce_add_attn_res_rms_norm::
                    all_reduce_add_attn_res_rms_norm_ll);
#endif  // VLLM_SKIP_HIP_CUSTOM_COMMUNICATOR
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
