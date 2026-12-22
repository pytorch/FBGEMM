/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "common.h"
#include "fbgemm_gpu/split_embeddings_cache/raw_embedding_streamer.h"

namespace {

TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
#ifdef HAS_IMPL_ABSTRACT_PYSTUB
  m.impl_abstract_pystub(
      "fbgemm_gpu.sparse_ops",
      "//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_py");
#endif
  m.def(
      "linearize_cache_indices(Tensor cache_hash_size_cumsum, Tensor indices, Tensor offsets, Tensor? B_offsets=None, int max_B=-1, int indices_base_offset=0) -> Tensor");
  m.def(
      "linearize_cache_indices_from_row_idx(Tensor cache_hash_size_cumsum, Tensor update_table_indices, Tensor update_row_indices) -> Tensor");
  m.def(
      "lru_cache_populate(Tensor weights, Tensor hash_size_cumsum, int total_cache_hash_size, Tensor cache_index_table_map, Tensor weights_offsets, Tensor D_offsets, Tensor linear_cache_indices, Tensor(a!) lxu_cache_state, Tensor(b!) lxu_cache_weights, int time_stamp, Tensor(c!) lru_state, bool stochastic_rounding, bool gather_cache_stats=False, Tensor(d!)? uvm_cache_stats=None, bool lock_cache_line=False, Tensor(e!)? lxu_cache_locking_counter=None) -> ()");
  m.def(
      "lru_cache_populate_byte(Tensor weights, Tensor hash_size_cumsum, int total_cache_hash_size, Tensor cache_index_table_map, Tensor weights_offsets, Tensor weights_tys, Tensor D_offsets, Tensor linear_cache_indices, Tensor(a!) lxu_cache_state, Tensor(b!) lxu_cache_weights, int time_stamp, Tensor(c!) lru_state, int row_alignment=16, bool gather_cache_stats=False, Tensor(d!)? uvm_cache_stats=None) -> ()");
  m.def(
      "direct_mapped_lru_cache_populate_byte(Tensor weights, Tensor hash_size_cumsum, int total_cache_hash_size, Tensor cache_index_table_map, Tensor weights_offsets, Tensor weights_tys, Tensor D_offsets, Tensor linear_cache_indices, Tensor(a!) lxu_cache_state, Tensor(b!) lxu_cache_weights, int time_stamp, Tensor(c!) lru_state, Tensor(d!) lxu_cache_miss_timestamp, int row_alignment=16, bool gather_cache_stats=False, Tensor(e!)? uvm_cache_stats=None) -> ()");
  m.def(
      "lfu_cache_populate(Tensor weights, Tensor cache_hash_size_cumsum, int total_cache_hash_size, Tensor cache_index_table_map, Tensor weights_offsets, Tensor D_offsets, Tensor linear_cache_indices, Tensor(a!) lxu_cache_state, Tensor(b!) lxu_cache_weights, Tensor(c!) lfu_state, bool stochastic_rounding) -> ()");
  m.def(
      "lfu_cache_populate_byte(Tensor weights, Tensor cache_hash_size_cumsum, int total_cache_hash_size, Tensor cache_index_table_map, Tensor weights_offsets, Tensor weights_tys, Tensor D_offsets, Tensor linear_cache_indices, Tensor(a!) lxu_cache_state, Tensor(b!) lxu_cache_weights, Tensor(c!) lfu_state, int row_alignment=16) -> ()");
  m.def(
      "lxu_cache_lookup(Tensor linear_cache_indices, Tensor lxu_cache_state, int invalid_index = -1, bool gather_cache_stats=False, Tensor(a!)? uvm_cache_stats=None, Tensor? num_uniq_cache_indices=None, Tensor(b!)? lxu_cache_locations_output=None) -> Tensor(b!)");
  m.def(
      "direct_mapped_lxu_cache_lookup(Tensor linear_cache_indices, Tensor lxu_cache_state, int invalid_index = -1, bool gather_cache_stats=False, Tensor(a!)? uvm_cache_stats=None) -> Tensor");
  m.def(
      "lxu_cache_flush(Tensor(a!) uvm_weights, Tensor cache_hash_size_cumsum, Tensor cache_index_table_map, Tensor weights_offsets, Tensor D_offsets, int total_D, Tensor(b!) lxu_cache_state, Tensor(c!) lxu_cache_weights, bool stochastic_rounding) -> ()");
  m.def("lxu_cache_slot(int h_in, int C) -> int");
  // KV TBE HBM row cache (dram_kv_embedding_inference_wrapper.cpp).
  m.def(
      "kv_hbm_cache_lookup(Tensor unique_keys, Tensor tags, Tensor cache_rows, Tensor(a!) lru, int tick) -> (Tensor, Tensor)");
  m.def(
      "kv_hbm_cache_admit(Tensor keys, Tensor input_rows, Tensor(a!) tags, Tensor(b!) cache_rows, Tensor(c!) lru, Tensor(d!) epochs, Tensor(e!) heads, Tensor(f!) counts, Tensor(g!) next, Tensor(h!) touched, int tick, int generation, int min_fused_keys=32) -> (int, int, bool, bool, bool, bool)");
  m.def(
      "kv_hbm_cache_lookup_direct(Tensor keys, Tensor tags, Tensor cache_rows, Tensor(a!) lru, int tick) -> (Tensor, Tensor, Tensor, Tensor, int)");
  // kv_hbm_cache_lookup_direct that hands its status and miss keys to the host
  // through status_host and status_device, which must be the CPU and device
  // int64 views of one mapped pinned buffer laid out as [sequence, hits,
  // misses, miss keys...]: the schema gives them separate alias sets, and the
  // op cannot check that they alias. Only one call at a time may use a buffer
  // (KVHbmRowCache passes its own under its cache lock). Its last kernel
  // publishes `sequence`, which must not be there yet, after the rest, and the
  // op polls for it. Returns [rows, miss keys, host miss keys, miss slots, miss
  // rank, hits, copied], the misses in compact order. copied is 0 when the
  // status and miss keys came from the buffer, 1 when the miss keys did not
  // fit there and were copied from the device, and 2 when the stream went
  // idle without the sequence in the buffer (e.g. views of different buffers),
  // or with misses out of range, so both were copied from the device.
  m.def(
      "kv_hbm_cache_lookup_direct_mapped(Tensor keys, Tensor tags, Tensor cache_rows, Tensor(a!) lru, int tick, Tensor(b!) status_host, Tensor(c!) status_device, int sequence) -> (Tensor, Tensor, Tensor, Tensor, Tensor, int, int)");
  m.def(
      "kv_hbm_cache_admit_direct(Tensor keys, Tensor input_rows, Tensor(a!) tags, Tensor(b!) cache_rows, Tensor(c!) lru, Tensor(d!) epochs, Tensor(e!) heads, Tensor(f!) counts, Tensor(g!) next, Tensor(h!) touched, Tensor miss_slots, Tensor miss_rank, Tensor(i!) output_rows, int tick, int generation, int min_fused_keys=32) -> (int, int, bool, bool, bool, bool)");
  m.def(
      "kv_hbm_cache_merge_direct_hits(Tensor miss_slots, Tensor miss_rank, Tensor backend_hits) -> Tensor");
  m.def(
      "kv_hbm_cache_pad_output(Tensor input_rows, Tensor miss_slots, Tensor miss_rank, Tensor(a!) output_rows) -> Tensor");
  // Holds later work on the current stream of device_anchor's device until
  // another thread sets `ready` (one int32 in unpinned CPU memory) to 1. If it
  // is still 0 timeout_ms after the wait was queued, the wait sets it to 2 and
  // adds 1 to `timeouts` (one int64 in unpinned CPU memory) if given; 3 holds
  // the stream until 1 regardless of the timeout. With `timing` (three int64
  // in unpinned CPU memory), the wait then adds 1, the microseconds from its
  // queueing to its start, and the microseconds from its start to its end to
  // it.
  m.def(
      "kv_hbm_cache_wait_host_flag(Tensor(a!) ready, Tensor device_anchor, int timeout_ms, Tensor(b!)? timeouts=None, Tensor(c!)? timing=None) -> ()");
  // [stream id, device index, device type] of a stream of device_anchor's
  // device that no other code gets: created at the first call for the device
  // and never destroyed.
  m.def("kv_hbm_cache_private_stream(Tensor device_anchor) -> int[]");
  // [rows, row_bytes] uint8 views of one pinned host allocation mapped for
  // device_anchor's device: on the CPU, and on that device.
  m.def(
      "kv_hbm_cache_mapped_rows(int rows, int row_bytes, Tensor device_anchor) -> (Tensor, Tensor)");
  // One int32 flag in host memory that streams on device_anchor's device can
  // wait on with kv_hbm_cache_wait_value: an HSA signal value on ROCm, mapped
  // pinned memory on CUDA. Returns its CPU view, set to 0, and its device view.
  m.def(
      "kv_hbm_cache_wait_value_flag(Tensor device_anchor) -> (Tensor, Tensor)");
  // Holds later work on the current stream of `flag`'s device, without a host
  // function, until the flag (the device view of one from
  // kv_hbm_cache_wait_value_flag) is at least 1.
  m.def("kv_hbm_cache_wait_value(Tensor flag) -> ()");
  m.def(
      "reset_weight_momentum(Tensor dev_weights, Tensor uvm_weights, Tensor lxu_cache_weights, Tensor weights_placements, Tensor weights_offsets, Tensor momentum1_dev, Tensor momentum1_uvm, Tensor momentum1_placements, Tensor momentum1_offsets, Tensor D_offsets, Tensor pruned_indices, Tensor pruned_indices_offsets, Tensor logical_table_ids, Tensor buffer_ids, Tensor cache_hash_size_cumsum, Tensor lxu_cache_state, int total_cache_hash_size) -> ()");
  m.def(
      "lxu_cache_locking_counter_decrement(Tensor(a!) lxu_cache_locking_counter, Tensor lxu_cache_locations) -> ()");
  m.def(
      "lxu_cache_locations_update(Tensor(a!) lxu_cache_locations, Tensor lxu_cache_locations_new, Tensor? num_uniq_cache_indices=None) -> ()");
  m.def(
      "get_unique_indices("
      "    Tensor linear_indices, "
      "    int max_indices, "
      "    bool compute_count"
      ") -> (Tensor, Tensor, Tensor?)");
  m.def(
      "get_unique_indices_with_inverse("
      "    Tensor linear_indices, "
      "    int max_indices, "
      "    bool compute_count, "
      "    bool compute_inverse_indices=False"
      ") -> (Tensor, Tensor, Tensor?, Tensor?)");
}

using namespace fbgemm_gpu;

TORCH_LIBRARY_FRAGMENT(fbgemm, m) {
  DISPATCH_TO_CPU("linearize_cache_indices", linearize_cache_indices_cpu);
  DISPATCH_TO_CPU(
      "linearize_cache_indices_from_row_idx",
      linearize_cache_indices_from_row_idx_cpu);
  DISPATCH_TO_CPU("lru_cache_populate_byte", lru_cache_populate_byte_cpu);
  DISPATCH_TO_CPU(
      "direct_mapped_lru_cache_populate_byte",
      direct_mapped_lru_cache_populate_byte_cpu);
  DISPATCH_TO_CPU("lfu_cache_populate_byte", lfu_cache_populate_byte_cpu);
  DISPATCH_TO_CPU("lxu_cache_lookup", lxu_cache_lookup_cpu);
  DISPATCH_TO_CPU(
      "direct_mapped_lxu_cache_lookup", direct_mapped_lxu_cache_lookup_cpu);
  DISPATCH_TO_CPU("get_unique_indices", get_unique_indices_cpu);
  DISPATCH_TO_CPU(
      "get_unique_indices_with_inverse", get_unique_indices_with_inverse_cpu);

  DISPATCH_TO_META("linearize_cache_indices", linearize_cache_indices_meta);
  // The CPU placeholder and CUDA kernel both return empty_like(row_indices).
  DISPATCH_TO_META(
      "linearize_cache_indices_from_row_idx",
      linearize_cache_indices_from_row_idx_cpu);
  DISPATCH_TO_META("lxu_cache_lookup", lxu_cache_lookup_meta);
  DISPATCH_TO_META("get_unique_indices", get_unique_indices_meta);
  DISPATCH_TO_META(
      "get_unique_indices_with_inverse", get_unique_indices_with_inverse_meta);
}

auto raw_embedding_streamer =
    torch::class_<fbgemm_gpu::RawEmbeddingStreamer>(
        "fbgemm",
        "RawEmbeddingStreamer")
        .def(
            torch::init<
                std::string,
                bool,
                int64_t,
                int64_t,
                std::vector<std::string>,
                std::vector<int64_t>,
                std::vector<int64_t>,
                int64_t,
                int64_t,
                int64_t,
                int64_t>(),
            "",
            {
                torch::arg("unique_id") = 0,
                torch::arg("enable_raw_embedding_streaming") = false,
                torch::arg("res_store_shards") = 0,
                torch::arg("res_server_port") = 0,
                torch::arg("table_names") = torch::List<std::string>(),
                torch::arg("table_offsets") = torch::List<int64_t>(),
                torch::arg("table_sizes") = torch::List<int64_t>(),
                torch::arg("res_chunk_size") = 500000,
                torch::arg("res_num_consumers") = 8,
                torch::arg("res_num_uvm_hit_copy_threads") = 4,
                torch::arg("res_num_hbm_copy_threads") = 4,
            })
        .def(
            "stream",
            &fbgemm_gpu::RawEmbeddingStreamer::stream,
            "",
            {
                torch::arg("indices"),
                torch::arg("weights"),
                torch::arg("identities"),
                torch::arg("runtime_meta"),
                torch::arg("count"),
                torch::arg("require_tensor_copy"),
                torch::arg("blocking_tensor_copy"),
                torch::arg("copy_done_flag") = std::nullopt,
                torch::arg("use_hbm") = false,
                torch::arg("expected_flag_value") = std::nullopt,
            })
        // The exposed name is kept as-is for backward compatibility: frozen
        // fbgemm clones bundled with published models (pyper_models/.../
        // archive/) still call join_stream_tensor_copy_thread() and are never
        // updated. Only the C++ method name changes to reflect that it joins
        // the dispatch, which in turn joins the copy threads.
        .def(
            "join_stream_tensor_copy_thread",
            &fbgemm_gpu::RawEmbeddingStreamer::join_dispatch_and_workers)
        .def(
            "join_hbm_dispatch_and_workers",
            &fbgemm_gpu::RawEmbeddingStreamer::join_hbm_dispatch_and_workers);

} // namespace
