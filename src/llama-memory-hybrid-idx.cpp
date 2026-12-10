#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache-kvarn.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <stdexcept>
#include <type_traits>

static void invalidate_cuda_louver_cache() {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) {
        return;
    }
    using louver_invalidate_t = void (*)(ggml_backend_dev_t);
    const auto fn = reinterpret_cast<louver_invalidate_t>(
            ggml_backend_reg_get_proc_address(reg, "ggml_cuda_louver_invalidate"));
    if (fn) {
        fn(nullptr);
    }
}

static ggml_type resolve_mem_idx_pooled_type(const llama_hparams & hp, ggml_type type_k) {
    if (const char * env = std::getenv("BEEHIVE_MEM_IDX_TYPE")) {
        if (std::strcmp(env, "f16") == 0) {
            return GGML_TYPE_F16;
        }
        if (std::strcmp(env, "q8_0") == 0) {
            return GGML_TYPE_Q8_0;
        }
        if (std::strcmp(env, "f32") == 0) {
            return GGML_TYPE_F32;
        }
        if (std::strcmp(env, "bf16") == 0) {
            return GGML_TYPE_BF16;
        }
    }
    if (type_k == GGML_TYPE_Q8_0 || type_k == GGML_TYPE_Q5_1 || type_k == GGML_TYPE_Q5_0 ||
            type_k == GGML_TYPE_Q4_1 || type_k == GGML_TYPE_Q4_0) {
        return type_k;
    }
    if (hp.indexer_head_size % ggml_blck_size(GGML_TYPE_Q8_0) == 0) {
        return GGML_TYPE_Q8_0;
    }
    if (type_k == GGML_TYPE_F8_E4M3) {
        return GGML_TYPE_F16;
    }
    return type_k;
}

static bool mem_idx_trim_enabled(const llama_model & model) {
    if (model.hparams.indexer_kpool == 0 || model.hparams.indexer_kpool_row != 2) {
        return false;
    }
    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return false;
    }
    if (const char * env = std::getenv("BEEHIVE_MEM_IDX_TRIM")) {
        if (std::strcmp(env, "0") == 0) {
            return false;
        }
    }
    return true;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                 uint32_t   n_ubatch,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
                 uint32_t   tail_tokens,
                ggml_type   tail_type,
                 uint32_t   tail_tokens_requested,
                 uint32_t   tail_rollback_tokens) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr, n_ubatch,
        tail_tokens, tail_type, tail_tokens_requested, tail_rollback_tokens),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        const bool trim = mem_idx_trim_enabled(model);
        const ggml_type idx_type_k = trim ? resolve_mem_idx_pooled_type(model.hparams, type_k) : type_k;
        // When pooled-only trim is active (qwen4exp), mem_idx stores ONLY pooled keys (128 dims);
        // k_raw lives in the small rolling staging ring mem_raw.
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size *
                (model.hparams.indexer_kpool > 0 && !trim ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells (type=%s, pooled_only=%s)\n",
                __func__, kv_size, ggml_type_name(idx_type_k), trim ? "yes" : "no");

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, idx_type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, 0, 0, GGML_TYPE_F16,
            UINT32_MAX, false, 0, 0, "idx_", false, true);
    }()),
    raw_bufs(no_alloc),
    n_ubatch_cfg(n_ubatch) {
        if (mem_idx && mem_idx_trim_enabled(model)) {
            init_raw_ring(model, no_alloc, type_k, n_rs_seq, n_ubatch, offload, filter_idx);
        }
    }

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
        std::unique_ptr<llama_memory_i> mem_attn,
        std::unique_ptr<llama_memory_recurrent> mem_recr,
                ggml_type   idx_type_k,
                ggml_type   idx_type_v,
                     bool   idx_v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
                     bool   offload,
                     bool   unified,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(model, std::move(mem_attn), std::move(mem_recr)),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        const bool trim = mem_idx_trim_enabled(model);
        const ggml_type pooled_type = trim ? resolve_mem_idx_pooled_type(model.hparams, idx_type_k) : idx_type_k;
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size *
                (model.hparams.indexer_kpool > 0 && !trim ? model.hparams.indexer_kpool_row : 1);
        // Raw indexer keys are rotated only after pooling, including owned KVarN contexts.
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells (type=%s, pooled_only=%s)\n",
                __func__, kv_size, ggml_type_name(pooled_type), trim ? "yes" : "no");

        return new llama_kv_cache(
            model, model.no_alloc(), hparams_idx, pooled_type, idx_type_v, idx_v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, n_ubatch, 0, GGML_TYPE_F16,
            UINT32_MAX, false, 0, 0, "idx_", false, true);
    }()),
    raw_bufs(model.no_alloc()),
    n_ubatch_cfg(n_ubatch) {
        if (mem_idx && mem_idx_trim_enabled(model)) {
            const uint32_t n_rs_seq = get_mem_recr() ? get_mem_recr()->n_rs_seq : 16u;
            init_raw_ring(model, model.no_alloc(), idx_type_k, n_rs_seq, n_ubatch, offload, filter_idx);
        }
    }

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_kv_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // Prepare through the generic attention-memory boundary so wrappers such as
        // KVarN retain their specialized batch context.
        auto ctx_attn = get_mem_attn()->init_kv_batch(ubatches);
        if (!ctx_attn || llama_memory_status_is_fail(ctx_attn->get_status())) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }
        const auto * kv_ctx = dynamic_cast<const llama_kv_cache_context *>(ctx_attn.get());
        if (!kv_ctx) {
            LLAMA_LOG_ERROR("%s: attention memory did not provide a KV context\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // The indexer uses the attention cache's slot layout; a separate one can drift from it.
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            if (!ubatches.empty() && ubatches[0].n_tokens) {
                heads_idx = kv_ctx->get_sinfos();
            } else {
                heads_idx = kv_ctx->get_sinfos();
            }
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(ctx_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
        invalidate_cuda_louver_cache();
    }
    if (use_raw_ring()) {
        std::fill(cell_to_raw_slot.begin(), cell_to_raw_slot.end(), -1);
        std::fill(raw_slot_to_cell.begin(), raw_slot_to_cell.end(), -1);
        raw_ring_head = raw_ring_size > 1 ? 1u : 0u;
        if (kpool_lay) {
            kpool_lay.reset();
        }
        if (data) {
            for (auto & [_, buf] : raw_bufs) {
                if (buf) {
                    ggml_backend_buffer_clear(buf.get(), 0);
                }
            }
        }
    }
}

bool llama_memory_hybrid_idx::can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    return llama_memory_hybrid::can_seq_rm(seq_id, p0, p1) &&
            (!mem_idx || mem_idx->can_seq_rm(seq_id, p0, p1));
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!can_seq_rm(seq_id, p0, p1)) {
        return false;
    }

    // Preflight above makes each mutation valid. Keep recurrent-first ordering.
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        if (!mem_idx->seq_rm(seq_id, p0, p1)) {
            return false;
        }
        mem_idx_stale_set(seq_id, stale);
        invalidate_cuda_louver_cache();
    }
    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        if (use_raw_ring()) {
            // Pooled keys already live in mem_idx; only rebuild the destination's layout unless non-unified tail needs copy.
            if (kpool_lay && seq_id_dst >= 0 && (size_t) seq_id_dst < kpool_lay->seqs.size()) {
                kpool_lay->seqs[seq_id_dst] = {};
            }
        } else {
            // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
            // pooled keys, the destination rebuilds its layout and re-pools into the same rows
            mem_idx_stale_set(seq_id_dst, 0);
        }
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        invalidate_cuda_louver_cache();
        if (use_raw_ring()) {
            if (kpool_lay) {
                for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                    if (s != seq_id) {
                        kpool_lay->seqs[s] = {};
                    }
                }
            }
        } else {
            // every other sequence loses its cells, so their layouts must rebuild
            mem_idx_stale_set(-1, 0);
        }
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
        invalidate_cuda_louver_cache();
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
        invalidate_cuda_louver_cache();
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    for (const auto & buft_size : raw_bufs.memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 && mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
        if (use_raw_ring()) {
            const uint32_t magic = 0x31574152u; // "RAW1"
            io.write(&magic, sizeof(magic));

            struct raw_save_item {
                llama_seq_id seq_id;
                llama_pos    pos;
                uint32_t     gcell;
                int32_t      slot;
            };
            std::vector<raw_save_item> items;
            const uint32_t kv_size = mem_idx->get_size();
            const uint32_t n_strm  = mem_idx->get_n_stream();
            const bool     unified = n_strm == 1;
            const uint32_t kpool   = get_kpool();
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (seq_id >= 0 && s != seq_id) {
                    continue;
                }
                if (!unified && (uint32_t) s >= n_strm) {
                    continue;
                }
                const uint32_t strm = unified ? 0 : mem_idx->get_stream(s);
                const auto & sp = mem_idx->get_cells(unified ? 0 : s).seq_pos_get(s);
                if (sp.empty()) {
                    continue;
                }
                // Save up to raw_keep_per_seq trailing entries so prefix cuts retain exact k_raw rows
                std::vector<std::pair<llama_pos, uint32_t>> tail_cells(sp.begin(), sp.end());
                const size_t keep_n = std::min<size_t>(tail_cells.size(), raw_keep_per_seq);
                for (size_t i = tail_cells.size() - keep_n; i < tail_cells.size(); ++i) {
                    const uint32_t gcell = strm * kv_size + tail_cells[i].second;
                    const int32_t  slot  = gcell < cell_to_raw_slot.size() ? cell_to_raw_slot[gcell] : -1;
                    if (slot >= 0) {
                        items.push_back({ s, tail_cells[i].first, gcell, slot });
                    }
                }
            }
            const uint32_t n_items  = (uint32_t) items.size();
            const uint32_t n_layers = (uint32_t) raw_layers.size();
            io.write(&n_items, sizeof(n_items));
            io.write(&n_layers, sizeof(n_layers));
            for (const auto & item : items) {
                io.write(&item.seq_id, sizeof(item.seq_id));
                io.write(&item.pos, sizeof(item.pos));
                for (const auto * t : raw_layers) {
                    if (!t) {
                        const uint64_t row_bytes = 0;
                        io.write(&row_bytes, sizeof(row_bytes));
                        continue;
                    }
                    const uint64_t row_bytes = ggml_row_size(t->type, t->ne[0]);
                    io.write(&row_bytes, sizeof(row_bytes));
                    std::vector<uint8_t> row(row_bytes);
                    if (t->buffer) {
                        ggml_backend_tensor_get(t, row.data(), (size_t) item.slot * row_bytes, row_bytes);
                    }
                    io.write(row.data(), row_bytes);
                }
            }
        }
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells; each reader stages its changes on the same IO commit

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    const bool read_attn = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ||
            get_mem_attn()->requires_state_for_partial_restore();
    if (read_attn) {
        if (auto * kvarn = dynamic_cast<llama_kv_cache_kvarn *>(get_mem_attn())) {
            kvarn->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        } else {
            static_cast<llama_kv_cache *>(get_mem_attn())->state_read_sinfo(
                    io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }
    }
    get_mem_recr()->state_read(io, seq_id, flags);
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 && mem_idx) {
        mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
        invalidate_cuda_louver_cache();
        if (use_raw_ring()) {
            struct raw_restore_item {
                llama_seq_id seq_id;
                llama_pos    pos;
                std::vector<std::vector<uint8_t>> layer_rows;
            };
            std::vector<raw_restore_item> restored_items;
            uint32_t magic = 0;
            io.read(&magic, sizeof(magic));
            if (magic == 0x31574152u) {
                uint32_t n_items = 0;
                uint32_t n_layers = 0;
                io.read(&n_items, sizeof(n_items));
                io.read(&n_layers, sizeof(n_layers));
                GGML_ASSERT(n_layers == raw_layers.size());
                restored_items.resize(n_items);
                for (uint32_t i = 0; i < n_items; ++i) {
                    io.read(&restored_items[i].seq_id, sizeof(restored_items[i].seq_id));
                    io.read(&restored_items[i].pos, sizeof(restored_items[i].pos));
                    restored_items[i].layer_rows.resize(n_layers);
                    for (uint32_t l = 0; l < n_layers; ++l) {
                        uint64_t row_bytes = 0;
                        io.read(&row_bytes, sizeof(row_bytes));
                        restored_items[i].layer_rows[l].resize(row_bytes);
                        if (row_bytes > 0) {
                            io.read(restored_items[i].layer_rows[l].data(), row_bytes);
                        }
                    }
                }
            }
            io.on_commit([this, seq_id, restored_items = std::move(restored_items)]() {
                if (kpool_lay) {
                    if (seq_id < 0) {
                        kpool_lay.reset();
                    } else if ((size_t) seq_id < kpool_lay->seqs.size()) {
                        kpool_lay->seqs[seq_id] = {};
                    }
                }
                // Pooled keys for all complete pools were restored directly into mem_idx;
                // do not mark [0..end] stale (their raw keys are intentionally absent from raw_ring).
                if (seq_id < 0) {
                    std::fill(mem_idx_stale.begin(), mem_idx_stale.end(), POS_CLEAN);
                } else if ((size_t) seq_id < mem_idx_stale.size()) {
                    mem_idx_stale[seq_id] = POS_CLEAN;
                }
                const uint32_t kv_size = mem_idx->get_size();
                const uint32_t n_strm  = mem_idx->get_n_stream();
                const bool     unified = n_strm == 1;
                for (const auto & item : restored_items) {
                    const llama_seq_id target_s = seq_id >= 0 ? seq_id : item.seq_id;
                    const uint32_t strm = unified ? 0 : mem_idx->get_stream(target_s);
                    const auto & cells = mem_idx->get_cells(unified ? 0 : target_s);
                    const auto & sp    = cells.seq_pos_get(target_s);
                    auto it = sp.lower_bound(std::make_pair(item.pos, uint32_t(0)));
                    if (it == sp.end() || it->first != item.pos) {
                        continue;
                    }
                    const uint32_t gcell = strm * kv_size + it->second;
                    int32_t slot = cell_to_raw_slot[gcell];
                    if (slot < 0) {
                        const uint32_t ring_cap = raw_ring_size > 1 ? raw_ring_size - 1 : 1u;
                        const uint32_t base = raw_ring_size > 1 ? 1u : 0u;
                        slot = (int32_t) raw_ring_head;
                        raw_ring_head = base + ((raw_ring_head - base + 1u) % ring_cap);
                        const int32_t old_cell = raw_slot_to_cell[slot];
                        if (old_cell >= 0 && (size_t) old_cell < cell_to_raw_slot.size()) {
                            cell_to_raw_slot[old_cell] = -1;
                        }
                        raw_slot_to_cell[slot] = (int32_t) gcell;
                        cell_to_raw_slot[gcell] = slot;
                    }
                    for (size_t l = 0; l < raw_layers.size() && l < item.layer_rows.size(); ++l) {
                        if (!item.layer_rows[l].empty() && raw_layers[l] && raw_layers[l]->buffer) {
                            ggml_backend_tensor_set(raw_layers[l], item.layer_rows[l].data(),
                                    (size_t) slot * item.layer_rows[l].size(), item.layer_rows[l].size());
                        }
                    }
                }
            });
        } else {
            io.on_commit([this, seq_id]() {
                mem_idx_stale_set(seq_id, 0);
            });
        }
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

void llama_memory_hybrid_idx::init_raw_ring(
        const llama_model & model,
        bool no_alloc,
        ggml_type type_k,
        uint32_t n_rs_seq,
        uint32_t n_ubatch,
        bool offload,
        const layer_filter_cb & filter_idx) {
    if (!mem_idx) {
        return;
    }
    const uint32_t kv_size    = mem_idx->get_size();
    const uint32_t n_stream   = mem_idx->get_n_stream();
    const uint32_t n_seq_max  = mem_idx->get_n_seq_max();
    const uint32_t kpool      = get_kpool();
    const uint64_t total_cells = uint64_t(kv_size) * n_stream;
    if (total_cells == 0) {
        return;
    }

    raw_keep_per_seq = kpool + n_rs_seq + 32u;
    const uint32_t min_ring = std::max<uint32_t>(512u, n_ubatch * 2u + std::max<uint32_t>(1u, n_seq_max) * raw_keep_per_seq);
    // Reserve +1 for slot 0 (fallback row) so small contexts where total_cells <= min_ring still have ring_cap >= total_cells.
    raw_ring_size = (uint32_t) std::min<uint64_t>(total_cells + 1u, GGML_PAD(min_ring, 64u));

    const ggml_type raw_type_cfg = (type_k == GGML_TYPE_F32) ? GGML_TYPE_F32 : GGML_TYPE_F16;
    const uint32_t  idx_dim      = model.hparams.indexer_head_size;
    const uint32_t  n_layer      = (uint32_t) model.layers.size();

    raw_type    = raw_type_cfg;
    raw_idx_dim = idx_dim;
    raw_layer_bufts.assign(n_layer, nullptr);

    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return std::strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, std::vector<uint32_t>, buft_cmp> layers_by_buft;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!hparams_idx.has_kv(il)) {
            continue;
        }
        if (filter_idx && !filter_idx(il)) {
            continue;
        }
        ggml_backend_buffer_type_t buft = offload
                ? ggml_backend_dev_buffer_type(model.dev_layer(il))
                : ggml_backend_cpu_buffer_type();
        auto * dev = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
            raw_ring_size = 0;
            return;
        }
        raw_layer_bufts[il] = buft;
        layers_by_buft[buft].push_back(il);
    }

    raw_layers.assign(n_layer, nullptr);
    for (const auto & [buft, ils] : layers_by_buft) {
        ggml_init_params p = {
            /*.mem_size   =*/ ils.size() * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(p));
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for indexer raw staging ring");
        }
        for (uint32_t il : ils) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), raw_type_cfg, idx_dim, raw_ring_size);
            ggml_format_name(t, "cache_idx_raw_l%u", il);
            raw_layers[il] = t;
            raw_layer_map[(int32_t) il] = (int32_t) il;
        }
        ggml_backend_buffer_t buf = raw_bufs.emplace(std::move(ctx), buft, "idx raw ring");
        if (buf) {
            if (!no_alloc) {
                ggml_backend_buffer_clear(buf, 0);
            }
            LLAMA_LOG_INFO("%s: %10s idx raw staging ring (%u rows) = %6.2f MiB\n",
                    __func__, ggml_backend_buffer_name(buf), raw_ring_size,
                    ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
        }
    }

    cell_to_raw_slot.assign((size_t) total_cells, -1);
    raw_slot_to_cell.assign(raw_ring_size, -1);
    raw_ring_head = raw_ring_size > 1 ? 1u : 0u;
}

void llama_memory_hybrid_idx::ensure_raw_ring_for_batch(uint32_t n_batch) {
    if (!use_raw_ring() || !mem_idx) {
        return;
    }
    const uint32_t n_seq_max_eff = std::max<uint32_t>(1u, mem_idx->get_n_seq_max());
    const uint32_t target = std::max<uint32_t>(raw_ring_size, GGML_PAD(n_batch + n_seq_max_eff * raw_keep_per_seq + 1u, 64u));
    if (target <= raw_ring_size) {
        return;
    }

    raw_ring_size = target;
    raw_bufs.bufs.clear();

    struct buft_cmp {
        bool operator()(ggml_backend_buffer_type_t a, ggml_backend_buffer_type_t b) const {
            return std::strcmp(ggml_backend_buft_name(a), ggml_backend_buft_name(b)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, std::vector<uint32_t>, buft_cmp> layers_by_buft;
    for (uint32_t il = 0; il < (uint32_t) raw_layer_bufts.size(); ++il) {
        if (raw_layer_bufts[il] != nullptr) {
            layers_by_buft[raw_layer_bufts[il]].push_back(il);
        }
    }

    raw_layers.assign(raw_layer_bufts.size(), nullptr);
    for (const auto & [buft, ils] : layers_by_buft) {
        ggml_init_params p = {
            /*.mem_size   =*/ ils.size() * ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(p));
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for indexer raw staging ring");
        }
        for (uint32_t il : ils) {
            ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), raw_type, raw_idx_dim, raw_ring_size);
            ggml_format_name(t, "cache_idx_raw_l%u", il);
            raw_layers[il] = t;
            raw_layer_map[(int32_t) il] = (int32_t) il;
        }
        ggml_backend_buffer_t buf = raw_bufs.emplace(std::move(ctx), buft, "idx raw ring");
        if (buf) {
            if (!raw_bufs.no_alloc) {
                ggml_backend_buffer_clear(buf, 0);
            }
            LLAMA_LOG_INFO("%s: %10s idx raw staging ring resized (%u rows) = %6.2f MiB\n",
                    __func__, ggml_backend_buffer_name(buf), raw_ring_size,
                    ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
        }
    }

    std::fill(cell_to_raw_slot.begin(), cell_to_raw_slot.end(), -1);
    raw_slot_to_cell.assign(raw_ring_size, -1);
    raw_ring_head = raw_ring_size > 1 ? 1u : 0u;
}

void llama_memory_hybrid_idx::raw_ring_state_get(std::vector<int32_t> & c2s, std::vector<int32_t> & s2c, uint32_t & head) const {
    c2s  = cell_to_raw_slot;
    s2c  = raw_slot_to_cell;
    head = raw_ring_head;
}

void llama_memory_hybrid_idx::raw_ring_state_set(const std::vector<int32_t> & c2s, const std::vector<int32_t> & s2c, uint32_t head) {
    cell_to_raw_slot = c2s;
    raw_slot_to_cell = s2c;
    raw_ring_head    = head;
}

ggml_tensor * llama_memory_hybrid_idx::get_k_raw_storage(int32_t il) const {
    if (il < 0 || (size_t) il >= raw_layers.size()) {
        return nullptr;
    }
    return raw_layers[il];
}

int32_t llama_memory_hybrid_idx::get_raw_slot(uint32_t gcell) const {
    GGML_ASSERT(gcell < cell_to_raw_slot.size());
    const int32_t slot = cell_to_raw_slot[gcell];
    GGML_ASSERT(slot >= 0 && (uint32_t) slot < raw_ring_size);
    return slot;
}

int32_t llama_memory_hybrid_idx::get_raw_slot_or_zero(uint32_t gcell) const {
    if (gcell >= cell_to_raw_slot.size()) {
        return 0;
    }
    const int32_t slot = cell_to_raw_slot[gcell];
    return (slot >= 0 && (uint32_t) slot < raw_ring_size) ? slot : 0;
}

void llama_memory_hybrid_idx::raw_ring_assign(const llama_ubatch & ubatch, const llama_kv_cache::slot_info & sinfo) {
    if (!use_raw_ring()) {
        return;
    }
    const uint32_t kv_size = mem_idx->get_size();
    std::vector<uint8_t> slot_protected(raw_ring_size, 0);
    if (raw_ring_size > 1) {
        slot_protected[0] = 1; // reserved zero fallback row
    }

    // Protect existing tail/rollback windows of every live sequence
    if (kpool_lay) {
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = kpool_lay->seqs[s];
            if (sq.cells.empty()) {
                continue;
            }
            const size_t start = sq.cells.size() > raw_keep_per_seq ? sq.cells.size() - raw_keep_per_seq : 0;
            for (size_t i = start; i < sq.cells.size(); ++i) {
                const uint32_t gcell = sq.strm * kv_size + sq.cells[i].second;
                if (gcell < cell_to_raw_slot.size()) {
                    const int32_t slot = cell_to_raw_slot[gcell];
                    if (slot >= 0) {
                        slot_protected[slot] = 1;
                    }
                }
            }
        }
    }

    // Protect cells already assigned in the current ubatch
    const uint32_t n_tps = (uint32_t) sinfo.size();
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const uint32_t si = i / n_tps;
        const uint32_t ti = i % n_tps;
        const uint32_t gcell = (uint32_t) sinfo.strm[si] * kv_size + sinfo.idxs[si][ti];
        const int32_t slot = cell_to_raw_slot[gcell];
        if (slot >= 0) {
            slot_protected[slot] = 1;
        }
    }

    // Assign slots to new cells in the current ubatch
    const uint32_t ring_base = raw_ring_size > 1 ? 1u : 0u;
    const uint32_t ring_cap  = raw_ring_size > 1 ? raw_ring_size - 1u : 1u;
    if (raw_ring_head < ring_base || raw_ring_head >= raw_ring_size) {
        raw_ring_head = ring_base;
    }
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const uint32_t si = i / n_tps;
        const uint32_t ti = i % n_tps;
        const uint32_t gcell = (uint32_t) sinfo.strm[si] * kv_size + sinfo.idxs[si][ti];
        if (cell_to_raw_slot[gcell] >= 0) {
            continue;
        }
        uint32_t scanned = 0;
        while (slot_protected[raw_ring_head] && scanned < ring_cap) {
            raw_ring_head = ring_base + ((raw_ring_head - ring_base + 1u) % ring_cap);
            ++scanned;
        }
        GGML_ASSERT(scanned < ring_cap && "indexer raw staging ring exhausted");
        const int32_t slot = (int32_t) raw_ring_head;
        raw_ring_head = ring_base + ((raw_ring_head - ring_base + 1u) % ring_cap);
        const int32_t old_cell = raw_slot_to_cell[slot];
        if (old_cell >= 0 && (size_t) old_cell < cell_to_raw_slot.size()) {
            cell_to_raw_slot[old_cell] = -1;
        }
        raw_slot_to_cell[slot] = (int32_t) gcell;
        cell_to_raw_slot[gcell] = slot;
        slot_protected[slot] = 1;
    }
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() {
    if (mem_idx) {
        invalidate_cuda_louver_cache();
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

void llama_memory_hybrid_idx::kpool_layout_set(const kpool_layout & lay) {
    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }
    *kpool_lay = lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        const uint32_t kpool = std::max<uint32_t>(mem->get_kpool(), 1u);
        const uint32_t n_ub  = mem->get_n_ubatch() > 0 ? mem->get_n_ubatch() : 512u;
        const uint32_t max_new_ub = (n_ub + kpool - 1u) / kpool + std::max<uint32_t>(2u, idx->get_n_seq_max());
        st.n_new   = std::min(st.n_pool_real, max_new_ub);
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
         llama_memory_context_ptr ctx_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(ctx_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

struct llama_memory_hybrid_idx_context::kpool_hist {
    struct raw_ring_snap {
        std::vector<int32_t> cell_to_raw_slot;
        std::vector<int32_t> raw_slot_to_cell;
        uint32_t             raw_ring_head = 0;
    };
    std::vector<llama_memory_hybrid_idx::kpool_layout> lay;
    std::vector<kpool_state>                           st;
    std::vector<raw_ring_snap>                         raw;
};

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::rewind() {
    if (ctx_idx && !ctx_idx->rewind()) {
        return false;
    }
    if (kpool_track() && (!kpool_h || kpool_h->st.size() < i_cur)) {
        return false;
    }
    if (!llama_memory_hybrid_context::rewind()) {
        return false;
    }

    i_cur  = 0;
    replay = true;

    return true;
}

void llama_memory_hybrid_idx_context::set_layerwise(bool active) {
    lw_active = active;
    llama_memory_hybrid_context::set_layerwise(active);
    if (ctx_idx) {
        ctx_idx->set_layerwise(active);
    }
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        if (replay) {
            GGML_ASSERT(kpool_h && i_cur < kpool_h->st.size());
            mem->kpool_layout_set(kpool_h->lay[i_cur]);
            *kpool_st = kpool_h->st[i_cur];
            if (mem->use_raw_ring()) {
                GGML_ASSERT(i_cur < kpool_h->raw.size());
                mem->raw_ring_state_set(
                        kpool_h->raw[i_cur].cell_to_raw_slot,
                        kpool_h->raw[i_cur].raw_slot_to_cell,
                        kpool_h->raw[i_cur].raw_ring_head);
            }
            i_kpool = i_cur;
        } else {
            mem->kpool_layout_update();
            kpool_build_state(get_ubatch());
            if (mem->use_raw_ring() && i_cur < sinfos_kpool.size()) {
                mem->raw_ring_assign(get_ubatch(), sinfos_kpool[i_cur]);
            }
            i_kpool = i_cur;
            if (lw_active) {
                if (!kpool_h) {
                    kpool_h = std::make_unique<kpool_hist>();
                }
                if (kpool_h->lay.size() <= i_cur) {
                    kpool_h->lay.resize(i_cur + 1);
                    kpool_h->st.resize(i_cur + 1);
                    if (mem->use_raw_ring()) {
                        kpool_h->raw.resize(i_cur + 1);
                    }
                }
                kpool_h->lay[i_cur] = mem->kpool_layout_get();
                kpool_h->st[i_cur]  = *kpool_st;
                if (mem->use_raw_ring()) {
                    mem->raw_ring_state_get(
                            kpool_h->raw[i_cur].cell_to_raw_slot,
                            kpool_h->raw[i_cur].raw_slot_to_cell,
                            kpool_h->raw[i_cur].raw_ring_head);
                }
            }
        }
    }

    return res;
}

void llama_memory_hybrid_idx_context::graph_compute_start() {
    llama_memory_hybrid_context::graph_compute_start();
    if (ctx_idx) {
        ctx_idx->graph_compute_start();
    }
}

void llama_memory_hybrid_idx_context::graph_compute_finish(ggml_status status) {
    llama_memory_hybrid_context::graph_compute_finish(status);
    if (ctx_idx) {
        ctx_idx->graph_compute_finish(status);
    }
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(
        ggml_context * ctx, ggml_tensor * k_pooled, ggml_tensor * k_raw_ring, int64_t n_embd) : ctx(ctx) {
    GGML_ASSERT(k_pooled != nullptr && k_raw_ring != nullptr);
    GGML_ASSERT(k_pooled->ne[0] == n_embd && k_raw_ring->ne[0] == n_embd);
    key_gate = ggml_view_2d(ctx, k_raw_ring, n_embd, k_raw_ring->ne[1], k_raw_ring->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k_pooled, n_embd, k_pooled->ne[1] * k_pooled->ne[2], k_pooled->nb[1], 0);
}

ggml_tensor * llama_memory_hybrid_idx_context::build_input_k_raw_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    ggml_tensor * idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, ubatch.n_tokens);
    ggml_set_name(idxs, "kpool_raw_k_idxs");
    ggml_set_input(idxs);
    return idxs;
}

ggml_tensor * llama_memory_hybrid_idx_context::cpy_k_raw(
        ggml_context * ctx, ggml_tensor * k_raw, ggml_tensor * raw_k_idxs, int32_t il) const {
    GGML_ASSERT(mem != nullptr && mem->use_raw_ring());
    ggml_tensor * dst = mem->get_k_raw_storage(il);
    GGML_ASSERT(dst != nullptr);
    const int64_t n_embd   = dst->ne[0];
    const int64_t n_tokens = raw_k_idxs->ne[0];
    ggml_tensor * src = ggml_reshape_2d(ctx, k_raw, n_embd, n_tokens);
    return ggml_set_rows(ctx, dst, src, raw_k_idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    if (mem->use_raw_ring()) {
        return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), mem->get_k_raw_storage(il), n_embd);
    }
    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, ggml_tensor * raw_k_idxs) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    const bool raw_ring = mem->use_raw_ring();
    if (raw_k_idxs != nullptr) {
        GGML_ASSERT(raw_ring && by_order);
        GGML_ASSERT(raw_k_idxs->buffer != nullptr);
        GGML_ASSERT(raw_k_idxs->ne[0] == (int64_t) n_tokens);
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();
        if (ggml_backend_buffer_is_host(raw_k_idxs->buffer)) {
            int64_t * rk = (int64_t *) raw_k_idxs->data;
            for (uint32_t i = 0; i < n_tokens; ++i) {
                const uint32_t si = i / n_tps;
                const uint32_t ti = i % n_tps;
                const uint32_t gc = (uint32_t) sinfo.strm[si] * kv_size + sinfo.idxs[si][ti];
                rk[i] = mem->get_raw_slot(gc);
            }
        } else {
            std::vector<int64_t> rk(n_tokens);
            for (uint32_t i = 0; i < n_tokens; ++i) {
                const uint32_t si = i / n_tps;
                const uint32_t ti = i % n_tps;
                const uint32_t gc = (uint32_t) sinfo.strm[si] * kv_size + sinfo.idxs[si][ti];
                rk[i] = mem->get_raw_slot(gc);
            }
            ggml_backend_tensor_set(raw_k_idxs, rk.data(), 0, rk.size() * sizeof(int64_t));
        }
    }

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the reps of all pools, the padded new entries must not write them
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    const uint32_t gc = (uint32_t) gcell(sq, sq.cells[j + k].second);
                    nidx[(size_t) i_new*kpool + k] = raw_ring ? mem->get_raw_slot_or_zero(gc) : (int32_t) gc;
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_cells && is_rep[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = raw_ring ? 0 : (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
