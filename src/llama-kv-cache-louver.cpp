#include "llama-kv-cache-louver.h"
// Louver hybrid KV cache lifecycle implementation

#include "llama-impl.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {

constexpr uint32_t LLAMA_LOUVER_STATE_MAGIC   = 0x4356554Cu; // "LUVC"
constexpr uint32_t LLAMA_LOUVER_STATE_VERSION = 1u;

uint64_t seq_bit(llama_seq_id seq_id) {
    return (seq_id >= 0 && seq_id < 64) ? (uint64_t(1) << uint32_t(seq_id)) : 0ULL;
}

template <typename T>
void io_write_val(llama_io_write_i & io, const T & v) {
    io.write(&v, sizeof(T));
}

template <typename T>
void io_read_val(llama_io_read_i & io, T & v) {
    io.read(&v, sizeof(T));
}

template <typename T>
void io_write_vec(llama_io_write_i & io, const std::vector<T> & vec) {
    const uint64_t n = vec.size();
    io_write_val(io, n);
    if (n > 0) {
        io.write(vec.data(), size_t(n) * sizeof(T));
    }
}

template <typename T>
void io_read_vec(llama_io_read_i & io, std::vector<T> & vec) {
    uint64_t n = 0;
    io_read_val(io, n);
    if (n > (1ULL << 28)) {
        throw std::runtime_error("llama_kv_cache_louver: invalid vector size in state");
    }
    vec.resize(size_t(n));
    if (n > 0) {
        io.read(vec.data(), size_t(n) * sizeof(T));
    }
}

} // namespace

void llama_kv_cache_louver::stream_state::reset(uint32_t kv_size) {
    index.clear();
    cell_pos.assign(kv_size, -1);
    cell_seq_mask.assign(kv_size, 0);
    cell_to_ord.assign(kv_size, -1);
    ord_to_cell.clear();
    active_tokens = 0;
}

bool llama_kv_cache_louver::is_layer_eligible(const llama_hparams & hparams, uint32_t il) {
    if (il >= hparams.n_layer()) {
        return false;
    }
    // Skip GDN / Mamba / RWKV recurrent layers and any layer without attention KV
    if (!hparams.has_kv(il) || hparams.is_recr(il)) {
        return false;
    }
    // Skip short SWA layers: Louver targets full-attention long-context layers
    if (hparams.is_swa(il)) {
        return false;
    }
    // Skip MLA latent caches (dense K/V heads only)
    if (hparams.is_mla()) {
        return false;
    }
    const uint32_t dk = hparams.n_embd_head_k(il);
    const uint32_t dv = hparams.n_embd_head_v(il);
    if (dk == 0 || dk != dv || (dk % 4) != 0 || dk > WUKONG_LOUVER_MAX_DIM) {
        return false;
    }
    return hparams.n_head_kv(il) > 0;
}

llama_kv_cache_louver::llama_kv_cache_louver(
        const llama_hparams & hparams_in,
        std::unique_ptr<llama_memory_i> inner_in,
        llama_louver_params params_in,
        uint32_t kv_size_in,
        uint32_t n_seq_max_in,
        bool     unified_in) :
    hparams(hparams_in),
    inner(std::move(inner_in)),
    params(params_in),
    kv_size(inner ? inner->get_kv_size() : kv_size_in),
    n_seq_max(std::max<uint32_t>(1, n_seq_max_in)),
    n_stream(inner ? std::max<uint32_t>(1, inner->get_kv_n_stream()) : (unified_in ? 1u : std::max<uint32_t>(1, n_seq_max_in))),
    unified(unified_in || n_stream == 1) {
    if (kv_size == 0) {
        kv_size = kv_size_in;
    }
    const uint32_t n_layer = hparams.n_layer();
    map_layer_ids.assign(n_layer, -1);

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (!is_layer_eligible(hparams, il)) {
            continue;
        }
        map_layer_ids[il] = int32_t(layers.size());
        layer_state ls;
        ls.il        = il;
        ls.n_head_kv = hparams.n_head_kv(il);
        ls.head_dim  = hparams.n_embd_head_k(il);
        ls.eligible  = true;
        ls.streams.resize(n_stream);

        wukong_louver_config cfg;
        cfg.block_size       = params.block_size;
        cfg.super_fanout     = params.super_fanout;
        cfg.head_dim         = ls.head_dim;
        cfg.n_head_kv        = ls.n_head_kv;
        cfg.crossover_n_kv   = params.crossover_n_kv;
        cfg.bound_mode       = params.bound_mode;
        cfg.rotated_domain   = params.rotated_domain;
        cfg.store_box_bounds = true;
        cfg.pin_sink_block   = params.pin_sink_block;
        cfg.sink_tokens      = params.sink_tokens;

        for (uint32_t s = 0; s < n_stream; ++s) {
            ls.streams[s].index.init(cfg);
            ls.streams[s].reset(kv_size);
        }
        layers.push_back(std::move(ls));
    }
}

bool llama_kv_cache_louver::is_layer_indexed(int32_t il) const {
    return il >= 0 && size_t(il) < map_layer_ids.size() && map_layer_ids[il] >= 0;
}

bool llama_kv_cache_louver::should_use_louver(int32_t il, uint32_t n_kv) const {
    return params.enabled && is_layer_indexed(il) && n_kv >= params.crossover_n_kv;
}

uint32_t llama_kv_cache_louver::get_stream_for_seq(llama_seq_id seq_id) const {
    if (unified || n_stream <= 1 || seq_id < 0) {
        return 0;
    }
    return uint32_t(seq_id) < n_stream ? uint32_t(seq_id) : 0;
}

uint32_t llama_kv_cache_louver::get_layer_active_tokens(int32_t il, uint32_t stream) const {
    if (!is_layer_indexed(il)) {
        return 0;
    }
    const auto & ls = layers[map_layer_ids[il]];
    return stream < ls.streams.size() ? ls.streams[stream].active_tokens : 0;
}

const wukong_louver_index * llama_kv_cache_louver::get_layer_index(int32_t il, uint32_t stream) const {
    if (!is_layer_indexed(il)) {
        return nullptr;
    }
    const auto & ls = layers[map_layer_ids[il]];
    return stream < ls.streams.size() ? &ls.streams[stream].index : nullptr;
}

wukong_louver_index * llama_kv_cache_louver::get_layer_index_mut(int32_t il, uint32_t stream) {
    if (!is_layer_indexed(il)) {
        return nullptr;
    }
    auto & ls = layers[map_layer_ids[il]];
    return stream < ls.streams.size() ? &ls.streams[stream].index : nullptr;
}

void llama_kv_cache_louver::build_seq_active_mask(
        int32_t il,
        uint32_t stream,
        llama_seq_id seq_id,
        std::vector<uint8_t> & out_mask) const {
    out_mask.clear();
    if (!is_layer_indexed(il)) {
        return;
    }
    const auto & ls = layers[map_layer_ids[il]];
    if (stream >= ls.streams.size()) {
        return;
    }
    const auto & st = ls.streams[stream];
    const uint64_t bit = seq_bit(seq_id);
    out_mask.resize(st.ord_to_cell.size(), 0);
    for (size_t ord = 0; ord < st.ord_to_cell.size(); ++ord) {
        const uint32_t cell = st.ord_to_cell[ord];
        if (cell < st.cell_seq_mask.size() && (st.cell_seq_mask[cell] & bit) != 0) {
            out_mask[ord] = 1;
        }
    }
}

void llama_kv_cache_louver::on_kv_append_f32(
        int32_t il,
        uint32_t stream,
        llama_seq_id seq_id,
        const uint32_t * cells,
        const llama_pos * positions,
        uint32_t m_tokens,
        const float * const * keys_per_head_f32,
        const float * const * eps_per_head) {
    if (!is_layer_indexed(il) || m_tokens == 0) {
        return;
    }
    auto & ls = layers[map_layer_ids[il]];
    if (stream >= ls.streams.size()) {
        return;
    }
    auto & st = ls.streams[stream];
    const uint64_t bit = seq_bit(seq_id);

    std::vector<int32_t> pos_i32(m_tokens);
    for (uint32_t i = 0; i < m_tokens; ++i) {
        const uint32_t cell = cells ? cells[i] : uint32_t(st.ord_to_cell.size());
        const llama_pos p   = positions ? positions[i] : llama_pos(st.ord_to_cell.size());
        pos_i32[i] = int32_t(p);
        if (cell < kv_size) {
            if (st.cell_seq_mask[cell] == 0) {
                ++st.active_tokens;
            }
            st.cell_pos[cell]      = int32_t(p);
            st.cell_seq_mask[cell] |= bit;
            st.cell_to_ord[cell]   = int32_t(st.ord_to_cell.size());
        }
        st.ord_to_cell.push_back(cell);
    }

    for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
        wukong_louver_append_head_f32(
            st.index, h, keys_per_head_f32[h], m_tokens,
            pos_i32.data(), eps_per_head ? eps_per_head[h] : nullptr);
    }
}

void llama_kv_cache_louver::on_kvarn_group_sealed(
        int32_t il,
        uint32_t stream,
        llama_seq_id seq_id,
        const uint32_t * cells,
        const llama_pos * positions,
        uint32_t valid_tokens_in_group,
        const uint8_t * const * const * k_records_per_head_slice,
        int record_dim,
        int bits,
        int n_slices,
        const float * const * exact_rot_f32_per_head) {
    if (!is_layer_indexed(il) || valid_tokens_in_group == 0) {
        return;
    }
    auto & ls = layers[map_layer_ids[il]];
    if (stream >= ls.streams.size()) {
        return;
    }
    auto & st = ls.streams[stream];
    const uint64_t bit = seq_bit(seq_id);

    std::vector<int32_t> pos_i32(valid_tokens_in_group);
    for (uint32_t i = 0; i < valid_tokens_in_group; ++i) {
        const uint32_t cell = cells ? cells[i] : uint32_t(st.ord_to_cell.size());
        const llama_pos p   = positions ? positions[i] : llama_pos(st.ord_to_cell.size());
        pos_i32[i] = int32_t(p);
        if (cell < kv_size) {
            if (st.cell_seq_mask[cell] == 0) {
                ++st.active_tokens;
            }
            st.cell_pos[cell]      = int32_t(p);
            st.cell_seq_mask[cell] |= bit;
            st.cell_to_ord[cell]   = int32_t(st.ord_to_cell.size());
        }
        st.ord_to_cell.push_back(cell);
    }

    for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
        wukong_louver_append_head_kvarn_group(
            st.index, h, k_records_per_head_slice[h],
            record_dim, bits, n_slices, valid_tokens_in_group,
            pos_i32.data(), exact_rot_f32_per_head ? exact_rot_f32_per_head[h] : nullptr);
    }
}

void llama_kv_cache_louver::sync_dirty_clusters(
        int32_t il,
        uint32_t stream,
        const float * const * head_keys_f32) {
    if (!is_layer_indexed(il)) {
        return;
    }
    auto & ls = layers[map_layer_ids[il]];
    if (stream >= ls.streams.size()) {
        return;
    }
    auto & st = ls.streams[stream];
    for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
        wukong_louver_recompute_dirty_f32(st.index, h, head_keys_f32[h]);
    }
}

size_t llama_kv_cache_louver::louver_memory_bytes() const {
    size_t total = 0;
    for (const auto & ls : layers) {
        for (const auto & st : ls.streams) {
            total += st.index.memory_bytes() +
                     st.cell_pos.size() * sizeof(int32_t) +
                     st.cell_seq_mask.size() * sizeof(uint64_t) +
                     st.cell_to_ord.size() * sizeof(int32_t) +
                     st.ord_to_cell.size() * sizeof(uint32_t);
        }
    }
    return total;
}

bool llama_kv_cache_louver::stream_is_exclusive_for(llama_seq_id seq_id) const {
    if (seq_id < 0 || unified) {
        return n_seq_max == 1;
    }
    return uint32_t(seq_id) < n_stream;
}

// ============================================================================
// llama_memory_i Lifecycle Implementations
// ============================================================================

llama_memory_context_ptr llama_kv_cache_louver::init_batch(
        llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    if (!inner) {
        return std::make_unique<llama_kv_cache_louver_context>(LLAMA_MEMORY_STATUS_SUCCESS);
    }
    return std::make_unique<llama_kv_cache_louver_context>(
        this, inner->init_batch(balloc, n_ubatch, embd_all));
}

llama_memory_context_ptr llama_kv_cache_louver::init_full() {
    if (!inner) {
        return std::make_unique<llama_kv_cache_louver_context>(LLAMA_MEMORY_STATUS_SUCCESS);
    }
    return std::make_unique<llama_kv_cache_louver_context>(this, inner->init_full());
}

llama_memory_context_ptr llama_kv_cache_louver::init_update(llama_context * lctx, bool optimize) {
    if (!inner) {
        return std::make_unique<llama_kv_cache_louver_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
    }
    return std::make_unique<llama_kv_cache_louver_context>(this, inner->init_update(lctx, optimize));
}

uint32_t llama_kv_cache_louver::get_kv_n_stream() const {
    return inner ? inner->get_kv_n_stream() : n_stream;
}

uint32_t llama_kv_cache_louver::get_kv_size() const {
    return inner ? inner->get_kv_size() : kv_size;
}

llama_memory_context_ptr llama_kv_cache_louver::init_kv_batch(const std::vector<llama_ubatch> & ubatches) {
    if (!inner) {
        return std::make_unique<llama_kv_cache_louver_context>(LLAMA_MEMORY_STATUS_SUCCESS);
    }
    return std::make_unique<llama_kv_cache_louver_context>(this, inner->init_kv_batch(ubatches));
}

bool llama_kv_cache_louver::get_can_shift() const {
    return inner ? inner->get_can_shift() : true;
}

llama_memory_i::seq_rm_capability llama_kv_cache_louver::get_seq_rm_capability() const {
    return inner ? inner->get_seq_rm_capability() : seq_rm_capability{};
}

void llama_kv_cache_louver::clear(bool data) {
    if (inner) {
        inner->clear(data);
    }
    for (auto & ls : layers) {
        for (auto & st : ls.streams) {
            st.reset(kv_size);
        }
    }
}

bool llama_kv_cache_louver::can_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    return inner ? inner->can_seq_rm(seq_id, p0, p1) : true;
}

bool llama_kv_cache_louver::seq_rm_plan(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1,
        llama_pos & planned_p0, llama_pos & planned_p1) const {
    if (inner) {
        return inner->seq_rm_plan(seq_id, p0, p1, planned_p0, planned_p1);
    }
    planned_p0 = p0;
    planned_p1 = p1;
    return true;
}

bool llama_kv_cache_louver::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (inner && !inner->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (seq_id < 0) {
        if (p0 <= 0 && p1 < 0) {
            for (auto & ls : layers) {
                for (auto & st : ls.streams) {
                    st.reset(kv_size);
                }
            }
            return true;
        }
    }

    const uint64_t bit = seq_bit(seq_id);
    const int32_t lo = p0 < 0 ? 0 : int32_t(p0);
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : int32_t(p1);

    for (auto & ls : layers) {
        const uint32_t s_begin = (seq_id < 0 || unified) ? 0u : get_stream_for_seq(seq_id);
        const uint32_t s_end   = (seq_id < 0 || unified) ? uint32_t(ls.streams.size()) : (s_begin + 1u);

        for (uint32_t s = s_begin; s < s_end; ++s) {
            auto & st = ls.streams[s];
            if (st.ord_to_cell.empty()) {
                continue;
            }

            // Full clear of this sequence
            if (p0 <= 0 && p1 < 0 && stream_is_exclusive_for(seq_id)) {
                st.reset(kv_size);
                continue;
            }

            for (uint32_t cell = 0; cell < kv_size; ++cell) {
                if (st.cell_seq_mask[cell] == 0) {
                    continue;
                }
                if (seq_id >= 0 && (st.cell_seq_mask[cell] & bit) == 0) {
                    continue;
                }
                if (st.cell_pos[cell] >= lo && st.cell_pos[cell] < hi) {
                    if (seq_id < 0) {
                        st.cell_seq_mask[cell] = 0;
                    } else {
                        st.cell_seq_mask[cell] &= ~bit;
                    }
                    if (st.cell_seq_mask[cell] == 0) {
                        st.cell_pos[cell] = -1;
                        if (st.active_tokens > 0) {
                            --st.active_tokens;
                        }
                        const int32_t ord = st.cell_to_ord[cell];
                        if (ord >= 0 && size_t(ord) < st.ord_to_cell.size()) {
                            for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
                                if (size_t(ord) < st.index.heads[h].token_valid.size()) {
                                    st.index.heads[h].token_valid[ord] = 0;
                                    st.index.heads[h].token_pos[ord]   = -1;
                                }
                            }
                        }
                        st.cell_to_ord[cell] = -1;
                    }
                }
            }

            // Suffix rollback optimization: pop trailing invalidated ordinals cleanly
            uint32_t new_n = uint32_t(st.ord_to_cell.size());
            while (new_n > 0) {
                const uint32_t tail_cell = st.ord_to_cell[new_n - 1];
                if (tail_cell < kv_size && st.cell_seq_mask[tail_cell] == 0) {
                    --new_n;
                } else {
                    break;
                }
            }
            if (new_n < st.ord_to_cell.size()) {
                st.ord_to_cell.resize(new_n);
                for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
                    wukong_louver_rollback_head_f32(st.index, h, new_n, nullptr);
                }
            }

            // Also mark any interior evicted ranges in Louver clusters
            if (p1 >= 0 || new_n > 0) {
                for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
                    auto & hd = st.index.heads[h];
                    for (uint32_t c = 0; c < hd.n_clusters; ++c) {
                        if (hd.leaf_count[c] == 0) {
                            continue;
                        }
                        if (hd.leaf_max_pos[c] < lo || hd.leaf_min_pos[c] >= hi) {
                            continue;
                        }
                        uint16_t live = 0;
                        int32_t min_p = std::numeric_limits<int32_t>::max();
                        int32_t max_p = std::numeric_limits<int32_t>::min();
                        const uint32_t beg = hd.leaf_start[c];
                        const uint32_t end = std::min<uint32_t>(hd.n_tokens, beg + hd.leaf_count[c]);
                        for (uint32_t t = beg; t < end; ++t) {
                            if (hd.token_valid[t]) {
                                ++live;
                                min_p = std::min(min_p, hd.token_pos[t]);
                                max_p = std::max(max_p, hd.token_pos[t]);
                            }
                        }
                        if (live == 0) {
                            hd.leaf_count[c] = 0;
                            hd.leaf_radii[c] = 0.0f;
                            hd.leaf_dirty[c] = 0;
                        } else if (live < hd.leaf_count[c]) {
                            hd.leaf_min_pos[c] = min_p;
                            hd.leaf_max_pos[c] = max_p;
                            hd.leaf_dirty[c]   = 1;
                        }
                    }
                    wukong_louver_rebuild_super(st.index, h);
                }
            }
        }
    }
    return true;
}

bool llama_kv_cache_louver::seq_rm_cell(llama_seq_id seq_id, uint32_t cell_idx) {
    if (inner && !inner->seq_rm_cell(seq_id, cell_idx)) {
        return false;
    }
    if (cell_idx >= kv_size) {
        return true;
    }
    const uint64_t bit = seq_bit(seq_id);
    for (auto & ls : layers) {
        const uint32_t s = get_stream_for_seq(seq_id);
        if (s >= ls.streams.size()) {
            continue;
        }
        auto & st = ls.streams[s];
        if ((st.cell_seq_mask[cell_idx] & bit) == 0) {
            continue;
        }
        st.cell_seq_mask[cell_idx] &= ~bit;
        if (st.cell_seq_mask[cell_idx] == 0) {
            st.cell_pos[cell_idx] = -1;
            if (st.active_tokens > 0) {
                --st.active_tokens;
            }
            const int32_t ord = st.cell_to_ord[cell_idx];
            st.cell_to_ord[cell_idx] = -1;
            if (ord >= 0) {
                for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
                    auto & hd = st.index.heads[h];
                    if (uint32_t(ord) < hd.token_valid.size()) {
                        hd.token_valid[ord] = 0;
                        hd.token_pos[ord]   = -1;
                        const uint32_t c = uint32_t(ord) / st.index.config.block_size;
                        if (c < hd.leaf_dirty.size()) {
                            hd.leaf_dirty[c] = 1;
                        }
                    }
                }
            }
        }
    }
    return true;
}

int llama_kv_cache_louver::cells_at_pos(
        llama_seq_id seq_id, llama_pos pos, uint32_t * cell_indices, int n_max) {
    if (inner) {
        return inner->cells_at_pos(seq_id, pos, cell_indices, n_max);
    }
    if (layers.empty()) {
        return 0;
    }
    const auto & st = layers[0].streams[get_stream_for_seq(seq_id)];
    const uint64_t bit = seq_bit(seq_id);
    int found = 0;
    for (uint32_t cell = 0; cell < kv_size; ++cell) {
        if ((st.cell_seq_mask[cell] & bit) != 0 && st.cell_pos[cell] == int32_t(pos)) {
            if (cell_indices && found < n_max) {
                cell_indices[found] = cell;
            }
            ++found;
        }
    }
    return found;
}

void llama_kv_cache_louver::copy_stream_state(
        uint32_t ssrc, uint32_t sdst, llama_seq_id seq_dst, llama_pos p0, llama_pos p1) {
    const uint64_t dst_bit = seq_bit(seq_dst);
    const int32_t lo = p0 < 0 ? 0 : int32_t(p0);
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : int32_t(p1);

    for (auto & ls : layers) {
        if (ssrc >= ls.streams.size() || sdst >= ls.streams.size()) {
            continue;
        }
        const auto & src = ls.streams[ssrc];
        auto &       dst = ls.streams[sdst];
        dst.index         = src.index; // deep copy of all aligned Louver summaries
        dst.cell_pos      = src.cell_pos;
        dst.cell_to_ord   = src.cell_to_ord;
        dst.ord_to_cell   = src.ord_to_cell;
        dst.cell_seq_mask.assign(kv_size, 0);
        dst.active_tokens = 0;

        for (uint32_t cell = 0; cell < kv_size; ++cell) {
            if (src.cell_seq_mask[cell] != 0 && src.cell_pos[cell] >= lo && src.cell_pos[cell] < hi) {
                dst.cell_seq_mask[cell] = dst_bit;
                ++dst.active_tokens;
            } else {
                dst.cell_pos[cell]    = -1;
                dst.cell_to_ord[cell] = -1;
            }
        }
    }
}

void llama_kv_cache_louver::seq_cp(
        llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (inner) {
        inner->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
    if (seq_id_src == seq_id_dst) {
        return;
    }

    const uint32_t s0 = get_stream_for_seq(seq_id_src);
    const uint32_t s1 = get_stream_for_seq(seq_id_dst);
    if (s0 != s1) {
        copy_stream_state(s0, s1, seq_id_dst, p0, p1);
        return;
    }

    // Unified single-stream copy: share cell ownership in [p0, p1) cleanly
    const uint64_t src_bit = seq_bit(seq_id_src);
    const uint64_t dst_bit = seq_bit(seq_id_dst);
    const int32_t lo = p0 < 0 ? 0 : int32_t(p0);
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : int32_t(p1);
    for (auto & ls : layers) {
        auto & st = ls.streams[s0];
        for (uint32_t cell = 0; cell < kv_size; ++cell) {
            if ((st.cell_seq_mask[cell] & src_bit) != 0 &&
                st.cell_pos[cell] >= lo && st.cell_pos[cell] < hi) {
                st.cell_seq_mask[cell] |= dst_bit;
            }
        }
    }
}

void llama_kv_cache_louver::seq_keep(llama_seq_id seq_id) {
    if (inner) {
        inner->seq_keep(seq_id);
    }
    const uint64_t keep_bit = seq_bit(seq_id);
    const uint32_t keep_s   = get_stream_for_seq(seq_id);

    for (auto & ls : layers) {
        for (uint32_t s = 0; s < ls.streams.size(); ++s) {
            auto & st = ls.streams[s];
            if (!unified && s != keep_s) {
                st.reset(kv_size);
                continue;
            }
            for (uint32_t cell = 0; cell < kv_size; ++cell) {
                if (st.cell_seq_mask[cell] == 0) {
                    continue;
                }
                st.cell_seq_mask[cell] &= keep_bit;
                if (st.cell_seq_mask[cell] == 0) {
                    st.cell_pos[cell] = -1;
                    if (st.active_tokens > 0) {
                        --st.active_tokens;
                    }
                    const int32_t ord = st.cell_to_ord[cell];
                    st.cell_to_ord[cell] = -1;
                    if (ord >= 0) {
                        for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
                            auto & hd = st.index.heads[h];
                            if (uint32_t(ord) < hd.token_valid.size()) {
                                hd.token_valid[ord] = 0;
                                hd.token_pos[ord]   = -1;
                                const uint32_t c = uint32_t(ord) / st.index.config.block_size;
                                if (c < hd.leaf_dirty.size()) {
                                    hd.leaf_dirty[c] = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void llama_kv_cache_louver::seq_add(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (inner) {
        inner->seq_add(seq_id, p0, p1, shift);
    }
    if (shift == 0) {
        return;
    }
    const uint64_t bit = seq_bit(seq_id);
    const int32_t lo = p0 < 0 ? 0 : int32_t(p0);
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : int32_t(p1);

    for (auto & ls : layers) {
        const uint32_t s = get_stream_for_seq(seq_id);
        if (s >= ls.streams.size()) {
            continue;
        }
        auto & st = ls.streams[s];
        // Mark affected Louver clusters dirty because RoPE shift changes key vectors
        for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
            wukong_louver_mark_pos_dirty(st.index, h, lo, hi);
        }
        for (uint32_t cell = 0; cell < kv_size; ++cell) {
            if ((st.cell_seq_mask[cell] & bit) != 0 &&
                st.cell_pos[cell] >= lo && st.cell_pos[cell] < hi) {
                st.cell_pos[cell] += int32_t(shift);
                const int32_t ord = st.cell_to_ord[cell];
                if (ord >= 0) {
                    for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
                        auto & hd = st.index.heads[h];
                        if (uint32_t(ord) < hd.token_pos.size()) {
                            hd.token_pos[ord] = st.cell_pos[cell];
                        }
                    }
                }
            }
        }
    }
}

void llama_kv_cache_louver::seq_div(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (inner) {
        inner->seq_div(seq_id, p0, p1, d);
    }
    if (d <= 1) {
        return;
    }
    const uint64_t bit = seq_bit(seq_id);
    const int32_t lo = p0 < 0 ? 0 : int32_t(p0);
    const int32_t hi = p1 < 0 ? std::numeric_limits<int32_t>::max() : int32_t(p1);
    for (auto & ls : layers) {
        const uint32_t s = get_stream_for_seq(seq_id);
        if (s >= ls.streams.size()) {
            continue;
        }
        auto & st = ls.streams[s];
        for (uint32_t h = 0; h < ls.n_head_kv; ++h) {
            wukong_louver_mark_pos_dirty(st.index, h, lo, hi);
        }
        for (uint32_t cell = 0; cell < kv_size; ++cell) {
            if ((st.cell_seq_mask[cell] & bit) != 0 &&
                st.cell_pos[cell] >= lo && st.cell_pos[cell] < hi) {
                st.cell_pos[cell] /= d;
            }
        }
    }
}

llama_pos llama_kv_cache_louver::seq_pos_min(llama_seq_id seq_id) const {
    if (inner) {
        return inner->seq_pos_min(seq_id);
    }
    if (layers.empty()) {
        return -1;
    }
    const auto & st = layers[0].streams[get_stream_for_seq(seq_id)];
    const uint64_t bit = seq_bit(seq_id);
    llama_pos res = std::numeric_limits<llama_pos>::max();
    bool found = false;
    for (uint32_t cell = 0; cell < kv_size; ++cell) {
        if ((st.cell_seq_mask[cell] & bit) != 0 && st.cell_pos[cell] >= 0) {
            res = std::min<llama_pos>(res, st.cell_pos[cell]);
            found = true;
        }
    }
    return found ? res : -1;
}

llama_pos llama_kv_cache_louver::seq_pos_max(llama_seq_id seq_id) const {
    if (inner) {
        return inner->seq_pos_max(seq_id);
    }
    if (layers.empty()) {
        return -1;
    }
    const auto & st = layers[0].streams[get_stream_for_seq(seq_id)];
    const uint64_t bit = seq_bit(seq_id);
    llama_pos res = -1;
    for (uint32_t cell = 0; cell < kv_size; ++cell) {
        if ((st.cell_seq_mask[cell] & bit) != 0) {
            res = std::max<llama_pos>(res, st.cell_pos[cell]);
        }
    }
    return res;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_louver::memory_breakdown() const {
    return inner ? inner->memory_breakdown() : std::map<ggml_backend_buffer_type_t, size_t>{};
}

llama_kv_memory_stats llama_kv_cache_louver::kv_memory_stats() const {
    return inner ? inner->kv_memory_stats() : llama_kv_memory_stats{};
}

ggml_type llama_kv_cache_louver::get_kv_tail_type() const {
    return inner ? inner->get_kv_tail_type() : GGML_TYPE_COUNT;
}

uint32_t llama_kv_cache_louver::get_kv_tail_group_count() const {
    return inner ? inner->get_kv_tail_group_count() : 0;
}

bool llama_kv_cache_louver::get_kv_tail_coverage(
        uint32_t group_index, llama_seq_id seq_id, llama_kv_tail_coverage_info & out) const {
    return inner ? inner->get_kv_tail_coverage(group_index, seq_id, out) : false;
}

void llama_kv_cache_louver::reset_kv_tail_planner_timing() {
    if (inner) {
        inner->reset_kv_tail_planner_timing();
    }
}

uint64_t llama_kv_cache_louver::get_kv_tail_planner_timing_ns() const {
    return inner ? inner->get_kv_tail_planner_timing_ns() : 0;
}

bool llama_kv_cache_louver::requires_state_for_partial_restore() const {
    return inner ? inner->requires_state_for_partial_restore() : false;
}

bool llama_kv_cache_louver::state_seq_can_save(llama_seq_id seq_id) const {
    return inner ? inner->state_seq_can_save(seq_id) : (seq_id >= 0);
}

bool llama_kv_cache_louver::state_seq_can_restore(llama_seq_id seq_id) const {
    return inner ? inner->state_seq_can_restore(seq_id) : (seq_id >= 0);
}

bool llama_kv_cache_louver::state_seq_can_save(
        llama_seq_id seq_id, llama_state_seq_flags flags) const {
    return inner ? inner->state_seq_can_save(seq_id, flags) : (seq_id >= 0);
}

bool llama_kv_cache_louver::state_seq_can_restore(
        llama_seq_id seq_id, llama_state_seq_flags flags) const {
    return inner ? inner->state_seq_can_restore(seq_id, flags) : (seq_id >= 0);
}

void llama_kv_cache_louver::state_write(
        llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (inner) {
        inner->state_write(io, seq_id, flags);
    }

    io_write_val(io, LLAMA_LOUVER_STATE_MAGIC);
    io_write_val(io, LLAMA_LOUVER_STATE_VERSION);
    io_write_val(io, params);
    io_write_val(io, kv_size);
    io_write_val(io, n_stream);
    const uint32_t n_layers_out = uint32_t(layers.size());
    io_write_val(io, n_layers_out);

    const bool full_state = (seq_id < 0);
    const uint32_t target_s = full_state ? 0u : get_stream_for_seq(seq_id);
    const uint32_t s_count  = full_state ? n_stream : 1u;
    io_write_val(io, uint8_t(full_state ? 1 : 0));
    io_write_val(io, s_count);

    for (const auto & ls : layers) {
        io_write_val(io, ls.il);
        for (uint32_t i = 0; i < s_count; ++i) {
            const uint32_t s = full_state ? i : target_s;
            const auto & st  = ls.streams[s];
            io_write_val(io, s);
            io_write_val(io, st.active_tokens);
            io_write_vec(io, st.cell_pos);
            io_write_vec(io, st.cell_seq_mask);
            io_write_vec(io, st.cell_to_ord);
            io_write_vec(io, st.ord_to_cell);

            std::vector<uint8_t> idx_bytes;
            if (!wukong_louver_serialize_index(st.index, idx_bytes)) {
                throw std::runtime_error("failed to serialize Louver index state");
            }
            io_write_vec(io, idx_bytes);
        }
    }
}

void llama_kv_cache_louver::state_read(
        llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (inner) {
        inner->state_read(io, seq_id, flags);
    }

    uint32_t magic = 0, ver = 0, saved_kv = 0, saved_streams = 0, saved_layers = 0;
    llama_louver_params saved_params;
    io_read_val(io, magic);
    io_read_val(io, ver);
    if (magic != LLAMA_LOUVER_STATE_MAGIC || ver != LLAMA_LOUVER_STATE_VERSION) {
        throw std::runtime_error("incompatible Louver KV cache state header");
    }
    io_read_val(io, saved_params);
    io_read_val(io, saved_kv);
    io_read_val(io, saved_streams);
    io_read_val(io, saved_layers);
    if (saved_kv != kv_size || saved_layers != layers.size() || saved_streams == 0 || saved_streams > n_stream) {
        throw std::runtime_error("incompatible Louver KV cache geometry");
    }

    uint8_t saved_full = 0;
    uint32_t s_count = 0;
    io_read_val(io, saved_full);
    io_read_val(io, s_count);
    if (s_count == 0 || s_count > n_stream) {
        throw std::runtime_error("invalid Louver stream count in state");
    }

    auto staged = std::make_shared<std::vector<layer_state>>(layers);
    const uint32_t dst_stream_single = get_stream_for_seq(seq_id);
    const uint64_t dst_seq_bit = seq_bit(seq_id);

    for (uint32_t li = 0; li < saved_layers; ++li) {
        uint32_t il = 0;
        io_read_val(io, il);
        if (il != (*staged)[li].il) {
            throw std::runtime_error("mismatched Louver layer id in state");
        }
        for (uint32_t i = 0; i < s_count; ++i) {
            uint32_t saved_s = 0;
            io_read_val(io, saved_s);
            const uint32_t dst_s = (seq_id < 0) ? saved_s : dst_stream_single;
            if (dst_s >= (*staged)[li].streams.size()) {
                throw std::runtime_error("Louver stream index out of range");
            }
            auto & st = (*staged)[li].streams[dst_s];
            io_read_val(io, st.active_tokens);
            io_read_vec(io, st.cell_pos);
            io_read_vec(io, st.cell_seq_mask);
            io_read_vec(io, st.cell_to_ord);
            io_read_vec(io, st.ord_to_cell);

            if (seq_id >= 0 && dst_seq_bit != 0) {
                for (uint64_t & mask : st.cell_seq_mask) {
                    if (mask != 0) {
                        mask = dst_seq_bit;
                    }
                }
            }

            std::vector<uint8_t> idx_bytes;
            io_read_vec(io, idx_bytes);
            if (!wukong_louver_deserialize_index(idx_bytes.data(), idx_bytes.size(), st.index)) {
                throw std::runtime_error("corrupt Louver index payload in state");
            }
        }
    }

    io.on_commit([this, staged]() mutable {
        layers = std::move(*staged);
    });
}

// ============================================================================
// llama_kv_cache_louver_context
// ============================================================================

llama_kv_cache_louver_context::llama_kv_cache_louver_context(
        llama_kv_cache_louver * owner_in,
        llama_memory_context_ptr inner_ctx_in) :
    owner(owner_in),
    inner_ctx(std::move(inner_ctx_in)) {}

llama_kv_cache_louver_context::llama_kv_cache_louver_context(llama_memory_status status) :
    fallback_status(status) {}

bool llama_kv_cache_louver_context::next() {
    return inner_ctx ? inner_ctx->next() : false;
}

bool llama_kv_cache_louver_context::apply() {
    return inner_ctx ? inner_ctx->apply() : true;
}

void llama_kv_cache_louver_context::graph_compute_start() {
    if (inner_ctx) {
        inner_ctx->graph_compute_start();
    }
}

void llama_kv_cache_louver_context::graph_compute_finish(ggml_status status) {
    if (inner_ctx) {
        inner_ctx->graph_compute_finish(status);
    }
}

llama_memory_status llama_kv_cache_louver_context::get_status() const {
    return inner_ctx ? inner_ctx->get_status() : fallback_status;
}

const llama_ubatch & llama_kv_cache_louver_context::get_ubatch() const {
    return inner_ctx ? inner_ctx->get_ubatch() : empty_ubatch;
}
