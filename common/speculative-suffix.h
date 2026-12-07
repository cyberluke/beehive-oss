// Session-local adaptive suffix tree speculative decoding for BeeLlama.cpp.
//
// Suffix tree structure and open-addressing Int32Map adapted from
// Snowflake Inc.'s ArcticInference suffix_decoding (Apache-2.0 license).

#pragma once

#include "llama.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_sampler;
struct llama_vocab;

struct common_suffix_cost_params {
    int32_t max_spec_tokens           = 16;    // hard upper bound on drafted tokens per step
    int32_t min_spec_tokens           = 0;     // minimum draft length (0 permits adaptive skip)
    int32_t max_depth                 = 64;    // max suffix match depth stored in trie
    float   max_spec_factor           = 1.0f;  // ArcticInference match_len * factor + offset cap
    float   max_spec_offset           = 0.0f;
    float   min_token_prob            = 0.1f;  // prune candidate branches below this cumulative prob
    bool    use_tree_spec             = true;  // explore multi-branch candidate tree before choosing best path
    bool    grammar_filter            = true;  // prune/validate candidates with active grammar
    bool    grammar_force             = true;  // emit deterministically forced single-token continuations
    bool    allow_llg_ff              = false; // allow llg_compute_ff_tokens (opt-in BEEHIVE_LLG_FF)
    float   verify_cost_per_token     = 0.08f; // batched verification cost per extra draft token (decode units)
    float   rollback_cost             = 0.12f; // expected KV/recurrent rollback cost when mismatch occurs
    float   checkpoint_cost           = 0.50f; // amortized full checkpoint capture + restore penalty
    float   min_net_gain              = 0.05f; // minimum expected net gain G(L) required to draft
    uint32_t rs_rollback_limit        = 0;     // in-place rollback bound (0 when FULL or unknown)
    bool    rollback_always_checkpoints = false; // true for COMMON_CONTEXT_SEQ_RM_TYPE_FULL
};

struct common_suffix_grammar_hooks {
    bool active = false;

    const uint32_t * valid_mask          = nullptr;
    size_t           valid_mask_words    = 0;
    uint32_t         valid_allowed_count = 0;

    // Step-0 validity predicate (O(1) bitmask check when LLGuidance mask is available).
    std::function<bool(llama_token)> is_token_allowed;

    // Validate candidate prefix tokens[0..n_tokens-1] from current grammar state.
    // Returns number of leading grammar-valid tokens.
    std::function<int32_t(const llama_token * tokens, int32_t n_tokens)> validate_prefix;

    // Return deterministically forced single-token continuations from current grammar state.
    std::function<int32_t(llama_token * out_tokens, int32_t max_tokens)> get_forced_tokens;
};

// Build grammar hooks from an active llama_sampler (LLGuidance or GBNF).
// Caller retains ownership of `grmr` and must keep it alive while hooks are used.
common_suffix_grammar_hooks common_suffix_make_grammar_hooks(
        struct llama_sampler * grmr,
        const struct llama_vocab * vocab,
        bool allow_llg_ff = false);

struct common_suffix_stats {
    uint64_t n_drafts          = 0;
    uint64_t n_drafted_tokens  = 0;
    uint64_t n_accepted_tokens = 0;
    uint64_t n_rollbacks       = 0;
    uint64_t n_forced_tokens   = 0;
    uint64_t n_grammar_pruned  = 0;
    float    ewma_accept_mult  = 1.0f;
};

struct common_suffix_draft {
    std::vector<llama_token> tokens;       // selected linear draft tokens (length L_spec)
    std::vector<float>       probs;        // cumulative survival probability per drafted token
    std::vector<uint8_t>     forced;       // 1 if token was deterministically forced by grammar

    // Multi-branch candidate tree explored before best-path extraction (for diagnostics/tests).
    std::vector<llama_token> tree_tokens;
    std::vector<int32_t>     tree_parents;
    std::vector<float>       tree_probs;

    int32_t match_len               = 0;
    int32_t forced_prefix_len       = 0;
    float   expected_accepted       = 0.0f;
    float   expected_cost           = 0.0f;
    float   net_gain                = 0.0f;
    bool    used_checkpoint_penalty = false;
};

// Path-compressed Suffix Tree over int32 token sequences.
class common_suffix_tree {
public:
    struct Group;

    struct Node {
        int64_t count = 0;
        int32_t token = 0;
        int32_t length = 0;
        int32_t ref_seq = -1;
        int32_t ref_idx = -1;

        std::unordered_map<int32_t, int32_t> endpoints;
        Node * parent = nullptr;

        struct ChildMap {
            struct Slot {
                int32_t key = 0;
                std::unique_ptr<Node> value;
            };
            std::vector<Slot> slots;
            std::vector<uint8_t> states; // 0=empty, 1=occupied, 2=deleted
            size_t count_used = 0;
            size_t tombstones = 0;

            ChildMap();
            size_t size() const { return count_used; }
            bool empty() const { return count_used == 0; }
            Node * find_ptr(int32_t key) const;
            bool contains(int32_t key) const { return find_ptr(key) != nullptr; }
            std::unique_ptr<Node> & operator[](int32_t key);
            void emplace(int32_t key, Node * ptr);
            std::unique_ptr<Node> release(int32_t key);
            void erase(int32_t key);
            void clear();

            template <typename Fn>
            void for_each(Fn && fn) const {
                for (size_t i = 0; i < slots.size(); ++i) {
                    if (states[i] == 1) {
                        fn(slots[i].key, slots[i].value.get());
                    }
                }
            }
        } children;

        Node * next_sibling = nullptr;
        Node * prev_sibling = nullptr;
        Node * head_child   = nullptr;
        Node * tail_child   = nullptr;
        std::shared_ptr<Group> group;

        Node() = default;
        Node(int64_t c, int32_t tok, int32_t len, int32_t rseq, int32_t ridx)
            : count(c), token(tok), length(len), ref_seq(rseq), ref_idx(ridx) {}
    };

    struct Group {
        Node * head = nullptr;
        Group * next = nullptr;
        Group * prev = nullptr;

        explicit Group(Node * h) : head(h) {}
    };

    explicit common_suffix_tree(int32_t max_depth = 64);
    ~common_suffix_tree();

    common_suffix_tree(const common_suffix_tree &) = delete;
    common_suffix_tree & operator=(const common_suffix_tree &) = delete;
    common_suffix_tree(common_suffix_tree &&) noexcept = default;
    common_suffix_tree & operator=(common_suffix_tree &&) noexcept = default;

    void append(int32_t seq_id, llama_token token);
    void extend(int32_t seq_id, const llama_token * tokens, size_t n_tokens);
    void remove(int32_t seq_id);
    void clear();

    int32_t max_depth() const { return max_depth_; }
    size_t  num_seqs() const { return seqs_.size(); }
    size_t  seq_len(int32_t seq_id) const;
    bool    has_seq(int32_t seq_id) const { return seqs_.find(seq_id) != seqs_.end(); }
    size_t  estimate_memory() const;

    // Match the longest/best suffix of context[0..n_context-1] and return candidate tree/path.
    struct MatchResult {
        Node * node = nullptr;
        int32_t idx = -1;
    };

    MatchResult match_context(const llama_token * context, size_t n_context) const;

    // Extract single greedy highest-frequency path starting from (node, idx).
    void speculate_path(
            Node * node,
            int32_t idx,
            int32_t max_spec_tokens,
            float min_token_prob,
            const common_suffix_grammar_hooks * grammar,
            std::vector<llama_token> & out_tokens,
            std::vector<float> & out_probs,
            uint64_t * out_pruned = nullptr) const;

    // Explore multi-branch candidate tree starting from (node, idx).
    void speculate_tree(
            Node * node,
            int32_t idx,
            int32_t max_nodes,
            float min_token_prob,
            const common_suffix_grammar_hooks * grammar,
            std::vector<llama_token> & out_tokens,
            std::vector<int32_t> & out_parents,
            std::vector<float> & out_probs,
            uint64_t * out_pruned = nullptr) const;

    // Verify all structural invariants; returns empty string on success or error detail.
    std::string check_integrity() const;

private:
    int32_t max_depth_;
    std::unique_ptr<Node> root_;
    std::unordered_map<int32_t, std::vector<int32_t>> seqs_;
    std::unordered_map<int32_t, std::deque<Node *>> active_nodes_;

    std::string check_node_integrity(const Node * node) const;
};

// Strictly session-isolated adaptive suffix speculative controller.
// Each session owns a private suffix tree (single seq_id = 0) and never reads
// or leaks tokens from any other session.
class common_suffix_session {
public:
    explicit common_suffix_session(const common_suffix_cost_params & params = {});

    void set_params(const common_suffix_cost_params & params);
    const common_suffix_cost_params & params() const { return params_; }
    const common_suffix_stats & stats() const { return stats_; }
    const std::vector<llama_token> & committed_tokens() const { return committed_tokens_; }

    // Reset session completely for a new request/prompt (wipes prior session history).
    void reset(const llama_token * prompt, size_t n_prompt);

    // Synchronize the isolated tree with verified history tokens[0..n_tokens-1].
    // Appends only newly verified tokens when extending; cleanly rolls back/rebuilds
    // if tokens shrunk or diverged.
    void sync_history(const llama_token * tokens, size_t n_tokens);

    // Generate adaptive draft using variable-length suffix matching, multi-branch
    // candidate tree exploration, explicit cost model L_spec selection, and
    // optional LLGuidance / GBNF grammar + forced-token hooks.
    common_suffix_draft speculate(
            const llama_token * context,
            size_t n_context,
            int32_t n_max_override = -1,
            const common_suffix_grammar_hooks * grammar = nullptr);

    // Record verification outcome to calibrate adaptive cost model.
    void observe_accept(size_t n_accepted, size_t n_drafted);

    // Binary checkpoint serialization for hybrid GDN / recurrent rollback.
    void serialize(std::vector<uint8_t> & out) const;
    static bool validate_serialized(const uint8_t * data, size_t size);
    bool deserialize(const uint8_t * data, size_t size);

    std::string check_integrity() const { return tree_.check_integrity(); }

private:
    common_suffix_cost_params params_;
    common_suffix_tree        tree_;
    std::vector<llama_token>  committed_tokens_;
    common_suffix_stats       stats_;
    float                     last_expected_accepted_ = 0.0f;
    size_t                    last_drafted_count_     = 0;

    float compute_net_gain(
            int32_t L,
            float expected_acc,
            float p_all_accepted,
            bool * out_used_ckpt) const;
};
