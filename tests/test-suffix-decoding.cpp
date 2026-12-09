#include "common.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "sampling.h"
#include "speculative.h"
#include "speculative-suffix.h"

#undef NDEBUG
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifdef assert
#undef assert
#endif
#define assert(cond)                                                                      \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "ASSERT FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::fflush(stderr);                                                          \
            std::fflush(stdout);                                                          \
            std::abort();                                                                 \
        }                                                                                 \
    } while (0)

namespace {

static std::vector<llama_token> tokenize_simple(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> tokens(text.size() + 16);
    const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), false, true);
    assert(n >= 0);
    tokens.resize((size_t) n);
    return tokens;
}

static void test_batch_clear(llama_batch & batch) {
    batch.n_tokens = 0;
}

static void test_batch_add(llama_batch & batch, llama_token id, llama_pos pos, llama_seq_id seq_id, bool logits) {
    const int32_t i = batch.n_tokens;
    batch.token[i]     = id;
    batch.pos[i]       = pos;
    batch.n_seq_id[i]  = 1;
    batch.seq_id[i][0] = seq_id;
    batch.logits[i]    = logits ? 1 : 0;
    batch.n_tokens++;
}

static std::string find_qwen35_vocab_path(int argc, char ** argv) {
    if (argc > 1 && argv[1] && std::filesystem::exists(argv[1])) {
        return argv[1];
    }
    for (const char * cand : {
            "models/ggml-vocab-qwen35.gguf",
            "../models/ggml-vocab-qwen35.gguf",
            "../../models/ggml-vocab-qwen35.gguf" }) {
        if (std::filesystem::exists(cand)) {
            return cand;
        }
    }
    return "";
}

// ---------------------------------------------------------------------------
// Synthetic tiny Llama & Qwen3.5 (hybrid GDN + full attention) model builder
// ---------------------------------------------------------------------------

struct synthetic_tensor_params {
    size_t seed;
    float  stdev;
};

static void fill_synthetic_tensor(struct ggml_tensor * tensor, void * userdata) {
    const auto & p = *static_cast<const synthetic_tensor_params *>(userdata);
    std::mt19937 gen(static_cast<uint32_t>(p.seed ^ std::hash<std::string>{}(tensor->name)));
    std::normal_distribution<float> dist(0.0f, p.stdev);

    const size_t n = ggml_nelements(tensor);
    std::vector<float> tmp(n);
    const bool is_ssm_a = std::strstr(tensor->name, "ssm_a") != nullptr;
    for (size_t i = 0; i < n; ++i) {
        float v = dist(gen);
        if (is_ssm_a) {
            v = -std::fabs(v);
        }
        tmp[i] = v;
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(n);
        for (size_t i = 0; i < n; ++i) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else {
        assert(false && "unexpected synthetic tensor type");
    }
}

static llama_model * create_synthetic_model(const std::string & arch, uint32_t n_vocab = 64) {
    struct gguf_context * gctx = gguf_init_empty();
    assert(gctx != nullptr);

    const uint32_t n_ctx       = 256;
    const uint32_t n_embd      = 128;
    const uint32_t n_head      = 2;
    const uint32_t n_head_kv   = 2;
    const uint32_t n_embd_head = n_embd / n_head;
    const uint32_t n_ff        = 256;
    const uint32_t n_layer     = 2;

    auto kv = [&](const char * suffix) { return arch + "." + suffix; };

    gguf_set_val_str(gctx, "general.architecture", arch.c_str());
    gguf_set_val_u32(gctx, kv("vocab_size").c_str(), n_vocab);
    gguf_set_val_u32(gctx, kv("context_length").c_str(), n_ctx);
    gguf_set_val_u32(gctx, kv("embedding_length").c_str(), n_embd);
    gguf_set_val_u32(gctx, kv("block_count").c_str(), n_layer);
    gguf_set_val_u32(gctx, kv("feed_forward_length").c_str(), n_ff);
    gguf_set_val_u32(gctx, kv("attention.head_count").c_str(), n_head);
    gguf_set_val_u32(gctx, kv("attention.head_count_kv").c_str(), n_head_kv);
    gguf_set_val_u32(gctx, kv("attention.key_length").c_str(), n_embd_head);
    gguf_set_val_u32(gctx, kv("attention.value_length").c_str(), n_embd_head);
    gguf_set_val_u32(gctx, kv("rope.dimension_count").c_str(), n_embd_head);
    gguf_set_val_f32(gctx, kv("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);

    {
        gguf_set_val_str(gctx, "tokenizer.ggml.model", "test");
        std::vector<std::string> tok_names(n_vocab);
        std::vector<const char *> tok_ptrs(n_vocab);
        std::vector<float> tok_scores(n_vocab, 0.0f);
        for (uint32_t i = 0; i < n_vocab; ++i) {
            tok_names[i] = "tok_" + std::to_string(i);
            tok_ptrs[i]  = tok_names[i].c_str();
        }
        gguf_set_arr_str(gctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
        gguf_set_arr_data(gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    }

    if (arch == "qwen35") {
        gguf_set_val_u32(gctx, kv("full_attention_interval").c_str(), 2);
        gguf_set_val_u32(gctx, kv("ssm.inner_size").c_str(), 256);
        gguf_set_val_u32(gctx, kv("ssm.conv_kernel").c_str(), 4);
        gguf_set_val_u32(gctx, kv("ssm.state_size").c_str(), 128);
        gguf_set_val_u32(gctx, kv("ssm.time_step_rank").c_str(), n_head);
        gguf_set_val_u32(gctx, kv("ssm.group_count").c_str(), 2);
        std::vector<uint32_t> sections = {
            n_embd_head / 4, n_embd_head / 4, n_embd_head / 4, n_embd_head / 4
        };
        gguf_set_arr_data(gctx, kv("rope.dimension_sections").c_str(),
                          GGUF_TYPE_UINT32, sections.data(), sections.size());
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.progress_callback = [](float, void *) { return true; };

    synthetic_tensor_params tparams = { 42, 0.05f };
    llama_model * model = llama_model_init_from_user(gctx, fill_synthetic_tensor, &tparams, mparams);
    gguf_free(gctx);
    assert(model != nullptr);
    return model;
}

// ---------------------------------------------------------------------------
// Test 1: Suffix trie accuracy, structural integrity, and multi-branch selection
// ---------------------------------------------------------------------------
static void test_suffix_trie_accuracy_and_tree() {
    common_suffix_tree tree(16);

    // Sequence 0 has repeated tool-call patterns plus competing branches:
    // After prefix [10, 20]:
    //   Branch A: [30, 40] occurs 3 times, then diverges ([51], [52], [53]) -> expected acc = 3/5 + 3/5 = 1.2 (stops at branch)
    //   Branch B: [60, 61, 62, 63, 64, 65] occurs 2 times identically -> expected acc = 2/5 * 6 = 2.4!
    std::vector<llama_token> seq0;
    for (int i = 0; i < 3; ++i) {
        seq0.insert(seq0.end(), {99, 1, 2, 3, 10, 20, 30, 40, 51 + i});
    }
    for (int i = 0; i < 2; ++i) {
        seq0.insert(seq0.end(), {99, 1, 2, 3, 10, 20, 60, 61, 62, 63, 64, 65});
    }
    tree.extend(0, seq0.data(), seq0.size());
    assert(tree.check_integrity().empty());
    assert(tree.num_seqs() == 1);
    assert(tree.seq_len(0) == seq0.size());

    // Exact longest suffix match for [10, 20, 60, 61]
    const std::vector<llama_token> q1 = {10, 20, 60, 61};
    auto m1 = tree.match_context(q1.data(), q1.size());
    assert(m1.node != nullptr);

    std::vector<llama_token> path_toks;
    std::vector<float> path_probs;
    tree.speculate_path(m1.node, m1.idx, 4, 0.1f, nullptr, path_toks, path_probs);
    assert((path_toks == std::vector<llama_token>{62, 63, 64, 65}));

    // Multi-branch session: tree spec beats greedy head_child at [99, 1, 2, 3, 10, 20]
    common_suffix_cost_params greedy_p;
    greedy_p.max_spec_tokens = 8;
    greedy_p.use_tree_spec   = false;
    greedy_p.min_token_prob  = 0.1f;
    common_suffix_session greedy_sess(greedy_p);
    greedy_sess.reset(seq0.data(), seq0.size());

    common_suffix_cost_params tree_p = greedy_p;
    tree_p.use_tree_spec = true;
    common_suffix_session tree_sess(tree_p);
    tree_sess.reset(seq0.data(), seq0.size());

    const std::vector<llama_token> q_branch = {99, 1, 2, 3, 10, 20};
    auto d_greedy = greedy_sess.speculate(q_branch.data(), q_branch.size());
    auto d_tree   = tree_sess.speculate(q_branch.data(), q_branch.size());

    assert(!d_greedy.tokens.empty() && d_greedy.tokens[0] == 30);
    assert(d_tree.tokens.size() >= 6);
    assert(d_tree.tokens[0] == 60 && d_tree.tokens[5] == 65);
    assert(d_tree.net_gain > d_greedy.net_gain);
    assert(!d_tree.tree_tokens.empty());

    // Structural integrity under append + remove across multiple internal seq_ids
    std::vector<llama_token> seq1 = {10, 20, 30, 70, 71, 72};
    tree.extend(1, seq1.data(), seq1.size());
    assert(tree.check_integrity().empty());
    tree.remove(0);
    assert(tree.check_integrity().empty());
    assert(!tree.has_seq(0) && tree.has_seq(1));
    tree.remove(1);
    assert(tree.check_integrity().empty());
    assert(tree.num_seqs() == 0);

    std::printf("[PASS] test_suffix_trie_accuracy_and_tree\n");
}

// ---------------------------------------------------------------------------
// Test 2: Adaptive L_spec driven by explicit cost model & online calibration
// ---------------------------------------------------------------------------
static void test_adaptive_cost_model() {
    std::vector<llama_token> prompt;
    // Unambiguous long repeated template: 8-token pattern repeated 4 times
    for (int r = 0; r < 4; ++r) {
        for (int t = 1; t <= 8; ++t) {
            prompt.push_back(200 + t);
        }
    }
    // Ambiguous noisy 1-token prefix [300 -> 301..310]
    for (int i = 0; i < 10; ++i) {
        prompt.push_back(300);
        prompt.push_back(301 + i);
    }

    common_suffix_cost_params params;
    params.max_spec_tokens       = 16;
    params.verify_cost_per_token = 0.08f;
    params.rollback_cost         = 0.12f;
    params.checkpoint_cost       = 1.20f;
    params.min_net_gain          = 0.05f;
    params.rs_rollback_limit     = 4; // in-place rollback only up to 4 tokens

    common_suffix_session sess(params);
    sess.reset(prompt.data(), prompt.size());

    // Case A: unseen prose context -> L_spec == 0
    const std::vector<llama_token> unseen = {900, 901, 902, 903};
    auto d_unseen = sess.speculate(unseen.data(), unseen.size());
    assert(d_unseen.tokens.empty());

    // Case B: noisy 10-way branch at [300] (p=0.1) -> net gain <= 0 -> L_spec == 0
    const std::vector<llama_token> noisy = {300};
    auto d_noisy = sess.speculate(noisy.data(), noisy.size());
    assert(d_noisy.tokens.empty());

    // Case C: deterministic repeated template [201, 202] -> L_spec == 6 (203..208),
    // checkpoint penalty is 0 when p == 1.0 (no mismatch rollback expected), wait:
    // checkpoint capture still pays 0.35 * checkpoint_cost if L > rs_rollback_limit (4).
    // With checkpoint_cost = 1.20 -> 0.35 * 1.20 = 0.42 < gain of 2 extra tokens (2*(1-0.08)=1.84).
    const std::vector<llama_token> match_ctx = {201, 202};
    auto d_det = sess.speculate(match_ctx.data(), match_ctx.size());
    assert(d_det.tokens.size() == 2); // match_len=2 caps cand_limit to 2*1.0=2!

    // With 4-token match [201,202,203,204] -> cand_limit=4 <= rs_rollback_limit=4 -> no checkpoint penalty!
    const std::vector<llama_token> match4 = {201, 202, 203, 204};
    auto d_m4 = sess.speculate(match4.data(), match4.size());
    assert(d_m4.tokens.size() == 4);
    assert(!d_m4.used_checkpoint_penalty);

    // Case D: verify rs_rollback_limit bounds moderate-gain paths vs high-checkpoint cost
    // Add partial divergence at pos 5..6 so L=4 has positive gain inside rs_rollback_limit,
    // while L>4 triggers high checkpoint_cost and gets clipped to <= rs_rollback_limit.
    std::vector<llama_token> bounded_prompt;
    for (int r = 0; r < 6; ++r) {
        bounded_prompt.insert(bounded_prompt.end(), {400, 401, 402, 403, 404, 405, 406, 407, 408});
    }
    // Inject uncertainty at token 409 (3 different endings)
    for (int r = 0; r < 3; ++r) {
        bounded_prompt.insert(bounded_prompt.end(), {400, 401, 402, 403, 404, 405, 406, 407, 408, 410 + r});
    }
    params.rs_rollback_limit = 4;
    params.checkpoint_cost   = 2.50f;
    sess.set_params(params);
    sess.reset(bounded_prompt.data(), bounded_prompt.size());
    const std::vector<llama_token> q_400 = {400, 401, 402, 403, 404};
    auto d_bounded = sess.speculate(q_400.data(), q_400.size());
    assert(!d_bounded.tokens.empty());
    assert(d_bounded.tokens.size() <= 4); // clipped at rs_rollback_limit to avoid 2.50 checkpoint penalty!

    // Case E: online calibration drops L_spec when repeated rejections occur
    params.checkpoint_cost = 0.0f;
    params.rs_rollback_limit = 0;
    params.rollback_always_checkpoints = false;
    sess.set_params(params);
    sess.reset(prompt.data(), prompt.size());
    for (int i = 0; i < 12; ++i) {
        auto d = sess.speculate(match4.data(), match4.size());
        (void) d;
        sess.observe_accept(0, 4);
    }
    assert(sess.stats().ewma_accept_mult < 0.4f);
    assert(sess.stats().n_rollbacks == 12);

    std::printf("[PASS] test_adaptive_cost_model\n");
}

// ---------------------------------------------------------------------------
// Test 3: Strict multi-session isolation & checkpoint serialization rollback
// ---------------------------------------------------------------------------
static void test_multi_session_isolation_and_checkpoint() {
    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SUFFIX };
    sp.suffix.n_max = 16;
    sp.suffix.min_net_gain = 0.01f;

    common_speculative_ptr spec(common_speculative_init(sp, 2));
    assert(spec != nullptr);
    assert(common_speculative_n_max(spec.get()) == 16);
    assert(common_speculative_adaptive_dm_supported(spec.get()));
    assert(!common_speculative_adaptive_dm_gate_only(spec.get()));

    const llama_tokens secret_prompt = {11, 22, 33, 44, 55, 66, 11, 22, 33, 44, 55, 66};
    const llama_tokens s0_query      = {11, 22, 33, 44, 55, 66, 11, 22, 33, 44, 55, 66, 11, 22, 33};
    const llama_tokens query_prompt  = {11, 22, 33};
    common_speculative_begin(spec.get(), 0, secret_prompt);
    common_speculative_begin(spec.get(), 1, query_prompt);

    // Session 0 must match its own prompt continuation [55, 66]
    llama_tokens out0;
    {
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 8;
        dp.id_last  = 44;
        dp.prompt   = &s0_query;
        dp.result   = &out0;
    }
    common_speculative_draft(spec.get());
    assert(out0.size() >= 2 && out0[0] == 55 && out0[1] == 66);

    // Session 1 has ONLY {11, 22, 33, 44} -> ZERO cross-session leakage from Session 0!
    llama_tokens out1;
    {
        auto & dp = common_speculative_get_draft_params(spec.get(), 1);
        dp.drafting = true;
        dp.n_max    = 8;
        dp.id_last  = 44;
        dp.prompt   = &query_prompt;
        dp.result   = &out1;
    }
    common_speculative_draft(spec.get());
    assert(out1.empty());

    // Capture checkpoint of Session 0 before advancing with new tokens
    std::vector<uint8_t> ckpt_s0;
    assert(common_speculative_get_state(spec.get(), 0, ckpt_s0));
    assert(common_speculative_validate_state(spec.get(), 0, ckpt_s0));

    // Advance Session 0 with new pattern {77, 78, 88, 99, 77}
    llama_tokens extended = s0_query;
    extended.insert(extended.end(), {44, 77, 78, 88, 99, 77});
    llama_tokens out_ext;
    {
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 8;
        dp.id_last  = 78;
        dp.prompt   = &extended;
        dp.result   = &out_ext;
    }
    common_speculative_draft(spec.get());
    assert((out_ext == llama_tokens{88, 99}));

    // Roll back Session 0 via checkpoint restore -> {77, 88, 99} must vanish completely
    auto * plan = common_speculative_prepare_state(spec.get(), 0, ckpt_s0.data(), ckpt_s0.size());
    assert(plan != nullptr);
    common_speculative_state_restore_plan_commit(plan);
    common_speculative_state_restore_plan_free(plan);

    llama_tokens probe_after_rb = s0_query;
    probe_after_rb.push_back(44);
    llama_tokens out_after_rb;
    {
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 8;
        dp.id_last  = 77;
        dp.prompt   = &probe_after_rb;
        dp.result   = &out_after_rb;
    }
    common_speculative_draft(spec.get());
    assert(out_after_rb.empty());

    // Reusing slot 0 for a brand new request via begin() must wipe Session 0's previous text
    const llama_tokens new_req = {500, 501, 502};
    common_speculative_begin(spec.get(), 0, new_req);
    llama_tokens out_new;
    {
        auto & dp = common_speculative_get_draft_params(spec.get(), 0);
        dp.drafting = true;
        dp.n_max    = 8;
        dp.id_last  = 44;
        dp.prompt   = &query_prompt;
        dp.result   = &out_new;
    }
    common_speculative_draft(spec.get());
    assert(out_new.empty());

    // Wide-64 check: DRAFT_SUFFIX proposes > 16 tokens when n_max = 64
    {
        common_params_speculative sp64;
        sp64.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SUFFIX };
        sp64.suffix.n_max = 64;
        sp64.suffix.max_spec_factor = 4.0f;
        sp64.suffix.min_net_gain = 0.01f;
        common_speculative_ptr spec64(common_speculative_init(sp64, 1));
        assert(spec64 != nullptr);
        assert(common_speculative_n_max(spec64.get()) == 64);

        llama_tokens wide_prompt;
        for (int t = 100; t < 180; ++t) {
            wide_prompt.push_back(t);
        }
        for (int t = 100; t < 112; ++t) {
            wide_prompt.push_back(t);
        }
        common_speculative_begin(spec64.get(), 0, wide_prompt);
        llama_tokens out64;
        {
            auto & dp = common_speculative_get_draft_params(spec64.get(), 0);
            dp.drafting = true;
            dp.n_max    = 64;
            dp.id_last  = 112;
            dp.prompt   = &wide_prompt;
            dp.result   = &out64;
        }
        common_speculative_draft(spec64.get());
        assert(out64.size() > 16 && out64.size() <= 64);
        assert(out64[0] == 113);
    }

    std::printf("[PASS] test_multi_session_isolation_and_checkpoint\n");
}

// ---------------------------------------------------------------------------
// Test 4: LLGuidance grammar filtering + forced single-token parity
// ---------------------------------------------------------------------------
static void test_llguidance_grammar_and_forced_tokens(const std::string & vocab_path) {
    if (vocab_path.empty()) {
        std::printf("[SKIP] test_llguidance_grammar_and_forced_tokens (vocab not found)\n");
        return;
    }

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path.c_str(), mp);
    assert(model != nullptr);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    assert(vocab != nullptr);

    const char * schema = R"json({
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["start_inference", "stop_inference"]},
            "threads": {"type": "integer"}
        },
        "required": ["action", "threads"],
        "additionalProperties": false
    })json";

    llama_sampler * llg = llama_sampler_init_llg(vocab, "json_schema", schema);
    assert(llg != nullptr);

    // 4a. Check LLGuidance forced-token continuations (both exact allowed==1 and ff_tokens)
    {
        // Exact allowed==1 forced-token parity test using a deterministic grammar transition
        // where only one token ID is valid in the entire vocabulary.
        const char * lark_exact = "start: /\\{\"a\":\"start_inference\"/";
        llama_sampler * llg_exact = llama_sampler_init_llg(vocab, "lark", lark_exact);
        assert(llg_exact != nullptr);

        // Advance past "{\"a\":\"start_infer" so "ence" + "\"" has unique single-token completion(s)
        const std::vector<llama_token> pfx = tokenize_simple(vocab, "{\"a\":\"start_infer");
        for (llama_token tok : pfx) {
            llama_sampler_accept(llg_exact, tok);
        }

        llama_sampler * llg_ref = llama_sampler_clone(llg_exact);
        auto hooks_exact = common_suffix_make_grammar_hooks(llg_exact, vocab, false);
        assert(hooks_exact.active);
        assert(hooks_exact.get_forced_tokens != nullptr);

        std::vector<llama_token> forced_exact(16);
        const int32_t n_exact = hooks_exact.get_forced_tokens(forced_exact.data(), 16);
        forced_exact.resize(n_exact > 0 ? (size_t) n_exact : 0);
        assert(n_exact >= 1);

        // Verify forced-token parity: every forced token MUST be the sole valid token under full-vocab llg_ref
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        for (llama_token tok : forced_exact) {
            std::vector<llama_token_data> cur(n_vocab);
            for (int32_t i = 0; i < n_vocab; ++i) {
                cur[i] = { i, 0.0f, 0.0f };
            }
            llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
            llama_sampler_apply(llg_ref, &arr);

            int32_t valid_count = 0;
            llama_token sole_valid = LLAMA_TOKEN_NULL;
            for (const auto & td : cur) {
                if (td.logit > -INFINITY) {
                    valid_count++;
                    sole_valid = td.id;
                }
            }
            assert(valid_count == 1);
            assert(sole_valid == tok);
            llama_sampler_accept(llg_ref, tok);
        }
        llama_sampler_free(llg_ref);
        llama_sampler_free(llg_exact);

        // Also verify LLGuidance json_schema fast-forward tokens (allow_llg_ff = true)
        llama_sampler * llg_ff = llama_sampler_clone(llg);
        for (llama_token tok : tokenize_simple(vocab, "{\"action\":\"start_infer")) {
            llama_sampler_accept(llg_ff, tok);
        }
        auto hooks_ff = common_suffix_make_grammar_hooks(llg_ff, vocab, true);
        assert(hooks_ff.active);
        std::vector<llama_token> forced_ff(16);
        const int32_t n_ff = hooks_ff.get_forced_tokens(forced_ff.data(), 16);
        forced_ff.resize(n_ff > 0 ? (size_t) n_ff : 0);
        assert(n_ff >= 1);
        assert(hooks_ff.validate_prefix(forced_ff.data(), n_ff) == n_ff);
        llama_sampler_free(llg_ff);
    }

    // 4b. Verify grammar filtering & multi-branch fallback:
    // Advance grammar to right after `{"action":"`
    const std::vector<llama_token> json_prefix = tokenize_simple(vocab, "{\"action\":\"");
    llama_sampler * llg_branch = llama_sampler_clone(llg);
    for (llama_token tok : json_prefix) {
        llama_sampler_accept(llg_branch, tok);
    }

    auto branch_hooks = common_suffix_make_grammar_hooks(llg_branch, vocab, false);
    assert(branch_hooks.active);

    const std::vector<llama_token> bad_val  = tokenize_simple(vocab, "invalid_op\", \"threads\": 8}");
    const std::vector<llama_token> good_val = tokenize_simple(vocab, "start_inference\", \"threads\": 8}");

    std::vector<llama_token> history;
    // Give the invalid branch higher frequency (3x) than the valid branch (2x)
    for (int i = 0; i < 3; ++i) {
        history.insert(history.end(), json_prefix.begin(), json_prefix.end());
        history.insert(history.end(), bad_val.begin(), bad_val.end());
    }
    for (int i = 0; i < 2; ++i) {
        history.insert(history.end(), json_prefix.begin(), json_prefix.end());
        history.insert(history.end(), good_val.begin(), good_val.end());
    }

    common_suffix_cost_params cp;
    cp.max_spec_tokens = 16;
    cp.use_tree_spec   = true;
    cp.grammar_filter  = true;
    cp.grammar_force   = false; // isolate branch-pruning check
    cp.min_net_gain    = 0.01f;

    common_suffix_session sess(cp);
    sess.reset(history.data(), history.size());

    auto draft = sess.speculate(json_prefix.data(), json_prefix.size(), 16, &branch_hooks);
    assert(!draft.tokens.empty());
    // Must have pruned invalid_op and selected start_inference!
    assert(draft.tokens[0] == good_val[0]);
    assert(sess.stats().n_grammar_pruned > 0);
    // Entire drafted prefix must validate against LLGuidance!
    assert(branch_hooks.validate_prefix(draft.tokens.data(), (int32_t) draft.tokens.size()) ==
           (int32_t) draft.tokens.size());

    llama_sampler_free(llg_branch);
    llama_sampler_free(llg);
    llama_model_free(model);

    std::printf("[PASS] test_llguidance_grammar_and_forced_tokens\n");
}

// ---------------------------------------------------------------------------
// Test 5: End-to-end deterministic parity vs non-speculative (Llama + Hybrid Qwen3.5 GDN)
// ---------------------------------------------------------------------------
static std::vector<llama_token> run_baseline_generate(
        llama_model * model,
        const std::vector<llama_token> & prompt,
        int n_gen,
        float temp,
        uint32_t seed,
        uint32_t n_rs_seq,
        llama_sampler * extra_grammar = nullptr) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 128;
    cparams.n_ubatch = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = n_rs_seq;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    assert(ctx != nullptr);

    common_params_sampling sparams;
    sparams.temp = temp;
    sparams.top_k = 40;
    sparams.seed = seed;
    common_sampler_ptr smpl(common_sampler_init(model, sparams));
    assert(smpl != nullptr);
    (void) extra_grammar;

    llama_batch batch = llama_batch_init(128, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        test_batch_add(batch, prompt[i], (llama_pos) i, 0, i + 1 == prompt.size());
        common_sampler_accept(smpl.get(), prompt[i], false);
    }
    assert(llama_decode(ctx, batch) == 0);

    std::vector<llama_token> generated;
    llama_pos pos = (llama_pos) prompt.size();
    for (int step = 0; step < n_gen; ++step) {
        const llama_token tok = common_sampler_sample(smpl.get(), ctx, -1);
        common_sampler_accept(smpl.get(), tok, true);
        generated.push_back(tok);

        test_batch_clear(batch);
        test_batch_add(batch, tok, pos++, 0, true);
        assert(llama_decode(ctx, batch) == 0);
    }

    llama_batch_free(batch);
    llama_free(ctx);
    return generated;
}

static std::vector<llama_token> run_suffix_spec_generate(
        llama_model * model,
        const std::vector<llama_token> & prompt,
        int n_gen,
        float temp,
        uint32_t seed,
        uint32_t n_rs_seq,
        bool force_checkpoint_every_rollback) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 256;
    cparams.n_batch = 128;
    cparams.n_ubatch = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = force_checkpoint_every_rollback ? 0 : n_rs_seq;
    cparams.n_threads = 2;
    cparams.n_threads_batch = 2;
    cparams.offload_kqv = false;

    llama_context * ctx = llama_init_from_model(model, cparams);
    assert(ctx != nullptr);

    common_params_sampling sparams;
    sparams.temp = temp;
    sparams.top_k = 40;
    sparams.seed = seed;
    common_sampler_ptr smpl(common_sampler_init(model, sparams));
    assert(smpl != nullptr);

    common_params_speculative sp;
    sp.types = { COMMON_SPECULATIVE_TYPE_DRAFT_SUFFIX };
    sp.draft.ctx_tgt = ctx;
    sp.suffix.n_max = 8;
    sp.suffix.min_net_gain = -1.0f; // intentionally aggressive to exercise both accepts AND rollback paths!
    common_speculative_ptr spec(common_speculative_init(sp, 1));
    assert(spec != nullptr);

    llama_batch batch = llama_batch_init(128, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        test_batch_add(batch, prompt[i], (llama_pos) i, 0, i + 1 == prompt.size());
        common_sampler_accept(smpl.get(), prompt[i], false);
    }
    assert(llama_decode(ctx, batch) == 0);

    common_speculative_begin(spec.get(), 0, prompt);

    std::vector<llama_token> hist = prompt;
    std::vector<llama_token> generated;
    llama_token id_last = common_sampler_sample(smpl.get(), ctx, -1);
    common_sampler_accept(smpl.get(), id_last, true);
    generated.push_back(id_last);

    const auto seq_rm_type = common_context_can_seq_rm(ctx);
    const uint32_t rb_limit = common_context_seq_rm_max_rollback(ctx);

    while ((int) generated.size() < n_gen) {
        std::vector<uint8_t> ckpt_tgt;
        std::vector<uint8_t> ckpt_spec;
        common_speculative_get_state(spec.get(), 0, ckpt_spec);

        llama_tokens draft;
        {
            auto & dp = common_speculative_get_draft_params(spec.get(), 0);
            dp.drafting = true;
            dp.n_max    = std::min<int32_t>(8, n_gen - (int32_t) generated.size());
            dp.pos0     = (llama_pos) (hist.size() + 1);
            dp.id_last  = id_last;
            dp.prompt   = &hist;
            dp.result   = &draft;
            dp.smpl     = smpl.get();
        }
        common_speculative_draft(spec.get());

        const bool use_ckpt = !draft.empty() && (
            seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
            (seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > rb_limit));

        if (use_ckpt) {
            const size_t sz = llama_state_seq_get_size_ext(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            assert(sz > 0);
            ckpt_tgt.resize(sz);
            assert(llama_state_seq_get_data_ext(ctx, ckpt_tgt.data(), sz, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == sz);
        }

        common_sampler_ptr smpl_save(use_ckpt ? common_sampler_clone(smpl.get()) : nullptr);

        test_batch_clear(batch);
        std::vector<int> idxs;
        const llama_pos base_pos = (llama_pos) hist.size();
        test_batch_add(batch, id_last, base_pos, 0, true);
        idxs.push_back(0);
        for (size_t i = 0; i < draft.size(); ++i) {
            test_batch_add(batch, draft[i], base_pos + 1 + (llama_pos) i, 0, true);
            idxs.push_back((int) i + 1);
        }
        assert(llama_decode(ctx, batch) == 0);

        const auto accepted = common_sampler_sample_and_accept_n(smpl.get(), ctx, idxs, draft);
        assert(!accepted.empty());

        const size_t n_accepted = accepted.size() - 1;
        const size_t n_rollback = draft.size() - n_accepted;

        if (n_rollback > 0 && use_ckpt) {
            // Hybrid checkpoint restore + server_accept_replay-equivalent transaction
            assert(llama_state_seq_set_data_ext(ctx, ckpt_tgt.data(), ckpt_tgt.size(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == ckpt_tgt.size());
            auto * plan = common_speculative_prepare_state(spec.get(), 0, ckpt_spec.data(), ckpt_spec.size());
            assert(plan != nullptr);
            common_speculative_state_restore_plan_commit(plan);
            common_speculative_state_restore_plan_free(plan);

            assert(llama_memory_seq_rm(llama_get_memory(ctx), 0, base_pos, -1));
            common_sampler_copy(smpl_save.get(), smpl.get());

            // Replay id_last + accepted[0..n_accepted-1] with logits=true on all positions
            // so sampler RNG & chain state advance identically to non-speculative decoding.
            test_batch_clear(batch);
            test_batch_add(batch, id_last, base_pos, 0, true);
            for (size_t i = 0; i < n_accepted; ++i) {
                test_batch_add(batch, accepted[i], base_pos + 1 + (llama_pos) i, 0, true);
            }
            assert(llama_decode(ctx, batch) == 0);
            for (size_t i = 0; i < n_accepted; ++i) {
                (void) common_sampler_sample(smpl.get(), ctx, (int32_t) i);
                common_sampler_accept(smpl.get(), accepted[i], true);
            }
            const llama_token replayed_last = common_sampler_sample(smpl.get(), ctx, (int32_t) n_accepted);
            assert(replayed_last == accepted.back());
            common_sampler_accept(smpl.get(), replayed_last, true);
        } else {
            if (n_rollback > 0) {
                assert(llama_memory_seq_rm(llama_get_memory(ctx), 0, base_pos + 1 + (llama_pos) n_accepted, -1));
            }
            common_speculative_accept(spec.get(), 0, (uint16_t) n_accepted);
        }

        hist.push_back(id_last);
        for (size_t i = 0; i < n_accepted; ++i) {
            hist.push_back(accepted[i]);
            if ((int) generated.size() < n_gen) {
                generated.push_back(accepted[i]);
            }
        }
        id_last = accepted.back();
        if ((int) generated.size() < n_gen) {
            generated.push_back(id_last);
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    return generated;
}

static void test_deterministic_parity_and_hybrid_gdn_rollback() {
    // Repeat a structured prompt so suffix matching triggers frequently AND mismatches/rollbacks happen
    std::vector<llama_token> prompt;
    for (int r = 0; r < 3; ++r) {
        for (int t = 1; t <= 10; ++t) {
            prompt.push_back(t);
        }
    }
    prompt.push_back(1);
    prompt.push_back(2);

    // 1. Standard Llama KV-cache parity (greedy + seeded stochastic RNG parity)
    {
        llama_model * llama_mod = create_synthetic_model("llama", 64);
        for (float temp : { 0.0f, 0.7f }) {
            const auto ref  = run_baseline_generate(llama_mod, prompt, 24, temp, 12345u, 0);
            const auto spec = run_suffix_spec_generate(llama_mod, prompt, 24, temp, 12345u, 0, false);
            assert(ref == spec);
        }
        llama_model_free(llama_mod);
    }

    // 2. Hybrid Qwen3.5 GDN parity: BOTH in-place rs_replay (n_rs_seq=8) AND full checkpoint rollback (n_rs_seq=0)
    {
        llama_model * qwen_mod = create_synthetic_model("qwen35", 64);
        for (float temp : { 0.0f, 0.7f }) {
            const auto ref = run_baseline_generate(qwen_mod, prompt, 24, temp, 67890u, 0);
            const auto spec_rs = run_suffix_spec_generate(qwen_mod, prompt, 24, temp, 67890u, 8, false);
            const auto spec_ckpt = run_suffix_spec_generate(qwen_mod, prompt, 24, temp, 67890u, 0, true);
            assert(ref == spec_rs);
            assert(ref == spec_ckpt);
        }
        llama_model_free(qwen_mod);
    }

    // 3. Forced-token LM-head bypass parity on hybrid Qwen3.5 GDN:
    // Advancing forced tokens in a batch with logits=false (skipping LM-head & sampling)
    // must preserve full transformer + GDN recurrent state and produce identical logits/tokens
    // at the branch point compared to decoding every token with logits=true.
    {
        llama_model * qwen_mod = create_synthetic_model("qwen35", 64);
        const std::vector<llama_token> forced_chain = { 7, 13, 21, 34 };

        auto eval_stepwise = [&]() {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 256;
            cp.n_batch = 128;
            cp.n_ubatch = 64;
            cp.n_threads = 2;
            cp.n_threads_batch = 2;
            cp.offload_kqv = false;
            llama_context * ctx = llama_init_from_model(qwen_mod, cp);
            assert(ctx != nullptr);

            llama_batch batch = llama_batch_init(128, 0, 1);
            for (size_t i = 0; i < prompt.size(); ++i) {
                test_batch_add(batch, prompt[i], (llama_pos) i, 0, i + 1 == prompt.size());
            }
            assert(llama_decode(ctx, batch) == 0);

            llama_pos pos = (llama_pos) prompt.size();
            for (llama_token tok : forced_chain) {
                test_batch_clear(batch);
                test_batch_add(batch, tok, pos++, 0, true);
                assert(llama_decode(ctx, batch) == 0);
            }
            const float * logits = llama_get_logits_ith(ctx, 0);
            std::vector<float> out(logits, logits + 64);
            llama_batch_free(batch);
            llama_free(ctx);
            return out;
        };

        auto eval_forced_bypass = [&]() {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 256;
            cp.n_batch = 128;
            cp.n_ubatch = 64;
            cp.n_threads = 2;
            cp.n_threads_batch = 2;
            cp.offload_kqv = false;
            llama_context * ctx = llama_init_from_model(qwen_mod, cp);
            assert(ctx != nullptr);

            llama_batch batch = llama_batch_init(128, 0, 1);
            for (size_t i = 0; i < prompt.size(); ++i) {
                test_batch_add(batch, prompt[i], (llama_pos) i, 0, false);
            }
            assert(llama_decode(ctx, batch) == 0);

            // Batch-advance forced_chain with logits=false on all intermediate tokens
            test_batch_clear(batch);
            llama_pos pos = (llama_pos) prompt.size();
            for (size_t i = 0; i < forced_chain.size(); ++i) {
                test_batch_add(batch, forced_chain[i], pos++, 0, i + 1 == forced_chain.size());
            }
            assert(llama_decode(ctx, batch) == 0);
            const float * logits = llama_get_logits_ith(ctx, (int32_t) forced_chain.size() - 1);
            std::vector<float> out(logits, logits + 64);
            llama_batch_free(batch);
            llama_free(ctx);
            return out;
        };

        const auto logits_step   = eval_stepwise();
        const auto logits_bypass = eval_forced_bypass();
        assert(logits_step.size() == logits_bypass.size());
        float max_diff = 0.0f;
        for (size_t i = 0; i < logits_step.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(logits_step[i] - logits_bypass[i]));
        }
        assert(max_diff < 1e-4f);
        llama_model_free(qwen_mod);
    }

    std::printf("[PASS] test_deterministic_parity_and_hybrid_gdn_rollback\n");
}

} // namespace

int main(int argc, char ** argv) {
    common_init();
    llama_backend_init();

    const std::string vocab_path = find_qwen35_vocab_path(argc, argv);

    std::printf("[START] test_suffix_trie_accuracy_and_tree\n"); std::fflush(stdout);
    test_suffix_trie_accuracy_and_tree();
    std::printf("[START] test_adaptive_cost_model\n"); std::fflush(stdout);
    test_adaptive_cost_model();
    std::printf("[START] test_multi_session_isolation_and_checkpoint\n"); std::fflush(stdout);
    test_multi_session_isolation_and_checkpoint();
    std::printf("[START] test_llguidance_grammar_and_forced_tokens\n"); std::fflush(stdout);
    test_llguidance_grammar_and_forced_tokens(vocab_path);
    std::printf("[START] test_deterministic_parity_and_hybrid_gdn_rollback\n"); std::fflush(stdout);
    test_deterministic_parity_and_hybrid_gdn_rollback();

    llama_backend_free();
    std::printf("ALL test-suffix-decoding tests PASSED\n");
    return 0;
}
