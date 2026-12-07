#include "speculative-suffix.h"

#include "sampling.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <queue>
#include <sstream>

namespace {

constexpr int32_t SUFFIX_EMPTY_KEY = INT32_MIN;
constexpr uint32_t SUFFIX_STATE_MAGIC = 0x53554658u; // 'SUFX'
constexpr uint32_t SUFFIX_STATE_VERSION = 1u;

inline size_t hash_int32(int32_t x) {
    uint32_t ux = static_cast<uint32_t>(x);
    ux = ((ux >> 16) ^ ux) * 0x45d9f3bu;
    ux = ((ux >> 16) ^ ux) * 0x45d9f3bu;
    ux = (ux >> 16) ^ ux;
    return static_cast<size_t>(ux);
}

using Node  = common_suffix_tree::Node;
using Group = common_suffix_tree::Group;

void remove_from_siblings(Node * node) {
    assert(node->parent != nullptr);
    Group * group = node->group.get();
    if (group->head == node) {
        if (node->next_sibling && node->next_sibling->count == node->count) {
            group->head = node->next_sibling;
            node->group.reset();
        } else {
            if (group->prev) {
                group->prev->next = group->next;
            }
            if (group->next) {
                group->next->prev = group->prev;
            }
            group->prev = nullptr;
            group->next = nullptr;
        }
    } else {
        node->group.reset();
    }

    if (node->next_sibling) {
        node->next_sibling->prev_sibling = node->prev_sibling;
    } else {
        node->parent->tail_child = node->prev_sibling;
    }
    if (node->prev_sibling) {
        node->prev_sibling->next_sibling = node->next_sibling;
    } else {
        node->parent->head_child = node->next_sibling;
    }
    node->prev_sibling = nullptr;
    node->next_sibling = nullptr;
}

void insert_into_siblings_before(Node * node, Node * other) {
    assert(node->parent != nullptr);
    assert(node->parent == other->parent);

    if (other->prev_sibling) {
        other->prev_sibling->next_sibling = node;
    } else {
        node->parent->head_child = node;
    }
    node->next_sibling = other;
    node->prev_sibling = other->prev_sibling;
    other->prev_sibling = node;

    Node * prev_sibling = node->prev_sibling;
    if (prev_sibling && node->count == prev_sibling->count) {
        node->group = prev_sibling->group;
    } else if (node->count == other->count) {
        node->group = other->group;
        node->group->head = node;
    } else {
        Group * group = node->group.get();
        if (!group) {
            group = new Group(node);
            node->group.reset(group);
        }
        assert(group->head == node && !group->next && !group->prev);
        if (prev_sibling) {
            group->prev = prev_sibling->group.get();
            group->prev->next = group;
        }
        group->next = other->group.get();
        group->next->prev = group;
    }
}

void insert_into_siblings_after(Node * node, Node * other) {
    assert(node->parent != nullptr);
    assert(node->parent == other->parent);

    if (other->next_sibling) {
        other->next_sibling->prev_sibling = node;
    } else {
        node->parent->tail_child = node;
    }
    node->prev_sibling = other;
    node->next_sibling = other->next_sibling;
    other->next_sibling = node;

    Node * next_sibling = node->next_sibling;
    if (next_sibling && node->count == next_sibling->count) {
        node->group = next_sibling->group;
        if (node->group->head == next_sibling) {
            node->group->head = node;
        }
    } else if (node->count == other->count) {
        node->group = other->group;
    } else {
        Group * group = node->group.get();
        if (!group) {
            group = new Group(node);
            node->group.reset(group);
        }
        assert(group->head == node && !group->next && !group->prev);
        if (next_sibling) {
            group->next = next_sibling->group.get();
            group->next->prev = group;
        }
        group->prev = other->group.get();
        group->prev->next = group;
    }
}

void replace_in_siblings(Node * old_node, Node * new_node) {
    assert(old_node->count == new_node->count);
    assert(old_node->parent != nullptr);

    if (old_node->next_sibling) {
        old_node->next_sibling->prev_sibling = new_node;
    } else {
        old_node->parent->tail_child = new_node;
    }
    if (old_node->prev_sibling) {
        old_node->prev_sibling->next_sibling = new_node;
    } else {
        old_node->parent->head_child = new_node;
    }
    new_node->prev_sibling = old_node->prev_sibling;
    new_node->next_sibling = old_node->next_sibling;
    old_node->prev_sibling = nullptr;
    old_node->next_sibling = nullptr;

    Group * group = old_node->group.get();
    if (group->head == old_node) {
        group->head = new_node;
    }
    new_node->group = old_node->group;
    old_node->group.reset();
}

void increment_count(Node * node) {
    if (!node->parent) {
        node->count += 1;
        return;
    }
    if (!node->prev_sibling || node->prev_sibling->count > node->count + 1) {
        assert(node->group->head == node);
        if (!node->next_sibling || node->next_sibling->count < node->count) {
            assert(node->group.use_count() == 1);
            node->count += 1;
        } else {
            assert(node->next_sibling->count == node->count);
            Group * orig_group = node->group.get();
            orig_group->head = node->next_sibling;
            Group * new_group = new Group(node);
            new_group->next = orig_group;
            if (orig_group->prev) {
                new_group->prev = orig_group->prev;
                new_group->prev->next = new_group;
            }
            orig_group->prev = new_group;
            node->group.reset(new_group);
            node->count += 1;
        }
    } else {
        assert(node->prev_sibling->count >= node->count);
        Node * other_node = node->prev_sibling->group->head;
        remove_from_siblings(node);
        node->count += 1;
        insert_into_siblings_before(node, other_node);
    }
}

void decrement_count(Node * node) {
    assert(node->count > 0);
    if (!node->parent) {
        node->count -= 1;
        return;
    }
    if (!node->next_sibling || node->next_sibling->count < node->count - 1) {
        if (!node->prev_sibling || node->prev_sibling->count > node->count) {
            assert(node->group.use_count() == 1);
            node->count -= 1;
        } else {
            assert(node->prev_sibling->count == node->count);
            Group * orig_group = node->group.get();
            Group * new_group = new Group(node);
            new_group->prev = orig_group;
            if (orig_group->next) {
                new_group->next = orig_group->next;
                new_group->next->prev = new_group;
            }
            orig_group->next = new_group;
            node->group.reset(new_group);
            node->count -= 1;
        }
    } else if (node->next_sibling->count == node->count - 1) {
        assert(node->next_sibling->group->head == node->next_sibling);
        node->next_sibling->group->head = node;
        if (node->group->head == node) {
            assert(node->group.use_count() == 1);
            Group * group = node->group.get();
            if (group->prev) {
                group->prev->next = group->next;
            }
            if (group->next) {
                group->next->prev = group->prev;
            }
        }
        node->group = node->next_sibling->group;
        node->count -= 1;
    } else {
        assert(node->next_sibling->count == node->count);
        Group * other_group = node->group->next;
        remove_from_siblings(node);
        node->count -= 1;
        if (!other_group) {
            insert_into_siblings_after(node, node->parent->tail_child);
        } else {
            insert_into_siblings_before(node, other_group->head);
        }
    }
}

inline llama_token find_single_allowed_token(const uint32_t * mask, size_t n_words) {
    for (size_t w = 0; w < n_words; ++w) {
        const uint32_t word = mask[w];
        if (word != 0) {
            // Confirm only one bit is set in this word
            if ((word & (word - 1u)) != 0) {
                return LLAMA_TOKEN_NULL;
            }
            for (uint32_t b = 0; b < 32; ++b) {
                if ((word >> b) & 1u) {
                    return static_cast<llama_token>(w * 32 + b);
                }
            }
        }
    }
    return LLAMA_TOKEN_NULL;
}

template <typename T>
void write_pod(std::vector<uint8_t> & out, const T & val) {
    const size_t off = out.size();
    out.resize(off + sizeof(T));
    std::memcpy(out.data() + off, &val, sizeof(T));
}

template <typename T>
bool read_pod(const uint8_t * data, size_t size, size_t & off, T & val) {
    if (off + sizeof(T) > size) {
        return false;
    }
    std::memcpy(&val, data + off, sizeof(T));
    off += sizeof(T);
    return true;
}

} // namespace

//
// common_suffix_tree::Node::ChildMap
//

common_suffix_tree::Node::ChildMap::ChildMap() = default;

Node * common_suffix_tree::Node::ChildMap::find_ptr(int32_t key) const {
    if (slots.empty() || key == SUFFIX_EMPTY_KEY) {
        return nullptr;
    }
    const size_t mask = slots.size() - 1;
    size_t idx = hash_int32(key) & mask;
    while (states[idx] != 0) {
        if (states[idx] == 1 && slots[idx].key == key) {
            return slots[idx].value.get();
        }
        idx = (idx + 1) & mask;
    }
    return nullptr;
}

std::unique_ptr<Node> & common_suffix_tree::Node::ChildMap::operator[](int32_t key) {
    assert(key != SUFFIX_EMPTY_KEY);
    if (slots.empty() || (count_used + tombstones + 1) * 10 >= slots.size() * 7) {
        const size_t new_cap = slots.empty() ? 4 : slots.size() * 2;
        std::vector<Slot> old_slots = std::move(slots);
        std::vector<uint8_t> old_states = std::move(states);
        slots.resize(new_cap);
        states.assign(new_cap, 0);
        count_used = 0;
        tombstones = 0;
        const size_t mask = new_cap - 1;
        for (size_t i = 0; i < old_slots.size(); ++i) {
            if (old_states[i] == 1) {
                size_t idx = hash_int32(old_slots[i].key) & mask;
                while (states[idx] == 1) {
                    idx = (idx + 1) & mask;
                }
                states[idx] = 1;
                slots[idx].key = old_slots[i].key;
                slots[idx].value = std::move(old_slots[i].value);
                count_used++;
            }
        }
    }

    const size_t mask = slots.size() - 1;
    size_t idx = hash_int32(key) & mask;
    size_t first_tombstone = SIZE_MAX;
    while (states[idx] != 0) {
        if (states[idx] == 1 && slots[idx].key == key) {
            return slots[idx].value;
        }
        if (states[idx] == 2 && first_tombstone == SIZE_MAX) {
            first_tombstone = idx;
        }
        idx = (idx + 1) & mask;
    }
    if (first_tombstone != SIZE_MAX) {
        idx = first_tombstone;
        tombstones--;
    }
    states[idx] = 1;
    slots[idx].key = key;
    count_used++;
    return slots[idx].value;
}

void common_suffix_tree::Node::ChildMap::emplace(int32_t key, Node * ptr) {
    (*this)[key].reset(ptr);
}

std::unique_ptr<Node> common_suffix_tree::Node::ChildMap::release(int32_t key) {
    if (slots.empty() || key == SUFFIX_EMPTY_KEY) {
        return nullptr;
    }
    const size_t mask = slots.size() - 1;
    size_t idx = hash_int32(key) & mask;
    while (states[idx] != 0) {
        if (states[idx] == 1 && slots[idx].key == key) {
            std::unique_ptr<Node> out = std::move(slots[idx].value);
            states[idx] = 2;
            count_used--;
            tombstones++;
            return out;
        }
        idx = (idx + 1) & mask;
    }
    return nullptr;
}

void common_suffix_tree::Node::ChildMap::erase(int32_t key) {
    (void) release(key);
}

void common_suffix_tree::Node::ChildMap::clear() {
    slots.clear();
    states.clear();
    count_used = 0;
    tombstones = 0;
}

//
// common_suffix_tree
//

common_suffix_tree::common_suffix_tree(int32_t max_depth)
    : max_depth_(std::max<int32_t>(1, max_depth)), root_(new Node()) {
}

common_suffix_tree::~common_suffix_tree() = default;

void common_suffix_tree::clear() {
    root_.reset(new Node());
    seqs_.clear();
    active_nodes_.clear();
}

size_t common_suffix_tree::seq_len(int32_t seq_id) const {
    auto it = seqs_.find(seq_id);
    return it == seqs_.end() ? 0 : it->second.size();
}

void common_suffix_tree::append(int32_t seq_id, llama_token token) {
    if (token < 0) {
        return;
    }
    if (seqs_.find(seq_id) == seqs_.end()) {
        assert(active_nodes_.find(seq_id) == active_nodes_.end());
        seqs_.emplace(seq_id, std::vector<int32_t>{});
        active_nodes_.emplace(seq_id, std::deque<Node *>{});
    }

    std::vector<int32_t> & seq = seqs_[seq_id];
    std::deque<Node *> & active_nodes = active_nodes_[seq_id];

    active_nodes.push_back(root_.get());
    root_->endpoints[seq_id] = static_cast<int32_t>(seq.size());
    root_->count += 1;

    if (active_nodes.size() > static_cast<size_t>(max_depth_)) {
        active_nodes.pop_front();
    }
    seq.push_back(static_cast<int32_t>(token));
    const int32_t seq_len_i = static_cast<int32_t>(seq.size());

    for (Node *& active_node : active_nodes) {
        Node * node = active_node;
        Node * child = node->children.find_ptr(token);

        assert(node->endpoints.find(seq_id) != node->endpoints.end());
        assert(node->endpoints[seq_id] == seq_len_i - 1);

        if (child == nullptr) {
            if (node->count == 1 && node != root_.get()) {
                assert(node->children.empty());
                assert(node->ref_seq == seq_id);
                node->length += 1;
                node->endpoints[seq_id] += 1;
            } else {
                Node * new_child = new Node(1, token, 1, seq_id, seq_len_i - 1);
                new_child->parent = node;
                new_child->endpoints[seq_id] = seq_len_i;

                node->children.emplace(token, new_child);
                node->endpoints.erase(seq_id);

                if (node->children.size() == 1) {
                    assert(!node->head_child && !node->tail_child);
                    node->head_child = new_child;
                    node->tail_child = new_child;
                    new_child->group.reset(new Group(new_child));
                } else {
                    assert(node->tail_child != nullptr);
                    insert_into_siblings_after(new_child, node->tail_child);
                }

                active_node = new_child;
            }
        } else if (node->count == child->count + 1 && node != root_.get()) {
            assert(node->children.size() == 1);
            assert(node->endpoints.size() == 1);
            if (child->length == 1) {
                child->count += 1;
                child->token = node->token;
                child->length = node->length + 1;
                child->ref_seq = seq_id;
                child->ref_idx = seq_len_i - child->length;
                child->endpoints[seq_id] = seq_len_i;
                child->parent = node->parent;

                replace_in_siblings(node, child);

                Node * parent = node->parent;
                assert(parent->children.find_ptr(node->token) == node);
                std::unique_ptr<Node> child_owned = node->children.release(token);
                parent->children[child->token] = std::move(child_owned);

                active_node = child;
            } else {
                node->length += 1;
                node->endpoints[seq_id] += 1;
                node->ref_seq = seq_id;
                node->ref_idx = seq_len_i - node->length;

                child->length -= 1;
                child->ref_idx += 1;
                child->token = seqs_[child->ref_seq][child->ref_idx];
                if (child->token != token) {
                    std::unique_ptr<Node> child_owned = node->children.release(token);
                    node->children[child->token] = std::move(child_owned);
                }
            }
        } else {
            if (child->length == 1) {
                node->endpoints.erase(seq_id);
                child->endpoints[seq_id] = seq_len_i;
                increment_count(child);
                active_node = child;
            } else {
                Node * new_node = new Node(child->count, token, 1, seq_id, seq_len_i - 1);
                new_node->parent = node;

                replace_in_siblings(child, new_node);

                std::unique_ptr<Node> child_owned = node->children.release(token);
                node->children.emplace(token, new_node);

                child->length -= 1;
                child->ref_idx += 1;
                child->token = seqs_[child->ref_seq][child->ref_idx];

                new_node->children[child->token] = std::move(child_owned);
                child->parent = new_node;

                node->endpoints.erase(seq_id);
                new_node->endpoints[seq_id] = seq_len_i;

                new_node->head_child = child;
                new_node->tail_child = child;
                child->group.reset(new Group(child));

                increment_count(new_node);
                active_node = new_node;
            }
        }
    }
}

void common_suffix_tree::extend(int32_t seq_id, const llama_token * tokens, size_t n_tokens) {
    for (size_t i = 0; i < n_tokens; ++i) {
        append(seq_id, tokens[i]);
    }
}

void common_suffix_tree::remove(int32_t seq_id) {
    auto seq_it = seqs_.find(seq_id);
    if (seq_it == seqs_.end()) {
        return;
    }
    const std::vector<int32_t> & seq = seq_it->second;
    std::vector<Node *> path;
    for (size_t start = 0; start < seq.size(); ++start) {
        Node * node = root_.get();
        node->count--;
        size_t idx = start;
        path.clear();
        while (idx < seq.size()) {
            const int32_t token = seq[idx];
            Node * child = node->children.find_ptr(token);
            if (!child) {
                break;
            }
            if (child->count > 1) {
                decrement_count(child);
            } else {
                assert(child->count == 1);
                remove_from_siblings(child);
                node->children.erase(token);
                break;
            }
            child->endpoints.erase(seq_id);
            idx += static_cast<size_t>(child->length);
            node = child;
            path.push_back(node);
        }

        if (node != root_.get() && node->children.size() == 1) {
            Node * only_child = node->head_child;
            if (only_child && node->count == only_child->count) {
                const int32_t old_child_tok = only_child->token;
                const int32_t old_node_tok = node->token;
                std::unique_ptr<Node> child_owned = node->children.release(old_child_tok);
                only_child->token = old_node_tok;
                only_child->length += node->length;
                only_child->ref_idx -= node->length;
                only_child->parent = node->parent;
                replace_in_siblings(node, only_child);
                Node * parent = only_child->parent;
                parent->children[old_node_tok] = std::move(child_owned);
                path.back() = only_child;
                node = only_child;
            }
        }

        Node * leaf = node;
        int32_t distance = 0;
        while (!leaf->children.empty()) {
            leaf = leaf->head_child;
            distance += leaf->length;
        }
        if (leaf->endpoints.empty() || leaf->endpoints.find(seq_id) != leaf->endpoints.end()) {
            continue;
        }
        const auto & ref = *leaf->endpoints.begin();
        const int32_t ref_seq = ref.first;
        int32_t ref_idx = ref.second - distance;
        while (!path.empty()) {
            Node * n = path.back();
            path.pop_back();
            ref_idx -= n->length;
            if (n->ref_seq == seq_id) {
                n->ref_seq = ref_seq;
                n->ref_idx = ref_idx;
            }
        }
    }

    seqs_.erase(seq_id);
    active_nodes_.erase(seq_id);
}

common_suffix_tree::MatchResult common_suffix_tree::match_context(
        const llama_token * context,
        size_t n_context) const {
    Node * node = root_.get();
    int32_t idx = 0;
    const int32_t * ref_data = nullptr;

    for (size_t i = 0; i < n_context; ++i) {
        const int32_t token = static_cast<int32_t>(context[i]);
        if (idx >= node->length) {
            Node * next = node->children.find_ptr(token);
            if (!next) {
                return {nullptr, -1};
            }
            node = next;
            auto it = seqs_.find(node->ref_seq);
            assert(it != seqs_.end());
            ref_data = it->second.data() + node->ref_idx;
            idx = 0;
        }
        assert(idx < node->length);
        if (ref_data[idx] != token) {
            return {nullptr, -1};
        }
        idx++;
    }
    return {node, idx};
}

void common_suffix_tree::speculate_path(
        Node * node,
        int32_t idx,
        int32_t max_spec_tokens,
        float min_token_prob,
        const common_suffix_grammar_hooks * grammar,
        std::vector<llama_token> & out_tokens,
        std::vector<float> & out_probs,
        uint64_t * out_pruned) const {
    out_tokens.clear();
    out_probs.clear();
    if (!node || max_spec_tokens <= 0) {
        return;
    }

    float prob = 1.0f;
    const bool check_step0 = grammar && grammar->active && grammar->is_token_allowed;
    const int32_t * ref_data = (node != root_.get())
        ? (seqs_.at(node->ref_seq).data() + node->ref_idx)
        : nullptr;

    while (static_cast<int32_t>(out_tokens.size()) < max_spec_tokens && prob >= min_token_prob) {
        if (idx < node->length) {
            const llama_token tok = static_cast<llama_token>(ref_data[idx]);
            if (out_tokens.empty() && check_step0 && !grammar->is_token_allowed(tok)) {
                if (out_pruned) {
                    (*out_pruned)++;
                }
                break;
            }
            out_tokens.push_back(tok);
            out_probs.push_back(prob);
            idx++;
        } else {
            Node * child = node->head_child;
            if (out_tokens.empty() && check_step0) {
                while (child && !grammar->is_token_allowed(static_cast<llama_token>(child->token))) {
                    if (out_pruned) {
                        (*out_pruned)++;
                    }
                    child = child->next_sibling;
                }
            }
            if (!child) {
                break;
            }
            prob *= static_cast<float>(child->count) / static_cast<float>(node->count);
            if (prob < min_token_prob) {
                break;
            }
            node = child;
            ref_data = seqs_.at(node->ref_seq).data() + node->ref_idx;
            idx = 0;
        }
    }
}

void common_suffix_tree::speculate_tree(
        Node * node,
        int32_t idx,
        int32_t max_nodes,
        float min_token_prob,
        const common_suffix_grammar_hooks * grammar,
        std::vector<llama_token> & out_tokens,
        std::vector<int32_t> & out_parents,
        std::vector<float> & out_probs,
        uint64_t * out_pruned) const {
    out_tokens.clear();
    out_parents.clear();
    out_probs.clear();
    if (!node || max_nodes <= 0) {
        return;
    }

    struct HeapItem {
        float prob;
        Node * node;
        int32_t idx;
        int32_t parent;
    };
    struct HeapCmp {
        bool operator()(const HeapItem & a, const HeapItem & b) const {
            return a.prob < b.prob;
        }
    };

    const bool check_step0 = grammar && grammar->active && grammar->is_token_allowed;
    std::priority_queue<HeapItem, std::vector<HeapItem>, HeapCmp> queue;
    queue.push({1.0f, node, idx, -1});

    while (static_cast<int32_t>(out_tokens.size()) < max_nodes && !queue.empty()) {
        HeapItem it = queue.top();
        queue.pop();

        if (it.idx < it.node->length) {
            const auto & ref_vec = seqs_.at(it.node->ref_seq);
            const llama_token tok = static_cast<llama_token>(ref_vec[it.node->ref_idx + it.idx]);
            if (it.parent == -1 && check_step0 && !grammar->is_token_allowed(tok)) {
                if (out_pruned) {
                    (*out_pruned)++;
                }
                continue;
            }
            const int32_t my_idx = static_cast<int32_t>(out_tokens.size());
            out_tokens.push_back(tok);
            out_parents.push_back(it.parent);
            out_probs.push_back(it.prob);
            queue.push({it.prob, it.node, it.idx + 1, my_idx});
        } else {
            Node * child = it.node->head_child;
            while (child) {
                const float prob = it.prob * static_cast<float>(child->count) /
                                   static_cast<float>(it.node->count);
                if (prob < min_token_prob) {
                    break;
                }
                if (it.parent == -1 && check_step0 &&
                    !grammar->is_token_allowed(static_cast<llama_token>(child->token))) {
                    if (out_pruned) {
                        (*out_pruned)++;
                    }
                    child = child->next_sibling;
                    continue;
                }
                queue.push({prob, child, 0, it.parent});
                child = child->next_sibling;
            }
        }
    }
}

size_t common_suffix_tree::estimate_memory() const {
    size_t total = sizeof(*this);
    std::vector<const Node *> stack;
    stack.push_back(root_.get());
    while (!stack.empty()) {
        const Node * node = stack.back();
        stack.pop_back();
        total += sizeof(*node) + node->children.slots.capacity() * sizeof(Node::ChildMap::Slot);
        if (node->head_child) {
            const Group * group = node->head_child->group.get();
            while (group) {
                total += sizeof(*group);
                group = group->next;
            }
        }
        node->children.for_each([&](int32_t, Node * child) {
            stack.push_back(child);
        });
    }
    for (const auto & kv : seqs_) {
        total += sizeof(int32_t) * kv.second.capacity();
    }
    for (const auto & kv : active_nodes_) {
        total += sizeof(Node *) * kv.second.size();
    }
    return total;
}

std::string common_suffix_tree::check_node_integrity(const Node * node) const {
    auto check_fail = [](int line, const char * cond) {
        return std::string("Integrity check failed at line ") + std::to_string(line) + ": " + cond;
    };
#define SUFFIX_CHECK(cond) if (!(cond)) { return check_fail(__LINE__, #cond); }

    int64_t children_count = 0;
    node->children.for_each([&](int32_t, Node * child) {
        if (child->parent == node) {
            children_count++;
        }
    });
    SUFFIX_CHECK(children_count == static_cast<int64_t>(node->children.size()));
    SUFFIX_CHECK(children_count <= node->count);

    if (node == root_.get()) {
        SUFFIX_CHECK(node->count >= 0);
        SUFFIX_CHECK(node->parent == nullptr);
        SUFFIX_CHECK(node->length == 0);
        SUFFIX_CHECK(node->endpoints.empty());
        SUFFIX_CHECK(node->ref_idx == -1);
    } else {
        SUFFIX_CHECK(node->length > 0);
        SUFFIX_CHECK(node->count > 0);
        std::string child_err;
        node->children.for_each([&](int32_t, Node * child) {
            if (child_err.empty() && child->count >= node->count) {
                child_err = check_fail(__LINE__, "child->count < node->count");
            }
        });
        if (!child_err.empty()) {
            return child_err;
        }
        auto ref_it = seqs_.find(node->ref_seq);
        SUFFIX_CHECK(ref_it != seqs_.end());
        SUFFIX_CHECK(node->ref_idx >= 0);
        SUFFIX_CHECK(static_cast<size_t>(node->ref_idx + node->length) <= ref_it->second.size());
        SUFFIX_CHECK(node->token == ref_it->second[node->ref_idx]);
        SUFFIX_CHECK(node->parent->children.find_ptr(node->token) == node);

        for (const auto & ep : node->endpoints) {
            auto seq_it = seqs_.find(ep.first);
            SUFFIX_CHECK(seq_it != seqs_.end());
            const int32_t end_idx = ep.second;
            SUFFIX_CHECK(end_idx > 0 && static_cast<size_t>(end_idx) <= seq_it->second.size());
            const Node * n = node;
            int32_t idx = end_idx;
            while (n != nullptr && n != root_.get()) {
                SUFFIX_CHECK(n->length <= idx);
                idx -= n->length;
                const auto & rseq = seqs_.at(n->ref_seq);
                for (int32_t i = 0; i < n->length; ++i) {
                    SUFFIX_CHECK(seq_it->second[idx + i] == rseq[n->ref_idx + i]);
                }
                n = n->parent;
            }
        }
    }

    if (!node->head_child && !node->tail_child) {
        SUFFIX_CHECK(node->children.empty());
    } else {
        SUFFIX_CHECK(node->head_child && node->tail_child);
        SUFFIX_CHECK(node->head_child->prev_sibling == nullptr);
        SUFFIX_CHECK(node->tail_child->next_sibling == nullptr);

        size_t count = 0;
        const Node * child = node->head_child;
        const Node * prev_child = nullptr;
        while (child != nullptr) {
            count++;
            SUFFIX_CHECK(node->children.find_ptr(child->token) == child);
            SUFFIX_CHECK(child->group != nullptr);
            if (prev_child) {
                SUFFIX_CHECK(child->count <= prev_child->count);
                SUFFIX_CHECK(child->prev_sibling == prev_child);
                SUFFIX_CHECK(prev_child->next_sibling == child);
                if (child->count == prev_child->count) {
                    SUFFIX_CHECK(child->group == prev_child->group);
                } else {
                    SUFFIX_CHECK(child->group != prev_child->group);
                    SUFFIX_CHECK(child->group->head == child);
                    SUFFIX_CHECK(child->group->prev == prev_child->group.get());
                    SUFFIX_CHECK(prev_child->group->next == child->group.get());
                }
            } else {
                SUFFIX_CHECK(child == node->head_child);
            }
            prev_child = child;
            child = child->next_sibling;
        }
        SUFFIX_CHECK(prev_child == node->tail_child);
        SUFFIX_CHECK(count == node->children.size());
    }
#undef SUFFIX_CHECK
    return "";
}

std::string common_suffix_tree::check_integrity() const {
    std::queue<const Node *> q;
    q.push(root_.get());
    while (!q.empty()) {
        const Node * node = q.front();
        q.pop();
        std::string err = check_node_integrity(node);
        if (!err.empty()) {
            return err;
        }
        node->children.for_each([&](int32_t, Node * child) {
            q.push(child);
        });
    }

    std::unordered_map<const Node *, int64_t> visit_count;
    for (const auto & kv : seqs_) {
        const int32_t seq_id = kv.first;
        const std::vector<int32_t> & seq = kv.second;
        for (size_t start = 0; start < seq.size(); ++start) {
            size_t idx = start;
            const Node * node = root_.get();
            visit_count[node]++;
            while (idx < seq.size() && idx - start < static_cast<size_t>(max_depth_)) {
                const Node * child = node->children.find_ptr(seq[idx]);
                if (!child) {
                    return "Integrity check failed: missing child in suffix traversal";
                }
                node = child;
                visit_count[node]++;
                if (idx + static_cast<size_t>(node->length) > seq.size()) {
                    return "Integrity check failed: suffix ends mid-node";
                }
                const auto & rseq = seqs_.at(node->ref_seq);
                for (int32_t i = 0; i < node->length; ++i) {
                    if (seq[idx + i] != rseq[node->ref_idx + i]) {
                        return "Integrity check failed: token mismatch along node";
                    }
                }
                idx += static_cast<size_t>(node->length);
            }
            if (node->endpoints.find(seq_id) == node->endpoints.end()) {
                return "Integrity check failed: missing endpoint on leaf/suffix end";
            }
        }
    }

    q.push(root_.get());
    while (!q.empty()) {
        const Node * node = q.front();
        q.pop();
        if (node->count != visit_count[node]) {
            return "Integrity check failed: node count mismatch";
        }
        node->children.for_each([&](int32_t, Node * child) {
            q.push(child);
        });
    }
    return "";
}

//
// Grammar hooks helper
//

common_suffix_grammar_hooks common_suffix_make_grammar_hooks(
        struct llama_sampler * grmr,
        const struct llama_vocab * vocab,
        bool allow_llg_ff) {
    common_suffix_grammar_hooks hooks;
    if (!grmr) {
        return hooks;
    }

    hooks.active = true;

    const uint32_t * mask = nullptr;
    size_t n_words = 0;
    uint32_t allowed = 0;
    if (llama_sampler_llg_get_sparse_mask(grmr, &mask, &n_words, &allowed) &&
        mask && n_words > 0 && allowed > 0) {
        hooks.valid_mask          = mask;
        hooks.valid_mask_words    = n_words;
        hooks.valid_allowed_count = allowed;
        hooks.is_token_allowed = [mask, n_words](llama_token tok) -> bool {
            if (tok < 0) {
                return false;
            }
            const size_t w = static_cast<size_t>(tok) >> 5;
            if (w >= n_words) {
                return false;
            }
            return ((mask[w] >> (tok & 31)) & 1u) != 0;
        };
    } else {
        // Generic GBNF fallback: probe single-candidate logit check on grmr
        hooks.is_token_allowed = [grmr](llama_token tok) -> bool {
            if (tok < 0) {
                return false;
            }
            llama_token_data td = { tok, 0.0f, 0.0f };
            llama_token_data_array arr = { &td, 1, -1, false };
            llama_sampler_apply(grmr, &arr);
            return td.logit != -INFINITY;
        };
    }

    hooks.get_forced_tokens = [grmr, vocab, allow_llg_ff](llama_token * out_tokens, int32_t max_tokens) -> int32_t {
        if (!out_tokens || max_tokens <= 0) {
            return 0;
        }
        if (allow_llg_ff) {
            const int32_t n_ff = llama_sampler_llg_compute_ff_tokens(grmr, out_tokens, max_tokens);
            if (n_ff > 0) {
                int32_t kept = 0;
                for (int32_t i = 0; i < n_ff; ++i) {
                    if (out_tokens[i] < 0 || (vocab && llama_vocab_is_eog(vocab, out_tokens[i]))) {
                        break;
                    }
                    kept++;
                }
                return kept;
            }
        }

        // Exact forced single-token chain: only emit when grammar allows literally 1 token ID.
        llama_sampler * clone = llama_sampler_clone(grmr);
        if (!clone) {
            return 0;
        }
        int32_t count = 0;
        while (count < max_tokens) {
            const uint32_t * m = nullptr;
            size_t nw = 0;
            uint32_t cnt = 0;
            if (!llama_sampler_llg_get_sparse_mask(clone, &m, &nw, &cnt) || !m || nw == 0 || cnt != 1) {
                break;
            }
            const llama_token forced_tok = find_single_allowed_token(m, nw);
            if (forced_tok == LLAMA_TOKEN_NULL || (vocab && llama_vocab_is_eog(vocab, forced_tok))) {
                break;
            }
            out_tokens[count++] = forced_tok;
            llama_sampler_accept(clone, forced_tok);
        }
        llama_sampler_free(clone);
        return count;
    };

    hooks.validate_prefix = [grmr](const llama_token * tokens, int32_t n_tokens) -> int32_t {
        if (!tokens || n_tokens <= 0) {
            return 0;
        }
        llama_sampler * clone = llama_sampler_clone(grmr);
        if (!clone) {
            return 0;
        }
        int32_t valid = 0;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_token tok = tokens[i];
            if (tok < 0) {
                break;
            }
            const uint32_t * m = nullptr;
            size_t nw = 0;
            uint32_t cnt = 0;
            if (llama_sampler_llg_get_sparse_mask(clone, &m, &nw, &cnt) && m && nw > 0) {
                const size_t w = static_cast<size_t>(tok) >> 5;
                if (w >= nw || ((m[w] >> (tok & 31)) & 1u) == 0) {
                    break;
                }
            } else {
                llama_token_data td = { tok, 0.0f, 0.0f };
                llama_token_data_array arr = { &td, 1, -1, false };
                llama_sampler_apply(clone, &arr);
                if (td.logit == -INFINITY) {
                    break;
                }
            }
            llama_sampler_accept(clone, tok);
            valid++;
        }
        llama_sampler_free(clone);
        return valid;
    };

    return hooks;
}

//
// common_suffix_session
//

common_suffix_session::common_suffix_session(const common_suffix_cost_params & params)
    : params_(params), tree_(params.max_depth) {
}

void common_suffix_session::set_params(const common_suffix_cost_params & params) {
    const bool depth_changed = params.max_depth != params_.max_depth;
    params_ = params;
    if (depth_changed) {
        std::vector<llama_token> saved = committed_tokens_;
        tree_ = common_suffix_tree(params_.max_depth);
        committed_tokens_.clear();
        if (!saved.empty()) {
            reset(saved.data(), saved.size());
        }
    }
}

void common_suffix_session::reset(const llama_token * prompt, size_t n_prompt) {
    tree_.clear();
    committed_tokens_.clear();
    last_expected_accepted_ = 0.0f;
    last_drafted_count_     = 0;
    stats_ = common_suffix_stats{};

    if (prompt && n_prompt > 0) {
        committed_tokens_.assign(prompt, prompt + n_prompt);
        tree_.extend(0, committed_tokens_.data(), committed_tokens_.size());
    }
}

void common_suffix_session::sync_history(const llama_token * tokens, size_t n_tokens) {
    if (!tokens || n_tokens == 0) {
        if (!committed_tokens_.empty()) {
            tree_.clear();
            committed_tokens_.clear();
        }
        return;
    }

    size_t lcp = 0;
    const size_t min_len = std::min(committed_tokens_.size(), n_tokens);
    while (lcp < min_len && committed_tokens_[lcp] == tokens[lcp]) {
        lcp++;
    }

    if (lcp == committed_tokens_.size()) {
        if (n_tokens > committed_tokens_.size()) {
            const size_t n_new = n_tokens - committed_tokens_.size();
            tree_.extend(0, tokens + committed_tokens_.size(), n_new);
            committed_tokens_.insert(committed_tokens_.end(), tokens + committed_tokens_.size(), tokens + n_tokens);
        }
        return;
    }

    // History rolled back or diverged: rebuild this session's local tree cleanly.
    tree_.clear();
    committed_tokens_.assign(tokens, tokens + n_tokens);
    tree_.extend(0, committed_tokens_.data(), committed_tokens_.size());
}

float common_suffix_session::compute_net_gain(
        int32_t L,
        float expected_acc,
        float p_all_accepted,
        bool * out_used_ckpt) const {
    if (L <= 0) {
        if (out_used_ckpt) {
            *out_used_ckpt = false;
        }
        return 0.0f;
    }

    const float p_mismatch = std::clamp(1.0f - p_all_accepted, 0.0f, 1.0f);
    const float verify_cost = params_.verify_cost_per_token * static_cast<float>(L);
    const float rb_cost     = params_.rollback_cost * p_mismatch;

    const bool needs_ckpt = params_.rollback_always_checkpoints ||
                            (params_.rs_rollback_limit > 0 && static_cast<uint32_t>(L) > params_.rs_rollback_limit);
    if (out_used_ckpt) {
        *out_used_ckpt = needs_ckpt;
    }

    // Checkpoint capture runs unconditionally before verify whenever needs_ckpt is true,
    // and checkpoint restore + replay adds penalty proportional to mismatch probability.
    const float ckpt_cost = needs_ckpt
        ? (params_.checkpoint_cost * (0.35f + 0.65f * p_mismatch))
        : 0.0f;

    return expected_acc - (verify_cost + rb_cost + ckpt_cost);
}

common_suffix_draft common_suffix_session::speculate(
        const llama_token * context,
        size_t n_context,
        int32_t n_max_override,
        const common_suffix_grammar_hooks * grammar) {
    common_suffix_draft best;

    const int32_t effective_n_max = n_max_override > 0
        ? std::min(params_.max_spec_tokens, n_max_override)
        : params_.max_spec_tokens;
    if (effective_n_max <= 0) {
        return best;
    }

    const bool use_grammar = grammar && grammar->active;

    // 1. Collect deterministically forced single-token continuations from grammar.
    std::vector<llama_token> forced_prefix;
    if (use_grammar && params_.grammar_force && grammar->get_forced_tokens) {
        forced_prefix.resize(static_cast<size_t>(effective_n_max));
        const int32_t n_forced = grammar->get_forced_tokens(forced_prefix.data(), effective_n_max);
        forced_prefix.resize(n_forced > 0 ? static_cast<size_t>(n_forced) : 0);
        stats_.n_forced_tokens += forced_prefix.size();
    }

    const int32_t n_forced = static_cast<int32_t>(forced_prefix.size());

    // Baseline candidate: forced prefix alone (guaranteed probability 1.0 per token).
    if (n_forced > 0) {
        best.tokens = forced_prefix;
        best.probs.assign(static_cast<size_t>(n_forced), 1.0f);
        best.forced.assign(static_cast<size_t>(n_forced), 1);
        best.forced_prefix_len = n_forced;
        best.expected_accepted = static_cast<float>(n_forced);
        bool used_ckpt = false;
        best.net_gain = compute_net_gain(n_forced, best.expected_accepted, 1.0f, &used_ckpt);
        best.expected_cost = best.expected_accepted - best.net_gain;
        best.used_checkpoint_penalty = used_ckpt;
    }

    const int32_t rem_max = effective_n_max - n_forced;
    if (rem_max <= 0) {
        if (best.net_gain > params_.min_net_gain || static_cast<int32_t>(best.tokens.size()) >= std::max(1, params_.min_spec_tokens)) {
            stats_.n_drafts++;
            stats_.n_drafted_tokens += best.tokens.size();
            last_expected_accepted_ = best.expected_accepted;
            last_drafted_count_     = best.tokens.size();
        }
        return best;
    }

    // Build context for suffix lookup (append forced_prefix when present).
    std::vector<llama_token> ext_context;
    const llama_token * match_ctx = context;
    size_t match_ctx_len = n_context;
    if (n_forced > 0) {
        ext_context.reserve(n_context + forced_prefix.size());
        if (context && n_context > 0) {
            ext_context.insert(ext_context.end(), context, context + n_context);
        }
        ext_context.insert(ext_context.end(), forced_prefix.begin(), forced_prefix.end());
        match_ctx = ext_context.data();
        match_ctx_len = ext_context.size();
    }

    const int32_t max_match = std::min<int32_t>(params_.max_depth, static_cast<int32_t>(match_ctx_len));
    const common_suffix_grammar_hooks * step0_grammar =
        (use_grammar && params_.grammar_filter && n_forced == 0) ? grammar : nullptr;

    std::vector<llama_token> path_tokens;
    std::vector<float> path_probs;
    std::vector<llama_token> tree_tokens;
    std::vector<int32_t> tree_parents;
    std::vector<float> tree_probs;

    auto eval_candidate_path = [&](
            const std::vector<llama_token> & cand_suffix,
            const std::vector<float> & cand_probs,
            int32_t match_len,
            const std::vector<llama_token> * dbg_tree_toks,
            const std::vector<int32_t> * dbg_tree_pars,
            const std::vector<float> * dbg_tree_probs) {
        if (cand_suffix.empty()) {
            return;
        }

        // Validate full (forced_prefix + cand_suffix) against multi-step grammar if active.
        int32_t valid_suffix_len = static_cast<int32_t>(cand_suffix.size());
        if (use_grammar && params_.grammar_filter && grammar->validate_prefix) {
            std::vector<llama_token> full_cand;
            full_cand.reserve(forced_prefix.size() + cand_suffix.size());
            full_cand.insert(full_cand.end(), forced_prefix.begin(), forced_prefix.end());
            full_cand.insert(full_cand.end(), cand_suffix.begin(), cand_suffix.end());
            const int32_t valid_total = grammar->validate_prefix(
                full_cand.data(), static_cast<int32_t>(full_cand.size()));
            valid_suffix_len = std::max<int32_t>(0, valid_total - n_forced);
            if (valid_suffix_len < static_cast<int32_t>(cand_suffix.size())) {
                stats_.n_grammar_pruned += static_cast<uint64_t>(cand_suffix.size() - valid_suffix_len);
            }
        }
        if (valid_suffix_len <= 0) {
            return;
        }

        // Evaluate explicit cost model G(L) over all prefixes L = n_forced + 1 .. n_forced + valid_suffix_len.
        float cum_expected = static_cast<float>(n_forced);
        int32_t best_L_s = 0;
        float best_gain = -1e9f;
        float best_exp  = cum_expected;
        bool best_ckpt  = false;

        for (int32_t k = 0; k < valid_suffix_len; ++k) {
            const float cal_p = std::clamp(cand_probs[k] * stats_.ewma_accept_mult, 0.0f, 1.0f);
            cum_expected += cal_p;
            const int32_t total_L = n_forced + k + 1;
            bool used_ckpt = false;
            const float gain = compute_net_gain(total_L, cum_expected, cal_p, &used_ckpt);
            if (gain > best_gain) {
                best_gain = gain;
                best_L_s  = k + 1;
                best_exp  = cum_expected;
                best_ckpt = used_ckpt;
            }
        }

        if (best_L_s > 0 && best_gain >= best.net_gain) {
            best.tokens.clear();
            best.probs.clear();
            best.forced.clear();
            best.tokens.reserve(static_cast<size_t>(n_forced + best_L_s));
            best.probs.reserve(static_cast<size_t>(n_forced + best_L_s));
            best.forced.reserve(static_cast<size_t>(n_forced + best_L_s));

            for (int32_t i = 0; i < n_forced; ++i) {
                best.tokens.push_back(forced_prefix[i]);
                best.probs.push_back(1.0f);
                best.forced.push_back(1);
            }
            for (int32_t i = 0; i < best_L_s; ++i) {
                best.tokens.push_back(cand_suffix[i]);
                best.probs.push_back(std::clamp(cand_probs[i] * stats_.ewma_accept_mult, 0.0f, 1.0f));
                best.forced.push_back(0);
            }
            best.match_len               = match_len;
            best.forced_prefix_len       = n_forced;
            best.expected_accepted       = best_exp;
            best.net_gain                = best_gain;
            best.expected_cost           = best_exp - best_gain;
            best.used_checkpoint_penalty = best_ckpt;
            if (dbg_tree_toks && dbg_tree_pars && dbg_tree_probs) {
                best.tree_tokens  = *dbg_tree_toks;
                best.tree_parents = *dbg_tree_pars;
                best.tree_probs   = *dbg_tree_probs;
            } else {
                best.tree_tokens.clear();
                best.tree_parents.clear();
                best.tree_probs.clear();
            }
        }
    };

    for (int32_t match_len = 1; match_len <= max_match; ++match_len) {
        const auto match = tree_.match_context(
            match_ctx + (match_ctx_len - static_cast<size_t>(match_len)),
            static_cast<size_t>(match_len));
        if (!match.node) {
            break;
        }

        int32_t cand_limit = static_cast<int32_t>(
            static_cast<float>(match_len) * params_.max_spec_factor + params_.max_spec_offset + 1e-6f);
        cand_limit = std::clamp(cand_limit, 0, rem_max);
        if (cand_limit <= 0) {
            continue;
        }

        if (params_.use_tree_spec) {
            const int32_t tree_budget = std::min<int32_t>(cand_limit * 4, 64);
            tree_.speculate_tree(
                match.node, match.idx, tree_budget, params_.min_token_prob,
                step0_grammar, tree_tokens, tree_parents, tree_probs,
                &stats_.n_grammar_pruned);

            if (tree_tokens.empty()) {
                continue;
            }

            // Rank candidate paths inside the explored multi-branch tree by expected net gain
            // (and try top leaves in case grammar pruning rejects the top branch).
            const size_t n_nodes = tree_tokens.size();
            std::vector<uint8_t> is_parent(n_nodes, 0);
            std::vector<int32_t> depth(n_nodes, 1);
            std::vector<float> path_exp(n_nodes, 0.0f);
            std::vector<float> path_gain(n_nodes, -1e9f);

            for (size_t u = 0; u < n_nodes; ++u) {
                const int32_t p = tree_parents[u];
                const float cal_p = std::clamp(tree_probs[u] * stats_.ewma_accept_mult, 0.0f, 1.0f);
                if (p >= 0 && static_cast<size_t>(p) < u) {
                    is_parent[p] = 1;
                    depth[u] = depth[p] + 1;
                    path_exp[u] = path_exp[p] + cal_p;
                } else {
                    depth[u] = 1;
                    path_exp[u] = cal_p;
                }
                if (depth[u] <= cand_limit) {
                    const int32_t total_L = n_forced + depth[u];
                    path_gain[u] = compute_net_gain(
                        total_L, static_cast<float>(n_forced) + path_exp[u], cal_p, nullptr);
                }
            }

            // Collect top distinct candidate endpoints (preferring leaves and highest gain).
            std::vector<size_t> order;
            order.reserve(n_nodes);
            for (size_t u = 0; u < n_nodes; ++u) {
                if (depth[u] <= cand_limit) {
                    order.push_back(u);
                }
            }
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                if (path_gain[a] != path_gain[b]) {
                    return path_gain[a] > path_gain[b];
                }
                return is_parent[a] < is_parent[b];
            });

            const size_t max_branches_to_check = (use_grammar && params_.grammar_filter) ? 4 : 1;
            const size_t n_check = std::min(order.size(), max_branches_to_check);
            for (size_t bi = 0; bi < n_check; ++bi) {
                const size_t leaf = order[bi];
                path_tokens.clear();
                path_probs.clear();
                int32_t cur = static_cast<int32_t>(leaf);
                while (cur >= 0) {
                    path_tokens.push_back(tree_tokens[cur]);
                    path_probs.push_back(tree_probs[cur]);
                    cur = tree_parents[cur];
                }
                std::reverse(path_tokens.begin(), path_tokens.end());
                std::reverse(path_probs.begin(), path_probs.end());

                eval_candidate_path(
                    path_tokens, path_probs, match_len,
                    &tree_tokens, &tree_parents, &tree_probs);
            }
        } else {
            tree_.speculate_path(
                match.node, match.idx, cand_limit, params_.min_token_prob,
                step0_grammar, path_tokens, path_probs,
                &stats_.n_grammar_pruned);
            eval_candidate_path(path_tokens, path_probs, match_len, nullptr, nullptr, nullptr);
        }
    }

    if (best.net_gain <= params_.min_net_gain &&
        static_cast<int32_t>(best.tokens.size()) > params_.min_spec_tokens) {
        if (params_.min_spec_tokens <= 0) {
            best = common_suffix_draft{};
        } else {
            best.tokens.resize(static_cast<size_t>(params_.min_spec_tokens));
            best.probs.resize(static_cast<size_t>(params_.min_spec_tokens));
            best.forced.resize(static_cast<size_t>(params_.min_spec_tokens));
        }
    }

    stats_.n_drafts++;
    stats_.n_drafted_tokens += best.tokens.size();
    last_expected_accepted_ = best.expected_accepted;
    last_drafted_count_     = best.tokens.size();

    return best;
}

void common_suffix_session::observe_accept(size_t n_accepted, size_t n_drafted) {
    const size_t denom_drafted = n_drafted > 0 ? n_drafted : last_drafted_count_;
    stats_.n_accepted_tokens += n_accepted;
    if (denom_drafted > 0 && n_accepted < denom_drafted) {
        stats_.n_rollbacks++;
    }

    if (last_expected_accepted_ > 0.25f) {
        const float ratio = std::clamp(
            static_cast<float>(n_accepted) / last_expected_accepted_,
            0.25f, 1.25f);
        constexpr float alpha = 0.15f;
        stats_.ewma_accept_mult = std::clamp(
            (1.0f - alpha) * stats_.ewma_accept_mult + alpha * ratio,
            0.25f, 1.25f);
    }

    last_expected_accepted_ = 0.0f;
    last_drafted_count_     = 0;
}

void common_suffix_session::serialize(std::vector<uint8_t> & out) const {
    out.clear();
    const uint32_t n_tokens = static_cast<uint32_t>(committed_tokens_.size());
    out.reserve(sizeof(uint32_t) * 3 + sizeof(common_suffix_stats) + sizeof(float) +
                static_cast<size_t>(n_tokens) * sizeof(int32_t));

    write_pod(out, SUFFIX_STATE_MAGIC);
    write_pod(out, SUFFIX_STATE_VERSION);
    write_pod(out, n_tokens);
    write_pod(out, stats_);
    write_pod(out, last_expected_accepted_);
    write_pod(out, static_cast<uint32_t>(last_drafted_count_));
    if (n_tokens > 0) {
        const size_t off = out.size();
        out.resize(off + static_cast<size_t>(n_tokens) * sizeof(llama_token));
        std::memcpy(out.data() + off, committed_tokens_.data(),
                    static_cast<size_t>(n_tokens) * sizeof(llama_token));
    }
}

bool common_suffix_session::validate_serialized(const uint8_t * data, size_t size) {
    if (!data) {
        return false;
    }
    size_t off = 0;
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t n_tokens = 0;
    common_suffix_stats tmp_stats;
    float tmp_exp = 0.0f;
    uint32_t tmp_cnt = 0;

    if (!read_pod(data, size, off, magic) || magic != SUFFIX_STATE_MAGIC) {
        return false;
    }
    if (!read_pod(data, size, off, version) || version != SUFFIX_STATE_VERSION) {
        return false;
    }
    if (!read_pod(data, size, off, n_tokens)) {
        return false;
    }
    if (!read_pod(data, size, off, tmp_stats) ||
        !read_pod(data, size, off, tmp_exp) ||
        !read_pod(data, size, off, tmp_cnt)) {
        return false;
    }
    const size_t expected_bytes = off + static_cast<size_t>(n_tokens) * sizeof(llama_token);
    return size == expected_bytes;
}

bool common_suffix_session::deserialize(const uint8_t * data, size_t size) {
    if (!validate_serialized(data, size)) {
        return false;
    }

    size_t off = 0;
    uint32_t magic = 0;
    uint32_t version = 0;
    uint32_t n_tokens = 0;
    uint32_t drafted_cnt = 0;
    common_suffix_stats new_stats;
    float new_exp = 0.0f;

    read_pod(data, size, off, magic);
    read_pod(data, size, off, version);
    read_pod(data, size, off, n_tokens);
    read_pod(data, size, off, new_stats);
    read_pod(data, size, off, new_exp);
    read_pod(data, size, off, drafted_cnt);

    std::vector<llama_token> new_tokens(n_tokens);
    if (n_tokens > 0) {
        std::memcpy(new_tokens.data(), data + off, static_cast<size_t>(n_tokens) * sizeof(llama_token));
    }

    // Fast path: if committed_tokens_ already matches new_tokens, avoid rebuilding the tree.
    if (new_tokens.size() != committed_tokens_.size() ||
        !std::equal(new_tokens.begin(), new_tokens.end(), committed_tokens_.begin())) {
        sync_history(new_tokens.data(), new_tokens.size());
    }

    stats_ = new_stats;
    last_expected_accepted_ = new_exp;
    last_drafted_count_     = drafted_cnt;
    return true;
}
