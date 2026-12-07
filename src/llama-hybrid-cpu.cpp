#include "llama-hybrid-cpu.h"
#include "ggml-topology.h"

#include <cctype>
#include <cstdlib>
#include <string>

namespace {

bool is_env_false(const char * val) {
    if (!val || !*val) {
        return false;
    }
    std::string s(val);
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s == "0" || s == "false" || s == "off" || s == "no";
}

} // namespace

bool llama_cpu_pin_performance_cores(void) {
    return ggml_topology_pin_process_hybrid_p_cores();
}

void llama_cpu_restore_process_affinity(void) {
    ggml_topology_restore_process_affinity();
}

struct llama_cpu_topology_info llama_cpu_get_topology_info(void) {
    const struct ggml_topology_snapshot * snap = ggml_topology_get_snapshot();
    struct llama_cpu_topology_info out = {};
    if (!snap) {
        return out;
    }
    out.is_hybrid         = (snap->policy == GGML_CPU_ARCH_POLICY_HETEROGENEOUS_HYBRID);
    out.pinned_to_p_cores = ggml_topology_is_process_pinned_p_cores();
    out.p_cores_physical  = snap->p_cores_physical;
    out.p_cores_logical   = snap->p_cores_logical;
    out.e_cores_physical  = snap->e_cores_physical;
    out.e_cores_logical   = snap->e_cores_logical;
    out.p_core_mask       = snap->p_core_mask.words[0];
    out.active_mask       = ggml_topology_get_active_process_mask_u64();
    return out;
}

int32_t llama_cpu_default_n_threads_impl(void) {
    return ggml_topology_default_math_workers();
}

bool llama_cpu_p_core_pinning_disabled(void) {
    return is_env_false(std::getenv("BEEHIVE_PIN_P_CORES")) ||
           is_env_false(std::getenv("LLAMA_PIN_P_CORES"));
}
