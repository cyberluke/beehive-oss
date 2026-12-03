#include "llama-hybrid-cpu.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#    if defined(_MSC_VER)
#        include <intrin.h>
#    elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#        include <cpuid.h>
#    endif
#elif defined(__linux__)
#    include <fstream>
#    include <sched.h>
#    include <sstream>
#    include <unistd.h>
#endif

namespace {

struct hybrid_cpu_state {
    bool                    probed            = false;
    bool                    disabled          = false;
    llama_cpu_topology_info info              = {};
#if defined(_WIN32)
    DWORD_PTR               saved_proc_mask   = 0;
#elif defined(__linux__)
    bool                    has_saved_cpuset  = false;
    cpu_set_t               saved_cpuset      = {};
#endif
};

std::mutex & get_state_mutex() {
    static std::mutex mtx;
    return mtx;
}

hybrid_cpu_state & get_state() {
    static hybrid_cpu_state state;
    return state;
}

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

bool check_opt_out() {
    return is_env_false(std::getenv("BEEHIVE_PIN_P_CORES")) ||
           is_env_false(std::getenv("LLAMA_PIN_P_CORES"));
}

#if defined(_WIN32)

int popcount_u64(uint64_t x) {
    int n = 0;
    while (x) {
        x &= (x - 1);
        ++n;
    }
    return n;
}

uint64_t lowest_bit_u64(uint64_t x) {
    return x & (~x + 1);
}

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
uint32_t query_cpuid_max_leaf() {
#if defined(_MSC_VER)
    int regs[4] = { 0, 0, 0, 0 };
    __cpuid(regs, 0);
    return static_cast<uint32_t>(regs[0]);
#elif defined(__GNUC__) || defined(__clang__)
    return __get_cpuid_max(0, nullptr);
#else
    return 0;
#endif
}

// Match NAI-Lattice (cpu_telemetry.rs): CPUID leaf 0x1A subleaf 0, EAX[31:24]:
//   0x40 = Performance core (P-core)
//   0x20 = Efficiency core (E-core)
uint8_t probe_core_type_cpuid_1a(const GROUP_AFFINITY & ga, uint32_t max_leaf) {
    if (max_leaf < 0x1A || ga.Mask == 0) {
        return 0;
    }
    GROUP_AFFINITY probe = ga;
    probe.Mask = static_cast<KAFFINITY>(lowest_bit_u64(static_cast<uint64_t>(ga.Mask)));
    GROUP_AFFINITY prev = {};
    if (!SetThreadGroupAffinity(GetCurrentThread(), &probe, &prev)) {
        return 0;
    }
    int regs[4] = { 0, 0, 0, 0 };
#if defined(_MSC_VER)
    __cpuidex(regs, 0x1A, 0);
#elif defined(__GNUC__) || defined(__clang__)
    __cpuid_count(0x1A, 0, regs[0], regs[1], regs[2], regs[3]);
#endif
    SetThreadGroupAffinity(GetCurrentThread(), &prev, nullptr);
    return static_cast<uint8_t>((static_cast<uint32_t>(regs[0]) >> 24) & 0xFFu);
}
#else
uint32_t query_cpuid_max_leaf() { return 0; }
uint8_t probe_core_type_cpuid_1a(const GROUP_AFFINITY &, uint32_t) { return 0; }
#endif

struct core_entry {
    uint16_t group     = 0;
    uint64_t mask      = 0;
    uint8_t  eff_class = 0;
    uint8_t  core_type = 0; // 0x40 = P, 0x20 = E, 0 = unknown
};

void probe_topology_locked(hybrid_cpu_state & st) {
    if (st.probed) {
        return;
    }
    st.probed   = true;
    st.disabled = check_opt_out();
    st.info     = {};

    DWORD_PTR proc_mask = 0;
    DWORD_PTR sys_mask  = 0;
    if (GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
        st.saved_proc_mask   = proc_mask;
        st.info.active_mask  = static_cast<uint64_t>(proc_mask);
    }

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || buffer_size == 0) {
            return;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()),
            &buffer_size)) {
        return;
    }

    const uint32_t max_leaf = query_cpuid_max_leaf();
    std::vector<core_entry> cores;
    std::set<uint8_t> eff_classes;
    bool has_cpuid_p = false;
    bool has_cpuid_e = false;

    DWORD offset = 0;
    const DWORD header_size = FIELD_OFFSET(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor);
    while (offset + header_size <= buffer_size) {
        auto * info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
        if (info->Size < header_size || offset + info->Size > buffer_size) {
            break;
        }
        if (info->Relationship == RelationProcessorCore &&
            info->Size >= header_size + sizeof(PROCESSOR_RELATIONSHIP) &&
            info->Processor.GroupCount > 0) {
            const GROUP_AFFINITY & ga = info->Processor.GroupMask[0];
            core_entry entry;
            entry.group     = ga.Group;
            entry.mask      = static_cast<uint64_t>(ga.Mask);
            entry.eff_class = info->Processor.EfficiencyClass;
            entry.core_type = probe_core_type_cpuid_1a(ga, max_leaf);
            if (entry.core_type == 0x40) {
                has_cpuid_p = true;
            } else if (entry.core_type == 0x20) {
                has_cpuid_e = true;
            }
            eff_classes.insert(entry.eff_class);
            cores.push_back(entry);
        }
        offset += info->Size;
    }

    const bool hybrid_by_cpuid = has_cpuid_p && has_cpuid_e;
    const bool hybrid_by_eff   = !hybrid_by_cpuid && eff_classes.size() > 1;
    if (!hybrid_by_cpuid && !hybrid_by_eff) {
        return;
    }

    uint8_t max_eff = 0;
    for (const auto & c : cores) {
        max_eff = std::max(max_eff, c.eff_class);
    }

    st.info.is_hybrid = true;
    for (const auto & c : cores) {
        const bool is_p = hybrid_by_cpuid ? (c.core_type == 0x40) : (c.eff_class == max_eff);
        const int logical = popcount_u64(c.mask);
        if (is_p) {
            st.info.p_cores_physical += 1;
            st.info.p_cores_logical  += logical;
            if (c.group == 0) {
                st.info.p_core_mask |= c.mask;
            }
        } else {
            st.info.e_cores_physical += 1;
            st.info.e_cores_logical  += logical;
        }
    }
}

void disable_process_eco_qos() {
    // Prevent Windows 11 Thread Director / EcoQoS from parking or throttling
    // CPU inference or CUDA/Vulkan host<->VRAM transfer threads.
    struct beehive_power_throttling_state {
        ULONG Version;
        ULONG ControlMask;
        ULONG StateMask;
    };
    beehive_power_throttling_state pts = {};
    pts.Version     = 1;     // PROCESS_POWER_THROTTLING_CURRENT_VERSION
    pts.ControlMask = 0x1;   // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    pts.StateMask   = 0;     // disable execution-speed throttling
    // ProcessPowerThrottling = 4 in PROCESS_INFORMATION_CLASS
    SetProcessInformation(GetCurrentProcess(), static_cast<PROCESS_INFORMATION_CLASS>(4), &pts, sizeof(pts));
}

bool pin_process_locked(hybrid_cpu_state & st) {
    probe_topology_locked(st);
    if (st.disabled || !st.info.is_hybrid || st.info.p_core_mask == 0) {
        return false;
    }
    if (st.info.pinned_to_p_cores) {
        return true;
    }

    DWORD_PTR cur_mask = 0;
    DWORD_PTR sys_mask = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &cur_mask, &sys_mask)) {
        return false;
    }
    if (st.saved_proc_mask == 0) {
        st.saved_proc_mask = cur_mask;
    }

    const DWORD_PTR target = cur_mask & static_cast<DWORD_PTR>(st.info.p_core_mask);
    if (target == 0) {
        return false;
    }
    if (target != cur_mask) {
        if (!SetProcessAffinityMask(GetCurrentProcess(), target)) {
            return false;
        }
    }
    disable_process_eco_qos();
    st.info.pinned_to_p_cores = true;
    st.info.active_mask       = static_cast<uint64_t>(target);
    return true;
}

void restore_process_locked(hybrid_cpu_state & st) {
    if (!st.info.pinned_to_p_cores || st.saved_proc_mask == 0) {
        return;
    }
    if (SetProcessAffinityMask(GetCurrentProcess(), st.saved_proc_mask)) {
        st.info.pinned_to_p_cores = false;
        st.info.active_mask       = static_cast<uint64_t>(st.saved_proc_mask);
    }
}

#elif defined(__linux__)

bool parse_cpu_list_file(const char * path, std::vector<int> & cpus) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    std::string content;
    std::getline(f, content);
    if (content.empty()) {
        return false;
    }
    std::stringstream ss(content);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto dash = tok.find('-');
        if (dash == std::string::npos) {
            cpus.push_back(std::stoi(tok));
        } else {
            int lo = std::stoi(tok.substr(0, dash));
            int hi = std::stoi(tok.substr(dash + 1));
            for (int i = lo; i <= hi; ++i) {
                cpus.push_back(i);
            }
        }
    }
    return !cpus.empty();
}

void probe_topology_locked(hybrid_cpu_state & st) {
    if (st.probed) {
        return;
    }
    st.probed   = true;
    st.disabled = check_opt_out();
    st.info     = {};

    cpu_set_t cur;
    CPU_ZERO(&cur);
    if (sched_getaffinity(0, sizeof(cur), &cur) == 0) {
        st.saved_cpuset     = cur;
        st.has_saved_cpuset = true;
    }

    std::vector<int> p_cpus;
    std::vector<int> e_cpus;
    if (parse_cpu_list_file("/sys/devices/cpu_core/cpus", p_cpus) &&
        parse_cpu_list_file("/sys/devices/cpu_atom/cpus", e_cpus)) {
        st.info.is_hybrid        = true;
        st.info.p_cores_logical  = static_cast<int32_t>(p_cpus.size());
        st.info.e_cores_logical  = static_cast<int32_t>(e_cpus.size());
        std::set<std::string> p_siblings;
        std::set<std::string> e_siblings;
        for (int cpu : p_cpus) {
            if (cpu >= 0 && cpu < 64) {
                st.info.p_core_mask |= (1ULL << cpu);
            }
            std::ifstream tf("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            std::string line;
            if (tf.is_open() && std::getline(tf, line)) {
                p_siblings.insert(line);
            }
        }
        for (int cpu : e_cpus) {
            std::ifstream tf("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/thread_siblings_list");
            std::string line;
            if (tf.is_open() && std::getline(tf, line)) {
                e_siblings.insert(line);
            }
        }
        st.info.p_cores_physical = p_siblings.empty() ? st.info.p_cores_logical : static_cast<int32_t>(p_siblings.size());
        st.info.e_cores_physical = e_siblings.empty() ? st.info.e_cores_logical : static_cast<int32_t>(e_siblings.size());
    }
}

bool pin_process_locked(hybrid_cpu_state & st) {
    probe_topology_locked(st);
    if (st.disabled || !st.info.is_hybrid || !st.has_saved_cpuset || st.info.p_core_mask == 0) {
        return false;
    }
    if (st.info.pinned_to_p_cores) {
        return true;
    }
    cpu_set_t target;
    CPU_ZERO(&target);
    int count = 0;
    for (int i = 0; i < 64; ++i) {
        if ((st.info.p_core_mask & (1ULL << i)) && CPU_ISSET(i, &st.saved_cpuset)) {
            CPU_SET(i, &target);
            ++count;
        }
    }
    if (count == 0) {
        return false;
    }
    if (sched_setaffinity(0, sizeof(target), &target) != 0) {
        return false;
    }
    st.info.pinned_to_p_cores = true;
    st.info.active_mask       = st.info.p_core_mask;
    return true;
}

void restore_process_locked(hybrid_cpu_state & st) {
    if (!st.info.pinned_to_p_cores || !st.has_saved_cpuset) {
        return;
    }
    if (sched_setaffinity(0, sizeof(st.saved_cpuset), &st.saved_cpuset) == 0) {
        st.info.pinned_to_p_cores = false;
    }
}

#else

void probe_topology_locked(hybrid_cpu_state & st) {
    if (st.probed) {
        return;
    }
    st.probed   = true;
    st.disabled = check_opt_out();
    st.info     = {};
}

bool pin_process_locked(hybrid_cpu_state &) {
    return false;
}

void restore_process_locked(hybrid_cpu_state &) {
}

#endif

} // namespace

bool llama_cpu_pin_performance_cores(void) {
    std::lock_guard<std::mutex> lock(get_state_mutex());
    return pin_process_locked(get_state());
}

void llama_cpu_restore_process_affinity(void) {
    std::lock_guard<std::mutex> lock(get_state_mutex());
    restore_process_locked(get_state());
}

struct llama_cpu_topology_info llama_cpu_get_topology_info(void) {
    std::lock_guard<std::mutex> lock(get_state_mutex());
    auto & st = get_state();
    probe_topology_locked(st);
    return st.info;
}

int32_t llama_cpu_default_n_threads_impl(void) {
    std::lock_guard<std::mutex> lock(get_state_mutex());
    auto & st = get_state();
    probe_topology_locked(st);
    if (!st.disabled && st.info.is_hybrid && st.info.p_cores_logical > 0) {
        return st.info.p_cores_logical;
    }
    const unsigned int hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int32_t>(hw) : 1;
}

bool llama_cpu_p_core_pinning_disabled(void) {
    std::lock_guard<std::mutex> lock(get_state_mutex());
    auto & st = get_state();
    probe_topology_locked(st);
    return st.disabled;
}
