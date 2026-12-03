#pragma once

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

// Returns the preferred default thread count (P-core logical threads on hybrid CPUs when
// P-core pinning is enabled, otherwise all logical hardware threads).
int32_t llama_cpu_default_n_threads_impl(void);

// Returns true if BEEHIVE_PIN_P_CORES / LLAMA_PIN_P_CORES disables automatic P-core pinning.
bool llama_cpu_p_core_pinning_disabled(void);

#ifdef __cplusplus
}
#endif
