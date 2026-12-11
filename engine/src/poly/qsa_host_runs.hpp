#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Visit contiguous source rows in the original selection order. Duplicate and
// out-of-order IDs are preserved; no sorting or deduplication is performed.
template <class CopyRun>
inline void for_qsa_host_run(const int32_t* ids, int count, CopyRun copy) {
    for (int j = 0; j < count;) {
        int end = j + 1;
        while (end < count && int64_t{ids[end]} == int64_t{ids[end - 1]} + 1)
            ++end;
        copy(static_cast<std::size_t>(j), static_cast<std::size_t>(ids[j]),
             static_cast<std::size_t>(end - j));
        j = end;
    }
}

}  // namespace strata::poly
