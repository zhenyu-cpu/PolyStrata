#include "qsa_host_runs.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <random>
#include <vector>

using strata::poly::for_qsa_host_run;

static void check(const std::vector<int32_t>& ids, std::size_t expected_runs) {
    constexpr std::size_t source_rows = 8192;
    // Two code planes and two scale planes, with distinct data per plane.
    const std::array<std::size_t, 4> widths = {512, 32, 512, 32};
    for (std::size_t lane = 0; lane < widths.size(); ++lane) {
        const std::size_t w = widths[lane];
        std::mt19937 random(static_cast<unsigned>(42 + lane));
        std::vector<uint8_t> src(source_rows * w);
        for (uint8_t& byte : src) byte = static_cast<uint8_t>(random());
        std::vector<uint8_t> ref(ids.size() * w + 32, 0xa5), actual = ref;
        for (std::size_t j = 0; j < ids.size(); ++j)
            std::memcpy(ref.data() + 16 + j * w, src.data() + ids[j] * w, w);
        std::size_t calls = 0;
        for_qsa_host_run(ids.data(), static_cast<int>(ids.size()),
            [&](std::size_t dst, std::size_t from, std::size_t rows) {
                std::memcpy(actual.data() + 16 + dst * w, src.data() + from * w, rows * w);
                ++calls;
            });
        assert(actual == ref);
        assert(calls == expected_runs);
    }
}

int main() {
    check({}, 0);
    check({8191}, 1);
    check({0, 1, 2, 4, 5, 5, 3, 7, 8, 9}, 5);
    std::vector<int32_t> ids;
    for (int b = 0; b < 512; ++b)
        for (int r = 0; r < 4; ++r) ids.push_back(b * 12 + r);
    for (int r = 0; r < 3; ++r) ids.push_back(8189 + r);
    check(ids, 513);
    std::reverse(ids.begin(), ids.end());
    check(ids, ids.size());
    std::mt19937 random(123);
    for (int32_t& id : ids) id = static_cast<int32_t>(random() % 8192);
    std::size_t runs = 1;
    for (std::size_t i = 1; i < ids.size(); ++i) runs += ids[i] != ids[i - 1] + 1;
    check(ids, runs);
    // Avoid overflow if a caller's selection ends at INT32_MAX.
    const int32_t edge[] = {INT32_MAX - 1, INT32_MAX, 0};
    std::size_t calls = 0;
    for_qsa_host_run(edge, 3, [&](std::size_t, std::size_t, std::size_t) { ++calls; });
    assert(calls == 2);
}
