#pragma once

// Registration entry points and shared helpers for the document-sourced
// optimization verification suite (`benchmark_doc_optimizations`).
//
// The suite implements 11 document-sourced paired A/B cases (documented in
// `.agents/skills/lc_optimize/doc_optimization_ab_reference.md`) on top of the
// shared harness in `src/tests/common/ab_bench.h`. Cases are split into three translation units
// (memory / compute / control) so each file stays small; every file keeps its
// helpers in a unique namespace (`luisa::test::doc_opt::<group>`) because the
// xmake build enables unity (jumbo) translation units.

#include "ab_bench.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace luisa::test::doc_opt {

void register_memory_cases();
void register_compute_cases();
void register_control_cases();

namespace util {

using namespace luisa::test::ab;

/// Bit-exact signed-integer buffer comparison (no float rounding involved).
[[nodiscard]] inline VerifyReport verify_int_exact(luisa::span<const int> actual,
                                                   luisa::span<const int> expected,
                                                   std::string_view label = {}) noexcept {
    VerifyReport rep{};
    auto n = std::min(actual.size(), expected.size());
    rep.checked = n;
    if (actual.size() != expected.size()) {
        rep.mismatches += static_cast<uint64_t>(actual.size() > expected.size() ?
                                                    actual.size() - expected.size() :
                                                    expected.size() - actual.size());
        rep.first_mismatch = n;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (actual[i] != expected[i]) {
            ++rep.mismatches;
            if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
        }
        auto d = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        rep.max_abs_error = std::max(rep.max_abs_error, d);
        rep.max_rel_error = std::max(rep.max_rel_error, d);
    }
    (void)label;
    return rep;
}

/// Bit-exact unsigned-integer buffer comparison.
[[nodiscard]] inline VerifyReport verify_uint_exact(luisa::span<const uint32_t> actual,
                                                    luisa::span<const uint32_t> expected,
                                                    std::string_view label = {}) noexcept {
    VerifyReport rep{};
    auto n = std::min(actual.size(), expected.size());
    rep.checked = n;
    if (actual.size() != expected.size()) {
        rep.mismatches += static_cast<uint64_t>(actual.size() > expected.size() ?
                                                    actual.size() - expected.size() :
                                                    expected.size() - actual.size());
        rep.first_mismatch = n;
    }
    for (size_t i = 0u; i < n; ++i) {
        if (actual[i] != expected[i]) {
            ++rep.mismatches;
            if (rep.first_mismatch == static_cast<size_t>(-1)) { rep.first_mismatch = i; }
        }
        auto d = std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        rep.max_abs_error = std::max(rep.max_abs_error, d);
        rep.max_rel_error = std::max(rep.max_rel_error, d);
    }
    (void)label;
    return rep;
}

/// Cleanly mark a case as skipped (backend-gated): both arms "verified", no
/// timed samples (the harness yields INCONCLUSIVE with n_pairs == 0 and
/// Expectation::Any passes as long as both verified flags are true).
inline void mark_skipped(CaseContext &ctx, ArmResult &base, ArmResult &optimized,
                         const char *reason) noexcept {
    std::string detail = std::string{"[SKIP] "} + (reason != nullptr ? reason : "skipped");
    LUISA_INFO("{}", detail);
    base.verified = true;
    optimized.verified = true;
    base.correctness_detail = detail;
    optimized.correctness_detail = detail;
}

}// namespace util

}// namespace luisa::test::doc_opt
