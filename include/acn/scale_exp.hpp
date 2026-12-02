#pragma once

// Checked arithmetic on the scale exponent k (DESIGN.md §4.4). k is a
// machine word (ScaleExp: i32, or i64 with ACN_SCALE_EXP_64), and every
// operation that computes a new k goes through these helpers: a k outside
// ScaleExp's range raises std::overflow_error (see ACN_REQUIRE) instead of
// wrapping around to a value of a completely different magnitude. The
// operands may have any integer type; the result is computed exactly, so
// only the final k is range-checked.

#include <stdexcept>

#include "acn/config.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE::detail {

inline constexpr const char* kScaleExpOutOfRange = "acn: scale exponent (k) out of range";

/// a + b as a ScaleExp; std::overflow_error if it does not fit.
template <class A, class B>
ScaleExp scale_exp_add(A a, B b) {
    ScaleExp sum;
    ACN_REQUIRE(!__builtin_add_overflow(a, b, &sum), std::overflow_error, kScaleExpOutOfRange);
    return sum;
}

/// a - b as a ScaleExp; std::overflow_error if it does not fit.
template <class A, class B>
ScaleExp scale_exp_sub(A a, B b) {
    ScaleExp difference;
    ACN_REQUIRE(!__builtin_sub_overflow(a, b, &difference), std::overflow_error, kScaleExpOutOfRange);
    return difference;
}

/// to - from for to >= from: the number of sqrt(2) factors a scale
/// alignment multiplies in. Can only overflow with a 64-bit ScaleExp.
inline long long scale_exp_distance(ScaleExp to, ScaleExp from) {
    long long distance;
    ACN_REQUIRE(!__builtin_sub_overflow(to, from, &distance), std::overflow_error, kScaleExpOutOfRange);
    return distance;
}

}  // namespace acn::detail
