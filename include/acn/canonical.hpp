#pragma once

// The canonical-form invariant (DESIGN.md §4): a value (c, k) denoting
// u / sqrt(2)^k is canonical iff either all coefficients are zero and k==0,
// or sqrt(2) does not divide the numerator u. Canonicalizing never clamps k
// at zero; k may go negative.

#include <span>

#include "acn/config.hpp"
#include "acn/ring.hpp"
#include "acn/scale_exp.hpp"
#include "acn/stats.hpp"
#include "acn/types.hpp"

namespace acn {

template <class Int>
bool all_zero(std::span<const Int> c) {
    for (const auto& value : c)
        if (!value.is_zero())
            return false;
    return true;
}

template <class Int>
bool all_even(std::span<const Int> c) {
    for (const auto& value : c)
        if (!value.is_even())
            return false;
    return true;
}

/// Reduces (c, k) to the unique canonical form in place. scratch must
/// have size 2*c.size() and must not alias c.
// canonicalize(c, k): in place. `scratch` must have size 2 * c.size() and
// must not alias c.
template <class Int>
void canonicalize(std::span<Int> c, ScaleExp& k, std::span<Int> scratch) {
    const std::size_t n = c.size();
    ACN_ASSERT(scratch.size() == 2 * n);
    ACN_ASSERT(scratch.data() != c.data());
    ACN_STAT_INC(canonicalize_calls);

    if (all_zero<Int>(c)) {
        k = 0;
        return;
    }

    // Bulk even reduction: divide out every shared factor of two at once,
    // rather than one sqrt(2) step at a time.
    int shared_ctz = -1;
    for (const auto& value : c) {
        if (value.is_zero())
            continue;
        int t = value.ctz();
        if (shared_ctz < 0 || t < shared_ctz)
            shared_ctz = t;
    }
    if (shared_ctz > 0) {
        // The new k first: if it is out of range, (c, k) is left unchanged.
        const ScaleExp reduced_k = detail::scale_exp_sub(k, 2LL * shared_ctz);
        for (auto& value : c)
            if (!value.is_zero())
                value = value.shift_right(shared_ctz);
        k = reduced_k;
    }

    if (n < 4)
        return;  // no omega^(n/4); the bulk-even path above is all there is.

    std::span<Int> candidate = scratch.subspan(0, n);
    std::span<Int> sqrt2_scratch = scratch.subspan(n, n);

    // Check if there exists a hidden common 1/sqrt(2) factor.
    ring::mul_by_sqrt2<Int>(candidate, std::span<const Int>(c), sqrt2_scratch);
    if (all_even<Int>(candidate)) {
        const ScaleExp reduced_k = detail::scale_exp_sub(k, 1);
        for (std::size_t j = 0; j < n; ++j)
            c[j] = candidate[j].halve_exact();
        k = reduced_k;
        ACN_STAT_INC(canonicalize_iterations);
    }
}

/// True iff (c, k) is already in canonical form.
template <class Int>
bool is_canonical(std::span<const Int> c, ScaleExp k, std::span<Int> scratch) {
    const std::size_t n = c.size();
    if (all_zero<Int>(c))
        return k == 0;
    if (n < 4)
        return !all_even<Int>(c);
    std::span<Int> candidate = scratch.subspan(0, n);
    std::span<Int> sqrt2_scratch = scratch.subspan(n, n);
    ring::mul_by_sqrt2<Int>(candidate, c, sqrt2_scratch);
    return !all_even<Int>(candidate);
}

}  // namespace acn
