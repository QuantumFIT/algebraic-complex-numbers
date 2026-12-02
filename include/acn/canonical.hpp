#pragma once

// The canonical-form invariant (DESIGN.md §4): a value (c, k) denoting
// u / sqrt(2)^k is canonical iff either all coefficients are zero and k==0,
// or sqrt(2) does not divide the numerator u. Canonicalizing never clamps k
// at zero; k may go negative.

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include "acn/config.hpp"
#include "acn/int_backend.hpp"
#include "acn/scale_exp.hpp"
#include "acn/stats.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

template <class Int>
constexpr bool all_zero(std::span<const Int> c) {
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

/// True iff sqrt(2) divides u = sum(c[j] * omega^j); requires c.size() >= 4.
// sqrt(2) | u iff sqrt(2) * u is all even, and in blocks B0..B3 of n/4
// coefficients sqrt(2) * u is (B1 - B3, B0 + B2, B1 + B3, B2 - B0) (see
// divide_by_sqrt2). So this is a parity test, with no arithmetic that
// could overflow: c[j] and c[j + n/2] are both even or both odd for every
// j < n/2.
template <class Int>
bool sqrt2_divides(std::span<const Int> c) {
    const std::size_t half = c.size() / 2;
    for (std::size_t j = 0; j < half; ++j)
        if (c[j].is_even() != c[j + half].is_even())
            return false;
    return true;
}

/// Replaces u = sum(c[j] * omega^j) by u / sqrt(2) in place; requires
/// c.size() >= 4 and sqrt2_divides(c).
// u / sqrt(2) = sqrt(2) * u / 2 with sqrt(2) = omega^(n/4) - omega^(3n/4):
// in blocks of n/4 coefficients, (B0, B1, B2, B3) becomes
// ((B1 - B3)/2, (B0 + B2)/2, (B1 + B3)/2, (B2 - B0)/2), a butterfly on the
// equal-parity pairs (B0, B2) and (B1, B3). Each result is half the sum or
// difference of two coefficients, so it fits wherever they do, and
// Int::half_sum/half_difference never form the full sum: a fixed-width
// Int cannot overflow here.
template <class Int>
void divide_by_sqrt2(std::span<Int> c) {
    const std::size_t q = c.size() / 4;
    for (std::size_t i = 0; i < q; ++i) {
        Int r0 = Int::half_difference(c[i + q], c[i + 3 * q]);
        Int r1 = Int::half_sum(c[i], c[i + 2 * q]);
        Int r2 = Int::half_sum(c[i + q], c[i + 3 * q]);
        Int r3 = Int::half_difference(c[i + 2 * q], c[i]);
        c[i] = std::move(r0);
        c[i + q] = std::move(r1);
        c[i + 2 * q] = std::move(r2);
        c[i + 3 * q] = std::move(r3);
    }
}

/// True iff (c, k) is already in canonical form.
// scratch is unused, as in canonicalize.
template <class Int>
bool is_canonical(std::span<const Int> c, ScaleExp k, std::span<Int> scratch) {
    (void)scratch;
    const std::size_t n = c.size();
    if (all_zero<Int>(c))
        return k == 0;
    if (n < 4)
        return !all_even<Int>(c);
    return !sqrt2_divides<Int>(c);
}

namespace detail {

// canonicalize's sqrt(2) step at the minimum k, which it cannot take:
// undoes the even reduction by `shift` that came before it on c (the
// caller restores k), and raises std::overflow_error. The even reduction
// shifted values that 2^shift divides, so shifting them back restores
// them exactly, without overflow.
template <class Int>
[[noreturn]] ACN_COLD void undo_even_reduction_and_throw(std::span<Int> c, int shift) {
    for (auto& value : c)
        if (!value.is_zero())
            value = value.shift_left(shift);
    require_failed<std::overflow_error>(kScaleExpOutOfRange);
}

// An upper bound on how far canonicalize can lower k for coefficients of
// type Int, or 0 if there is none (BigInt, or a backend not listed here).
// Every nonzero value of a fixed-width Int has ctz() < its bit width w: the
// even reduction lowers k by 2 * ctz() <= 2w - 2, and the sqrt(2) step by
// at most one more. That holds for any coefficients, also for those of a
// result that overflowed.
template <class Int>
inline constexpr long long kMaxCanonicalReduction = 0;

template <class Word>
inline constexpr long long kMaxCanonicalReduction<Checked<Word>> = 2 * 8 * static_cast<long long>(sizeof(Word)) - 1;

/// True if canonicalize cannot raise std::overflow_error for a value whose
/// k is raw_k: raw_k is at least kMaxCanonicalReduction above the minimum.
/// Always false for a backend without such a bound. The _into forms of Acn
/// and AcnDyn test it to keep the strong exception guarantee (DESIGN.md
/// §3.5) without a temporary in the common case.
template <class Int>
constexpr bool canonicalize_cannot_throw(ScaleExp raw_k) {
    if constexpr (kMaxCanonicalReduction<Int> == 0)
        return false;
    else
        return raw_k >= std::numeric_limits<ScaleExp>::min() + kMaxCanonicalReduction<Int>;
}

}  // namespace detail

/// Reduces (c, k) to the unique canonical form in place. scratch is not
/// used: it may be empty, or else must have size 2*c.size() and must not
/// alias c. If the canonical k would leave ScaleExp, raises
/// std::overflow_error and leaves (c, k) unchanged.
// canonicalize(c, k): in place. `scratch` is no longer used (the sqrt(2)
// step works in place) but stays in the signature, so callers are
// unchanged; the library's own pass an empty span. Never flags a
// Checked overflow: the even reduction only shifts right, and the sqrt(2)
// step is a parity test and divide_by_sqrt2. The even reduction
// range-checks its new k before it changes c. If the sqrt(2) step's k is
// out of range, the even reduction is undone on that (cold) path, so a
// throw leaves (c, k) unchanged at no cost to the common case.
template <class Int>
void canonicalize(std::span<Int> c, ScaleExp& k, std::span<Int> scratch) {
    const std::size_t n = c.size();
    ACN_ASSERT(scratch.empty() || scratch.size() == 2 * n);
    ACN_ASSERT(scratch.empty() || scratch.data() != c.data());
    (void)scratch;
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

    if (n < 4) {
        // No omega^(n/4); the bulk-even path above is all there is.
        ACN_ASSERT(is_canonical<Int>(std::span<const Int>(c), k, scratch));
        return;
    }

    // A hidden common 1/sqrt(2) factor. There is at most one: some
    // coefficient is odd now, so 2 = sqrt(2)^2 does not divide u.
    if (!sqrt2_divides<Int>(std::span<const Int>(c)))
        return;
    ScaleExp reduced_k;
    if (__builtin_sub_overflow(k, 1, &reduced_k)) [[unlikely]] {
        // shared_ctz >= 0, as c is not all zero, and k fitted before the
        // even reduction lowered it by 2 * shared_ctz.
        k = static_cast<ScaleExp>(k + 2 * shared_ctz);
        detail::undo_even_reduction_and_throw<Int>(c, shared_ctz);
    }
    divide_by_sqrt2<Int>(c);
    k = reduced_k;
    // The step multiplies by sqrt(2) and halves; the parity test that
    // rejects the other cases multiplies nothing.
    ACN_STAT_INC(mul_by_sqrt2_calls);
    ACN_STAT_INC(canonicalize_iterations);
    // The debug check of DESIGN.md §10: the result is canonical.
    ACN_ASSERT(is_canonical<Int>(std::span<const Int>(c), k, scratch));
}

}  // namespace acn
