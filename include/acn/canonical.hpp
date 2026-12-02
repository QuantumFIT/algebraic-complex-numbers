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
#include "acn/ring.hpp"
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
// A backend with an in-place set_half_difference (BigInt, which cannot
// overflow) runs the butterfly in place instead, so that it allocates
// nothing: (x, y) becomes ((x + y)/2, (y - x)/2) as y = (y - x)/2, then
// x += y, and two swaps put the four results where they belong.
template <class Int>
void divide_by_sqrt2(std::span<Int> c) {
    const std::size_t q = c.size() / 4;
    if constexpr (requires(Int& x, const Int& y) {
                      x.set_half_difference(y, y);
                      x += y;
                  }) {
        for (std::size_t i = 0; i < q; ++i) {
            c[i + 2 * q].set_half_difference(c[i + 2 * q], c[i]);  // (B2 - B0)/2
            c[i] += c[i + 2 * q];                                   // (B0 + B2)/2
            c[i + q].set_half_difference(c[i + q], c[i + 3 * q]);  // (B1 - B3)/2
            c[i + 3 * q] += c[i + q];                               // (B1 + B3)/2
            using std::swap;
            swap(c[i], c[i + q]);
            swap(c[i + 2 * q], c[i + 3 * q]);
        }
    } else {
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
}

namespace detail {

// True iff a numerator c that is not all zero is canonical, at any k:
// sqrt(2) (for c.size() < 4: 2) does not divide it. A parity scan.
template <class Int>
bool is_canonical_nonzero(std::span<const Int> c) {
    if (c.size() < 4)
        return !all_even<Int>(c);
    return !sqrt2_divides<Int>(c);
}

}  // namespace detail

/// True iff (c, k) is already in canonical form.
// scratch is unused, as in canonicalize.
template <class Int>
bool is_canonical(std::span<const Int> c, ScaleExp k, std::span<Int> scratch) {
    (void)scratch;
    if (all_zero<Int>(c))
        return k == 0;
    return detail::is_canonical_nonzero<Int>(c);
}

namespace detail {

// canonicalize_generic's sqrt(2) step at the minimum k, which it cannot take:
// undoes the even reduction by `shift` that came before it on c (the
// caller restores k), and raises std::overflow_error. The even reduction
// shifted values that 2^shift divides, so shifting them back restores
// them exactly, without overflow (and, for Checked, without a flag).
template <class Int>
[[noreturn]] ACN_COLD void undo_even_reduction_and_throw(std::span<Int> c, int shift) {
    for (auto& value : c)
        if (!value.is_zero())
            value = value.shift_left(shift);
    require_failed<std::overflow_error>(kScaleExpOutOfRange);
}

// canonicalize_words' even reduction when it lands on the minimum k, where
// a sqrt(2) step cannot lower k further: the parity test runs on the
// shifted words before c is written, so a throw leaves (c, k) unchanged
// (#18) and the hot path keeps nothing live for an undo (#45).
template <class Int>
ACN_COLD void canonicalize_words_to_min(std::span<Int> c, ScaleExp& k, int shared) {
    using Word = typename Int::word_type;
    const std::size_t n = c.size();
    if (n >= 4) {
        const std::size_t half = n / 2;
        bool divides = true;
        for (std::size_t j = 0; j < half; ++j)
            if ((((c[j].value() >> shared) ^ (c[j + half].value() >> shared)) & 1) != 0)
                divides = false;
        if (divides)
            require_failed<std::overflow_error>(kScaleExpOutOfRange);
    }
    for (auto& value : c)
        value = Int(static_cast<Word>(value.value() >> shared));
    k = std::numeric_limits<ScaleExp>::min();
}

// canonicalize for Checked<Word>, on the machine words: the OR of the
// coefficients is both the zero test and, by one countr_zero, the shared
// power of two (ctz(x | y) == min(ctz x, ctz y) for nonzero x, y, and
// ctz(-x) == ctz(x)); every coefficient is then shifted (0 >> t is 0), and
// the sqrt(2) test compares the low bits of c[j] and c[j + n/2]. The scan
// stops at the first odd coefficient (no shared factor of two then), and
// the parity test at the first mismatch. Both loops are deliberately
// scalar with an early exit: the coefficients were usually just stored
// one word at a time, and a vectorized OR reduction that loads them back
// as wider words stalls on store forwarding (measured: slower than the old
// per-coefficient ctz loop despite half the instructions).
// The early exit is a data-dependent branch on the OR chain. On an input
// with every coefficient even (no exit), the bare kernel at n = 4 takes
// about 5% more cycles than the per-coefficient ctz loop with GCC 15,
// though 16% fewer instructions (GCC 13 and Clang: fewer cycles too).
// Every path through Acn and AcnDyn is faster. A branch-free OR for
// n <= 4 made that input 1.2x faster, but canonical input 1.5x and Acn<4>
// products 1.4x slower in cycles, so it was not taken.
template <class Int>
void canonicalize_words(std::span<Int> c, ScaleExp& k) {
    using Word = typename Int::word_type;
    using Unsigned = typename unsigned_word<Word>::type;
    const std::size_t n = c.size();
    Unsigned any = 0;
    for (const auto& value : c) {
        any |= static_cast<Unsigned>(value.value());
        if ((any & 1u) != 0)
            break;
    }
    if (any == 0) {
        k = 0;
        return;
    }
    if ((any & 1u) == 0) {
        const int shared = trailing_zeros(any);
        // The new k first: if it is out of range, (c, k) is left unchanged.
        const ScaleExp reduced_k = scale_exp_sub(k, 2LL * shared);
        if (reduced_k == std::numeric_limits<ScaleExp>::min()) [[unlikely]] {
            canonicalize_words_to_min<Int>(c, k, shared);
            return;
        }
        for (auto& value : c)
            value = Int(static_cast<Word>(value.value() >> shared));
        k = reduced_k;
    }
    if (n < 4)
        return;
    const std::size_t half = n / 2;
    for (std::size_t j = 0; j < half; ++j)
        if (((c[j].value() ^ c[j + half].value()) & 1) != 0)
            return;
    // Nothing was shifted unless k > min (canonicalize_words_to_min handles
    // that case), so a throw here leaves (c, k) unchanged.
    const ScaleExp reduced_k = scale_exp_sub(k, 1);
    divide_by_sqrt2<Int>(c);
    k = reduced_k;
    ACN_STAT_INC(mul_by_sqrt2_calls);
    ACN_STAT_INC(canonicalize_iterations);
}

// canonicalize for any other IntBackend (BigInt): the same steps through
// the backend's members.
template <class Int>
void canonicalize_generic(std::span<Int> c, ScaleExp& k) {
    const std::size_t n = c.size();
    // Bulk even reduction: divide out every shared factor of two at once,
    // rather than one sqrt(2) step at a time. One pass finds the smallest
    // ctz of the nonzero coefficients (none: c is zero) and stops at an
    // odd one.
    int shared_ctz = -1;
    for (const auto& value : c) {
        if (value.is_zero())
            continue;
        const int t = value.is_even() ? value.ctz() : 0;
        if (shared_ctz < 0 || t < shared_ctz)
            shared_ctz = t;
        if (shared_ctz == 0)
            break;
    }
    if (shared_ctz < 0) {
        k = 0;
        return;
    }
    if (shared_ctz > 0) {
        // The new k first: if it is out of range, (c, k) is left unchanged.
        const ScaleExp reduced_k = scale_exp_sub(k, 2LL * shared_ctz);
        for (auto& value : c)
            if (!value.is_zero())
                detail::set_shift_right(value, value, shared_ctz);
        k = reduced_k;
    }

    if (n < 4)
        return;  // No omega^(n/4); the bulk-even path above is all there is.

    // A hidden common 1/sqrt(2) factor. There is at most one: some
    // coefficient is odd now, so 2 = sqrt(2)^2 does not divide u.
    if (!sqrt2_divides<Int>(std::span<const Int>(c)))
        return;
    ScaleExp reduced_k;
    if (__builtin_sub_overflow(k, 1, &reduced_k)) [[unlikely]] {
        // shared_ctz >= 0, as c is not all zero, and k fitted before the
        // even reduction lowered it by 2 * shared_ctz.
        k = static_cast<ScaleExp>(k + 2 * shared_ctz);
        undo_even_reduction_and_throw<Int>(c, shared_ctz);
    }
    divide_by_sqrt2<Int>(c);
    k = reduced_k;
    // The step multiplies by sqrt(2) and halves; the parity test that
    // rejects the other cases multiplies nothing.
    ACN_STAT_INC(mul_by_sqrt2_calls);
    ACN_STAT_INC(canonicalize_iterations);
}

}  // namespace detail

/// Reduces (c, k) to the unique canonical form in place. If the canonical
/// k would leave ScaleExp, raises std::overflow_error and leaves (c, k)
/// unchanged.
// Never flags a Checked overflow: the even reduction only shifts right,
// and the sqrt(2) step is a parity test and divide_by_sqrt2. Needs no
// scratch, so it cannot fail to allocate. Both paths range-check the even
// reduction's new k before they change c, so a throw leaves (c, k)
// unchanged. If the sqrt(2) step's k is out of range, the words path has
// not shifted yet (one compare with the minimum k, on the even-reduction
// branch only), and the generic path undoes the even reduction on that
// cold path.
template <class Int>
void canonicalize(std::span<Int> c, ScaleExp& k) {
    ACN_STAT_INC(canonicalize_calls);
    if constexpr (detail::is_checked_int<Int>)
        detail::canonicalize_words<Int>(c, k);
    else
        detail::canonicalize_generic<Int>(c, k);
    // The debug check of DESIGN.md §10: the result is canonical.
    ACN_ASSERT(is_canonical<Int>(std::span<const Int>(c), k, std::span<Int>()));
}

/// Reduces (c, k) to the unique canonical form in place, as
/// canonicalize(c, k). scratch is not used: it may be empty, or else must
/// have size 2*c.size() and must not alias c.
// The form with scratch: it is no longer used (the sqrt(2) step works in
// place) but stays in the signature, so callers are unchanged; the
// library's own call the form without it.
template <class Int>
void canonicalize(std::span<Int> c, ScaleExp& k, std::span<Int> scratch) {
    ACN_ASSERT(scratch.empty() || scratch.size() == 2 * c.size());
    ACN_ASSERT(scratch.empty() || scratch.data() != c.data());
    (void)scratch;
    canonicalize<Int>(c, k);
}

}  // namespace acn
