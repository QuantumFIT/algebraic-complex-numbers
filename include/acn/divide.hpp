#pragma once

// Division is not total in R_n[1/sqrt(2)] (DESIGN.md §5.3): the API is
// explicit about it. divide_by_unit divides by a unit and raises for
// anything else; it is cheap for the units +-omega^j * sqrt(2)^m that DD
// callers should actually use. divide_exact is the general (and much more
// expensive) test-and-divide, implemented via the field norm rather than
// any general-field-arithmetic machinery — no Frac<Acn> wrapper here, per
// DESIGN.md §5.3/§1.1. divide_by_unit uses the same norm for other units.
//
// Works identically for Acn<N,Int> and AcnDyn<Int> (both expose coeffs(),
// scale_exp(), int_type, mul_omega(), scale(), from_coeffs()). AcnDyn
// operands of different precisions are divided at the larger one, like
// AcnDyn's other binary operations.

#include <concepts>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "acn/concepts.hpp"
#include "acn/config.hpp"
#include "acn/ring.hpp"
#include "acn/scale_exp.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

namespace detail {

// AcnT::from_coeffs(c, k) for a k above ScaleExp's range, which
// canonicalizing may lower back into it. Canonicalize at the maximum k
// instead, then move the canonical value to its actual k, like
// format_detail::decoded_value does near the minimum. std::overflow_error
// if the canonical k does not fit either.
template <class AcnT, class Int>
ACN_COLD AcnT from_coeffs_above_max(std::span<const Int> c, i128 k) {
    constexpr ScaleExp kMaxK = std::numeric_limits<ScaleExp>::max();
    const AcnT at_max = AcnT::from_coeffs(c, kMaxK);
    return AcnT::from_coeffs(at_max.coeffs(), scale_exp_sub(k, static_cast<i128>(kMaxK) - at_max.scale_exp()));
}

// Division by a nonzero b through its field norm N(b), a rational integer
// (ring::field_norm): b * cofactor == N(b), so a / b == a * cofactor /
// N(b). N(b) need not divide a * cofactor coefficientwise even when b
// divides a: sqrt(2)^2 == 2, so a factor of 2 in the norm can be moved
// into k (an extra sqrt(2)-power reduction) instead. Split N(b) =
// 2^power_of_two * odd_part; only odd_part has to divide the coefficients
// of a * cofactor, and power_of_two feeds into the result's k.
template <class Int>
struct NormDivisor {
    std::vector<Int> cofactor;
    Int odd_part;
    int power_of_two = 0;

    explicit NormDivisor(std::span<const Int> b) : cofactor(b.size()) {
        std::vector<Int> image(b.size()), product(b.size());
        odd_part = ring::field_norm<Int>(b, cofactor, image, product);
        if (odd_part.is_zero())
            return;  // impossible for b != 0, short of an overflow: the caller checks
        while (odd_part.is_even()) {
            odd_part = odd_part.halve_exact();
            ++power_of_two;
        }
    }

    // N(b) == +-2^e: b is a unit, so it divides every value.
    bool is_unit() const { return odd_part == Int(1) || odd_part == Int(-1); }

    // a / b, where b's scale exponent is b_k; nullopt if b does not divide
    // a. Requires a nonzero odd_part.
    template <class AcnT>
    std::optional<AcnT> divide(const AcnT& a, ScaleExp b_k) const {
        std::vector<Int> quotient(cofactor.size());
        ring::mul<Int>(quotient, a.coeffs(), std::span<const Int>(cofactor));
        for (auto& value : quotient) {
            auto q = value.divide_exact(odd_part);
            if (!q)
                return std::nullopt;
            value = *q;
        }
        // a.k - b.k + 2e, computed in i128. Canonicalizing lowers it by up
        // to 2e, so a k above the range may still give a representable
        // quotient; only one below it certainly does not (std::overflow_error).
        const i128 k = static_cast<i128>(a.scale_exp()) - b_k + 2 * static_cast<i128>(power_of_two);
        if (k > std::numeric_limits<ScaleExp>::max()) [[unlikely]]
            return from_coeffs_above_max<AcnT>(std::span<const Int>(quotient), k);
        return AcnT::from_coeffs(quotient, scale_exp_add(k, 0));
    }
};

// NormDivisor(u), out of line. Inlined into divide_by_unit for Acn<1>
// and Acn<2>, field_norm draws false -Warray-bounds reports from GCC 15 at
// -O3 on its subscripts for n > 2, in code that cannot run there, which
// fails a -Werror build. Opaque to the optimizer, this does not know n.
template <class Int>
ACN_OPAQUE NormDivisor<Int> norm_divisor_out_of_line(std::span<const Int> u) {
    return NormDivisor<Int>(u);
}

// NormDivisor(u) for divide_by_unit: out of line for Acn<N> with N < 4
// (see above), where it is rare (the units at N = 2 other than
// +-omega^j * sqrt(2)^m, such as 1 + i), and inlined otherwise (out of
// line, dividing an Acn<4> by 1 + sqrt(2) ran 1.7x the instructions).
template <class AcnT, class Int>
NormDivisor<Int> unit_norm_divisor(std::span<const Int> u) {
    if constexpr (!RuntimePrecision<AcnT>) {
        if constexpr (AcnT::precision() < 4)
            return norm_divisor_out_of_line<Int>(u);
    }
    return NormDivisor<Int>(u);
}

}  // namespace detail

/// a / u for a unit u (see is_unit()); std::invalid_argument if u is not
/// a unit. O(n) for u = +-omega^j * sqrt(2)^m, O(n^2) for other units.
// A monomial unit u = +-omega^j * sqrt(2)^m is inverted directly: un-rotate
// by j (by j - n for the sign -1: -1 == omega^n, and a single rotation
// negates only the coefficients that wrap around), un-scale by m. Any other
// unit, such as 1 + sqrt(2), goes through its field norm like divide_exact: N(u) is
// +-2^e, so the division is always exact. Once Int's overflow flag is set,
// u or its norm may be wrong, so a divisor that looks like a non-unit
// raises nothing; the result is then as meaningless as everything else
// computed since the overflow, and the caller redoes it with a wider Int.
template <class AcnT>
AcnT divide_by_unit(const AcnT& a, const AcnT& u) {
    if constexpr (detail::RuntimePrecision<AcnT>) {
        // j is an index at u's precision, so both must have the same one.
        if (a.precision() < u.precision()) [[unlikely]]
            return divide_by_unit(a.widen(u.precision()), u);
        if (u.precision() < a.precision()) [[unlikely]]
            return divide_by_unit(a, u.widen(a.precision()));
    }
    using Int = typename AcnT::int_type;
    auto uc = u.coeffs();
    std::size_t nonzero = 0;
    std::size_t unit_index = 0;
    for (std::size_t j = 0; j < uc.size(); ++j) {
        if (!uc[j].is_zero()) {
            ++nonzero;
            unit_index = j;
        }
    }

    if (nonzero == 1 && (uc[unit_index] == Int(1) || uc[unit_index] == Int(-1))) {
        const long long n = static_cast<long long>(uc.size());
        const long long rotation = (uc[unit_index] == Int(-1) ? n : 0) - static_cast<long long>(unit_index);
        // u == sign*omega^unit_index * sqrt2^m, and since u's canonical
        // numerator is exactly the monomial sign*omega^unit_index, the
        // (c,k)~c/sqrt2^k convention gives u.scale_exp() == -m. So u^-1's
        // sqrt2^-m factor equals sqrt2^(u.scale_exp()); scale(d) multiplies
        // the value by sqrt2^d, so this is scale(u.scale_exp()) -- NOT
        // scale(-u.scale_exp()), which was the bug.
        // Scaled first, then rotated: the two commute, and on a canonical
        // a scale changes only k, so the result and the overflow flag (set
        // only by negating a wrapped INT64_MIN) are the same in either
        // order. Rotating last writes the result coefficient by coefficient
        // in place; scaling last copied the rotated value just written,
        // whose vector loads could not be forwarded from those stores
        // (Acn<4, CheckedI64> with g++-13: 63 -> 27 cycles a call).
        return a.scale(u.scale_exp()).mul_omega(rotation);
    }

    // Zero is not a unit, and neither is c * omega^j with c != +-1: c is
    // odd in canonical form, and N(u) == +-c^n.
    if (nonzero > 1) {
        const detail::NormDivisor<Int> divisor = detail::unit_norm_divisor<AcnT, Int>(uc);
        // +-1 divides every coefficient. 0 / u is 0 at k = 0, whatever u's k.
        if (divisor.is_unit())
            return a.is_zero() ? a : *divisor.divide(a, u.scale_exp());
    }
    // Not a unit, or an overflow made u or its norm wrong (see above).
    ACN_REQUIRE(Int::overflow_seen(), std::invalid_argument, "acn: divide_by_unit needs a unit divisor");
    return a;
}

/// a / b via the field norm; nullopt if b doesn't evenly divide a (or
/// b == 0). O(n^2), not for the innermost loop.
// a / b, or nullopt if b does not evenly divide a in the ring (b == 0
// always fails). General method: for n a power of two, the Galois group of
// Q(zeta_2n) over Q is exactly the odd residues mod 2n (n of them); the
// field norm N(b) = product over all such automorphisms sigma_j of
// sigma_j(b) is a rational integer, and a/b = a * (product over sigma_j,
// j!=1) / N(b), which is exact in the ring iff every coefficient of the
// numerator product divides N(b) evenly, up to the power of two that moves
// into k (detail::NormDivisor). ring::field_norm computes N(b) and the
// cofactor down the tower of quadratic subfields in O(n^2), and the
// quotient is one more ring multiplication: deliberately not the
// innermost loop (DESIGN.md §5.3 says as much).
template <class AcnT>
std::optional<AcnT> divide_exact(const AcnT& a, const AcnT& b) {
    if constexpr (detail::RuntimePrecision<AcnT>) {
        if (a.precision() < b.precision()) [[unlikely]]
            return divide_exact(a.widen(b.precision()), b);
        if (b.precision() < a.precision()) [[unlikely]]
            return divide_exact(a, b.widen(a.precision()));
    }
    using Int = typename AcnT::int_type;

    if (b.is_zero())
        return std::nullopt;

    ACN_ASSERT(a.coeffs().size() == b.coeffs().size());
    if (a.is_zero())
        return a;  // 0 / b == 0, whose k is 0 whatever b's k is

    const detail::NormDivisor<Int> divisor(b.coeffs());
    if (divisor.odd_part.is_zero())
        return std::nullopt;  // shouldn't happen since b != 0, but stay defensive
    return divisor.divide(a, b.scale_exp());
}

}  // namespace acn
