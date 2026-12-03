#pragma once

// PLAN.md §7.2: sound (non-heuristic) bounds on the value to_complex()
// only approximates. This is what a verifier's zero-pruning is allowed to
// trust: the exact value always lies inside the returned interval, so
// to_interval(x).may_be_zero() (equivalently contains(0)) is true whenever
// x.is_zero() is. The converse is the useful direction for pruning: if it
// is false, x is certainly nonzero; if it is true, x may still be nonzero
// (the interval was not tight enough), and the caller decides exactly.
//
// Rounding strategy: PLAN.md prefers explicit nextafter widening over
// std::fesetround ("it does not fight the optimizer"). Every primitive
// interval operation here computes the double result the normal
// (round-to-nearest) way and then widens outward by one ULP on each side
// (detail::next_up/next_down: std::nextafter, bit for bit, but inlined).
// That single-ULP margin is enough to cover round-to-nearest's own <=0.5
// ULP error; two extra sources need their own accounting, handled where
// they're introduced:
//   - the roots cos/sin(pi*j/n) come from libm, which the standard does not
//     require to be correctly rounded, at a rounded angle. The root table
//     (approx.hpp) reduces the angle exactly to the first octant and widens
//     by a larger margin (kRootUlpMargin), whose bound is derived there.
//   - converting an exact Int coefficient c_j, scaled by 2^-shift, to
//     double can lose precision for BigInt coefficients wider than 53
//     bits. It rounds to nearest like the arithmetic operators, or is
//     within one ULP if the result is subnormal (approx.hpp), so the same
//     one-ULP margin covers it.
// The scale 1/sqrt2^k is applied last, as an exact power of two (stepped
// outward only if the result leaves the normal range) and, for odd k, one
// multiply by the correctly rounded 1/sqrt2, so a value of moderate size
// never meets an intermediate overflow or underflow.
//
// Deviation from PLAN.md's std::complex<Interval<double>> sketch: returns
// a small ComplexInterval{re, im} struct instead. std::complex<T> is only
// specified by the standard for T in {float, double, long double}; while
// libstdc++/libc++ happen to instantiate the template for other T, a
// soundness-critical type shouldn't lean on that.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <type_traits>

#include "acn/approx.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

/// Sound directed-rounding interval [lo, hi]; every op widens by
/// enough ULPs to guarantee the true value stays enclosed.
template <class T>
class Interval {
public:
    T lo;
    T hi;

    constexpr Interval() : lo(T(0)), hi(T(0)) {}
    constexpr Interval(T lo_, T hi_) : lo(lo_), hi(hi_) {}

    // A degenerate interval around an exactly-known value.
    static constexpr Interval exact(T v) { return Interval(v, v); }

    // A value known only up to a directed-rounding computation: widen the
    // computed double by one ULP on each side.
    static Interval rounded(T v) { return Interval(round_down(v), round_up(v)); }

    // A value computed by a function without a correct-rounding guarantee
    // (e.g. std::cos/std::sin): widen by `ulps` steps on each side.
    static Interval rounded(T v, int ulps) {
        T lo_bound = v, hi_bound = v;
        for (int i = 0; i < ulps; ++i) {
            lo_bound = round_down(lo_bound);
            hi_bound = round_up(hi_bound);
        }
        return Interval(lo_bound, hi_bound);
    }

    bool contains(T x) const { return lo <= x && x <= hi; }
    bool contains_zero() const { return contains(T(0)); }

    friend Interval operator+(const Interval& a, const Interval& b) {
        return Interval(round_down(a.lo + b.lo), round_up(a.hi + b.hi));
    }

    friend Interval operator-(const Interval& a) { return Interval(-a.hi, -a.lo); }

    friend Interval operator-(const Interval& a, const Interval& b) { return a + (-b); }

    // The bounds of a*b are the extreme products of the bounds. A product
    // 0 * +-inf is taken as 0: an infinite bound only says the (finite)
    // value is unbounded, and IEEE's NaN would compare false with
    // everything and turn the result into [NaN, NaN].
    friend Interval operator*(const Interval& a, const Interval& b) {
        const T p0 = bound_product(a.lo, b.lo);
        const T p1 = bound_product(a.lo, b.hi);
        const T p2 = bound_product(a.hi, b.lo);
        const T p3 = bound_product(a.hi, b.hi);
        return Interval(round_down(std::min({p0, p1, p2, p3})), round_up(std::max({p0, p1, p2, p3})));
    }

private:
    static T bound_product(T x, T y) { return (x == T(0) || y == T(0)) ? T(0) : x * y; }

    // One ulp outward: std::nextafter, inlined for double (detail::next_up).
    static T round_down(T v) {
        if constexpr (std::is_same_v<T, double>)
            return detail::next_down(v);
        else
            return std::nextafter(v, -std::numeric_limits<T>::infinity());
    }
    static T round_up(T v) {
        if constexpr (std::is_same_v<T, double>)
            return detail::next_up(v);
        else
            return std::nextafter(v, std::numeric_limits<T>::infinity());
    }
};

/// Real/imaginary parts as sound Interval<double> bounds.
struct ComplexInterval {
    Interval<double> re;
    Interval<double> im;

    /// True iff z lies in the enclosure (both components).
    bool contains(std::complex<double> z) const { return re.contains(z.real()) && im.contains(z.imag()); }
    /// contains(0): false proves the enclosed value nonzero.
    bool may_be_zero() const { return re.contains_zero() && im.contains_zero(); }
};

namespace interval_detail {

// x * 2^e, rounded outward. std::ldexp is exact unless the result leaves
// the normal range (overflow, or gradual underflow); only then is a bound
// stepped outward, though not across 0, which scaling cannot cross.
inline Interval<double> times_pow2(const Interval<double>& x, int e) {
    double lo = std::ldexp(x.lo, e);
    double hi = std::ldexp(x.hi, e);
    if (x.lo != 0.0 && !std::isnormal(lo))
        lo = x.lo > 0.0 ? std::max(detail::next_down(lo), 0.0) : detail::next_down(lo);
    if (x.hi != 0.0 && !std::isnormal(hi))
        hi = x.hi < 0.0 ? std::min(detail::next_up(hi), 0.0) : detail::next_up(hi);
    return Interval<double>(lo, hi);
}

}  // namespace interval_detail

/// Sound complex-interval evaluation of any Acn\<N,Int\>/AcnDyn\<Int\>:
/// the exact value is always contained in the returned bounds.
// Sound complex-interval evaluation of any AcnT exposing coeffs() and
// scale_exp(). Works identically for Acn<N,Int> and AcnDyn<Int>. value =
// 2^shift * sum_j (c_j * 2^-shift) * omega^j / sqrt2^k, the scale applied
// last; the coefficients go through detail::coefficient_shift and
// scaled_to_double, which use a WideIntBackend's bit_length() and
// to_double_2exp() (see approx.hpp).
template <class AcnT>
ComplexInterval to_interval(const AcnT& value) {
    using Int = typename AcnT::int_type;
    const std::span<const Int> c = value.coeffs();
    const long long shift = detail::coefficient_shift(c);

    Interval<double> re_sum = Interval<double>::exact(0.0);
    Interval<double> im_sum = Interval<double>::exact(0.0);

    detail::for_each_term(c, [&](const Int& coeff_value, const detail::RootEntry& root) {
        const Interval<double> coeff = Interval<double>::rounded(detail::scaled_to_double(coeff_value, shift));
        re_sum = re_sum + coeff * Interval<double>(root.cos.lo, root.cos.hi);
        im_sum = im_sum + coeff * Interval<double>(root.sin.lo, root.sin.hi);
    });

    const detail::ScaleFactor scale = detail::scale_factor(shift, value.scale_exp());
    if (scale.odd) {
        const Interval<double> inv_sqrt2 = Interval<double>::rounded(std::numbers::sqrt2 / 2);
        re_sum = re_sum * inv_sqrt2;
        im_sum = im_sum * inv_sqrt2;
    }
    return ComplexInterval{interval_detail::times_pow2(re_sum, scale.exponent),
                           interval_detail::times_pow2(im_sum, scale.exponent)};
}

}  // namespace acn
