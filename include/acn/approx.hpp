#pragma once

// Machinery shared by to_complex() (acn_static.hpp, acn_dynamic.hpp) and
// to_interval() (interval.hpp): the roots omega^j = e^(i*pi*j/n), 0 <= j < n,
// and the scale 1/sqrt2^k.
//
// root_table(n) builds the table of a precision n on first use and keeps it
// for the lifetime of the process. An entry holds libm's estimate of cos
// and sin (what to_complex sums) and a sound enclosure of each (what
// to_interval sums). Only precisions up to kMaxRootTable are cached;
// above, for_each_term computes the root of each nonzero coefficient,
// reduced the same way, so the entries are the same.
//
// cos and sin are only evaluated in the first octant. Entry j is reduced
// exactly, in integer arithmetic, by cos(pi - t) = -cos t, sin(pi - t) =
// sin t and cos(pi/2 - t) = sin t, to an angle phi = pi*m/n with
// 0 <= m <= n/4. So the entries of 1 and i are exact, and those of pi/4
// are the correctly rounded sqrt2/2, rather than e.g. cos(fl(pi)/2) =
// 6.1e-17 for Re(i).
//
// The enclosures of the other entries, 0 < m < n/4, are sound because:
//   - phi is computed as fl(fl(pi)*m)/n: fl(pi) is within 0.36*2^-53 of pi
//     relatively, the product rounds once and the division by the power of
//     two n is exact, so the computed angle is within 1.36*2^-53 of phi,
//     relatively.
//   - On (0, pi/4], |sin'| <= 1 and sin(phi) >= (2*sqrt2/pi)*phi, so that
//     error moves sin by at most 1.52*2^-53 of its value. It moves cos by
//     at most sin(pi/4)*1.36*2^-53*(pi/4) < 0.76*2^-53, and cos >= 1/sqrt2,
//     so by less than 1.07*2^-53 of its value.
//   - libm's cos and sin are assumed accurate to 1 ulp (glibc, musl and
//     Apple's libm are; the C++ standard sets no bound). An ulp is at most
//     2^-52 of the value, so the computed double is within
//     (2 + 1.52)*2^-53 of the exact value, relatively.
//   - A nextafter step (next_up, next_down below) moves a double x by at
//     least 2^-53*|x|, so kRootUlpMargin = 4 steps on each side enclose the
//     exact value.

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>

#include "acn/config.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE::detail {

/// cos or sin of pi*j/n: libm's estimate and a sound enclosure [lo, hi].
struct RootComponent {
    double estimate;
    double lo;
    double hi;
};

/// omega^j = cos(pi*j/n) + i*sin(pi*j/n).
struct RootEntry {
    RootComponent cos;
    RootComponent sin;
};

// nextafter steps by which a libm cos/sin value is widened (see above).
inline constexpr int kRootUlpMargin = 4;

/// std::nextafter(v, +inf), bit for bit, for every double v (finite,
/// infinite, zero, subnormal; NaN is returned as is), without the call:
/// nextafter is an out-of-line libm function, and to_interval() rounds
/// outward ten times per coefficient. It does not set errno, and it does
/// not set the floating-point exception flags, which nextafter may, for
/// any input but a signaling NaN: that raises FE_INVALID, as it does in
/// nextafter.
// An IEEE double's bits, read as an integer, are ordered like its value
// within each sign, so the next double up is one step of that integer:
// up in magnitude for v > 0, down for v < 0 (-denorm_min goes to -0.0,
// -inf to -DBL_MAX, DBL_MAX to +inf). Both zeros go to +denorm_min.
// v must not meet a relational operator: v < inf on a NaN is a signaling
// comparison and raises FE_INVALID (GCC emits comisd). std::isless is the
// quiet form, and zero and the sign are read from the bits. A quiet
// comparison still raises FE_INVALID on a signaling NaN; only classifying
// v by its bits alone would avoid that, and it costs more on the hot path.
inline double next_up(double v) {
    static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == sizeof(u64));
    if (!std::isless(v, std::numeric_limits<double>::infinity()))
        return v;  // +inf or NaN
    const u64 bits = std::bit_cast<u64>(v);
    if ((bits << 1) == 0)
        return std::numeric_limits<double>::denorm_min();  // +0.0 or -0.0
    return std::bit_cast<double>(static_cast<i64>(bits) < 0 ? bits - 1 : bits + 1);
}

/// std::nextafter(v, -inf), bit for bit, like next_up.
inline double next_down(double v) { return -next_up(-v); }

inline RootComponent exact_root_component(double value) { return {value, value, value}; }

// value widened by `steps` nextafter steps on each side.
inline RootComponent enclosed_root_component(double value, int steps) {
    double lo = value;
    double hi = value;
    for (int i = 0; i < steps; ++i) {
        lo = next_down(lo);
        hi = next_up(hi);
    }
    return {value, lo, hi};
}

// cos and sin of pi*m/n in the first octant, 0 <= m <= n/4.
inline RootEntry first_octant_root(std::size_t m, std::size_t n) {
    if (m == 0)
        return {exact_root_component(1.0), exact_root_component(0.0)};
    if (4 * m == n) {
        // std::numbers::sqrt2 is correctly rounded, so is its half.
        const RootComponent half_sqrt2 = enclosed_root_component(std::numbers::sqrt2 / 2, 1);
        return {half_sqrt2, half_sqrt2};
    }
    const double phi = std::numbers::pi * static_cast<double>(m) / static_cast<double>(n);
    return {enclosed_root_component(std::cos(phi), kRootUlpMargin),
            enclosed_root_component(std::sin(phi), kRootUlpMargin)};
}

// Builds the table of a power of two n and publishes it in `slot`, unless
// another thread got there first. Runs once per n.
ACN_COLD inline const RootEntry* publish_root_table(std::atomic<const RootEntry*>& slot, std::size_t n) {
    RootEntry* table = new RootEntry[n];
    for (std::size_t j = 0; j < n; ++j) {
        if (2 * j > n) {
            // pi*j/n = pi - t with t = pi*(n - j)/n: cos changes sign.
            table[j] = table[n - j];
            const RootComponent cos_t = table[j].cos;
            table[j].cos = {-cos_t.estimate, -cos_t.hi, -cos_t.lo};
        } else if (4 * j > n) {
            // pi*j/n = pi/2 - t with t = pi*(n/2 - j)/n: cos and sin swap.
            table[j] = {table[n / 2 - j].sin, table[n / 2 - j].cos};
        } else {
            table[j] = first_octant_root(j, n);
        }
    }
    const RootEntry* published = nullptr;
    if (slot.compare_exchange_strong(published, table, std::memory_order_acq_rel, std::memory_order_acquire))
        return table;
    delete[] table;
    return published;
}

/// The n entries omega^0, ..., omega^(n-1) for a power of two n, built on
/// first use and shared by all threads; std::invalid_argument for any
/// other n. The tables are never freed: for_each_term uses them only up
/// to kMaxRootTable.
inline const RootEntry* root_table(std::size_t n) {
    ACN_REQUIRE(std::has_single_bit(n), std::invalid_argument, "acn: precision n must be a power of two");
    // One slot per value of countr_zero(n), 0 to digits (n = 0, the last, is rejected above).
    static std::atomic<const RootEntry*> tables[std::numeric_limits<std::size_t>::digits + 1] = {};
    std::atomic<const RootEntry*>& slot = tables[std::countr_zero(n)];
    const RootEntry* table = slot.load(std::memory_order_acquire);
    if (table == nullptr) [[unlikely]]
        table = publish_root_table(slot, n);
    return table;
}

// The largest precision whose roots are cached: 48 * 2^16 bytes = 3 MiB,
// and 6 MiB for all cached precisions together. A table per larger
// precision would stay allocated for the lifetime of the process (768 MiB
// after one to_complex() at n = 2^24, whatever its nonzero coefficients).
inline constexpr std::size_t kMaxRootTable = std::size_t{1} << 16;

/// omega^j for a power of two n, computed: equal to root_table(n)[j].
// The reduction of publish_root_table, applied to one j.
inline RootEntry computed_root(std::size_t j, std::size_t n) {
    const bool negate_cos = 2 * j > n;  // pi*j/n = pi - t
    if (negate_cos)
        j = n - j;
    RootEntry entry;
    if (4 * j > n) {  // pi*j/n = pi/2 - t
        const RootEntry t = first_octant_root(n / 2 - j, n);
        entry = {t.sin, t.cos};
    } else {
        entry = first_octant_root(j, n);
    }
    if (negate_cos)
        entry.cos = {-entry.cos.estimate, -entry.cos.hi, -entry.cos.lo};
    return entry;
}

/// Calls f(c[j], omega^j) for every nonzero c[j]; std::invalid_argument
/// unless c.size() is a power of two.
template <class Int, class F>
void for_each_term(std::span<const Int> c, F&& f) {
    const std::size_t n = c.size();
    if (n <= kMaxRootTable) [[likely]] {
        const RootEntry* roots = root_table(n);
        for (std::size_t j = 0; j < n; ++j)
            if (!c[j].is_zero())
                f(c[j], roots[j]);
    } else {
        ACN_REQUIRE(std::has_single_bit(n), std::invalid_argument, "acn: precision n must be a power of two");
        for (std::size_t j = 0; j < n; ++j)
            if (!c[j].is_zero())
                f(c[j], computed_root(j, n));
    }
}

// The scale. The coefficients are summed in double as c_j * 2^-shift, and
// the sum is multiplied by 2^shift / sqrt2^k only at the end, as
// 2^(shift - q) * (1/sqrt2)^r with k = 2q + r: an exact power of two and at
// most one rounded multiply. A value of moderate size then neither
// overflows nor underflows on the way, however wide its coefficients or
// large |k| (coefficients beyond DBL_MAX, or pow(1/sqrt2, k), made inf, 0
// or NaN of values near 1).
//
// shift is 0 unless a coefficient is wider than kSummandBits bits, which
// only a BigInt can be; then the widest is brought down to kSummandBits
// bits, so the sum of n < 2^62 terms stays below 2^1023.
inline constexpr long long kSummandBits = 960;

// A backend whose values can exceed the double range (BigInt).
template <class Int>
concept WideIntBackend = requires(const Int& x, long& exp) {
    { x.bit_length() } -> std::convertible_to<std::size_t>;
    { x.to_double_2exp(exp) } -> std::same_as<double>;
};

template <class Int>
long long coefficient_shift(std::span<const Int> c) {
    if constexpr (WideIntBackend<Int>) {
        std::size_t bits = 0;
        for (const Int& x : c)
            bits = std::max(bits, x.bit_length());
        return bits > kSummandBits ? static_cast<long long>(bits) - kSummandBits : 0;
    } else {
        return 0;  // a machine word has at most 128 bits
    }
}

// An exponent for std::ldexp. Any |e| beyond 2200 takes every nonzero
// double below 2^1024 to 0 or inf anyway.
inline int clamp_exponent(long long e) { return static_cast<int>(std::clamp<long long>(e, -2200, 2200)); }

// c * 2^-shift, rounded to nearest; within one ulp if that is subnormal
// (rounded to 53 bits first, then by std::ldexp).
template <class Int>
double scaled_to_double(const Int& c, long long shift) {
    if constexpr (WideIntBackend<Int>) {
        if (shift != 0) {
            long exp = 0;
            const double mantissa = c.to_double_2exp(exp);
            return std::ldexp(mantissa, clamp_exponent(exp - shift));
        }
    }
    return c.to_double();
}

// 2^shift / sqrt2^k = 2^exponent * (odd ? 1/sqrt2 : 1).
struct ScaleFactor {
    int exponent;
    bool odd;
};

// q = k >> 1 is floor(k/2), an arithmetic shift: k is never negated, so the
// minimum k is fine.
inline ScaleFactor scale_factor(long long shift, ScaleExp k) {
    return {clamp_exponent(shift - (static_cast<long long>(k) >> 1)), (k & 1) != 0};
}

/// to_complex() of sum_j c_j omega^j / sqrt2^k.
template <class Int>
std::complex<double> approximate(std::span<const Int> c, ScaleExp k) {
    const long long shift = coefficient_shift(c);
    double re = 0.0;
    double im = 0.0;
    for_each_term(c, [&](const Int& coeff, const RootEntry& root) {
        const double x = scaled_to_double(coeff, shift);
        re += x * root.cos.estimate;
        im += x * root.sin.estimate;
    });
    const ScaleFactor scale = scale_factor(shift, k);
    if (scale.odd) {
        re *= std::numbers::sqrt2 / 2;
        im *= std::numbers::sqrt2 / 2;
    }
    return {std::ldexp(re, scale.exponent), std::ldexp(im, scale.exponent)};
}

}  // namespace acn::detail
