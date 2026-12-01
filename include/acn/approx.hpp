#pragma once

// Machinery shared by to_complex() (acn_static.hpp, acn_dynamic.hpp) and
// to_interval() (interval.hpp): the roots omega^j = e^(i*pi*j/n), 0 <= j < n.
//
// root_table(n) builds the table of a precision n on first use and keeps it
// for the lifetime of the process. An entry holds libm's estimate of cos
// and sin (what to_complex sums) and a sound enclosure of each (what
// to_interval sums).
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
//   - A nextafter step moves a double x by at least 2^-53*|x|, so
//     kRootUlpMargin = 4 steps on each side enclose the exact value.

#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "acn/config.hpp"

namespace acn::detail {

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

inline RootComponent exact_root_component(double value) { return {value, value, value}; }

// value widened by `steps` nextafter steps on each side.
inline RootComponent enclosed_root_component(double value, int steps) {
    double lo = value;
    double hi = value;
    for (int i = 0; i < steps; ++i) {
        lo = std::nextafter(lo, -std::numeric_limits<double>::infinity());
        hi = std::nextafter(hi, std::numeric_limits<double>::infinity());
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
/// other n. The tables are never freed.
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

}  // namespace acn::detail
