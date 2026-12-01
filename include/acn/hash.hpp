#pragma once

// hash_value(a): hashes the canonical representation. Precondition: a is
// canonical, which every public operation guarantees. Generic over any
// coefficient backend that provides hash_component() (Checked<Word>,
// BigInt), not tied to a fixed-width .value().
//
// The hash is a sum of independently mixed terms: one for k, and one per
// coefficient, mixed with a seed for its position. Unlike a chain of mix64
// calls this has no symmetry between k and a coefficient (or between two
// positions), and the terms do not wait on each other.

#include <bit>
#include <concepts>
#include <cstddef>

#include "acn/acn_dynamic.hpp"
#include "acn/acn_static.hpp"
#include "acn/hash_mix.hpp"
#include "acn/types.hpp"

namespace acn {

namespace detail {

// The term of coefficient c at `position`; distinct positions get distinct
// seeds (the multiplier is odd). A backend may provide hash_component(seed)
// to fuse the two mixes (Checked<Word> mixes its word with the seed
// directly); otherwise hash_component() is mixed with the seed.
template <class Int>
u64 hash_term(const Int& c, u64 position) {
    const u64 seed = (position + 1) * 0x9e3779b97f4a7c15ULL;
    if constexpr (requires(u64 s) { { c.hash_component(s) } -> std::same_as<u64>; })
        return c.hash_component(seed);
    else
        return mix64(c.hash_component() ^ seed);
}

// AcnDyn: the terms of the nonzero coefficients, coefficient j of
// precision n at position j * 2^32/n. Widening only spreads a canonical
// numerator out and adds zero coefficients (see detail::WidenedView), so
// the sum is the same at every precision.
template <class Coeffs>
u64 hash_spread(u64 k, const Coeffs& c, std::size_t n) {
    const int shift = 32 - std::countr_zero(n);
    u64 h = mix64(k);
    for (std::size_t j = 0; j < n; ++j)
        if (!c[j].is_zero())
            h += hash_term(c[j], u64{j} << shift);
    return h;
}

}  // namespace detail

/// Hashes a's canonical representation; a must already be canonical.
template <std::size_t N, class Int>
u64 hash_value(const Acn<N, Int>& a) {
    u64 h = mix64(static_cast<u64>(a.scale_exp()));
    auto c = a.coeffs();
    for (std::size_t j = 0; j < N; ++j)
        h += detail::hash_term(c[j], j);
    return h;
}

/// Hashes a's value: equal values hash equally whatever their precision
/// (like ==); a must already be canonical.
template <class Int>
u64 hash_value(const AcnDyn<Int>& a) {
    auto c = a.coeffs();
    if (c.size() == 2 && !c[0].is_even() && !c[1].is_even()) [[unlikely]] {
        // Its canonical form from n = 4 on differs (see detail::WidenedView).
        const detail::WidenedView<Int> wide(c, a.scale_exp());
        return detail::hash_spread(static_cast<u64>(wide.scale_exp()), wide, wide.precision());
    }
    return detail::hash_spread(static_cast<u64>(a.scale_exp()), c, c.size());
}

}  // namespace acn

namespace std {

template <std::size_t N, class Int>
struct hash<::acn::Acn<N, Int>> {
    std::size_t operator()(const ::acn::Acn<N, Int>& a) const noexcept {
        return static_cast<std::size_t>(::acn::hash_value(a));
    }
};

template <class Int>
struct hash<::acn::AcnDyn<Int>> {
    std::size_t operator()(const ::acn::AcnDyn<Int>& a) const noexcept {
        return static_cast<std::size_t>(::acn::hash_value(a));
    }
};

}  // namespace std
