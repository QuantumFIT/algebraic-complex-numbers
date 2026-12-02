#pragma once

// The bit mixer used to turn raw coefficient/limb words into a hash. Lives
// in its own header (rather than hash.hpp) because int backends (Checked,
// BigInt) need it to implement their own hash_component(), and hash.hpp
// itself depends on the Acn types, which depend on the backends.

#include <bit>
#include <concepts>
#include <cstddef>

#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

// splitmix64, a fast fixed-point mixer with good avalanche properties.
inline u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return x;
}

namespace detail {

// The bodies of hash_value for Acn and AcnDyn, which each declare hash_value
// next to their class (so whether a type models AlgebraicComplex does not
// depend on what else is included). They hash the canonical representation,
// so the value must be canonical, which every public operation guarantees.
//
// The hash is a sum of independently mixed terms: one for k, and one per
// coefficient, mixed with a seed for its position. Unlike a chain of mix64
// calls this has no symmetry between k and a coefficient (or between two
// positions), and the terms do not wait on each other.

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

}  // namespace acn
