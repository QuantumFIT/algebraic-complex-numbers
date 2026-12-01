#pragma once

// std::hash for Acn<N, Int> and AcnDyn<Int>, so they work as keys of the
// unordered containers. Both forward to hash_value(a), which hashes the
// canonical representation (any coefficient backend that provides
// hash_component(): Checked<Word>, BigInt; hash_mix.hpp has the scheme).
// hash_value itself is declared next to each class (acn_static.hpp,
// acn_dynamic.hpp), not here: the AlgebraicComplex concept requires it,
// and whether a type models the concept must not depend on whether this
// header is included.

#include <cstddef>
#include <functional>

#include "acn/acn_dynamic.hpp"
#include "acn/acn_static.hpp"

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
