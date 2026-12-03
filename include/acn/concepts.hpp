#pragma once

// Concepts that let generic code (matrices, DD packages, tests) be written
// once against any backend/precision-binding pair. See DESIGN.md §3.3/§3.4.

#include <compare>
#include <concepts>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

/// A coefficient type for Acn<N, Int> and AcnDyn<Int>: everything they
/// and the functions on them (canonical form, ring, hash_value, format,
/// divide, to_interval) use of Int. Checked<i64>, Checked<i128> and
/// BigInt model it.
// Int() is zero. Neither it nor a move may throw: AcnDyn's noexcept moves
// construct and move coefficients. Int(i64) and Int(1) build values. The
// parity and power-of-two members serve canonicalize and the scale
// alignment: ctz() of a nonzero value, halve_exact() and shift_right() of
// an even one, half_sum/half_difference of two of equal parity (exact
// halves, see Checked). A fixed-width backend reports overflow through
// the sticky overflow_seen() flag instead of trapping; an exact one
// returns false. hash_component() hashes the value; a backend may also
// provide hash_component(u64 seed) (see detail::hash_term). parse()
// returns nullopt for malformed text.
template <class T>
concept IntBackend =
    std::semiregular<T> && std::is_nothrow_default_constructible_v<T> && std::is_nothrow_move_constructible_v<T> &&
    std::constructible_from<T, i64> && requires(const T a, const T b, int amount, std::string_view text) {
        { a + b } -> std::same_as<T>;
        { a - b } -> std::same_as<T>;
        { a * b } -> std::same_as<T>;
        { -a } -> std::same_as<T>;
        { a == b } -> std::same_as<bool>;
        { a <=> b } -> std::same_as<std::strong_ordering>;
        { a.is_zero() } -> std::same_as<bool>;
        { a.is_even() } -> std::same_as<bool>;
        { a.ctz() } -> std::same_as<int>;
        { a.halve_exact() } -> std::same_as<T>;
        { a.shift_left(amount) } -> std::same_as<T>;
        { a.shift_right(amount) } -> std::same_as<T>;
        { T::half_sum(a, b) } -> std::same_as<T>;
        { T::half_difference(a, b) } -> std::same_as<T>;
        { a.divide_exact(b) } -> std::same_as<std::optional<T>>;
        { a.to_double() } -> std::same_as<double>;
        { a.hash_component() } -> std::same_as<u64>;
        { a.to_string() } -> std::same_as<std::string>;
        { T::parse(text) } -> std::same_as<std::optional<T>>;
        { T::overflow_seen() } -> std::same_as<bool>;
        { T::clear_overflow() };
    };

// The free functions it requires are found by argument-dependent lookup
// and are declared with each type (hash_value and the _into forms next to
// Acn and AcnDyn), so whether a type models the concept does not depend
// on which other acn headers are included, or in which order.
template <class T>
concept AlgebraicComplex = requires(T a, T b, T& d, long long j, ScaleExp s) {
    { T::zero() } -> std::same_as<T>;
    { T::one() } -> std::same_as<T>;
    { a + b } -> std::same_as<T>;
    { a - b } -> std::same_as<T>;
    { a * b } -> std::same_as<T>;
    { -a } -> std::same_as<T>;
    { a.is_zero() } -> std::same_as<bool>;
    { a == b } -> std::same_as<bool>;
    { a.conj() } -> std::same_as<T>;
    { a.mul_omega(j) } -> std::same_as<T>;
    { a.scale(s) } -> std::same_as<T>;
    { hash_value(a) } -> std::same_as<u64>;
    { a.to_complex() };
    { add_into(d, a, b) };
    { mul_into(d, a, b) };
    { fma_into(d, a, b) };
};

namespace detail {

// A type whose precision is a runtime value, with widen(m) to a larger one
// (AcnDyn). Acn<N, Int>'s precision is a compile-time constant instead.
// Generic code needs the distinction where a zero operand is not neutral
// for the precision: AcnDyn computes a + b, a * b and d += a*b at the
// largest operand precision, a zero's included (see Matrix).
template <class AcnT>
concept RuntimePrecision = requires(const AcnT& x, u32 n) {
    { x.precision() } -> std::same_as<u32>;
    { x.widen(n) } -> std::same_as<AcnT>;
};

}  // namespace detail

}  // namespace acn
