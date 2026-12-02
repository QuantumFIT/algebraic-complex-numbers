#pragma once

// The mathematical core: index/sign arithmetic on Z[x]/(x^n+1), the ring
// with basis 1, omega, ..., omega^(n-1) where omega = e^(i*pi/n) and
// omega^n = -1. Coefficient j is the multiplier of omega^j. Nothing here
// knows about the scale exponent or canonical form; those live one layer up
// in canonical.hpp.
//
// n must be a power of two. Every function requires all spans passed to it
// to have the same size n, and (unless documented otherwise) requires the
// output span not to alias any input span.

#include <cstddef>
#include <limits>
#include <span>
#include <utility>

#include "acn/config.hpp"
#include "acn/stats.hpp"

namespace acn::inline ACN_ABI_NAMESPACE::detail {

/// A backend with in-place multiply-accumulate kernels (BigInt: mpz_addmul
/// and mpz_submul). Code that has a separate path for it keeps the
/// original one, operation for operation, for every other backend.
template <class Int>
concept InPlaceKernels = requires(Int& acc, const Int& a) {
    acc.add_product(a, a);
    acc.sub_product(a, a);
};

// Coefficient kernels that write into an existing Int. A backend whose
// temporaries are expensive (BigInt: each one allocates) provides them as
// members that work in place; for any other backend they are the
// value-returning operators, in the same order, so a Checked backend
// computes (and flags overflow) exactly as before.
template <class Int>
ACN_INLINE void set_sum(Int& out, const Int& a, const Int& b) {
    if constexpr (requires { out.set_sum(a, b); })
        out.set_sum(a, b);
    else
        out = a + b;
}

template <class Int>
ACN_INLINE void set_difference(Int& out, const Int& a, const Int& b) {
    if constexpr (requires { out.set_difference(a, b); })
        out.set_difference(a, b);
    else
        out = a - b;
}

template <class Int>
ACN_INLINE void set_negation(Int& out, const Int& a) {
    if constexpr (requires { out.set_negation(a); })
        out.set_negation(a);
    else
        out = -a;
}

template <class Int>
ACN_INLINE void set_product(Int& out, const Int& a, const Int& b) {
    if constexpr (requires { out.set_product(a, b); })
        out.set_product(a, b);
    else
        out = a * b;
}

template <class Int>
ACN_INLINE void set_shift_left(Int& out, const Int& a, int amount) {
    if constexpr (requires { out.set_shift_left(a, amount); })
        out.set_shift_left(a, amount);
    else
        out = a.shift_left(amount);
}

template <class Int>
ACN_INLINE void set_shift_right(Int& out, const Int& a, int amount) {
    if constexpr (requires { out.set_shift_right(a, amount); })
        out.set_shift_right(a, amount);
    else
        out = a.shift_right(amount);
}

// acc += a * b and acc -= a * b, as ring::mul accumulates its terms.
template <class Int>
ACN_INLINE void accumulate_product(Int& acc, const Int& a, const Int& b, bool subtract) {
    if constexpr (InPlaceKernels<Int>) {
        if (subtract)
            acc.sub_product(a, b);
        else
            acc.add_product(a, b);
    } else {
        Int term = a * b;
        acc = subtract ? acc - term : acc + term;
    }
}

/// out = 0, keeping BigInt's limbs for the next value written into it
/// (assigning Int{} would free them).
template <class Int>
ACN_INLINE void set_zero(Int& out) {
    if constexpr (requires { out.set_zero(); })
        out.set_zero();
    else
        out = Int{};
}

/// out = src, leaving src unspecified: an exchange for a backend with
/// in-place kernels (mpz_swap moves no limbs, and src keeps out's for its
/// next use), a plain assignment otherwise.
template <class Int>
ACN_INLINE void take_value(Int& out, Int& src) noexcept {
    if constexpr (InPlaceKernels<Int>) {
        using std::swap;
        swap(out, src);
    } else {
        out = std::move(src);
    }
}

// The coefficients 0, 2, 4, ... of the negacyclic product x * y (size m,
// m even) into out (size m/2), when the odd ones are known to be zero, as
// for x * tau(x): only the terms x[t] * y[u] with t + u even are formed.
// out must not alias x or y. Forced inline: otherwise GCC 13 keeps it,
// and with it NormDivisor's constructor, out of line, and field_norm runs
// on a runtime n instead of Acn<N>'s constant one (divide_exact on
// Acn<4, CheckedI64>: 1388 instructions a call, 779 inlined).
template <class Int>
ACN_INLINE void even_half_of_product(std::span<Int> out, std::span<const Int> x, std::span<const Int> y) {
    const std::size_t m = x.size();
    ACN_ASSERT(y.size() == m && out.size() == m / 2);
    for (auto& value : out)
        set_zero(value);
    for (std::size_t t = 0; t < m; ++t) {
        if (x[t].is_zero())
            continue;
        for (std::size_t u = t % 2; u < m; u += 2) {
            const std::size_t l = t + u;
            if (l < m)
                accumulate_product(out[l / 2], x[t], y[u], false);
            else
                accumulate_product(out[(l - m) / 2], x[t], y[u], true);
        }
    }
}

}  // namespace acn::detail

namespace acn::inline ACN_ABI_NAMESPACE::ring {

/// out = a + b, componentwise.
template <class Int>
void add(std::span<Int> out, std::span<const Int> a, std::span<const Int> b) {
    ACN_ASSERT(out.size() == a.size() && a.size() == b.size());
    for (std::size_t j = 0; j < out.size(); ++j)
        detail::set_sum(out[j], a[j], b[j]);
}

/// out = a - b, componentwise.
template <class Int>
void sub(std::span<Int> out, std::span<const Int> a, std::span<const Int> b) {
    ACN_ASSERT(out.size() == a.size() && a.size() == b.size());
    for (std::size_t j = 0; j < out.size(); ++j)
        detail::set_difference(out[j], a[j], b[j]);
}

/// out = -a, componentwise.
template <class Int>
void neg(std::span<Int> out, std::span<const Int> a) {
    ACN_ASSERT(out.size() == a.size());
    for (std::size_t j = 0; j < out.size(); ++j)
        detail::set_negation(out[j], a[j]);
}

/// Complex conjugate: out[0] = a[0], out[j] = -a[n-j] for 0 < j < n.
template <class Int>
void conj(std::span<Int> out, std::span<const Int> a) {
    ACN_ASSERT(out.size() == a.size());
    ACN_ASSERT(out.data() != a.data());
    const std::size_t n = a.size();
    out[0] = a[0];
    for (std::size_t j = 1; j < n; ++j)
        detail::set_negation(out[j], a[n - j]);
}

/// True iff a equals its conjugate: a[j] == -a[n-j] for 0 < j < n.
// Each pair is tested once, as a[j] + a[n-j] == 0: equal parity and a zero
// Int::half_sum. Nothing is negated or added, so a fixed-width Int cannot
// overflow (-a[n-j] does not fit for the minimum, and used to wrap to it,
// which made a value with a coefficient of -2^63 look real).
template <class Int>
bool is_self_conjugate(std::span<const Int> a) {
    const std::size_t n = a.size();
    for (std::size_t j = 1; j <= n / 2; ++j)
        if (a[j].is_even() != a[n - j].is_even() || !Int::half_sum(a[j], a[n - j]).is_zero())
            return false;
    return true;
}

/// out = omega^j * a (index/sign work only, exact).
// out = omega^j * a, for j in [0, 2n). Coefficient t of a lands at index
// (t + j) mod n, with a sign flip each time the index wraps past n (since
// omega^n = -1). out must not alias a.
template <class Int>
void rotate(std::span<Int> out, std::span<const Int> a, long long j) {
    ACN_ASSERT(out.size() == a.size());
    ACN_ASSERT(out.data() != a.data());
    const long long n = static_cast<long long>(a.size());
    const long long two_n = 2 * n;
    j = ((j % two_n) + two_n) % two_n;
    bool extra_negate = false;
    if (j >= n) {
        j -= n;
        extra_negate = true;
    }
    for (long long t = 0; t < n; ++t) {
        long long idx = t + j;
        bool negate = extra_negate;
        if (idx >= n) {
            idx -= n;
            negate = !negate;
        }
        if constexpr (detail::InPlaceKernels<Int>) {
            if (negate)
                detail::set_negation(out[static_cast<std::size_t>(idx)], a[static_cast<std::size_t>(t)]);
            else
                out[static_cast<std::size_t>(idx)] = a[static_cast<std::size_t>(t)];
        } else {
            out[static_cast<std::size_t>(idx)] =
                negate ? -a[static_cast<std::size_t>(t)] : a[static_cast<std::size_t>(t)];
        }
    }
}

/// out = sigma_j(a), the Galois automorphism omega -> omega^j (j odd).
// out = sigma_j(a), the Galois automorphism omega -> omega^j (j odd, i.e.
// coprime to 2n since n is a power of two — the full unit group of Z/2nZ).
// Unlike rotate (which multiplies a by a fixed omega^j), this substitutes
// omega^j for omega *inside* a's own expansion: term c_t*omega^t becomes
// c_t*omega^(t*j). j=1 is the identity; j=2n-1 (i.e. j=-1 mod 2n) is
// conjugation (matches conj() above). out must not alias a.
template <class Int>
void apply_automorphism(std::span<Int> out, std::span<const Int> a, long long j) {
    ACN_ASSERT(out.size() == a.size());
    ACN_ASSERT(out.data() != a.data());
    const long long n = static_cast<long long>(a.size());
    const long long two_n = 2 * n;
    long long jj = ((j % two_n) + two_n) % two_n;
    ACN_ASSERT(jj % 2 == 1);
    for (long long t = 0; t < n; ++t) {
        long long target = (t * jj) % two_n;
        bool negate = false;
        if (target >= n) {
            target -= n;
            negate = true;
        }
        if constexpr (detail::InPlaceKernels<Int>) {
            if (negate)
                detail::set_negation(out[static_cast<std::size_t>(target)], a[static_cast<std::size_t>(t)]);
            else
                out[static_cast<std::size_t>(target)] = a[static_cast<std::size_t>(t)];
        } else {
            out[static_cast<std::size_t>(target)] =
                negate ? -a[static_cast<std::size_t>(t)] : a[static_cast<std::size_t>(t)];
        }
    }
}

/// Negacyclic convolution (ring multiplication).
// Negacyclic convolution: out[l] = sum_{t+u==l} a[t]*b[u]
//                                 - sum_{t+u==l+n} a[t]*b[u].
// out must not alias a or b.
template <class Int>
void mul(std::span<Int> out, std::span<const Int> a, std::span<const Int> b) {
    ACN_ASSERT(out.size() == a.size() && a.size() == b.size());
    ACN_ASSERT(out.data() != a.data() && out.data() != b.data());
    const std::size_t n = a.size();
    for (std::size_t l = 0; l < n; ++l)
        detail::set_zero(out[l]);
    for (std::size_t t = 0; t < n; ++t) {
        if (a[t].is_zero())
            continue;
        for (std::size_t u = 0; u < n; ++u) {
            std::size_t l = t + u;
            if constexpr (detail::InPlaceKernels<Int>) {
                if (l < n)
                    out[l].add_product(a[t], b[u]);
                else
                    out[l - n].sub_product(a[t], b[u]);
            } else {
                Int term = a[t] * b[u];
                if (l < n)
                    out[l] = out[l] + term;
                else
                    out[l - n] = out[l - n] - term;
            }
        }
    }
}

/// Negacyclic convolution for a compile-time n, accumulating in locals.
// The same terms as mul, added to each output in the same order (t
// ascending), so the results and a Checked overflow flag are equal; the
// accumulators stay in registers instead of a read-modify-write of out
// per term. out must not alias a or b.
template <std::size_t N, class Int>
void mul_fixed(std::span<Int> out, std::span<const Int> a, std::span<const Int> b) {
    ACN_ASSERT(out.size() == N && a.size() == N && b.size() == N);
    ACN_ASSERT(out.data() != a.data() && out.data() != b.data());
    Int acc[N] = {};
#pragma GCC unroll 64
    for (std::size_t t = 0; t < N; ++t) {
        if (a[t].is_zero())
            continue;
        const Int at = a[t];
#pragma GCC unroll 64
        for (std::size_t u = 0; u < N; ++u) {
            Int term = at * b[u];
            if (t + u < N)
                acc[t + u] = acc[t + u] + term;
            else
                acc[t + u - N] = acc[t + u - N] - term;
        }
    }
    for (std::size_t l = 0; l < N; ++l)
        out[l] = acc[l];
}

/// out = a * scalar, componentwise.
template <class Int>
void mul_small(std::span<Int> out, std::span<const Int> a, Int scalar) {
    ACN_ASSERT(out.size() == a.size());
    for (std::size_t j = 0; j < out.size(); ++j)
        detail::set_product(out[j], a[j], scalar);
}

/// a = a * 2^amount in place, componentwise; amount >= 0.
// One Int::shift_left per coefficient, so the cost does not grow with
// amount (a scale alignment across a k gap near 2^31 used to take 2^30
// single-bit shifts per coefficient). Int::shift_left takes an int, so a
// larger amount is applied in steps of at most INT_MAX; a fixed-width Int
// is zero after the first such step (flagged, if it was nonzero), which
// ends the loop. Same result and overflow flag as amount shifts by one: a
// Checked value overflows the first time its magnitude leaves the word,
// and a single shift flags exactly when the final magnitude does not fit.
template <class Int>
void shift_left(std::span<Int> a, long long amount) {
    ACN_ASSERT(amount >= 0);
    constexpr long long max_step = std::numeric_limits<int>::max();
    if (amount <= max_step) [[likely]] {
        const int step = static_cast<int>(amount);
        for (auto& value : a)
            detail::set_shift_left(value, value, step);
        return;
    }
    for (auto& value : a) {
        for (long long left = amount; left > 0 && !value.is_zero();) {
            const int step = static_cast<int>(left < max_step ? left : max_step);
            detail::set_shift_left(value, value, step);
            left -= step;
        }
    }
}

/// out = sqrt(2) * a; requires n >= 4.
// sqrt(2) = omega^(n/4) - omega^(3n/4), valid only for n >= 4 (there is no
// omega^(n/4) for smaller n). scratch must have the same size as out/a and
// must not alias out or a.
template <class Int>
void mul_by_sqrt2(std::span<Int> out, std::span<const Int> a, std::span<Int> scratch) {
    ACN_ASSERT(out.size() == a.size() && a.size() == scratch.size());
    ACN_ASSERT(out.data() != a.data());
    ACN_ASSERT(scratch.data() != a.data() && scratch.data() != out.data());
    const long long n = static_cast<long long>(a.size());
    ACN_ASSERT(n >= 4);
    ACN_STAT_INC(mul_by_sqrt2_calls);
    rotate<Int>(out, a, n / 4);
    rotate<Int>(scratch, a, 3 * n / 4);
    for (std::size_t j = 0; j < out.size(); ++j)
        detail::set_difference(out[j], out[j], scratch[j]);
}

/// out = sqrt(2) * a for a compile-time n = N >= 4; no scratch.
// mul_by_sqrt2 with the rotations resolved at compile time: out[j] is
// (omega^(N/4) a)[j] - (omega^(3N/4) a)[j], where (omega^m a)[j] is a[j - m]
// for j >= m and -a[j - m + N] otherwise. The same negations and
// differences as mul_by_sqrt2, so the same results and Checked overflow
// flag. out must not alias a.
template <std::size_t N, class Int>
ACN_INLINE void mul_by_sqrt2_fixed(std::span<Int> out, std::span<const Int> a) {
    static_assert(N >= 4, "sqrt(2) = omega^(n/4) - omega^(3n/4) needs n >= 4");
    ACN_ASSERT(out.size() == N && a.size() == N);
    ACN_ASSERT(out.data() != a.data());
    ACN_STAT_INC(mul_by_sqrt2_calls);
    constexpr std::size_t q = N / 4;
#pragma GCC unroll 64
    for (std::size_t j = 0; j < N; ++j) {
        if (j >= q)
            out[j] = a[j - q];
        else
            detail::set_negation(out[j], a[j - q + N]);
        if (j >= 3 * q) {
            detail::set_difference(out[j], out[j], a[j - 3 * q]);
        } else {
            Int negated;
            detail::set_negation(negated, a[j - 3 * q + N]);
            detail::set_difference(out[j], out[j], negated);
        }
    }
}

/// out = a * conj(a); fixed by conjugation (real-valued).
// a * conj(a) = sum_{s,t} a_s a_t omega^(s-t) is fixed by conjugation (its
// "imaginary part" is zero) but is not generally a single coefficient:
// out[n/2] == 0 and out[n-l] == -out[l], so only out[l] for l < n/2 is
// computed, out[l] = sum_t a[t+l] * a[t] with a[t+l-n] negated for
// t + l >= n: n^2/2 multiplies instead of the n^2 of mul(a, conj(a)).
// Overflow: every partial sum of out[l] is at most sum_t a[t]^2 = out[0]
// in magnitude (Cauchy-Schwarz), and the partial sums of out[0] only
// grow, so a Checked backend flags exactly when out[0] does not fit, as
// mul(a, conj(a)) did, and the words are the same (modulo 2^bits).
// out must not alias a.
template <class Int>
void norm2(std::span<Int> out, std::span<const Int> a) {
    ACN_ASSERT(out.size() == a.size());
    ACN_ASSERT(out.data() != a.data());
    const std::size_t n = a.size();
    if (n == 1) {
        detail::set_product(out[0], a[0], a[0]);
        return;
    }
    const std::size_t half = n / 2;
    for (std::size_t l = 0; l < half; ++l)
        detail::set_zero(out[l]);
    for (std::size_t t = 0; t < n; ++t) {
        if (a[t].is_zero())
            continue;
        for (std::size_t l = 0; l < half; ++l) {
            if constexpr (detail::InPlaceKernels<Int>) {
                if (t + l < n)
                    out[l].add_product(a[t + l], a[t]);
                else
                    out[l].sub_product(a[t + l - n], a[t]);
            } else {
                if (t + l < n)
                    out[l] = out[l] + a[t + l] * a[t];
                else
                    out[l] = out[l] - a[t + l - n] * a[t];
            }
        }
    }
    detail::set_zero(out[half]);
    for (std::size_t l = 1; l < half; ++l)
        detail::set_negation(out[n - l], out[l]);
}

/// The same, with a scratch span that is no longer used (kept so callers
/// are unchanged); scratch must have the size of a and not alias it.
template <class Int>
void norm2(std::span<Int> out, std::span<const Int> a, std::span<Int> scratch) {
    ACN_ASSERT(out.size() == a.size() && a.size() == scratch.size());
    ACN_ASSERT(scratch.data() != a.data());
    (void)scratch;
    norm2<Int>(out, a);
}

/// The field norm N(a) as the product of all n conjugates of a: O(n)
/// ring multiplications, so O(n^3). field_norm computes the same values
/// in O(n^2), and falls back to this when that overflows.
// For n a power of two, the Galois group of Q(omega) over Q is exactly
// the odd residues j mod 2n (n of them), and N(a) is the product of all
// sigma_j(a): a = sigma_1(a) times the cofactor, the product over j = 3,
// 5, ..., 2n-1. N(a) is coefficient 0 of a * cofactor; the others are
// zero. Same contract as field_norm.
template <class Int>
Int field_norm_by_automorphisms(std::span<const Int> a, std::span<Int> cofactor, std::span<Int> image,
                                std::span<Int> product) {
    const std::size_t n = a.size();
    ACN_ASSERT(cofactor.size() == n && image.size() == n && product.size() == n);
    for (auto& value : cofactor)
        value = Int{};
    cofactor[0] = Int(1);  // multiplicative identity: the empty product
    const long long two_n = 2 * static_cast<long long>(n);
    for (long long j = 3; j < two_n; j += 2) {
        apply_automorphism<Int>(image, a, j);
        mul<Int>(product, std::span<const Int>(cofactor), std::span<const Int>(image));
        for (std::size_t t = 0; t < n; ++t)
            cofactor[t] = product[t];
    }
    mul<Int>(product, a, std::span<const Int>(cofactor));
    // The field norm always lands in Z; a nonzero non-c_0 coefficient here
    // would mean a bug in this file (or n not a power of two), not a user
    // error. A Checked overflow does not trip it: wrapped arithmetic is
    // exact modulo 2^bits, and the true coefficients are zero.
    for (std::size_t t = 1; t < n; ++t)
        ACN_ASSERT(product[t].is_zero());
    return product[0];
}

/// The field norm N(a), a rational integer, nonzero iff a is. cofactor
/// receives the product of a's other conjugates: a * cofactor == N(a).
// Down the tower Q(omega) > Q(omega^2) > ... > Q(omega^n) = Q: with
// tau: omega -> -omega (the automorphism j = n + 1, which negates the odd
// coefficients and fixes Q(omega^2)), a * tau(a) lies in Z[omega^2], an
// element of the same ring at half the precision, and its norm there is
// N(a). So log2(n) steps x -> x * tau(x) give N(a), and the cofactor is
// the product of the tau-images, tau_0(a) * tau_1(a * tau_0(a)) * ...
// (each embedded back into Z[omega]); it is unique, being N(a) / a. Step
// s costs one ring multiplication at precision n / 2^s and one sparse
// product into the cofactor, O(n^2) in all, where the product of all n
// conjugates (field_norm_by_automorphisms) costs O(n^3).
//
// The two compute different intermediate values. When the tower
// overflows a fixed-width Int, the result comes from
// field_norm_by_automorphisms instead (with the flag cleared first), so
// the overflow flag is set iff it sets it, and a result the old method
// computed exactly is computed exactly. If the flag is already set on
// entry, nothing can be told apart and that method is used directly.
//
// image and product are scratch; all spans have size n, and none may
// alias another. Not for the innermost loop. Shared by divide.hpp and
// is_unit().
template <class Int>
Int field_norm(std::span<const Int> a, std::span<Int> cofactor, std::span<Int> image, std::span<Int> product) {
    const std::size_t n = a.size();
    ACN_ASSERT(cofactor.size() == n && image.size() == n && product.size() == n);
    if (Int::overflow_seen()) [[unlikely]]
        return field_norm_by_automorphisms<Int>(a, cofactor, image, product);
    if (n == 1) {
        cofactor[0] = Int(1);
        return a[0];
    }
    // Step 0: the cofactor is tau(a), and x = a * tau(a), at precision
    // n/2, goes to image[0, n/2).
    for (std::size_t j = 0; j < n; ++j) {
        if (j % 2 == 0)
            cofactor[j] = a[j];
        else
            detail::set_negation(cofactor[j], a[j]);
    }
    detail::even_half_of_product<Int>(image.first(n / 2), a, std::span<const Int>(cofactor));
    std::size_t m = n / 2;  // x = image[0, m) lies in Z[omega^stride]
    std::size_t stride = 2;
    while (m > 1) {
        const std::span<Int> x = image.first(m);
        const std::span<Int> tau = image.subspan(m, m);
        for (std::size_t j = 0; j < m; ++j) {
            if (j % 2 == 0)
                tau[j] = x[j];
            else
                detail::set_negation(tau[j], x[j]);
        }
        // cofactor *= tau(x), whose coefficient j multiplies omega^(j * stride).
        for (std::size_t l = 0; l < n; ++l) {
            detail::set_product(product[l], cofactor[l], tau[0]);
            for (std::size_t j = 1; j < m; ++j) {
                const std::size_t shift = j * stride;
                if (shift <= l)
                    detail::accumulate_product(product[l], cofactor[l - shift], tau[j], false);
                else  // omega^(l + n) = -omega^l
                    detail::accumulate_product(product[l], cofactor[l + n - shift], tau[j], true);
            }
        }
        for (std::size_t l = 0; l < n; ++l)
            detail::take_value(cofactor[l], product[l]);
        // x = x * tau(x), at half the precision.
        detail::even_half_of_product<Int>(product.first(m / 2), std::span<const Int>(x), std::span<const Int>(tau));
        for (std::size_t j = 0; j < m / 2; ++j)
            detail::take_value(x[j], product[j]);
        m /= 2;
        stride *= 2;
    }
    if (Int::overflow_seen()) [[unlikely]] {
        Int::clear_overflow();
        return field_norm_by_automorphisms<Int>(a, cofactor, image, product);
    }
#if ACN_DEBUG
    // a * cofactor == N(a). Its intermediate values may not fit where the
    // tower's did, so the flag is restored (it was clear).
    mul<Int>(product, a, std::span<const Int>(cofactor));
    ACN_ASSERT(product[0] == image[0]);
    for (std::size_t t = 1; t < n; ++t)
        ACN_ASSERT(product[t].is_zero());
    Int::clear_overflow();
#endif
    return image[0];
}

/// True iff norm is +-2^e: the field norm of a unit.
// Values have powers of sqrt(2) as denominators and nothing else, so 2 is
// the only prime they invert: a nonzero value is a unit iff the norm of
// its numerator has no odd prime factor.
template <class Int>
bool is_unit_norm(Int norm) {
    if (norm.is_zero())
        return false;
    while (norm.is_even())
        norm = norm.halve_exact();
    return norm == Int(1) || norm == Int(-1);
}

}  // namespace acn::ring
