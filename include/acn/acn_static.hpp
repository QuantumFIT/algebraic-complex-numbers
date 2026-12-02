#pragma once

// Acn<N, Int>: the compile-time-precision algebraic complex number type.
// A value (c, k) with c an array of N coefficients (coefficient j
// multiplies omega^j, omega = e^(i*pi/N), omega^N = -1) and k a scale
// exponent denotes u / sqrt(2)^k where u = sum c_j * omega^j. Every public
// operation returns a canonical value (DESIGN.md §4), so operator== is a
// componentwise compare and hash_value may hash the raw representation.
//
// Operators are convenience; the _into forms are the performance API and
// are what the library's own internals (matrix, echelon) use.
//
// For N < 4, R_N has no sqrt(2): a sum of two nonzero values whose k
// differ by an odd amount, such as 1 + 1/sqrt(2), is not representable,
// and +, -, add_into, sub_into and fma_into raise std::domain_error for it.

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <compare>
#include <complex>
#include <cstddef>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

#include "acn/approx.hpp"
#include "acn/canonical.hpp"
#include "acn/concepts.hpp"
#include "acn/config.hpp"
#include "acn/hash_mix.hpp"
#include "acn/int_backend.hpp"
#include "acn/ring.hpp"
#include "acn/scale_exp.hpp"
#include "acn/stats.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

/// Compile-time-precision element of Z[x]/(x^N+1)[1/sqrt2]: canonical
/// (coeffs, k) pair denoting sum(coeffs[j]*omega^j) / sqrt2^k.
template <std::size_t N, IntBackend Int = CheckedI64>
class Acn {
    static_assert(std::has_single_bit(N), "N must be a power of two");

    std::array<Int, N> c_{};
    ScaleExp k_ = 0;

    constexpr std::span<Int> coeff_span() { return std::span<Int>(c_); }
    constexpr std::span<const Int> coeff_span() const { return std::span<const Int>(c_); }

    void canonicalize_self() { acn::canonicalize<Int>(coeff_span(), k_, {}); }

    // *this = (c, k) canonicalized. c is canonicalized where it is, and
    // only then moved in, so a throw leaves *this unchanged.
    void assign_canonicalized(std::array<Int, N>& c, ScaleExp k) {
        acn::canonicalize<Int>(std::span<Int>(c), k, {});
        c_ = std::move(c);
        k_ = k;
    }

public:
    using int_type = Int;

    /// The precision N, as a function like AcnDyn::precision().
    static constexpr std::size_t precision() { return N; }

    constexpr Acn() = default;

    // The constants, the queries is_zero/is_one/coeffs/scale_exp and the
    // comparisons are constexpr: with a Checked backend, constexpr
    // Acn<4> h = Acn<4>::inv_sqrt2(); is a compile-time constant.

    /// Additive identity.
    static constexpr Acn zero() { return Acn(); }

    /// Multiplicative identity.
    static constexpr Acn one() {
        Acn result;
        result.c_[0] = Int(1);
        return result;
    }

    /// i = omega^(N/2).
    static constexpr Acn imag() {
        static_assert(N >= 2, "omega^(N/2) requires N >= 2");
        Acn result;
        result.c_[N / 2] = Int(1);
        return result;
    }

    /// sqrt(2) = omega^(N/4) - omega^(3N/4).
    // That numerator is divisible by sqrt(2) twice: its canonical form is
    // 2 / sqrt(2) = 1 / sqrt(2)^-1, i.e. c = (1, 0, ...), k = -1.
    static constexpr Acn sqrt2() {
        static_assert(N >= 4, "sqrt(2) = omega^(N/4) - omega^(3N/4) requires N >= 4");
        Acn result;
        result.c_[0] = Int(1);
        result.k_ = -1;
        return result;
    }

    /// 1/sqrt(2).
    static constexpr Acn inv_sqrt2() {
        static_assert(N >= 4, "1/sqrt(2) requires N >= 4");
        Acn result;
        result.c_[0] = Int(1);
        result.k_ = 1;
        return result;
    }

    /// omega^j, j taken mod 2N.
    static Acn omega(long long j) {
        Acn result;
        std::array<Int, N> basis{};
        basis[0] = Int(1);
        ring::rotate<Int>(result.coeff_span(), std::span<const Int>(basis), j);
        return result;
    }

    /// Builds sum(coeffs[j]*omega^j) / sqrt2^k from machine-word coefficients.
    static Acn from_ints(const std::array<i64, N>& coeffs, ScaleExp k) {
        Acn result;
        for (std::size_t j = 0; j < N; ++j)
            result.c_[j] = Int(coeffs[j]);
        result.k_ = k;
        result.canonicalize_self();
        return result;
    }

    // Like from_ints, but takes already-Int-typed coefficients (needed when
    // Int is BigInt and a coefficient may not fit in i64, e.g. divide.hpp's
    // intermediate products).
    /// Like from_ints(), but takes already-Int-typed coefficients (for
    /// values, e.g. BigInt, that don't fit in i64); std::invalid_argument
    /// unless there are N of them, like AcnDyn::from_coeffs.
    static Acn from_coeffs(std::span<const Int> coeffs, ScaleExp k) {
        ACN_REQUIRE(coeffs.size() == N, std::invalid_argument, "acn: from_coeffs(coeffs, k) needs N coefficients");
        Acn result;
        for (std::size_t j = 0; j < N; ++j)
            result.c_[j] = coeffs[j];
        result.k_ = k;
        result.canonicalize_self();
        return result;
    }

    constexpr std::span<const Int> coeffs() const { return coeff_span(); }
    constexpr ScaleExp scale_exp() const { return k_; }

    /// True iff this value is exactly zero.
    constexpr bool is_zero() const { return all_zero<Int>(coeff_span()); }

    /// True iff this value is exactly one.
    constexpr bool is_one() const {
        if (k_ != 0)
            return false;
        if (!(c_[0] == Int(1)))
            return false;
        for (std::size_t j = 1; j < N; ++j)
            if (!c_[j].is_zero())
                return false;
        return true;
    }

    /// True iff this value equals its own conjugate.
    // conj() keeps c_0 and k and maps c_j to -c_{N-j} for 0 < j < N, so the
    // value is real iff c_j == -c_{N-j} for those j. No coefficient is
    // negated, so this never flags overflow (see ring::is_self_conjugate).
    bool is_real() const { return ring::is_self_conjugate<Int>(coeff_span()); }

    /// True iff this value is a rational integer.
    // Canonical form pushes k as negative as possible (e.g. the integer 2
    // canonicalizes to c=(1,0,...), k=-2), so an integer does not generally
    // have k==0. A nonzero integer m is rational (k even, only c_0 nonzero),
    // and its k is <= 0: for k > 0 the numerator u = m * 2^(k/2) would be
    // divisible by 2 (so by sqrt(2)), which canonical form rules out.
    // Conversely c_0 / sqrt2^k with k even and k <= 0 is c_0 * 2^(-k/2).
    // O(N), with no coefficient arithmetic, so it cannot overflow.
    bool is_integer() const { return is_rational() && k_ <= 0; }

    /// True iff this value is a (dyadic) rational number.
    // A value is rational iff it's a dyadic rational: since {1, omega, ...,
    // omega^(N-1)} is a Z-basis of R_N, the only combination that is
    // rational is c_0 alone (the basis is linearly independent over Q, and
    // omega^j for j != 0 is irrational). sqrt(2)^k is itself rational iff k
    // is even (a power of 2); an odd k in canonical form means sqrt(2)
    // genuinely doesn't divide out of the numerator, so the value is
    // irrational regardless of which coefficient is nonzero.
    bool is_rational() const {
        if (is_zero())
            return true;
        if (k_ % 2 != 0)
            return false;
        for (std::size_t j = 1; j < N; ++j)
            if (!c_[j].is_zero())
                return false;
        return true;
    }

    /// True iff this value is a unit, i.e. has an inverse (see
    /// divide_by_unit). O(N) if at most one coefficient is nonzero (as for
    /// +-omega^j * sqrt(2)^m), O(N^3) otherwise.
    // A value is a unit iff the field norm of its numerator is +-2^e
    // (ring::is_unit_norm). Besides the monomials +-omega^j * sqrt(2)^m
    // that includes 1 + sqrt(2), 1 + omega + omega^2 at N = 4, and 1 + i at
    // N = 2. A numerator c * omega^j has norm +-c^N, and c is odd in
    // canonical form, so it is a unit iff c == +-1: no norm needed. The
    // norm of any other value can overflow a Checked backend; the flag is
    // set then, and the answer is meaningless.
    bool is_unit() const {
        std::size_t nonzero = 0;
        for (const auto& value : c_)
            if (!value.is_zero())
                ++nonzero;
        if (nonzero <= 1)
            return is_monomial_unit();
        std::array<Int, N> cofactor{};
        std::array<Int, N> image{};
        std::array<Int, N> product{};
        return ring::is_unit_norm(ring::field_norm<Int>(coeff_span(), cofactor, image, product));
    }

    /// True iff this value is +-omega^j * sqrt(2)^m, the units that
    /// divide_by_unit inverts without arithmetic. O(N).
    // Exactly one coefficient nonzero, with value +-1 (DESIGN.md §5.3). k
    // is unconstrained (sqrt(2) is a unit, so any power of it composes with
    // any rotation).
    bool is_monomial_unit() const {
        bool seen_nonzero = false;
        for (std::size_t j = 0; j < N; ++j) {
            if (c_[j].is_zero())
                continue;
            if (seen_nonzero)
                return false;
            if (!(c_[j] == Int(1) || c_[j] == Int(-1)))
                return false;
            seen_nonzero = true;
        }
        return seen_nonzero;
    }

    friend constexpr bool operator==(const Acn& a, const Acn& b) {
        if (a.k_ != b.k_)
            return false;
        for (std::size_t j = 0; j < N; ++j)
            if (!(a.c_[j] == b.c_[j]))
                return false;
        return true;
    }

    friend constexpr std::strong_ordering operator<=>(const Acn& a, const Acn& b) {
        if (auto cmp = a.k_ <=> b.k_; cmp != 0)
            return cmp;
        for (std::size_t j = 0; j < N; ++j)
            if (auto cmp = a.c_[j] <=> b.c_[j]; cmp != 0)
                return cmp;
        return std::strong_ordering::equal;
    }

    Acn operator-() const {
        Acn result;
        ring::neg<Int>(result.coeff_span(), coeff_span());
        result.k_ = k_;
        return result;
    }

    /// Complex conjugate.
    Acn conj() const {
        Acn result;
        ring::conj<Int>(result.coeff_span(), coeff_span());
        result.k_ = k_;
        return result;
    }

    /// Multiplies by omega^j (index/sign work only, exact, no canonicalize).
    // Rotation by omega^j: index/sign work only, no coefficient multiplies
    // and no canonicalization needed (it preserves sqrt(2)-valuation).
    Acn mul_omega(long long j) const {
        Acn result;
        ring::rotate<Int>(result.coeff_span(), coeff_span(), j);
        result.k_ = k_;
        return result;
    }

    /// Multiplies by sqrt(2)^d; d may be negative.
    // Multiply by sqrt(2)^d: k -= d, then canonicalize. d may be negative.
    // Zero keeps k == 0 for every d, so only a nonzero value can take k
    // out of range (std::overflow_error).
    Acn scale(ScaleExp d) const {
        Acn result = *this;
        if (!is_zero())
            result.k_ = detail::scale_exp_sub(k_, d);
        result.canonicalize_self();
        return result;
    }

    Acn operator+(const Acn& other) const {
        Acn result;
        add_into(result, *this, other);
        return result;
    }

    Acn operator-(const Acn& other) const {
        Acn result;
        sub_into(result, *this, other);
        return result;
    }

    Acn operator*(const Acn& other) const {
        Acn result;
        mul_into(result, *this, other);
        return result;
    }

    Acn& operator+=(const Acn& other) { return *this = *this + other; }
    Acn& operator-=(const Acn& other) { return *this = *this - other; }
    Acn& operator*=(const Acn& other) { return *this = *this * other; }

    /// this * conj(this); fixed by conjugation (real-valued).
    Acn norm2() const {
        Acn result;
        std::array<Int, N> scratch{};
        ring::norm2<Int>(result.coeff_span(), coeff_span(), std::span<Int>(scratch));
        result.k_ = detail::scale_exp_add(k_, k_);
        result.canonicalize_self();
        return result;
    }

    /// Heuristic (rounded) double-precision approximation; not sound --
    /// use to_interval() for soundness-critical comparisons.
    std::complex<double> to_complex() const { return detail::approximate(coeff_span(), k_); }

    // The _into forms give the strong exception guarantee: if one throws
    // (std::overflow_error for a k that leaves ScaleExp, std::domain_error
    // at N < 4), d is unchanged. Each range-checks the result's raw k
    // before it writes d. Canonicalizing can still lower k below the
    // minimum, but only by kMaxCanonicalReduction (2 * 64 - 1 for
    // CheckedI64) at most, so a result whose raw k is that far above the
    // minimum is computed in d as before, at the cost of one comparison.
    // Closer to the minimum (out of line, see near_min), or for a backend
    // without such a bound (BigInt: see kBounded), the result is
    // canonicalized before it is written to d.

    /// d = a + b, allocation-free. Performance API; see class docs.
    friend void add_into(Acn& d, const Acn& a, const Acn& b) {
        ACN_STAT_INC(add_count);
        align_and_combine(d, a, b, /*subtract=*/false);
    }

    /// d = a - b, allocation-free.
    friend void sub_into(Acn& d, const Acn& a, const Acn& b) {
        ACN_STAT_INC(sub_count);
        align_and_combine(d, a, b, /*subtract=*/true);
    }

    /// d = a * b, allocation-free; safe if d aliases a or b.
    friend void mul_into(Acn& d, const Acn& a, const Acn& b) {
        ACN_STAT_INC(mul_count);
        mul(d, a, b);
    }

    /// d += a*b, single canonicalize, allocation-free; safe if d aliases a or b.
    friend void fma_into(Acn& d, const Acn& a, const Acn& b) {
        ACN_STAT_INC(fma_count);
        fma(d, a, b);
    }

private:
    // mul_into and fma_into, without the statistics.
    // NearMinCheck = false: the result is known not to be near the
    // minimum k (the near_min forms below), which keeps them from calling
    // back into each other.
    template <bool NearMinCheck = true>
    static void mul(Acn& d, const Acn& a, const Acn& b) {
        const ScaleExp k = detail::scale_exp_add(a.k_, b.k_);  // before d is written
        if constexpr (!kBounded) {
            std::array<Int, N> product{};
            ring::mul<Int>(std::span<Int>(product), a.coeff_span(), b.coeff_span());
            d.assign_canonicalized(product, k);
        } else if (NearMinCheck && !detail::canonicalize_cannot_throw<Int>(k)) [[unlikely]] {
            mul_near_min(d, a, b);
        } else if (&d == &a || &d == &b) {
            // ring::mul clears its output before it reads the inputs, so
            // an aliased product goes through a temporary.
            std::array<Int, N> product{};
            ring::mul<Int>(std::span<Int>(product), a.coeff_span(), b.coeff_span());
            d.c_ = std::move(product);
            d.k_ = k;
            d.canonicalize_self();
        } else {
            ring::mul<Int>(d.coeff_span(), a.coeff_span(), b.coeff_span());
            d.k_ = k;
            d.canonicalize_self();
        }
    }

    // d += a*b with a single canonicalize (not mul_into's canonicalize
    // followed by add_into's), by combining mul_into's convolution and
    // add_into's scale-alignment into one pass before ever calling
    // canonicalize_self. Safe even when d aliases a or b: a/b are only
    // read (into the freshly computed `product`, and via the copy `dc` of
    // d's own coefficients) before d's storage is written.
    // A zero term or a zero accumulator is neutral and takes no part in
    // the scale alignment: zero's canonical k is 0, and aligning to it
    // would lift the other side to k = 0 (overflowing a Checked backend
    // for a value with k << 0).
    // The sum's raw k is the product's if d is zero, and otherwise the
    // larger of d's and the product's.
    template <bool NearMinCheck = true>
    static void fma(Acn& d, const Acn& a, const Acn& b) {
        if (a.is_zero() || b.is_zero())
            return;  // d + 0 == d
        ScaleExp product_k = detail::scale_exp_add(a.k_, b.k_);  // before d is written
        if constexpr (kBounded && NearMinCheck) {
            if (!detail::canonicalize_cannot_throw<Int>(product_k) &&
                (d.is_zero() || !detail::canonicalize_cannot_throw<Int>(d.k_))) [[unlikely]] {
                fma_near_min(d, a, b);
                return;
            }
        }
        if (d.is_zero()) {
            // 0 + a*b == a*b. d is zero and a, b are not, so d aliases neither.
            if constexpr (kBounded) {
                ring::mul<Int>(d.coeff_span(), a.coeff_span(), b.coeff_span());
                d.k_ = product_k;
                d.canonicalize_self();
            } else {
                std::array<Int, N> product{};
                ring::mul<Int>(std::span<Int>(product), a.coeff_span(), b.coeff_span());
                d.assign_canonicalized(product, product_k);
            }
            return;
        }
        std::array<Int, N> product{};
        ring::mul<Int>(std::span<Int>(product), a.coeff_span(), b.coeff_span());

        std::array<Int, N> dc = d.c_;
        ScaleExp target_k = std::max(d.k_, product_k);
        apply_sqrt2_power(dc, detail::scale_exp_distance(target_k, d.k_));
        apply_sqrt2_power(product, detail::scale_exp_distance(target_k, product_k));

        if constexpr (kBounded) {
            ring::add<Int>(d.coeff_span(), std::span<const Int>(dc), std::span<const Int>(product));
            d.k_ = target_k;
            d.canonicalize_self();
        } else {
            // out[j] depends on dc[j] and product[j] only, so out may be dc.
            ring::add<Int>(std::span<Int>(dc), std::span<const Int>(dc), std::span<const Int>(product));
            d.assign_canonicalized(dc, target_k);
        }
    }

    // Whether canonicalize can lower k by at most a known amount
    // (detail::kMaxCanonicalReduction), so that the _into forms can tell
    // a result whose canonicalize cannot throw from its raw k.
    static constexpr bool kBounded = detail::kMaxCanonicalReduction<Int> != 0;

    // The _into forms for a result whose raw k is within
    // kMaxCanonicalReduction of the minimum, so that canonicalizing it may
    // throw. sqrt(2)^-s * x is x with k + s and the same coefficients, also
    // canonical, and +, * commute with that scaling: these compute the
    // result with every operand's k raised by kLift (d's and a product's by
    // 2 * kLift), where the hot path handles it, and lower the result's k
    // again, range-checked, before d is written. Neither raised k can
    // overflow, since the operands' k are small enough for a result this
    // close to the minimum. Out of line and flattened, so that they leave
    // the inlining of the hot path alone.
    static constexpr ScaleExp kLift = static_cast<ScaleExp>(detail::kMaxCanonicalReduction<Int>);

    // *this with k + by; zero stays zero (k = 0). std::overflow_error if
    // k + by leaves ScaleExp.
    Acn with_k_raised(ScaleExp by) const {
        Acn result = *this;
        if (!is_zero())
            result.k_ = detail::scale_exp_add(k_, by);
        return result;
    }

    ACN_COLD ACN_FLATTEN static void combine_near_min(Acn& d, const Acn& a, const Acn& b, bool subtract) {
        Acn result;
        align_and_combine<false>(result, a.with_k_raised(kLift), b.with_k_raised(kLift), subtract);
        d = result.with_k_raised(-kLift);
    }

    ACN_COLD ACN_FLATTEN static void mul_near_min(Acn& d, const Acn& a, const Acn& b) {
        Acn result;
        mul<false>(result, a.with_k_raised(kLift), b.with_k_raised(kLift));
        d = result.with_k_raised(-2 * kLift);
    }

    ACN_COLD ACN_FLATTEN static void fma_near_min(Acn& d, const Acn& a, const Acn& b) {
        Acn result = d.with_k_raised(2 * kLift);
        fma<false>(result, a.with_k_raised(kLift), b.with_k_raised(kLift));
        d = result.with_k_raised(-2 * kLift);
    }

public:

    // R_N embeds into R_M when N | M via omega_N -> omega_M^(M/N)
    // (DESIGN.md §2.2/§6): coefficient j moves to index j*(M/N), the rest
    // stay zero, and k is unchanged. A ring homomorphism, so it commutes
    // with +, *, and the additive/multiplicative identities. Canonicalized
    // via from_coeffs, which matters from N = 2 to M >= 4: there a
    // numerator that 1 + i = sqrt(2) * omega_8 divides becomes divisible by
    // sqrt(2), so 1 + i widens to (omega_8, k = -1) (see narrow). Every
    // other embedding keeps a canonical numerator canonical.
    /// Ring embedding R_N -> R_M (N | M); a ring homomorphism.
    template <std::size_t M>
    Acn<M, Int> widen() const {
        static_assert(M % N == 0, "widen<M>() requires N | M");
        ACN_STAT_INC(widen_calls);
        std::array<Int, M> dst{};
        constexpr std::size_t stride = M / N;
        for (std::size_t j = 0; j < N; ++j)
            dst[j * stride] = c_[j];
        return Acn<M, Int>::from_coeffs(std::span<const Int>(dst), k_);
    }

    /// Inverse of widen(): the value at precision M, or nullopt if it is not
    /// in widen's image (not representable at M).
    // Inverse of widen<N>(): a value in the image has every coefficient
    // outside the sublattice (index not a multiple of N/M) zero, except
    // from N >= 4 to M = 2 (see narrow_off_sublattice).
    template <std::size_t M>
    std::optional<Acn<M, Int>> narrow() const {
        static_assert(N % M == 0, "narrow<M>() requires M | N");
        ACN_STAT_INC(narrow_calls);
        constexpr std::size_t stride = N / M;
        for (std::size_t j = 0; j < N; ++j)
            if (j % stride != 0 && !c_[j].is_zero())
                return narrow_off_sublattice<M>();
        std::array<Int, M> dst{};
        for (std::size_t j = 0; j < M; ++j)
            dst[j] = c_[j * stride];
        return Acn<M, Int>::from_coeffs(std::span<const Int>(dst), k_);
    }

private:
    // narrow<M>() of a value whose numerator is off the sublattice. That
    // can still be in widen's image from M = 2 to N >= 4: Z[i] has no
    // sqrt(2), so a canonical v in R_2 may be divisible by
    // 1 + i = sqrt(2) * omega_8 (iff both its coefficients are odd), and
    // widen's canonicalize then divides v by sqrt(2), once, with k - 1.
    // v / sqrt(2) = sqrt(2) * v / 2 is zero except a = (v_0 + v_1)/2 at
    // index N/4 and b = (v_1 - v_0)/2 at 3N/4, so v = (a - b, a + b) at
    // k + 1. Nothing is computed for a value off the image, so that never
    // flags overflow. At the maximum k, k + 1 does not fit: such a value
    // is not in the image either (nullopt, not std::overflow_error, so the
    // answer does not depend on M). For M = 1, 1 + i does not divide an
    // odd integer, and for M >= 4, R_M contains sqrt(2): neither has such
    // values.
    template <std::size_t M>
    std::optional<Acn<M, Int>> narrow_off_sublattice() const {
        if constexpr (M == 2 && N >= 4) {
            constexpr std::size_t q = N / 4;
            for (std::size_t j = 0; j < N; ++j)
                if (j != q && j != 3 * q && !c_[j].is_zero())
                    return std::nullopt;
            ScaleExp k;
            if (__builtin_add_overflow(k_, 1, &k))
                return std::nullopt;
            const std::array<Int, 2> v{c_[q] - c_[3 * q], c_[q] + c_[3 * q]};
            return Acn<2, Int>::from_coeffs(std::span<const Int>(v), k);
        } else {
            return std::nullopt;
        }
    }

    // Multiplies coefficients by sqrt(2)^delta, delta >= 0, staying in R_n.
    // Even part is a plain shift; an odd remainder costs one mul_by_sqrt2.
    // For N < 4 an odd delta raises std::domain_error, before anything is
    // shifted: R_N has no sqrt(2) there, and canonicalize only divides out
    // 2s, so a nonzero value's k keeps its parity. The callers align two
    // nonzero terms (zero takes no part), and if their k differ by an odd
    // amount the sum is x + y*sqrt(2) with x, y in Q(i) both nonzero, which
    // no (c, k) at N < 4 denotes. The callers align copies, so their
    // destination is left unchanged.
    static void apply_sqrt2_power(std::array<Int, N>& coeffs, long long delta) {
        if (delta == 0)
            return;
        ACN_ASSERT(delta > 0);
        if constexpr (N < 4)
            ACN_REQUIRE(delta % 2 == 0, std::domain_error,
                        "acn: sum not representable at N < 4 (scale exponents differ by an odd amount; "
                        "widen to N >= 4)");
        long long even_steps = delta / 2;
        if (even_steps > 0) {
            for (auto& value : coeffs)
                for (long long i = 0; i < even_steps; ++i)
                    value = value.shift_left(1);
        }
        if constexpr (N >= 4) {
            if (delta % 2 != 0) {
                std::array<Int, N> rotated{};
                std::array<Int, N> scratch{};
                ring::mul_by_sqrt2<Int>(std::span<Int>(rotated), std::span<const Int>(coeffs),
                                         std::span<Int>(scratch));
                coeffs = rotated;
            }
        }
    }

    template <bool NearMinCheck = true>
    static void align_and_combine(Acn& d, const Acn& a, const Acn& b, bool subtract) {
        // Zero is neutral and takes no part in the alignment (see fma_into):
        // the result is the other operand as it is. Safe if d aliases a or b.
        if (b.is_zero()) {
            d = a;
            return;
        }
        if (a.is_zero()) {
            d = subtract ? -b : b;
            return;
        }
        std::array<Int, N> ca = a.c_;
        std::array<Int, N> cb = b.c_;
        ScaleExp target_k = std::max(a.k_, b.k_);  // the sum's raw k
        if constexpr (kBounded && NearMinCheck) {
            if (!detail::canonicalize_cannot_throw<Int>(target_k)) [[unlikely]] {
                combine_near_min(d, a, b, subtract);
                return;
            }
        }
        const long long distance_a = detail::scale_exp_distance(target_k, a.k_);
        const long long distance_b = detail::scale_exp_distance(target_k, b.k_);
        ACN_STAT_INC(scale_alignment_calls);
        ACN_STAT_ADD(scale_alignment_total_distance, distance_a + distance_b);
        apply_sqrt2_power(ca, distance_a);
        apply_sqrt2_power(cb, distance_b);
        if constexpr (kBounded) {
            if (subtract)
                ring::sub<Int>(std::span<Int>(d.c_), std::span<const Int>(ca), std::span<const Int>(cb));
            else
                ring::add<Int>(std::span<Int>(d.c_), std::span<const Int>(ca), std::span<const Int>(cb));
            d.k_ = target_k;
            d.canonicalize_self();
        } else {
            // out[j] depends on ca[j] and cb[j] only, so out may be ca.
            if (subtract)
                ring::sub<Int>(std::span<Int>(ca), std::span<const Int>(ca), std::span<const Int>(cb));
            else
                ring::add<Int>(std::span<Int>(ca), std::span<const Int>(ca), std::span<const Int>(cb));
            d.assign_canonicalized(ca, target_k);
        }
    }
};

/// Hashes a's canonical representation; a must already be canonical.
/// Declared with the class, so AlgebraicComplex<Acn<N, Int>> holds without
/// hash.hpp (which adds std::hash). See hash_mix.hpp for the scheme.
template <std::size_t N, class Int>
u64 hash_value(const Acn<N, Int>& a) {
    u64 h = mix64(static_cast<u64>(a.scale_exp()));
    auto c = a.coeffs();
    for (std::size_t j = 0; j < N; ++j)
        h += detail::hash_term(c[j], j);
    return h;
}

}  // namespace acn
