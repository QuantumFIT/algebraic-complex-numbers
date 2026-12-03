#pragma once

// Acn<N, Int>: the compile-time-precision algebraic complex number type.
// A value (c, k) with c an array of N coefficients (coefficient j
// multiplies omega^j, omega = e^(i*pi/N), omega^N = -1) and k a scale
// exponent denotes u / sqrt(2)^k where u = sum c_j * omega^j. Every public
// operation returns a canonical value (DESIGN.md §4), so operator== is a
// componentwise compare and hash_value may hash the raw representation.
//
// Operators are convenience; the _into forms are the performance API and
// are what the library's own internals (matrix, echelon) use. With a
// Checked backend nothing allocates. With BigInt the internal temporaries
// are thread-local scratch buffers, allocated on a thread's first use.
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
#include <type_traits>
#include <utility>

#include "acn/approx.hpp"
#include "acn/canonical.hpp"
#include "acn/concepts.hpp"
#include "acn/config.hpp"
#include "acn/hash_mix.hpp"
#include "acn/int_backend.hpp"
#include "acn/ring.hpp"
#include "acn/scale_exp.hpp"
#include "acn/scratch.hpp"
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

    // Size Ints for an internal temporary: an array on the stack for a
    // trivially copyable Int (Checked), and otherwise (BigInt) the
    // thread's reused scratch buffer for Tag (scratch.hpp), whose limbs
    // persist across calls, so that writing a coefficient into it does not
    // allocate. Its old values are stale: callers overwrite before reading.
    template <detail::ScratchTag Tag, std::size_t Size = N>
    static auto temporary() {
        if constexpr (std::is_trivially_copyable_v<Int>)
            return std::array<Int, Size>{};
        else
            return detail::scratch_span<Int, Tag>(Size);
    }

    void canonicalize_self() { acn::canonicalize<Int>(coeff_span(), k_); }

    // out = a * b (ring::mul's contract). For a Checked backend and N >= 8
    // the fixed-N kernel, which accumulates in locals (#53): with GCC 15
    // about a third fewer instructions at N = 8 and half at N = 16, less
    // with GCC 13 and Clang (DESIGN.md §3.1). At N = 4, GCC's -O3 code for
    // ring::mul is faster than the fixed kernel (which only wins at -O2),
    // so N = 4 keeps ring::mul. Both compute the same terms in the same
    // order: equal results and overflow flag.
    static void ring_mul(std::span<Int> out, std::span<const Int> a, std::span<const Int> b) {
        if constexpr (detail::is_checked_int<Int> && N >= 8)
            ring::mul_fixed<N, Int>(out, a, b);
        else
            ring::mul<Int>(out, a, b);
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

    /// Multiplies by sqrt(2)^d; d may be negative. O(N), no arithmetic
    /// for a canonical value.
    // Multiply by sqrt(2)^d: k -= d. d may be negative. A canonical value's
    // numerator is not divisible by sqrt(2) (or, for N < 4, by 2), so
    // changing k alone keeps it canonical: no canonicalize. Zero keeps
    // k == 0 for every d, so only a nonzero value can take k out of range
    // (std::overflow_error). *this can be non-canonical only if a throwing
    // operation left it so (DESIGN.md §3.5); scale canonicalizes such a
    // value, as it did before #48, so that == and hash_value hold for the
    // result. Telling the two apart is a parity scan.
    Acn scale(ScaleExp d) const {
        Acn result = *this;
        if (!is_zero())
            result.k_ = detail::scale_exp_sub(k_, d);
        if (!acn::is_canonical<Int>(result.coeff_span(), result.k_, std::span<Int>())) [[unlikely]]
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

    // The _into forms are alias-safe, so these work in place (no temporary
    // Acn, which for BigInt costs N allocations). Like them, they give the
    // basic guarantee (DESIGN.md §3.5): a canonicalize step whose k leaves
    // the range throws with *this written and possibly not canonical.
    Acn& operator+=(const Acn& other) {
        add_into(*this, *this, other);
        return *this;
    }
    Acn& operator-=(const Acn& other) {
        sub_into(*this, *this, other);
        return *this;
    }
    Acn& operator*=(const Acn& other) {
        mul_into(*this, *this, other);
        return *this;
    }

    /// this * conj(this); fixed by conjugation (real-valued).
    Acn norm2() const {
        Acn result;
        ring::norm2<Int>(result.coeff_span(), coeff_span());
        result.k_ = detail::scale_exp_add(k_, k_);
        result.canonicalize_self();
        return result;
    }

    /// Heuristic (rounded) double-precision approximation; not sound --
    /// use to_interval() for soundness-critical comparisons.
    std::complex<double> to_complex() const { return detail::approximate(coeff_span(), k_); }

    /// d = a + b, allocation-free. Performance API; see class docs.
    // For BigInt "allocation-free" means: once the thread's scratch
    // buffers exist (temporary()). The first use on a thread allocates them
    // and can throw std::bad_alloc, with d unchanged (DESIGN.md §3.5).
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
        const ScaleExp k = detail::scale_exp_add(a.k_, b.k_);  // before d is written
        if (&d == &a || &d == &b) {
            // ring::mul clears its output before it reads the inputs, so
            // an aliased product goes through a temporary.
            auto product = temporary<detail::ScratchTag::MulProduct>();
            ring_mul(std::span<Int>(product), a.coeff_span(), b.coeff_span());
            for (std::size_t j = 0; j < N; ++j)
                detail::take_value(d.c_[j], product[j]);
        } else {
            ring_mul(d.coeff_span(), a.coeff_span(), b.coeff_span());
        }
        d.k_ = k;
        d.canonicalize_self();
    }

    /// d += a*b, single canonicalize, allocation-free; safe if d aliases a or b.
    // d += a*b with a single canonicalize (not mul_into's canonicalize
    // followed by add_into's), by combining mul_into's convolution and
    // add_into's scale-alignment into one pass before ever calling
    // canonicalize_self. Safe even when d aliases a or b: a/b are only
    // read (into the freshly computed `product`) before d's storage is
    // written. d is then aligned in place.
    // A zero term or a zero accumulator is neutral and takes no part in
    // the scale alignment: zero's canonical k is 0, and aligning to it
    // would lift the other side to k = 0 (overflowing a Checked backend
    // for a value with k << 0).
    friend void fma_into(Acn& d, const Acn& a, const Acn& b) {
        ACN_STAT_INC(fma_count);
        if (a.is_zero() || b.is_zero())
            return;  // d + 0 == d
        ScaleExp product_k = detail::scale_exp_add(a.k_, b.k_);  // before d is written
        if (d.is_zero()) {
            // 0 + a*b == a*b. d is zero and a, b are not, so d aliases neither.
            ring_mul(d.coeff_span(), a.coeff_span(), b.coeff_span());
            d.k_ = product_k;
            d.canonicalize_self();
            return;
        }
        auto product = temporary<detail::ScratchTag::FmaProduct>();
        ring_mul(std::span<Int>(product), a.coeff_span(), b.coeff_span());

        // Only one side is raised. The product first: for N < 4 an odd
        // distance raises std::domain_error before d is written.
        ScaleExp target_k = std::max(d.k_, product_k);
        apply_sqrt2_power(product, detail::scale_exp_distance(target_k, product_k));
        apply_sqrt2_power(d.c_, detail::scale_exp_distance(target_k, d.k_));
        for (std::size_t j = 0; j < N; ++j)
            detail::set_sum(d.c_[j], d.c_[j], product[j]);
        d.k_ = target_k;
        d.canonicalize_self();
    }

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
    // Even part is one shift of each coefficient by delta/2 bits
    // (ring::shift_left); an odd remainder costs one mul_by_sqrt2.
    // For N < 4 an odd delta raises std::domain_error, before anything is
    // shifted: R_N has no sqrt(2) there, and canonicalize only divides out
    // 2s, so a nonzero value's k keeps its parity. The callers align two
    // nonzero terms (zero takes no part), and if their k differ by an odd
    // amount the sum is x + y*sqrt(2) with x, y in Q(i) both nonzero, which
    // no (c, k) at N < 4 denotes. The check comes before anything is
    // shifted, so the destination is left unchanged.
    // coeffs is d.c_ or a temporary(): N Ints, indexed with a compile-time
    // bound so that a fixed-size loop stays unrolled.
    // For BigInt the temporaries of the odd remainder are borrowed before
    // coeffs is shifted: a thread's first borrow allocates and can throw
    // std::bad_alloc, and fma_into aligns d.c_ in place, which must then be
    // unchanged (DESIGN.md §3.5). For Checked they are arrays on the stack
    // and nothing throws; that path keeps a single shift_left call site,
    // which GCC inlines (with two it did not). For Checked and N >= 8 the
    // sqrt(2) step is the fixed-N kernel ring::mul_by_sqrt2_fixed: GCC did
    // not inline ring::mul_by_sqrt2 into Acn<8> and Acn<16> sums whose k
    // differ by an odd amount (1.3-1.8x more cycles than before #43). At
    // N = 4 it does, and the fixed kernel is not faster there. Both compute
    // the same negations and differences: equal results and overflow flag.
    template <class Coeffs>
    static void apply_sqrt2_power(Coeffs& coeffs, long long delta) {
        if (delta == 0)
            return;
        ACN_ASSERT(delta > 0);
        if constexpr (N < 4) {
            ACN_REQUIRE(delta % 2 == 0, std::domain_error,
                        "acn: sum not representable at N < 4 (scale exponents differ by an odd amount; "
                        "widen to N >= 4)");
            ring::shift_left<Int>(std::span<Int>(coeffs), delta / 2);
        } else if constexpr (std::is_trivially_copyable_v<Int>) {
            ring::shift_left<Int>(std::span<Int>(coeffs), delta / 2);
            if (delta % 2 != 0) {
                auto rotated = temporary<detail::ScratchTag::Sqrt2Rotated>();
                if constexpr (detail::is_checked_int<Int> && N >= 8) {
                    ring::mul_by_sqrt2_fixed<N, Int>(std::span<Int>(rotated), std::span<const Int>(coeffs));
                } else {
                    auto scratch = temporary<detail::ScratchTag::Sqrt2Scratch>();
                    ring::mul_by_sqrt2<Int>(std::span<Int>(rotated), std::span<const Int>(coeffs),
                                             std::span<Int>(scratch));
                }
                for (std::size_t j = 0; j < N; ++j)
                    detail::take_value(coeffs[j], rotated[j]);
            }
        } else {
            if (delta % 2 == 0) {
                ring::shift_left<Int>(std::span<Int>(coeffs), delta / 2);
                return;
            }
            auto rotated = temporary<detail::ScratchTag::Sqrt2Rotated>();
            auto scratch = temporary<detail::ScratchTag::Sqrt2Scratch>();
            ring::shift_left<Int>(std::span<Int>(coeffs), delta / 2);
            ring::mul_by_sqrt2<Int>(std::span<Int>(rotated), std::span<const Int>(coeffs), std::span<Int>(scratch));
            for (std::size_t j = 0; j < N; ++j)
                detail::take_value(coeffs[j], rotated[j]);
        }
    }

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
        ScaleExp target_k = std::max(a.k_, b.k_);
        const long long distance_a = detail::scale_exp_distance(target_k, a.k_);
        const long long distance_b = detail::scale_exp_distance(target_k, b.k_);
        ACN_STAT_INC(scale_alignment_calls);
        ACN_STAT_ADD(scale_alignment_total_distance, distance_a + distance_b);
        auto ca = temporary<detail::ScratchTag::AlignCa>();
        auto cb = temporary<detail::ScratchTag::AlignCb>();
        for (std::size_t j = 0; j < N; ++j) {
            ca[j] = a.c_[j];
            cb[j] = b.c_[j];
        }
        apply_sqrt2_power(ca, distance_a);
        apply_sqrt2_power(cb, distance_b);
        if (subtract)
            ring::sub<Int>(std::span<Int>(d.c_), std::span<const Int>(ca), std::span<const Int>(cb));
        else
            ring::add<Int>(std::span<Int>(d.c_), std::span<const Int>(ca), std::span<const Int>(cb));
        d.k_ = target_k;
        d.canonicalize_self();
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
