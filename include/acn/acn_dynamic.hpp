#pragma once

// AcnDyn<Int>: same semantics as Acn<N, Int> (see acn_static.hpp) but with
// the precision n chosen at construction rather than at compile time.
// n <= kInlineN coefficients live inline in the object (no allocation);
// larger n falls back to a heap array owned by the value.
//
// Values of different precisions mix (DESIGN.md §6): a binary operation
// (+, -, *, the _into forms, divide_exact, divide_by_unit) widens the
// narrower operand to the larger precision, and the result has that
// precision (for fma_into, d's precision counts as well). R_n embeds into
// R_m for n | m (widen()), so this is exact. It is a performance cliff (a
// widened copy, allocated for n > kInlineN), so it runs out of line and
// each widened operand counts in stats::Counters::widen_calls. == and <=>
// compare values across precisions without widening (see compare_widened).
//
// For n < 4, R_n has no sqrt(2): a sum of two nonzero values whose k differ
// by an odd amount, such as 1 + 1/sqrt(2), is computed at n = 4, the
// smallest precision that has sqrt(2). (Acn<N, Int> with N < 4 cannot
// change its precision and raises std::domain_error instead.)
//
// DESIGN.md §11 open question 1 is answered here the way PLAN.md §5.1
// commits to: NumberContext is a thin factory that fixes n for the values
// it creates, so ordinary construction/copy/assignment of AcnDyn itself
// does not need a context. (PLAN.md §5.1/§5.3's full bump-allocator Arena
// for a value's *own* coefficient storage is not implemented: a value with
// n > kInlineN owns a plain new[] array. Internal *scratch* temporaries --
// the scale-aligned copies add/sub/fma need, fma_into's product and
// accumulator copies -- now come from acn/scratch.hpp's thread-local
// reusable slots instead of a fresh std::vector<Int> per call, which is
// the concrete performance property PLAN.md's ScratchBuffer was after.)

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <compare>
#include <complex>
#include <cstddef>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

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

namespace detail {

// A canonical AcnDyn value as ==, <=> and hash_value see it across
// precisions: the canonical form widen() gives it at every precision >= 4,
// up to the stride of its indices. From n = 1 or n >= 4, widen() is a
// strided copy that keeps the canonical form, so that is the value's own
// (c, k). The exception is an n = 2 value (a + b*i)/sqrt2^k with a and b
// odd: 1 + i = sqrt(2) * omega_8 divides it, and widen(4) gives
// (0, (a + b)/2, 0, (b - a)/2)/sqrt2^(k - 1). That form is computed here
// without throwing (k - 1 may not fit ScaleExp, hence i128). The view must
// not outlive c.
template <class Int>
class WidenedView {
public:
    WidenedView(std::span<const Int> c, ScaleExp k) : c_(c), k_(k) {
        if (c.size() == 2 && !c[0].is_even() && !c[1].is_even()) {
            rewritten_ = true;
            n4_[1] = Int::half_sum(c[0], c[1]);
            n4_[3] = Int::half_difference(c[1], c[0]);
        }
    }

    i128 scale_exp() const { return static_cast<i128>(k_) - (rewritten_ ? 1 : 0); }
    std::size_t precision() const { return rewritten_ ? 4 : c_.size(); }
    const Int& operator[](std::size_t j) const { return rewritten_ ? n4_[j] : c_[j]; }

private:
    std::span<const Int> c_;
    ScaleExp k_;
    bool rewritten_ = false;
    std::array<Int, 4> n4_{};
};

}  // namespace detail

/// Runtime-precision element of Z[x]/(x^n+1)[1/sqrt2]; same semantics as
/// Acn<N,Int> with n chosen at construction. n is a power of two in
/// [1, kMaxPrecision]; n <= kInlineN is inline (no allocation). A
/// moved-from value is zero() (zero at precision 1).
template <IntBackend Int = CheckedI64>
class AcnDyn {
public:
    static constexpr u32 kInlineN = 8;
    /// The largest precision n. 2^30 keeps index arithmetic such as 3n in u32.
    static constexpr u32 kMaxPrecision = u32{1} << 30;
    using int_type = Int;

    /// True iff n is a valid precision: a power of two in [1, kMaxPrecision].
    // Only then is Z[x]/(x^n+1) the ring Z[omega]. For any other n it has
    // zero divisors, and a nonzero numerator can denote 0 (1 - x + x^2 at
    // n = 3), so canonical form and == would mean nothing.
    static constexpr bool is_valid_precision(u64 n) { return std::has_single_bit(n) && n <= kMaxPrecision; }

private:
    alignas(Int) unsigned char inline_storage_[sizeof(Int) * kInlineN];
    Int* c_ = nullptr;
    u32 n_ = 0;
    ScaleExp k_ = 0;

    Int* inline_ptr() { return reinterpret_cast<Int*>(inline_storage_); }
    const Int* inline_ptr() const { return reinterpret_cast<const Int*>(inline_storage_); }
    bool is_inline() const { return c_ == inline_ptr(); }

    // The inline buffer is raw bytes, not an array of live Int objects, so
    // (unlike the heap path, where new Int[n]/delete[] manage lifetime)
    // inline elements must be placement-constructed/destroyed explicitly.
    // This matters for non-trivial backends like BigInt: assigning through
    // an Int* that was never constructed invokes operator= on an mpz_t with
    // garbage limb pointers, which segfaults.
    void release() {
        if (!c_)
            return;
        if (is_inline()) {
            for (u32 i = 0; i < n_; ++i)
                c_[i].~Int();
        } else {
            delete[] c_;
        }
        c_ = nullptr;
    }

    // Requires that *this holds no storage. n_ is set only once the
    // storage exists. Int's default constructor (zero) does not throw.
    void allocate_zeroed(u32 n) {
        if (n <= kInlineN) {
            c_ = inline_ptr();
            for (u32 i = 0; i < n; ++i)
                ::new (static_cast<void*>(&c_[i])) Int();
        } else {
            c_ = new Int[n];  // Int's own default constructor already zeros.
        }
        n_ = n;
    }

    // Gives *this zeroed storage for n != n_ coefficients, with k_ = 0;
    // the callers then write the value. Strong guarantee: the new storage
    // is allocated before the old one is released, so if that throws,
    // *this is unchanged.
    void reallocate(u32 n) { *this = AcnDyn(ValidPrecision{}, n); }

    // Moves other's value into *this, which holds no storage, and leaves
    // other as zero() (zero at precision 1, k = 0): a canonical value like
    // any other, whichever storage it had. Heap coefficients are handed
    // over; inline ones are moved one by one, since the buffer is part of
    // the object.
    void take(AcnDyn& other) noexcept {
        if (other.is_inline()) {
            c_ = inline_ptr();
            for (u32 i = 0; i < other.n_; ++i)
                ::new (static_cast<void*>(&c_[i])) Int(std::move(other.c_[i]));
            n_ = other.n_;
            other.release();
        } else {
            c_ = other.c_;
            n_ = other.n_;
            other.c_ = nullptr;
        }
        k_ = other.k_;
        other.allocate_zeroed(1);
        other.k_ = 0;
    }

    std::span<Int> coeff_span() { return std::span<Int>(c_, n_); }
    std::span<const Int> coeff_span() const { return std::span<const Int>(c_, n_); }

    // Borrows no scratch (canonicalize needs none), so it cannot fail to
    // allocate: an operation that resizes its destination and then
    // canonicalizes it keeps the strong guarantee of reallocate.
    void canonicalize_self() { acn::canonicalize<Int>(coeff_span(), k_, {}); }

    // *this = (c, k) canonicalized, at precision c.size(); c is scratch,
    // not *this's storage. c is canonicalized where it is, and only then is
    // *this resized (strong guarantee, see reallocate) and written, so a
    // throw leaves *this unchanged.
    void assign_canonicalized(std::span<Int> c, ScaleExp k) {
        acn::canonicalize<Int>(c, k, {});
        const u32 n = static_cast<u32>(c.size());
        if (n_ != n)
            reallocate(n);
        for (u32 i = 0; i < n; ++i)
            c_[i] = std::move(c[i]);
        k_ = k;
    }

    // std::invalid_argument unless n is a valid precision. Every public way
    // to choose a precision checks it, in every build.
    static void require_valid_precision(u64 n) {
        ACN_REQUIRE(is_valid_precision(n), std::invalid_argument,
                    "acn: AcnDyn precision n must be a power of two in [1, 2^30]");
    }

    // Zero at a precision that is already known to be valid (an operand's),
    // so the operators do not check it again.
    struct ValidPrecision {};
    AcnDyn(ValidPrecision, u32 n) { allocate_zeroed(n); }

public:
    AcnDyn() { allocate_zeroed(1); }

    /// Zero at precision n; std::invalid_argument unless n is a power of
    /// two in [1, kMaxPrecision].
    explicit AcnDyn(u32 n) {
        require_valid_precision(n);
        allocate_zeroed(n);
    }

    // Delegates the allocation, so the destructor frees it if a
    // coefficient copy throws.
    AcnDyn(const AcnDyn& other) : AcnDyn(ValidPrecision{}, other.n_) {
        for (u32 i = 0; i < n_; ++i)
            c_[i] = other.c_[i];
        k_ = other.k_;
    }

    /// Leaves other as zero() (zero at precision 1, k = 0), whether its
    /// coefficients were inline or on the heap.
    AcnDyn(AcnDyn&& other) noexcept { take(other); }

    /// Strong exception guarantee: if the copy throws (std::bad_alloc),
    /// *this is unchanged.
    // At the same precision the coefficients are assigned in place when
    // that cannot throw (Checked). Otherwise the copy is made first and
    // then moved in, which does not throw.
    AcnDyn& operator=(const AcnDyn& other) {
        if (this == &other)
            return *this;
        if constexpr (std::is_nothrow_copy_assignable_v<Int>) {
            if (n_ == other.n_) {
                for (u32 i = 0; i < n_; ++i)
                    c_[i] = other.c_[i];
                k_ = other.k_;
                return *this;
            }
        }
        return *this = AcnDyn(other);
    }

    /// Leaves other as zero(), like the move constructor.
    AcnDyn& operator=(AcnDyn&& other) noexcept {
        if (this == &other)
            return *this;
        release();
        take(other);
        return *this;
    }

    ~AcnDyn() { release(); }

    u32 precision() const { return n_; }
    std::span<const Int> coeffs() const { return coeff_span(); }
    ScaleExp scale_exp() const { return k_; }

    // The factories below take a precision n and throw std::invalid_argument
    // unless it is a power of two in [1, kMaxPrecision].

    // zero() and one() default to precision 1. R_1 lies in every R_n, and a
    // binary operation widens a precision-1 operand to the other operand's
    // precision, so they are the identities for values of every precision.
    // That is what generic code written against AlgebraicComplex
    // (Matrix<AcnDyn>, EchelonBasis<AcnDyn>) needs from T::zero() and
    // T::one().

    /// Additive identity at precision n (default 1, see above).
    static AcnDyn zero(u32 n = 1) { return AcnDyn(n); }

    /// Multiplicative identity at precision n (default 1, see above).
    static AcnDyn one(u32 n = 1) {
        AcnDyn result(n);
        result.c_[0] = Int(1);
        return result;
    }

    /// i = omega^(n/2); std::invalid_argument if n < 2, like Acn<N>::imag's
    /// static_assert.
    static AcnDyn imag(u32 n) {
        ACN_REQUIRE(n >= 2, std::invalid_argument, "acn: imag(n) requires n >= 2");
        AcnDyn result(n);
        result.c_[n / 2] = Int(1);
        return result;
    }

    /// sqrt(2) = omega^(n/4) - omega^(3n/4); std::invalid_argument if n < 4,
    /// like Acn<N>::sqrt2's static_assert.
    static AcnDyn sqrt2(u32 n) {
        ACN_REQUIRE(n >= 4, std::invalid_argument, "acn: sqrt2(n) requires n >= 4");
        AcnDyn result(n);
        result.c_[n / 4] = Int(1);
        result.c_[3 * n / 4] = Int(-1);
        result.canonicalize_self();
        return result;
    }

    /// 1/sqrt(2); std::invalid_argument if n < 4, like sqrt2(n).
    static AcnDyn inv_sqrt2(u32 n) {
        ACN_REQUIRE(n >= 4, std::invalid_argument, "acn: inv_sqrt2(n) requires n >= 4");
        AcnDyn result(n);
        result.c_[0] = Int(1);
        result.k_ = 1;
        return result;
    }

    /// omega^j, j taken mod 2n.
    static AcnDyn omega(u32 n, long long j) {
        AcnDyn basis = one(n);
        AcnDyn result(ValidPrecision{}, n);
        ring::rotate<Int>(result.coeff_span(), basis.coeff_span(), j);
        return result;
    }

    /// Builds sum(coeffs[j]*omega^j) / sqrt2^k from machine-word
    /// coefficients; std::invalid_argument unless there are n of them.
    static AcnDyn from_ints(u32 n, std::span<const i64> coeffs, ScaleExp k) {
        // The count first, so that a mismatch does not allocate n
        // coefficients (or fail to). The constructor then checks n.
        ACN_REQUIRE(coeffs.size() == n, std::invalid_argument, "acn: from_ints(n, coeffs, k) needs n coefficients");
        AcnDyn result(n);
        for (u32 i = 0; i < n; ++i)
            result.c_[i] = Int(coeffs[i]);
        result.k_ = k;
        result.canonicalize_self();
        return result;
    }

    /// Like from_ints(), but takes already-Int-typed coefficients.
    // Like from_ints, but takes already-Int-typed coefficients (needed when
    // Int is BigInt and a coefficient may not fit in i64).
    static AcnDyn from_coeffs(u32 n, std::span<const Int> coeffs, ScaleExp k) {
        // The count first, as in from_ints.
        ACN_REQUIRE(coeffs.size() == n, std::invalid_argument, "acn: from_coeffs(n, coeffs, k) needs n coefficients");
        AcnDyn result(n);
        for (u32 i = 0; i < n; ++i)
            result.c_[i] = coeffs[i];
        result.k_ = k;
        result.canonicalize_self();
        return result;
    }

    // Same as above with n taken from coeffs.size(), for generic code
    // (divide.hpp) that's written once against both Acn<N,Int> and AcnDyn.
    // The size is checked before it is narrowed to u32.
    static AcnDyn from_coeffs(std::span<const Int> coeffs, ScaleExp k) {
        require_valid_precision(coeffs.size());
        return from_coeffs(static_cast<u32>(coeffs.size()), coeffs, k);
    }

    /// True iff this value is exactly zero.
    bool is_zero() const { return all_zero<Int>(coeff_span()); }

    /// True iff this value is exactly one.
    bool is_one() const {
        if (k_ != 0 || !(c_[0] == Int(1)))
            return false;
        for (u32 j = 1; j < n_; ++j)
            if (!c_[j].is_zero())
                return false;
        return true;
    }

    /// True iff this value equals its own conjugate.
    // See Acn<N,Int>::is_real: no allocation, and never flags overflow.
    bool is_real() const { return ring::is_self_conjugate<Int>(coeff_span()); }

    /// True iff this value is a rational integer.
    // See Acn<N,Int>::is_integer for why this is the right test.
    bool is_integer() const { return is_rational() && k_ <= 0; }

    /// True iff this value is a (dyadic) rational number.
    // See Acn<N,Int>::is_rational for the reasoning.
    bool is_rational() const {
        if (is_zero())
            return true;
        if (k_ % 2 != 0)
            return false;
        for (u32 j = 1; j < n_; ++j)
            if (!c_[j].is_zero())
                return false;
        return true;
    }

    /// True iff this value is a unit, i.e. has an inverse (see
    /// divide_by_unit). O(n) if at most one coefficient is nonzero (as for
    /// +-omega^j * sqrt(2)^m), O(n^3) otherwise.
    // See Acn<N,Int>::is_unit for the reasoning.
    bool is_unit() const {
        u32 nonzero = 0;
        for (u32 j = 0; j < n_; ++j)
            if (!c_[j].is_zero())
                ++nonzero;
        if (nonzero <= 1)
            return is_monomial_unit();
        std::vector<Int> cofactor(n_), image(n_), product(n_);
        return ring::is_unit_norm(ring::field_norm<Int>(coeff_span(), cofactor, image, product));
    }

    /// True iff this value is +-omega^j * sqrt(2)^m, the units that
    /// divide_by_unit inverts without arithmetic. O(n).
    // See Acn<N,Int>::is_monomial_unit for the reasoning.
    bool is_monomial_unit() const {
        bool seen_nonzero = false;
        for (u32 j = 0; j < n_; ++j) {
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

    /// Value equality, also across precisions: x == x.widen(m).
    friend bool operator==(const AcnDyn& a, const AcnDyn& b) {
        if (a.n_ != b.n_) [[unlikely]]
            return compare_widened(a, b) == 0;
        if (a.k_ != b.k_)
            return false;
        for (u32 j = 0; j < a.n_; ++j)
            if (!(a.c_[j] == b.c_[j]))
                return false;
        return true;
    }

    /// A total order on values, consistent with == across precisions:
    /// (k, c) compared lexicographically at a common precision >= 4. For
    /// operands at the same precision n != 2 that is (k, c_0, ..., c_{n-1}).
    // A larger common precision only inserts zeros at the same indices of
    // both operands, so the order is the same at every common precision
    // (see compare_widened). At n = 2 the n = 4 form can differ (see
    // detail::WidenedView), so n = 2 compares like mixed precisions.
    friend std::strong_ordering operator<=>(const AcnDyn& a, const AcnDyn& b) {
        if (a.n_ != b.n_ || a.n_ == 2) [[unlikely]]
            return compare_widened(a, b);
        if (auto cmp = a.k_ <=> b.k_; cmp != 0)
            return cmp;
        for (u32 j = 0; j < a.n_; ++j)
            if (auto cmp = a.c_[j] <=> b.c_[j]; cmp != 0)
                return cmp;
        return std::strong_ordering::equal;
    }

    AcnDyn operator-() const {
        AcnDyn result(ValidPrecision{}, n_);
        ring::neg<Int>(result.coeff_span(), coeff_span());
        result.k_ = k_;
        return result;
    }

    /// Complex conjugate.
    AcnDyn conj() const {
        AcnDyn result(ValidPrecision{}, n_);
        ring::conj<Int>(result.coeff_span(), coeff_span());
        result.k_ = k_;
        return result;
    }

    /// Multiplies by omega^j (index/sign work only, exact, no canonicalize).
    AcnDyn mul_omega(long long j) const {
        AcnDyn result(ValidPrecision{}, n_);
        ring::rotate<Int>(result.coeff_span(), coeff_span(), j);
        result.k_ = k_;
        return result;
    }

    /// Multiplies by sqrt(2)^d; d may be negative.
    // See Acn<N,Int>::scale: zero keeps k == 0 for every d.
    AcnDyn scale(ScaleExp d) const {
        AcnDyn result = *this;
        if (!is_zero())
            result.k_ = detail::scale_exp_sub(k_, d);
        result.canonicalize_self();
        return result;
    }

    // The result has the larger of the two precisions (see the file
    // comment); the _into forms resize it when other's is the larger.
    AcnDyn operator+(const AcnDyn& other) const {
        AcnDyn result(ValidPrecision{}, n_);
        add_into(result, *this, other);
        return result;
    }

    AcnDyn operator-(const AcnDyn& other) const {
        AcnDyn result(ValidPrecision{}, n_);
        sub_into(result, *this, other);
        return result;
    }

    AcnDyn operator*(const AcnDyn& other) const {
        AcnDyn result(ValidPrecision{}, n_);
        mul_into(result, *this, other);
        return result;
    }

    AcnDyn& operator+=(const AcnDyn& other) { return *this = *this + other; }
    AcnDyn& operator-=(const AcnDyn& other) { return *this = *this - other; }
    AcnDyn& operator*=(const AcnDyn& other) { return *this = *this * other; }

    /// this * conj(this); fixed by conjugation (real-valued).
    AcnDyn norm2() const {
        AcnDyn result(ValidPrecision{}, n_);
        auto scratch = detail::scratch_span<Int, detail::ScratchTag::Norm2>(n_);
        ring::norm2<Int>(result.coeff_span(), coeff_span(), scratch);
        result.k_ = detail::scale_exp_add(k_, k_);
        result.canonicalize_self();
        return result;
    }

    /// Heuristic (rounded) double-precision approximation; not sound --
    /// use to_interval() for soundness-critical comparisons.
    std::complex<double> to_complex() const { return detail::approximate(coeff_span(), k_); }

    // The _into forms below are allocation-free for operands of one
    // precision n <= kInlineN. For add_into, sub_into and mul_into d is a
    // pure output and takes the result's precision; fma_into's d is an
    // accumulator and is widened if a or b has a larger precision.

    /// d = a + b, allocation-free (n <= kInlineN). Performance API.
    friend void add_into(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        ACN_STAT_INC(add_count);
        align_and_combine(d, a, b, /*subtract=*/false);
    }

    /// d = a - b, allocation-free (n <= kInlineN).
    friend void sub_into(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        ACN_STAT_INC(sub_count);
        align_and_combine(d, a, b, /*subtract=*/true);
    }

    /// d = a * b, allocation-free (n <= kInlineN); safe if d aliases a or b.
    friend void mul_into(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        ACN_STAT_INC(mul_count);
        if (a.n_ == b.n_) [[likely]]
            mul_same_precision(d, a, b);
        else
            mul_at(d, a, b, std::max(a.n_, b.n_));
    }

    /// d += a*b, single canonicalize, allocation-free (n <= kInlineN);
    /// safe if d aliases a or b.
    friend void fma_into(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        ACN_STAT_INC(fma_count);
        if (d.n_ == a.n_ && b.n_ == a.n_ && (a.n_ >= 4 || !fma_needs_sqrt2(d, a, b))) [[likely]]
            fma_same_precision(d, a, b);
        else
            fma_at(d, a, b, fma_precision(d, a, b));
    }

    /// Ring embedding R_n -> R_target_n (n | target_n); a ring homomorphism.
    /// std::invalid_argument unless target_n is a valid precision >= n.
    // See Acn<N,Int>::widen/narrow. Both are powers of two, so n_ divides
    // target_n. Coefficient j moves to index j * target_n/n_. From n_ = 1
    // or n_ >= 4 that keeps a canonical numerator canonical (sqrt(2) | u
    // is a parity test on the pairs (c_j, c_{j+n/2}), which the stride
    // maps to pairs of the same kind), so only a widening from n_ < 4
    // canonicalizes: from n_ = 2 to target_n >= 4, 1 + i may divide u.
    AcnDyn widen(u32 target_n) const {
        ACN_REQUIRE(is_valid_precision(target_n) && target_n >= n_, std::invalid_argument,
                    "acn: widen(m) requires a power of two m with n <= m <= 2^30");
        ACN_STAT_INC(widen_calls);
        AcnDyn result(ValidPrecision{}, target_n);
        const u32 stride = target_n / n_;
        for (u32 j = 0; j < n_; ++j)
            result.c_[j * stride] = c_[j];
        result.k_ = k_;
        if (n_ < 4)
            result.canonicalize_self();
        return result;
    }

    /// Inverse of widen(): the value at precision target_n, or nullopt if it
    /// is not in widen's image (not representable at target_n).
    /// std::invalid_argument unless target_n is a power of two <= n.
    // target_n then divides n_. A value in the image has every coefficient
    // outside the sublattice (index not a multiple of n_/target_n) zero,
    // except from n_ >= 4 to target_n = 2 (see
    // Acn<N,Int>::narrow_off_sublattice).
    std::optional<AcnDyn> narrow(u32 target_n) const {
        ACN_REQUIRE(std::has_single_bit(target_n) && target_n <= n_, std::invalid_argument,
                    "acn: narrow(m) requires a power of two m <= n");
        ACN_STAT_INC(narrow_calls);
        u32 stride = n_ / target_n;
        for (u32 j = 0; j < n_; ++j)
            if (j % stride != 0 && !c_[j].is_zero())
                return narrow_off_sublattice(target_n);
        // Built in place: no temporary array, and no allocation for
        // target_n <= kInlineN.
        AcnDyn result(ValidPrecision{}, target_n);
        for (u32 j = 0; j < target_n; ++j)
            result.c_[j] = c_[j * stride];
        result.k_ = k_;
        result.canonicalize_self();
        return result;
    }

private:
    // See Acn<N,Int>::narrow_off_sublattice: only a value narrowed from
    // n_ >= 4 to 2 can be in widen's image with its numerator off the
    // sublattice, as v / sqrt(2) for v = (a - b, a + b) in Z[i], where a
    // and b are its coefficients at indices n_/4 and 3n_/4. nullopt at the
    // maximum k, where k + 1 does not fit.
    std::optional<AcnDyn> narrow_off_sublattice(u32 target_n) const {
        if (target_n != 2 || n_ < 4)
            return std::nullopt;
        const u32 q = n_ / 4;
        for (u32 j = 0; j < n_; ++j)
            if (j != q && j != 3 * q && !c_[j].is_zero())
                return std::nullopt;
        ScaleExp k;
        if (__builtin_add_overflow(k_, 1, &k))
            return std::nullopt;
        const std::array<Int, 2> v{c_[q] - c_[3 * q], c_[q] + c_[3 * q]};
        return AcnDyn::from_coeffs(2, std::span<const Int>(v), k);
    }

    // Multiplies coefficients by sqrt(2)^delta, delta >= 0, staying in R_n.
    // `coeffs` is mutated in place (via the Sqrt2Rotated/Sqrt2Scratch
    // scratch slots) rather than reassigned wholesale, since it's now a
    // span borrowed from some other scratch slot rather than an owned
    // std::vector.
    static void apply_sqrt2_power(std::span<Int> coeffs, long long delta) {
        if (delta == 0)
            return;
        ACN_ASSERT(delta > 0);
        std::size_t n = coeffs.size();
        long long even_steps = delta / 2;
        if (even_steps > 0) {
            for (auto& value : coeffs)
                for (long long i = 0; i < even_steps; ++i)
                    value = value.shift_left(1);
        }
        if (delta % 2 != 0) {
            ACN_ASSERT(n >= 4);  // see sum_needs_sqrt2
            auto rotated = detail::scratch_span<Int, detail::ScratchTag::Sqrt2Rotated>(n);
            auto scratch = detail::scratch_span<Int, detail::ScratchTag::Sqrt2Scratch>(n);
            ring::mul_by_sqrt2<Int>(rotated, std::span<const Int>(coeffs), scratch);
            for (std::size_t j = 0; j < n; ++j)
                coeffs[j] = rotated[j];
        }
    }

    // Whether a + b needs sqrt(2), given precisions below 4. There a
    // nonzero value's k keeps its parity: canonicalize only divides out 2s,
    // and widening from n = 1 to 2 copies k. A sum of nonzero terms whose
    // k differ by an odd amount is x + y*sqrt(2) with x, y in Q(i) both
    // nonzero, which no (c, k) at n < 4 denotes (see
    // Acn<N,Int>::apply_sqrt2_power), so add, sub and fma_into compute it
    // at n = 4 (sum_precision, fma_precision).
    static bool sum_needs_sqrt2(const AcnDyn& a, const AcnDyn& b) {
        return ((a.k_ ^ b.k_) & 1) != 0 && !a.is_zero() && !b.is_zero();
    }

    // The same for d + a*b: the product's k is a.k + b.k, and a product of
    // nonzero values is nonzero.
    static bool fma_needs_sqrt2(const AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        return ((d.k_ ^ a.k_ ^ b.k_) & 1) != 0 && !d.is_zero() && !a.is_zero() && !b.is_zero();
    }

    // The precision a + b and d + a*b are computed at: the largest operand
    // precision, or 4 if that is below 4 and the sum needs sqrt(2).
    static u32 sum_precision(const AcnDyn& a, const AcnDyn& b) {
        const u32 n = std::max(a.n_, b.n_);
        return n < 4 && sum_needs_sqrt2(a, b) ? 4 : n;
    }

    static u32 fma_precision(const AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        const u32 n = std::max(d.n_, std::max(a.n_, b.n_));
        return n < 4 && fma_needs_sqrt2(d, a, b) ? 4 : n;
    }

    // d = src, or d = -src: the result of an add/sub with a zero operand.
    // Like the full path, it reuses d's storage when the precision already
    // matches. Safe if d aliases src.
    static void assign_operand(AcnDyn& d, const AcnDyn& src, bool negate) {
        if (d.n_ != src.n_)
            d.reallocate(src.n_);
        if (negate) {
            for (u32 i = 0; i < d.n_; ++i)
                d.c_[i] = -src.c_[i];
        } else if (&d != &src) {
            for (u32 i = 0; i < d.n_; ++i)
                d.c_[i] = src.c_[i];
        }
        d.k_ = src.k_;
    }

    // add_into/sub_into, dispatching on the precisions: the
    // same-precision body below, or the out-of-line widening path. Neither
    // calls back into this, so the hot path inlines as before.
    static void align_and_combine(AcnDyn& d, const AcnDyn& a, const AcnDyn& b, bool subtract) {
        if (a.n_ == b.n_ && (a.n_ >= 4 || !sum_needs_sqrt2(a, b))) [[likely]]
            combine_same_precision(d, a, b, subtract);
        else
            combine_at(d, a, b, subtract, sum_precision(a, b));
    }

    // x at precision n >= x.n_: x itself, or x widened into storage.
    static const AcnDyn& at_precision(const AcnDyn& x, u32 n, std::optional<AcnDyn>& storage) {
        if (x.n_ == n)
            return x;
        return storage.emplace(x.widen(n));
    }

    // add/sub, mul_into and fma_into at precision n, for operands of
    // different precisions (n is the largest of them), or for a sum below
    // n = 4 that needs sqrt(2) (n = 4): each operand below n is widened
    // first. The widened operands are copies, so d may alias a or b as
    // usual. fma_into's accumulator d is widened into a copy that replaces
    // d when the sum is done.
    ACN_COLD static void combine_at(AcnDyn& d, const AcnDyn& a, const AcnDyn& b, bool subtract, u32 n) {
        std::optional<AcnDyn> wide_a, wide_b;
        combine_same_precision(d, at_precision(a, n, wide_a), at_precision(b, n, wide_b), subtract);
    }

    // A zero factor makes the product zero at precision n; the other
    // factor is not widened then, as widening can raise
    // std::overflow_error (see widen) for a value whose product with zero
    // is still zero.
    ACN_COLD static void mul_at(AcnDyn& d, const AcnDyn& a, const AcnDyn& b, u32 n) {
        if (a.is_zero() || b.is_zero()) {
            if (d.n_ != n) {
                d.reallocate(n);  // zero, k = 0
            } else {
                for (u32 i = 0; i < n; ++i)
                    d.c_[i] = Int();
                d.k_ = 0;
            }
            return;
        }
        std::optional<AcnDyn> wide_a, wide_b;
        mul_same_precision(d, at_precision(a, n, wide_a), at_precision(b, n, wide_b));
    }

    ACN_COLD static void fma_at(AcnDyn& d, const AcnDyn& a, const AcnDyn& b, u32 n) {
        if (a.is_zero() || b.is_zero()) {
            // d + 0 is d at precision n; a and b are not widened (see
            // mul_at).
            if (d.n_ != n)
                d = d.widen(n);
            return;
        }
        std::optional<AcnDyn> wide_a, wide_b;
        const AcnDyn& a_at_n = at_precision(a, n, wide_a);
        const AcnDyn& b_at_n = at_precision(b, n, wide_b);
        if (d.n_ == n) {
            fma_same_precision(d, a_at_n, b_at_n);
            return;
        }
        // d is widened into a copy, which is moved in once the sum is
        // done, so a throw leaves d unchanged. a_at_n and b_at_n are not d
        // here: an operand that aliases d has d's precision < n, so it was
        // widened into a copy too.
        AcnDyn wide_d = d.widen(n);
        fma_same_precision(wide_d, a_at_n, b_at_n);
        d = std::move(wide_d);
    }

    // == and <=> on operands of different precisions, and <=> at n = 2:
    // (k, c) compared lexicographically at the larger precision n of the
    // two detail::WidenedView forms, where coefficient j of a form at
    // precision p sits at index j * n/p. Does not allocate for Checked
    // and never throws.
    ACN_COLD static std::strong_ordering compare_widened(const AcnDyn& a, const AcnDyn& b) {
        const detail::WidenedView<Int> x(a.coeff_span(), a.k_);
        const detail::WidenedView<Int> y(b.coeff_span(), b.k_);
        if (auto cmp = x.scale_exp() <=> y.scale_exp(); cmp != 0)
            return cmp;
        const std::size_t n = std::max(x.precision(), y.precision());
        const std::size_t stride_x = n / x.precision();
        const std::size_t stride_y = n / y.precision();
        const Int zero{};
        for (std::size_t i = 0; i < n; ++i) {
            const Int& cx = i % stride_x == 0 ? x[i / stride_x] : zero;
            const Int& cy = i % stride_y == 0 ? y[i / stride_y] : zero;
            if (auto cmp = cx <=> cy; cmp != 0)
                return cmp;
        }
        return std::strong_ordering::equal;
    }

    // The bodies of add/sub, mul_into and fma_into for operands of one
    // precision. Each is inlined into its dispatcher (the hot path) and into
    // the widening path.

    // NearMinCheck = false: the result is known not to be near the
    // minimum k (the near_min forms below), which keeps them from calling
    // back into each other.
    template <bool NearMinCheck = true>
    ACN_INLINE static void combine_same_precision(AcnDyn& d, const AcnDyn& a, const AcnDyn& b, bool subtract) {
        // See Acn<N,Int>::align_and_combine: zero takes no part in the
        // alignment.
        if (b.is_zero()) {
            assign_operand(d, a, /*negate=*/false);
            return;
        }
        if (a.is_zero()) {
            assign_operand(d, b, /*negate=*/subtract);
            return;
        }
        u32 n = a.n_;
        auto ca = detail::scratch_span<Int, detail::ScratchTag::AlignCa>(n);
        auto cb = detail::scratch_span<Int, detail::ScratchTag::AlignCb>(n);
        for (u32 i = 0; i < n; ++i) {
            ca[i] = a.c_[i];
            cb[i] = b.c_[i];
        }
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
            if (d.n_ != n)
                d.reallocate(n);
            if (subtract)
                ring::sub<Int>(d.coeff_span(), std::span<const Int>(ca), std::span<const Int>(cb));
            else
                ring::add<Int>(d.coeff_span(), std::span<const Int>(ca), std::span<const Int>(cb));
            d.k_ = target_k;
            d.canonicalize_self();
        } else {
            // out[j] depends on ca[j] and cb[j] only, so out may be ca.
            if (subtract)
                ring::sub<Int>(ca, std::span<const Int>(ca), std::span<const Int>(cb));
            else
                ring::add<Int>(ca, std::span<const Int>(ca), std::span<const Int>(cb));
            d.assign_canonicalized(ca, target_k);
        }
    }

    template <bool NearMinCheck = true>
    ACN_INLINE static void mul_same_precision(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        const ScaleExp k = detail::scale_exp_add(a.k_, b.k_);  // before d is written
        const u32 n = a.n_;
        if constexpr (!kBounded) {
            auto product = detail::scratch_span<Int, detail::ScratchTag::MulProduct>(n);
            ring::mul<Int>(product, a.coeff_span(), b.coeff_span());
            d.assign_canonicalized(product, k);
            return;
        } else if (NearMinCheck && !detail::canonicalize_cannot_throw<Int>(k)) [[unlikely]] {
            mul_near_min(d, a, b);
            return;
        }
        if (&d == &a || &d == &b) {
            // ring::mul clears its output before it reads the inputs, so
            // an aliased product goes through scratch. a and b are not read
            // after it.
            auto product = detail::scratch_span<Int, detail::ScratchTag::MulProduct>(n);
            ring::mul<Int>(product, a.coeff_span(), b.coeff_span());
            if (d.n_ != n)
                d.reallocate(n);
            for (u32 i = 0; i < n; ++i)
                d.c_[i] = product[i];
        } else {
            if (d.n_ != n)
                d.reallocate(n);
            ring::mul<Int>(d.coeff_span(), a.coeff_span(), b.coeff_span());
        }
        d.k_ = k;
        d.canonicalize_self();
    }

    // See Acn<N,Int>::fma_into: one canonicalize instead of mul_into's-
    // then-add_into's-two, by combining the convolution and the
    // scale-alignment before ever calling canonicalize_self. Safe even
    // when d aliases a or b (only read, via `product`/`dc`, before d's
    // storage is written).
    template <bool NearMinCheck = true>
    ACN_INLINE static void fma_same_precision(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        // As in Acn<N,Int>::fma_into, a zero term or a zero accumulator
        // takes no part in the scale alignment.
        if (a.is_zero() || b.is_zero())
            return;  // d + 0 == d
        u32 n = a.n_;
        ScaleExp product_k = detail::scale_exp_add(a.k_, b.k_);  // before d is written
        // The sum's raw k is the product's if d is zero, and otherwise the
        // larger of d's and the product's.
        if constexpr (kBounded && NearMinCheck) {
            if (!detail::canonicalize_cannot_throw<Int>(product_k) &&
                (d.is_zero() || !detail::canonicalize_cannot_throw<Int>(d.k_))) [[unlikely]] {
                fma_near_min(d, a, b);
                return;
            }
        }
        if (d.is_zero()) {
            // 0 + a*b == a*b, computed into d as mul_into does. d is zero
            // and a, b are not, so d aliases neither.
            if constexpr (kBounded) {
                ring::mul<Int>(d.coeff_span(), a.coeff_span(), b.coeff_span());
                d.k_ = product_k;
                d.canonicalize_self();
            } else {
                auto product = detail::scratch_span<Int, detail::ScratchTag::FmaProduct>(n);
                ring::mul<Int>(product, a.coeff_span(), b.coeff_span());
                d.assign_canonicalized(product, product_k);
            }
            return;
        }
        auto product = detail::scratch_span<Int, detail::ScratchTag::FmaProduct>(n);
        ring::mul<Int>(product, a.coeff_span(), b.coeff_span());

        auto dc = detail::scratch_span<Int, detail::ScratchTag::FmaAccumulator>(n);
        for (u32 i = 0; i < n; ++i)
            dc[i] = d.c_[i];
        ScaleExp target_k = std::max(d.k_, product_k);
        const long long distance_d = detail::scale_exp_distance(target_k, d.k_);
        const long long distance_product = detail::scale_exp_distance(target_k, product_k);
        apply_sqrt2_power(dc, distance_d);
        apply_sqrt2_power(product, distance_product);

        if constexpr (kBounded) {
            ring::add<Int>(d.coeff_span(), std::span<const Int>(dc), std::span<const Int>(product));
            d.k_ = target_k;
            d.canonicalize_self();
        } else {
            // out[j] depends on dc[j] and product[j] only, so out may be dc.
            ring::add<Int>(dc, std::span<const Int>(dc), std::span<const Int>(product));
            d.assign_canonicalized(dc, target_k);
        }
    }

    // See Acn<N,Int>::kBounded and its near_min forms of the _into forms;
    // these work on operands of one precision.
    static constexpr bool kBounded = detail::kMaxCanonicalReduction<Int> != 0;
    static constexpr ScaleExp kLift = static_cast<ScaleExp>(detail::kMaxCanonicalReduction<Int>);

    // *this with k + by; zero stays zero (k = 0). std::overflow_error if
    // k + by leaves ScaleExp.
    AcnDyn with_k_raised(ScaleExp by) const {
        AcnDyn result = *this;
        if (!is_zero())
            result.k_ = detail::scale_exp_add(k_, by);
        return result;
    }

    ACN_COLD ACN_FLATTEN static void combine_near_min(AcnDyn& d, const AcnDyn& a, const AcnDyn& b, bool subtract) {
        AcnDyn result(ValidPrecision{}, a.n_);
        combine_same_precision<false>(result, a.with_k_raised(kLift), b.with_k_raised(kLift), subtract);
        d = result.with_k_raised(-kLift);
    }

    ACN_COLD ACN_FLATTEN static void mul_near_min(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        AcnDyn result(ValidPrecision{}, a.n_);
        mul_same_precision<false>(result, a.with_k_raised(kLift), b.with_k_raised(kLift));
        d = result.with_k_raised(-2 * kLift);
    }

    ACN_COLD ACN_FLATTEN static void fma_near_min(AcnDyn& d, const AcnDyn& a, const AcnDyn& b) {
        AcnDyn result = d.with_k_raised(2 * kLift);
        fma_same_precision<false>(result, a.with_k_raised(kLift), b.with_k_raised(kLift));
        d = result.with_k_raised(-2 * kLift);
    }
};

/// Hashes a's value: equal values hash equally whatever their precision
/// (like ==); a must already be canonical. Declared with the class, like
/// hash_value(const Acn&); hash.hpp adds std::hash.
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

/// Thin factory fixing the precision n for the AcnDyn<Int> values it
/// creates. Not arena-backed: each AcnDyn owns its own storage.
// A thin factory that fixes n for the values it creates. PLAN.md §5.1
// commits to context-owned precision as the primary model; the bump
// allocator / arena it also describes is not implemented (each AcnDyn
// owns its own storage).
template <IntBackend Int = CheckedI64>
class NumberContext {
    u32 n_;

public:
    /// std::invalid_argument unless n is a power of two in
    /// [1, AcnDyn<Int>::kMaxPrecision].
    explicit NumberContext(u32 n) : n_(n) {
        ACN_REQUIRE(AcnDyn<Int>::is_valid_precision(n), std::invalid_argument,
                    "acn: NumberContext precision n must be a power of two in [1, 2^30]");
    }

    u32 precision() const { return n_; }

    AcnDyn<Int> zero() const { return AcnDyn<Int>::zero(n_); }
    AcnDyn<Int> one() const { return AcnDyn<Int>::one(n_); }
    // imag, sqrt2 and inv_sqrt2 throw like AcnDyn's for a too small n.
    AcnDyn<Int> imag() const { return AcnDyn<Int>::imag(n_); }
    AcnDyn<Int> sqrt2() const { return AcnDyn<Int>::sqrt2(n_); }
    AcnDyn<Int> inv_sqrt2() const { return AcnDyn<Int>::inv_sqrt2(n_); }
    AcnDyn<Int> from_ints(std::span<const i64> coeffs, ScaleExp k) const {
        return AcnDyn<Int>::from_ints(n_, coeffs, k);
    }
};

}  // namespace acn
