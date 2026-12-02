// M5 (#18): every scale-exponent (k) update used plain int arithmetic, so
// a k past ScaleExp's range was UB and in Release wrapped around: a tiny
// value became ~2 or ~inf. Now the operation raises std::overflow_error.
// Built twice: with the default 32-bit ScaleExp and with ACN_SCALE_EXP_64.

#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;
using acn::ScaleExp;

using Acn4 = Acn<4, CheckedI64>;
using Dyn = AcnDyn<CheckedI64>;

namespace {

constexpr ScaleExp kMaxK = std::numeric_limits<ScaleExp>::max();
constexpr ScaleExp kMinK = std::numeric_limits<ScaleExp>::min();

// k passes through a volatile so the Release build cannot fold the checks.
ScaleExp opaque(ScaleExp k) {
    volatile ScaleExp v = k;
    return v;
}

// c / sqrt2^k, canonicalized (as every public value is).
Acn4 make(std::array<i64, 4> c, ScaleExp k) { return Acn4::from_ints(c, opaque(k)); }
Dyn make_dyn(std::array<i64, 4> c, ScaleExp k) { return Dyn::from_ints(4, c, opaque(k)); }

// 1 / sqrt2^k: canonical for every k.
Acn4 unit_at(ScaleExp k) { return make({1, 0, 0, 0}, k); }
Dyn dyn_unit_at(ScaleExp k) { return make_dyn({1, 0, 0, 0}, k); }

}  // namespace

TEST_CASE("multiplication raises std::overflow_error when k_a + k_b leaves ScaleExp", "[scale_exp]") {
    const Acn4 tiny = unit_at(kMaxK);
    const Acn4 huge = unit_at(kMinK);
    REQUIRE_THROWS_AS(tiny * tiny, std::overflow_error);
    REQUIRE_THROWS_AS(huge * huge, std::overflow_error);
    REQUIRE_THROWS_AS(dyn_unit_at(kMaxK) * dyn_unit_at(1), std::overflow_error);

    Acn4 d = Acn4::one();
    REQUIRE_THROWS_AS(mul_into(d, tiny, unit_at(1)), std::overflow_error);
    REQUIRE(d == Acn4::one());  // the destination is untouched

    REQUIRE(unit_at(kMaxK - 1) * unit_at(1) == tiny);
    REQUIRE(tiny * huge == unit_at(-1));
    REQUIRE(dyn_unit_at(kMinK + 1) * dyn_unit_at(-1) == dyn_unit_at(kMinK));
}

TEST_CASE("fma_into raises std::overflow_error when the product's k leaves ScaleExp", "[scale_exp]") {
    const Acn4 tiny = unit_at(kMaxK);
    Acn4 acc = Acn4::one();
    REQUIRE_THROWS_AS(fma_into(acc, tiny, tiny), std::overflow_error);
    REQUIRE(acc == Acn4::one());

    Dyn dyn_acc = Dyn::one(4);
    REQUIRE_THROWS_AS(fma_into(dyn_acc, dyn_unit_at(kMinK), dyn_unit_at(-1)), std::overflow_error);
    REQUIRE(dyn_acc == Dyn::one(4));

    acc = tiny;
    fma_into(acc, unit_at(kMaxK - 1), unit_at(1));  // 1/sqrt2^max + 1/sqrt2^max
    REQUIRE(acc == unit_at(kMaxK - 2));
}

TEST_CASE("norm2 raises std::overflow_error when 2k leaves ScaleExp", "[scale_exp]") {
    REQUIRE_THROWS_AS(unit_at(kMaxK / 2 + 1).norm2(), std::overflow_error);
    REQUIRE_THROWS_AS(unit_at(kMinK / 2 - 1).norm2(), std::overflow_error);
    REQUIRE_THROWS_AS(dyn_unit_at(kMaxK).norm2(), std::overflow_error);
    REQUIRE(unit_at(kMinK / 2).norm2() == unit_at(kMinK));
    REQUIRE(dyn_unit_at(kMaxK / 2).norm2() == dyn_unit_at(kMaxK - 1));
}

TEST_CASE("scale raises std::overflow_error when k - d leaves ScaleExp, but never for zero", "[scale_exp]") {
    REQUIRE_THROWS_AS(Acn4::one().scale(opaque(kMinK)), std::overflow_error);
    REQUIRE_THROWS_AS(unit_at(kMaxK).scale(opaque(-1)), std::overflow_error);
    REQUIRE_THROWS_AS(Dyn::one(4).scale(opaque(kMinK)), std::overflow_error);
    REQUIRE(Acn4::one().scale(opaque(-kMaxK)) == unit_at(kMaxK));
    REQUIRE(unit_at(kMaxK).scale(opaque(1)) == unit_at(kMaxK - 1));
    REQUIRE(Acn4::zero().scale(opaque(kMinK)) == Acn4::zero());
    REQUIRE(Dyn::zero(4).scale(opaque(kMinK)) == Dyn::zero(4));
}

TEST_CASE("canonicalize raises std::overflow_error when reducing k leaves ScaleExp", "[scale_exp]") {
    // 2 / sqrt2^min: the even reduction needs k = min - 2.
    REQUIRE_THROWS_AS(make({2, 0, 0, 0}, kMinK), std::overflow_error);
    REQUIRE_THROWS_AS(make_dyn({2, 0, 0, 0}, kMinK), std::overflow_error);
    // sqrt2 / sqrt2^min (sqrt2 = w - w^3): the sqrt2 step needs k = min - 1.
    REQUIRE_THROWS_AS(make({0, 1, 0, -1}, kMinK), std::overflow_error);
    REQUIRE_THROWS_AS(make_dyn({0, 1, 0, -1}, kMinK), std::overflow_error);
    REQUIRE(make({4, 0, 0, 0}, kMinK + 4) == unit_at(kMinK));
    REQUIRE(make({0, 1, 0, -1}, kMinK + 1) == unit_at(kMinK));
}

TEST_CASE("add and sub keep working at the ends of ScaleExp", "[scale_exp]") {
    REQUIRE(unit_at(kMaxK) + unit_at(kMaxK) == unit_at(kMaxK - 2));
    REQUIRE(unit_at(kMaxK) - unit_at(kMaxK) == Acn4::zero());
    REQUIRE(dyn_unit_at(kMaxK) + dyn_unit_at(kMaxK) == dyn_unit_at(kMaxK - 2));
    // 1/sqrt2^min + 1/sqrt2^min = 2/sqrt2^min = 1/sqrt2^(min - 2): out of range.
    REQUIRE_THROWS_AS(unit_at(kMinK) + unit_at(kMinK), std::overflow_error);
    REQUIRE_THROWS_AS(dyn_unit_at(kMinK) - (-dyn_unit_at(kMinK)), std::overflow_error);
    if constexpr (sizeof(ScaleExp) == 8) {
        // Aligning 1/sqrt2^min to k = max needs 2^64 - 1 sqrt(2) steps, a
        // count no long long holds. (With a 32-bit ScaleExp the count fits
        // and the alignment runs, flagging Checked overflow; that takes far
        // too long for a unit test.)
        REQUIRE_THROWS_AS(unit_at(kMaxK) + unit_at(kMinK), std::overflow_error);
        REQUIRE_THROWS_AS(dyn_unit_at(kMinK) - dyn_unit_at(kMaxK), std::overflow_error);
        Acn4 acc = unit_at(kMaxK);
        REQUIRE_THROWS_AS(fma_into(acc, unit_at(kMinK), Acn4::one()), std::overflow_error);
        REQUIRE(acc == unit_at(kMaxK));
    }
}

// M1 (#14): a zero operand takes no part in the alignment. With a 64-bit
// ScaleExp the distance from k = min to zero's k = 0 does not fit a long
// long, so 0 + x raised std::overflow_error instead of returning x.
TEST_CASE("add, sub and fma_into with a zero operand work at the ends of ScaleExp", "[scale_exp]") {
    REQUIRE(Acn4::zero() + unit_at(kMinK) == unit_at(kMinK));
    REQUIRE(Dyn::zero(4) - dyn_unit_at(kMinK) == -dyn_unit_at(kMinK));
    Acn4 acc = Acn4::zero();
    fma_into(acc, unit_at(kMinK), Acn4::one());
    REQUIRE(acc == unit_at(kMinK));
    acc = unit_at(kMaxK);
    fma_into(acc, Acn4::zero(), unit_at(kMinK));
    REQUIRE(acc == unit_at(kMaxK));
}

TEST_CASE("divide_exact raises std::overflow_error when the quotient's k leaves ScaleExp", "[scale_exp]") {
    const Acn4 sqrt2 = make({1, 0, 0, 0}, -1);  // 1 / sqrt2^-1
    REQUIRE_THROWS_AS(acn::divide_exact(unit_at(kMaxK), sqrt2), std::overflow_error);
    REQUIRE_THROWS_AS(acn::divide_exact(unit_at(kMinK), unit_at(1)), std::overflow_error);
    REQUIRE_THROWS_AS(acn::divide_exact(dyn_unit_at(kMaxK), make_dyn({1, 0, 0, 0}, -1)), std::overflow_error);
    REQUIRE(acn::divide_exact(unit_at(kMaxK - 1), sqrt2) == unit_at(kMaxK));
    // 0 / b is 0 even when -b.k is out of range.
    REQUIRE(acn::divide_exact(Acn4::zero(), unit_at(kMinK)) == Acn4::zero());
    REQUIRE(acn::divide_exact(Dyn::zero(4), dyn_unit_at(kMinK)) == Dyn::zero(4));
}

TEST_CASE("divide_by_unit raises std::overflow_error when the quotient's k leaves ScaleExp", "[scale_exp]") {
    REQUIRE_THROWS_AS(acn::divide_by_unit(unit_at(kMaxK), make({1, 0, 0, 0}, -1)), std::overflow_error);
    REQUIRE_THROWS_AS(acn::divide_by_unit(unit_at(kMinK), unit_at(1)), std::overflow_error);
    REQUIRE(acn::divide_by_unit(unit_at(kMinK + 1), unit_at(1)) == unit_at(kMinK));
    REQUIRE(acn::divide_by_unit(Acn4::zero(), unit_at(kMinK)) == Acn4::zero());
}

// L11 (#37) and M2 (#15): is_integer negated k, which is UB for the minimum
// 64-bit k (Debug aborted), and with a 32-bit k it took 2^30 shift steps
// per coefficient and flagged overflow.
TEST_CASE("is_integer at the ends of ScaleExp", "[scale_exp]") {
    CheckedI64::clear_overflow();
    REQUIRE(unit_at(kMinK).is_integer());  // 2^(-min/2)
    REQUIRE(dyn_unit_at(kMinK).is_integer());
    REQUIRE_FALSE(make({1, 1, 0, 0}, kMinK).is_integer());  // (1 + w) * 2^(-min/2)
    REQUIRE_FALSE(unit_at(kMaxK).is_integer());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// M4 (#17): narrow<2> from N >= 4 can return k + 1 (1 + i widens to
// (omega_8, k = -1)). At the maximum k that does not fit, so the value is
// not in widen's image: nullopt, as for every other M (review of #17; it
// used to raise std::overflow_error, while narrow<1> returned nullopt).
TEST_CASE("narrow<2> is nullopt when k + 1 leaves ScaleExp", "[scale_exp]") {
    using Acn2 = Acn<2, CheckedI64>;
    REQUIRE(make({0, 1, 0, 0}, kMaxK - 1).narrow<2>() == Acn2::from_ints({1, 1}, kMaxK));
    REQUIRE(make({0, 1, 0, 0}, kMinK).narrow<2>() == Acn2::from_ints({1, 1}, kMinK + 1));
    REQUIRE(make_dyn({0, 1, 0, 0}, kMaxK - 1).narrow(2) == Dyn::from_ints(2, std::array<i64, 2>{1, 1}, kMaxK));
    REQUIRE_FALSE(make({0, 1, 0, 0}, kMaxK).narrow<2>().has_value());
    REQUIRE_FALSE(make({0, 1, 0, 0}, kMaxK).narrow<1>().has_value());
    REQUIRE_FALSE(make_dyn({0, 1, 0, 0}, kMaxK).narrow(2).has_value());
    REQUIRE_FALSE(make_dyn({0, 1, 0, 0}, kMaxK).narrow(1).has_value());
}

// L11 (#37): sqrt2_power_interval negated k, which is UB for the minimum
// 64-bit k; Release returned [1, 1] for 1/sqrt2^min = 2^(2^62).
TEST_CASE("to_interval encloses 1/sqrt2^k at the minimum k", "[scale_exp][interval]") {
    const acn::ComplexInterval huge = acn::to_interval(unit_at(kMinK));
    REQUIRE(huge.re.hi == std::numeric_limits<double>::infinity());  // exact value > DBL_MAX
    REQUIRE(huge.re.lo > 1.0);
}

// M7 (#20): to_complex multiplied by pow(1/sqrt2, k), so at the minimum k
// the imaginary part was 0 * inf = NaN. The scale is now applied last, as
// a power of two and at most one multiply by 1/sqrt2.
TEST_CASE("to_complex and to_interval saturate at the ends of ScaleExp", "[scale_exp][interval]") {
    const double inf = std::numeric_limits<double>::infinity();
    REQUIRE(unit_at(kMinK).to_complex() == std::complex<double>(inf, 0.0));
    REQUIRE(dyn_unit_at(kMinK).to_complex() == std::complex<double>(inf, 0.0));
    REQUIRE(unit_at(kMinK + 1).to_complex() == std::complex<double>(inf, 0.0));
    REQUIRE(unit_at(kMaxK).to_complex() == std::complex<double>(0.0, 0.0));
    REQUIRE(dyn_unit_at(kMaxK).to_complex() == std::complex<double>(0.0, 0.0));

    const acn::ComplexInterval huge_odd = acn::to_interval(unit_at(kMinK + 1));
    REQUIRE(huge_odd.re.hi == inf);
    REQUIRE(huge_odd.re.lo > 1.0);
    REQUIRE(huge_odd.im.contains(0.0));
    REQUIRE_FALSE(std::isnan(huge_odd.im.lo));
    REQUIRE_FALSE(std::isnan(huge_odd.im.hi));

    // 1/sqrt2^max is positive but below every double.
    const acn::ComplexInterval tiny = acn::to_interval(dyn_unit_at(kMaxK));
    REQUIRE(tiny.re.lo == 0.0);
    REQUIRE(tiny.re.hi > 0.0);
    REQUIRE(tiny.im.contains(0.0));
}
