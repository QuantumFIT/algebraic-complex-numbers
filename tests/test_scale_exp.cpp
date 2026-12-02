// M5 (#18): every scale-exponent (k) update used plain int arithmetic, so
// a k past ScaleExp's range was UB and in Release wrapped around: a tiny
// value became ~2 or ~inf. Now the operation raises std::overflow_error.
// Built twice: with the default 32-bit ScaleExp and with ACN_SCALE_EXP_64.

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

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

// The decimal text of k + delta, which need not fit in ScaleExp (or i64).
std::string k_text(ScaleExp k, int delta) {
    const acn::i128 value = static_cast<acn::i128>(k) + delta;
    acn::u128 magnitude = value < 0 ? acn::u128(0) - static_cast<acn::u128>(value) : static_cast<acn::u128>(value);
    std::string digits;
    do {
        digits.insert(digits.begin(), static_cast<char>('0' + static_cast<int>(magnitude % 10)));
        magnitude /= 10;
    } while (magnitude != 0);
    return value < 0 ? "-" + digits : digits;
}

// The text form of (c, k + delta), not necessarily canonical.
std::string text_form(const std::array<i64, 4>& c, ScaleExp k, int delta) {
    std::string text = "(";
    for (std::size_t j = 0; j < 4; ++j)
        text += (j ? ", " : "") + std::to_string(c[j]);
    return text + ")/sqrt2^" + k_text(k, delta);
}

// The binary form of (c, k), written out here so that it can encode a
// (c, k) that is not canonical: varint(4), zigzag-varint(k), then each
// coefficient's decimal text after its varint length.
std::vector<std::uint8_t> binary_form(const std::array<i64, 4>& c, i64 k) {
    std::vector<std::uint8_t> out;
    auto varint = [&out](std::uint64_t v) {
        for (; v >= 0x80; v >>= 7)
            out.push_back(static_cast<std::uint8_t>(v | 0x80));
        out.push_back(static_cast<std::uint8_t>(v));
    };
    varint(4);
    varint((static_cast<std::uint64_t>(k) << 1) ^ static_cast<std::uint64_t>(k >> 63));
    for (i64 x : c) {
        const std::string digits = std::to_string(x);
        varint(digits.size());
        out.insert(out.end(), digits.begin(), digits.end());
    }
    return out;
}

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

// Review of #18: divide_exact range-checked the quotient's k before
// canonicalizing, which lowers it by up to 2e (2^e the power of two in
// N(b)), so a representable quotient near the maximum k raised.
TEST_CASE("divide_exact range-checks the quotient's canonical k, not the raw one", "[scale_exp]") {
    const Acn4 b = make({1, 1, 0, 0}, 0);  // 1 + omega, N(b) == 2
    for (const ScaleExp k : {kMaxK, kMaxK - 1, kMaxK - 2}) {
        INFO(k);
        const Acn4 expected = unit_at(k);
        const Acn4 x = b * expected;  // (1 + omega) / sqrt2^k
        REQUIRE(x.scale_exp() == k);
        REQUIRE(acn::divide_exact(x, b) == expected);
        const Dyn dyn_b = make_dyn({1, 1, 0, 0}, 0);
        REQUIRE(acn::divide_exact(dyn_b * dyn_unit_at(k), dyn_b) == dyn_unit_at(k));
    }
    using Acn2 = Acn<2, CheckedI64>;
    const Acn2 one_plus_i = Acn2::from_ints({1, 1}, opaque(0));
    const Acn2 at_max = Acn2::from_ints({1, 1}, opaque(kMaxK));
    REQUIRE(acn::divide_exact(at_max, one_plus_i) == Acn2::from_ints({1, 0}, opaque(kMaxK)));
    // A quotient whose canonical k is out of range still raises.
    // (1 + omega) * unit / sqrt2^(max + 1)
    REQUIRE_THROWS_AS(acn::divide_exact(unit_at(kMaxK), b), std::overflow_error);
}

// Review of #28: 0 / u for a unit u that is not a monomial went through the
// norm and computed -u.k + 2e, which raised near the minimum k.
TEST_CASE("divide_by_unit of zero by a non-monomial unit at the minimum k is zero", "[scale_exp]") {
    const Acn4 u = make({1, 1, 0, -1}, kMinK);  // (1 + sqrt2) / sqrt2^kmin
    REQUIRE(u.is_unit());
    REQUIRE_FALSE(u.is_monomial_unit());
    REQUIRE(acn::divide_by_unit(Acn4::zero(), u) == Acn4::zero());
    const Dyn dyn_u = make_dyn({1, 1, 0, -1}, kMinK);
    REQUIRE(acn::divide_by_unit(Dyn::zero(4), dyn_u) == Dyn::zero(4));
    REQUIRE_THROWS_AS(acn::divide_by_unit(unit_at(1), u), std::overflow_error);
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

// H4 (#11): the decoders truncated a k outside ScaleExp, and an encoding
// whose own k is in range raised std::overflow_error when canonicalizing
// took k below the minimum, e.g. (2, 0, 0, 0)/sqrt2^min. Both are nullopt.
TEST_CASE("the decoders reject a k outside ScaleExp as given or after canonicalizing", "[scale_exp][format]") {
    const std::array<i64, 4> unit{1, 0, 0, 0};
    REQUIRE(acn::parse<4, CheckedI64>(text_form(unit, kMaxK, 0)) == unit_at(kMaxK));
    REQUIRE(acn::parse_dyn<CheckedI64>(text_form(unit, kMinK, 0)) == dyn_unit_at(kMinK));
    REQUIRE(acn::deserialize<4, CheckedI64>(acn::serialize(unit_at(kMinK))) == unit_at(kMinK));
    REQUIRE(acn::deserialize_dyn<CheckedI64>(acn::serialize_dyn(dyn_unit_at(kMaxK))) == dyn_unit_at(kMaxK));
    for (const auto& [k, delta] : {std::pair{kMaxK, 1}, std::pair{kMinK, -1}, std::pair{kMaxK, 1000}}) {
        INFO("k = " << k_text(k, delta));
        REQUIRE_FALSE(acn::parse<4, CheckedI64>(text_form(unit, k, delta)).has_value());
        REQUIRE_FALSE(acn::parse_dyn<CheckedI64>(text_form(unit, k, delta)).has_value());
        if constexpr (sizeof(ScaleExp) < sizeof(i64)) {  // a zigzag varint holds any i64
            REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(binary_form(unit, i64{k} + delta)).has_value());
            REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(binary_form(unit, i64{k} + delta)).has_value());
        }
    }

    // c / sqrt2^(min + delta), canonicalized: 2 = sqrt2^2 lowers k by 2,
    // sqrt2 = w - w^3 by 1, 2 sqrt2 by 3; sqrt2 divides c iff c0 = c2 and
    // c1 = c3 (mod 2).
    const struct {
        std::array<i64, 4> c;
        int delta;
        bool fits;
    } cases[] = {
        {{2, 0, 0, 0}, 0, false},  {{2, 0, 0, 0}, 1, false},   {{2, 0, 0, 0}, 2, true},
        {{0, 1, 0, -1}, 0, false}, {{0, 1, 0, -1}, 1, true},   {{4, 0, 0, 0}, 3, false},
        {{4, 0, 0, 0}, 4, true},   {{0, 2, 0, -2}, 2, false},  {{0, 2, 0, -2}, 3, true},
        {{6, -2, 4, 8}, 1, false}, {{6, -2, 4, 8}, 2, true},   {{-3, 5, 7, 1}, 0, false},
        {{-3, 5, 7, 1}, 1, true},  {{-3, 5, 7, 2}, 0, true},   {{1, 0, 0, 0}, 0, true},
        {{1, 1, 0, 0}, 0, true},   {{0, 0, 0, 0}, 0, true},
    };
    for (const auto& c : cases) {
        INFO("(" << c.c[0] << ", " << c.c[1] << ", " << c.c[2] << ", " << c.c[3] << ")/sqrt2^(min + " << c.delta << ")");
        const std::string text = text_form(c.c, kMinK, c.delta);
        const std::vector<std::uint8_t> bytes = binary_form(c.c, i64{kMinK} + c.delta);
        std::optional<Acn4> parsed, deserialized;
        std::optional<Dyn> parsed_dyn, deserialized_dyn;
        REQUIRE_NOTHROW(parsed = acn::parse<4, CheckedI64>(text));
        REQUIRE_NOTHROW(parsed_dyn = acn::parse_dyn<CheckedI64>(text));
        REQUIRE_NOTHROW(deserialized = acn::deserialize<4, CheckedI64>(bytes));
        REQUIRE_NOTHROW(deserialized_dyn = acn::deserialize_dyn<CheckedI64>(bytes));
        REQUIRE(parsed.has_value() == c.fits);
        REQUIRE(parsed_dyn.has_value() == c.fits);
        REQUIRE(deserialized.has_value() == c.fits);
        REQUIRE(deserialized_dyn.has_value() == c.fits);
        if (c.fits) {
            const Acn4 expected = make(c.c, kMinK + c.delta);
            REQUIRE(*parsed == expected);
            REQUIRE(*deserialized == expected);
            REQUIRE(*parsed_dyn == make_dyn(c.c, kMinK + c.delta));
            REQUIRE(*deserialized_dyn == make_dyn(c.c, kMinK + c.delta));
        }
    }

#if defined(ACN_WITH_GMP)
    // A BigInt coefficient can share far more trailing zeros: 2^100 lowers
    // k by 200, and 2^100 * sqrt2 by 201.
    using Big4 = Acn<4, acn::BigInt>;
    const std::string p100 = acn::BigInt(1).shift_left(100).to_string();
    auto big_text = [&](const std::string& coeffs, int delta) { return "(" + coeffs + ")/sqrt2^" + k_text(kMinK, delta); };
    const Big4 big_unit = Big4::from_ints({1, 0, 0, 0}, opaque(kMinK));
    REQUIRE(acn::parse<4, acn::BigInt>(big_text(p100 + ", 0, 0, 0", 200)) == big_unit);
    REQUIRE_FALSE(acn::parse<4, acn::BigInt>(big_text(p100 + ", 0, 0, 0", 199)).has_value());
    REQUIRE(acn::parse_dyn<acn::BigInt>(big_text("0, " + p100 + ", 0, -" + p100, 201)) ==
            AcnDyn<acn::BigInt>::from_ints(4, std::array<i64, 4>{1, 0, 0, 0}, opaque(kMinK)));
    REQUIRE_FALSE(acn::parse_dyn<acn::BigInt>(big_text("0, " + p100 + ", 0, -" + p100, 200)).has_value());
#endif
}

// Review of #18 (CodeRabbit on PR #56): canonicalize applied the even
// reduction to (c, k) before it found that the sqrt(2) step after it took
// k below the minimum, so a caller that caught the std::overflow_error
// was left with a partly reduced (c, k), which is not canonical.
template <class Int>
void check_canonicalize_is_strong() {
    // 2 + 2i = 2 * sqrt2 * omega: the even reduction lowers k by 2, the
    // sqrt(2) step by one more.
    const std::array<Int, 4> two_two{Int(2), Int(0), Int(2), Int(0)};
    std::array<Int, 8> scratch{};
    std::array<Int, 4> c = two_two;
    ScaleExp k = opaque(kMinK + 2);
    REQUIRE_THROWS_AS(acn::canonicalize<Int>(std::span<Int>(c), k, std::span<Int>(scratch)), std::overflow_error);
    REQUIRE(c == two_two);
    REQUIRE(k == kMinK + 2);
    // One more step of k, and it completes: omega / sqrt2^min.
    k = opaque(kMinK + 3);
    acn::canonicalize<Int>(std::span<Int>(c), k, std::span<Int>(scratch));
    REQUIRE(c == std::array<Int, 4>{Int(0), Int(1), Int(0), Int(0)});
    REQUIRE(k == kMinK);
    // An even reduction that does not fit by itself changes nothing either.
    const std::array<Int, 4> four{Int(4), Int(0), Int(0), Int(0)};
    c = four;
    k = opaque(kMinK + 3);
    REQUIRE_THROWS_AS(acn::canonicalize<Int>(std::span<Int>(c), k, std::span<Int>(scratch)), std::overflow_error);
    REQUIRE(c == four);
    REQUIRE(k == kMinK + 3);
}

TEST_CASE("canonicalize leaves c and k unchanged when it raises", "[scale_exp]") {
    check_canonicalize_is_strong<CheckedI64>();
#if defined(ACN_WITH_GMP)
    check_canonicalize_is_strong<acn::BigInt>();
#endif
}

// Review of #9 (CodeRabbit on PR #56): mul_into and fma_into widened both
// factors to the larger precision before they looked at either. 1 + i at
// n = 2 and the minimum k cannot be widened (at n >= 4 its k is one
// lower), so a product with a zero factor raised std::overflow_error,
// although it is zero at every precision.
TEST_CASE("AcnDyn mul_into and fma_into do not widen the other factor of a zero product", "[scale_exp][dynamic]") {
    const Dyn odd2 = Dyn::from_ints(2, std::array<i64, 2>{1, 1}, opaque(kMinK));
    REQUIRE_THROWS_AS(odd2.widen(4), std::overflow_error);
    for (const Dyn& zero : {Dyn::zero(4), Dyn::zero(8)}) {
        CAPTURE(zero.precision());
        Dyn d = Dyn::one(16);
        mul_into(d, odd2, zero);
        REQUIRE(d == zero);
        REQUIRE(d.precision() == zero.precision());
        d = Dyn::one(zero.precision());
        mul_into(d, zero, odd2);
        REQUIRE(d == zero);
        REQUIRE(d.precision() == zero.precision());
        REQUIRE(odd2 * zero == zero);

        // d + 0 * odd2 is d at the larger precision.
        Dyn acc = Dyn::one(2);
        fma_into(acc, odd2, zero);
        REQUIRE(acc == Dyn::one(2));
        REQUIRE(acc.precision() == zero.precision());
        fma_into(acc, zero, odd2);
        REQUIRE(acc.precision() == zero.precision());
        acc = odd2;
        REQUIRE_THROWS_AS(fma_into(acc, zero, odd2), std::overflow_error);  // acc itself cannot be widened
        REQUIRE(acc == odd2);
    }
}
