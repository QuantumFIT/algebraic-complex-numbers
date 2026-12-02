#include <limits>
#include <random>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::BigInt;
using acn::CheckedI64;
using acn::i64;
using acn::promote;

using Acn4Checked = Acn<4, CheckedI64>;
using Acn4Big = Acn<4, BigInt>;

TEST_CASE("repeated squaring overflows i64 at a known step, flagged and not silently wrong", "[overflow]") {
    CheckedI64::clear_overflow();

    // Start from something with coefficient 3 at every slot: squaring under
    // the negacyclic convolution roughly triples the coefficient magnitude
    // each round (empirically, for this ring), so i64 (~9.2e18) overflows
    // well before the promoted BigInt computation runs into any limit.
    std::array<i64, 4> start{3, 3, 3, 3};
    Acn4Checked checked = Acn4Checked::from_ints(start, 0);
    Acn4Big big = Acn4Big::from_ints(start, 0);

    bool overflow_hit = false;
    for (int round = 0; round < 40; ++round) {
        checked = checked * checked;
        big = big * big;
        if (CheckedI64::overflow_seen()) {
            overflow_hit = true;
            break;
        }
        // Until overflow, the checked path must still track the exact
        // (BigInt) result exactly -- this is the "no wrong-but-flagless
        // result" half of the acceptance criterion.
        auto promoted_checked = promote<4>(checked);
        REQUIRE(promoted_checked == big);
    }

    REQUIRE(overflow_hit);
    CheckedI64::clear_overflow();
}

// L14 (#41): promote() was documented as the way to widen a value "after
// overflow", but a value computed after the flag fired holds wrapped
// coefficients. The documented recipe is to promote the inputs and run the
// computation again with BigInt.
TEST_CASE("after an overflow, promote the inputs and recompute, not the result", "[overflow][convert]") {
    volatile i64 three = 3;  // opaque, so the squarings run at run time
    const Acn4Checked input = Acn4Checked::from_ints({three, three, three, three}, 0);
    auto sixth_power_of_two = [](auto x) {
        for (int i = 0; i < 6; ++i)
            x = x * x;  // x^64: overflows i64
        return x;
    };

    CheckedI64::clear_overflow();
    const Acn4Checked wrapped = sixth_power_of_two(input);
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();

    const Acn4Big exact = sixth_power_of_two(promote<4>(input));  // the recipe
    REQUIRE(exact == sixth_power_of_two(Acn4Big::from_ints({3, 3, 3, 3}, 0)));
    REQUIRE_FALSE(promote<4>(wrapped) == exact);  // what the old comment suggested
    REQUIRE_FALSE(acn::try_narrow<4>(exact).has_value());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// C1 (#6): fma_into aligns the raw, uncanonicalized product, so a product
// coefficient of exactly -2^63 reaches Checked<i64>::shift_left. Its overflow
// check used to be compiled away at -O1 and above (Release returned a wrong
// value with the flag clear).
TEST_CASE("fma_into flags an INT64_MIN product coefficient that alignment scales up", "[overflow]") {
    const i64 p = i64(1) << 62;
    SECTION("(-2^62 + w)(2 + w) has c0 = -2^63") {
        Acn4Checked a = Acn4Checked::from_ints({-p, 1, 0, 0}, 0);
        Acn4Checked b = Acn4Checked::from_ints({2, 1, 0, 0}, 0);
        Acn4Checked acc = Acn4Checked::from_ints({1, 0, 0, 0}, 2);  // 1/2
        CheckedI64::clear_overflow();
        fma_into(acc, a, b);  // exact c0 = 1 - 2^64 does not fit
        REQUIRE(CheckedI64::overflow_seen());
    }
    SECTION("(1 + w)(-2^62 - 1, 2^62, -2^62 + 1, 2^62 - 1) = (-2^63, -1, 1, 0)") {
        Acn4Checked a = Acn4Checked::from_ints({1, 1, 0, 0}, 0);
        Acn4Checked b = Acn4Checked::from_ints({-p - 1, p, -p + 1, p - 1}, 0);
        Acn4Checked acc = Acn4Checked::from_ints({1, 0, 0, 0}, 2);
        CheckedI64::clear_overflow();
        fma_into(acc, a, b);
        REQUIRE(CheckedI64::overflow_seen());
    }
    CheckedI64::clear_overflow();
}

// C1 (#6): with N < 4 canonicalize has no sqrt(2) probe, so a canonical
// value can hold INT64_MIN and a plain + aligns it.
TEST_CASE("N=2: (INT64_MIN + i) + 1/2 flags the alignment shift", "[overflow]") {
    using Acn2Checked = Acn<2, CheckedI64>;
    Acn2Checked x = Acn2Checked::from_ints({std::numeric_limits<i64>::min(), 1}, 0);
    Acn2Checked half = Acn2Checked::from_ints({1, 0}, 2);
    CheckedI64::clear_overflow();
    Acn2Checked sum = x + half;
    (void)sum;
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

// L1 (#27): canonicalize tested sqrt(2) | u by forming sqrt(2) * c with
// checked adds, so coefficients >= 2^62 raised a spurious flag: try_narrow
// returned a value that fits and flagged, and a value that reduces came
// out corrupted.
TEST_CASE("canonicalizing coefficients near the i64 limits does not flag", "[overflow]") {
    const i64 p = i64(1) << 62;
    CheckedI64::clear_overflow();
    // (P+1)(1 + i) = (P+1) * sqrt2 * omega: the canonical form fits.
    const Acn4Checked reduced = Acn4Checked::from_ints({p + 1, 0, p + 1, 0}, 0);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    REQUIRE(promote<4>(reduced) == Acn4Big::from_ints({p + 1, 0, p + 1, 0}, 0));
    REQUIRE(reduced.scale_exp() == -1);

    const std::array<i64, 4> fits{p + 1, 0, p, 0};  // canonical, every coefficient fits
    const Acn4Big big = Acn4Big::from_ints(fits, 0);
    auto narrowed = acn::try_narrow<4>(big);
    REQUIRE(narrowed.has_value());
    REQUIRE(promote<4>(*narrowed) == big);
    auto narrowed_dyn = acn::try_narrow(acn::AcnDyn<BigInt>::from_ints(4, fits, 0));
    REQUIRE(narrowed_dyn.has_value());
    REQUIRE_FALSE(CheckedI64::overflow_seen());

    const auto widened = narrowed->widen<8>();
    REQUIRE(widened.narrow<4>() == narrowed);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

// C1 (#6) needs #27's parity test to land no earlier than C1's fix: the old
// sqrt(2) probe flagged every canonicalize of a value holding INT64_MIN, so
// a C1 miss in the alignment below was masked. Now x is built without a
// flag, and the alignment shift itself must flag.
TEST_CASE("N=4: (INT64_MIN + w) + 1/2 flags the alignment shift, not the canonicalize before it", "[overflow]") {
    volatile i64 min = std::numeric_limits<i64>::min();
    CheckedI64::clear_overflow();
    const Acn4Checked x = Acn4Checked::from_ints({min, 1, 0, 0}, 0);  // canonical as it is
    REQUIRE(x.coeffs()[0].value() == std::numeric_limits<i64>::min());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    const Acn4Checked half = Acn4Checked::from_ints({1, 0, 0, 0}, 2);
    Acn4Checked sum = x + half;  // x is lifted to k = 2: 2 * INT64_MIN does not fit
    (void)sum;
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

TEST_CASE("BigInt reproduces the mathematically correct result past the point i64 overflows", "[overflow]") {
    CheckedI64::clear_overflow();
    std::array<i64, 4> start{3, 3, 3, 3};
    Acn4Big big = Acn4Big::from_ints(start, 0);
    Acn4Big reference = Acn4Big::from_ints(start, 0);

    // Reference computed by repeated multiplication in a different order
    // (accumulated product vs. repeated squaring) so it is not simply the
    // same call sequence duplicated.
    Acn4Big accumulated = Acn4Big::one();
    for (int i = 0; i < 8; ++i)
        accumulated = accumulated * reference;  // reference^8

    for (int round = 0; round < 3; ++round)
        big = big * big;  // reference^8 too (3 squarings == ^8)

    REQUIRE(big == accumulated);
    CheckedI64::clear_overflow();
}

TEST_CASE("fuzz: Checked<i64> and BigInt never silently diverge", "[overflow][fuzz]") {
    CheckedI64::clear_overflow();
    std::mt19937_64 rng(0xF00D);
    std::uniform_int_distribution<i64> dist(-1000, 1000);
    std::uniform_int_distribution<int> op_dist(0, 2);

    for (int series = 0; series < 30; ++series) {
        CheckedI64::clear_overflow();
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        Acn4Checked checked = Acn4Checked::from_ints(coeffs, 0);
        Acn4Big big = Acn4Big::from_ints(coeffs, 0);

        for (int step = 0; step < 60; ++step) {
            std::array<i64, 4> operand_coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
            Acn4Checked checked_operand = Acn4Checked::from_ints(operand_coeffs, 0);
            Acn4Big big_operand = Acn4Big::from_ints(operand_coeffs, 0);

            if (CheckedI64::overflow_seen())
                break;  // no further guarantee once the sticky flag fired

            switch (op_dist(rng)) {
                case 0:
                    checked = checked + checked_operand;
                    big = big + big_operand;
                    break;
                case 1:
                    checked = checked - checked_operand;
                    big = big - big_operand;
                    break;
                default:
                    checked = checked * checked_operand;
                    big = big * big_operand;
                    break;
            }

            if (!CheckedI64::overflow_seen())
                REQUIRE(promote<4>(checked) == big);
        }
    }
    CheckedI64::clear_overflow();
}
