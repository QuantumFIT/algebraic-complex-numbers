#include <algorithm>
#include <array>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::divide_by_unit;
using acn::divide_exact;
using acn::i64;

using Acn2 = Acn<2, CheckedI64>;
using Acn4 = Acn<4, CheckedI64>;
using Dyn = AcnDyn<CheckedI64>;

namespace {

Acn4 random_acn(std::mt19937_64& rng, i64 bound = 6) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
    return Acn4::from_ints(coeffs, 0);
}

}  // namespace

TEST_CASE("divide_exact(a*b, b) == a for random nonzero a, b", "[divide]") {
    std::mt19937_64 rng(101);
    int successes = 0;
    for (int trial = 0; trial < 500; ++trial) {
        Acn4 a, b;
        do {
            a = random_acn(rng, 5);
        } while (a.is_zero());
        do {
            b = random_acn(rng, 5);
        } while (b.is_zero());

        auto product = a * b;
        auto quotient = divide_exact(product, b);
        REQUIRE(quotient.has_value());
        REQUIRE(*quotient == a);
        ++successes;
    }
    REQUIRE(successes == 500);
}

TEST_CASE("divide_exact returns nullopt for division by zero", "[divide]") {
    auto a = Acn4::one();
    REQUIRE_FALSE(divide_exact(a, Acn4::zero()).has_value());
}

TEST_CASE("divide_exact detects genuine non-divisibility", "[divide]") {
    // 2 == sqrt(2)^2 is a unit here (negative k adjoins 1/sqrt(2), hence
    // 1/2), so it's not a counterexample. 3 genuinely is not a unit and
    // does not divide 1: its canonical form stays c=(3,0,0,0), k=0.
    auto one = Acn4::one();
    auto three = one + one + one;
    REQUIRE_FALSE(three.is_unit());
    REQUIRE_FALSE(divide_exact(one, three).has_value());
}

TEST_CASE("divide_exact of self is one", "[divide]") {
    std::mt19937_64 rng(202);
    for (int trial = 0; trial < 100; ++trial) {
        Acn4 a;
        do {
            a = random_acn(rng, 8);
        } while (a.is_zero());
        auto q = divide_exact(a, a);
        REQUIRE(q.has_value());
        REQUIRE(*q == Acn4::one());
    }
}

TEST_CASE("divide_by_unit agrees with divide_exact whenever the divisor is a unit", "[divide]") {
    std::mt19937_64 rng(303);
    std::vector<Acn4> units = {Acn4::one(),      -Acn4::one(),      Acn4::imag(),     -Acn4::imag(),
                                Acn4::sqrt2(),    Acn4::inv_sqrt2(), Acn4::omega(1),   Acn4::omega(3),
                                Acn4::omega(5),   Acn4::omega(7)};
    for (const auto& u : units)
        REQUIRE(u.is_unit());

    for (int trial = 0; trial < 200; ++trial) {
        auto a = random_acn(rng, 6);
        const auto& u = units[static_cast<std::size_t>(trial) % units.size()];
        auto via_unit = divide_by_unit(a, u);
        auto via_exact = divide_exact(a, u);
        REQUIRE(via_exact.has_value());
        REQUIRE(via_unit == *via_exact);
        // And it really is a's inverse-of-multiplication: via_unit * u == a.
        REQUIRE((via_unit * u) == a);
    }
}

TEST_CASE("divide_exact matches Acn<N> and AcnDyn identically", "[divide][dynamic]") {
    std::mt19937_64 rng(404);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<i64, 4> a_coeffs{}, b_coeffs{};
        std::uniform_int_distribution<i64> dist(-6, 6);
        for (auto& v : a_coeffs)
            v = dist(rng);
        for (auto& v : b_coeffs)
            v = dist(rng);

        auto a_static = Acn4::from_ints(a_coeffs, 0);
        auto b_static = Acn4::from_ints(b_coeffs, 0);
        if (b_static.is_zero())
            continue;
        auto product_static = a_static * b_static;

        auto a_dyn = AcnDyn<CheckedI64>::from_ints(4, a_coeffs, 0);
        auto b_dyn = AcnDyn<CheckedI64>::from_ints(4, b_coeffs, 0);
        auto product_dyn = a_dyn * b_dyn;

        auto q_static = divide_exact(product_static, b_static);
        auto q_dyn = divide_exact(product_dyn, b_dyn);
        REQUIRE(q_static.has_value() == q_dyn.has_value());
        if (q_static) {
            REQUIRE(q_static->scale_exp() == q_dyn->scale_exp());
            for (std::size_t j = 0; j < 4; ++j)
                REQUIRE(q_static->coeffs()[j].value() == q_dyn->coeffs()[j].value());
        }
    }
}

// The units of the ring (#28) are the values whose numerator has field
// norm +-2^e, not only the monomials +-omega^j * sqrt(2)^m (mwe/L2_is_unit).
TEST_CASE("is_unit is true for every unit, not only for +-omega^j * sqrt(2)^m", "[divide][unit]") {
    CheckedI64::clear_overflow();
    const Acn4 one = Acn4::one();
    const Acn4 sqrt2 = Acn4::sqrt2();
    const Acn4 silver = one + sqrt2;  // 1 + sqrt(2)
    REQUIRE(silver * (sqrt2 - one) == one);
    REQUIRE(silver.is_unit());
    REQUIRE((sqrt2 - one).is_unit());
    REQUIRE(Acn4::from_ints({1, 1, 1, 0}, 0).is_unit());  // 1 + omega + omega^2
    REQUIRE(Acn4::from_ints({1, -1, 0, 0}, 3).is_unit());  // (1 - omega) / sqrt(2)^3: norm 2
    REQUIRE(Acn2::from_ints({1, 1}, 0).is_unit());          // 1 + i at N = 2: norm 2
    REQUIRE(Acn<8, CheckedI64>::from_ints({1, 0, 0, 1, 0, 0, 0, 0}, 0).is_unit());  // 1 + omega^3
    REQUIRE(Dyn::from_ints(4, std::vector<i64>{1, 1, 1, 0}, 0).is_unit());
    REQUIRE((Dyn::one(4) + Dyn::sqrt2(4)).is_unit());

    // Not units: each norm has an odd prime factor.
    REQUIRE_FALSE(Acn4::zero().is_unit());
    REQUIRE_FALSE((one + one + one).is_unit());                // norm 3^4
    REQUIRE_FALSE(Acn4::from_ints({1, 2, 0, 0}, 0).is_unit());  // 1 + 2 omega: norm 17
    REQUIRE_FALSE((one + sqrt2 + sqrt2).is_unit());            // 1 + 2 sqrt(2): norm 7^2
    REQUIRE_FALSE(Acn2::from_ints({2, 1}, 0).is_unit());        // 2 + i: norm 5
    REQUIRE_FALSE(Dyn::zero(4).is_unit());
    REQUIRE_FALSE(Dyn::from_ints(4, std::vector<i64>{1, 2, 0, 0}, 0).is_unit());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("is_monomial_unit is true exactly for +-omega^j * sqrt(2)^m", "[divide][unit]") {
    REQUIRE(Acn4::omega(3).scale(-5).is_monomial_unit());
    REQUIRE((-Acn4::sqrt2()).is_monomial_unit());
    REQUIRE((Acn4::one() + Acn4::imag()).is_monomial_unit());  // sqrt(2) * omega
    REQUIRE_FALSE((Acn4::one() + Acn4::sqrt2()).is_monomial_unit());
    REQUIRE_FALSE((Acn4::one() + Acn4::one() + Acn4::one()).is_monomial_unit());
    REQUIRE_FALSE(Acn4::zero().is_monomial_unit());
    REQUIRE(Dyn::omega(4, 5).scale(2).is_monomial_unit());
    REQUIRE_FALSE((Dyn::one(4) + Dyn::sqrt2(4)).is_monomial_unit());
}

TEST_CASE("divide_by_unit divides exactly by a unit that is not a monomial", "[divide][unit]") {
    CheckedI64::clear_overflow();
    // mwe/L2_is_unit: divide_by_unit(1, 1 + sqrt(2)) returned 1.
    const Acn4 one = Acn4::one();
    const Acn4 sqrt2 = Acn4::sqrt2();
    REQUIRE(divide_by_unit(one, one + sqrt2) == sqrt2 - one);

    const Acn4 cyclotomic = Acn4::from_ints({1, 1, 1, 0}, 0);  // 1 + omega + omega^2
    const Acn4 a = Acn4::from_ints({3, -1, 4, 1}, 5);
    const Acn4 quotient = divide_by_unit(a, cyclotomic);
    REQUIRE(quotient * cyclotomic == a);
    REQUIRE(divide_exact(a, cyclotomic) == quotient);

    // 1 / (1 + i) == (1 - i) / 2 at N = 2.
    REQUIRE(divide_by_unit(Acn2::one(), Acn2::from_ints({1, 1}, 0)) == Acn2::from_ints({1, -1}, 2));

    const Dyn dyn_one = Dyn::one(4);
    REQUIRE(divide_by_unit(dyn_one, dyn_one + Dyn::sqrt2(4)) == Dyn::sqrt2(4) - dyn_one);

    // AcnDyn operands of different precisions are divided at the larger
    // one (#9), also through the norm: 1 + sqrt(2) at n = 4 and 1 + i at
    // n = 2 divide an n = 8 value.
    const Dyn x8 = Dyn::from_ints(8, std::vector<i64>{1, 2, 3, 4, 5, 6, 7, 8}, 3);
    for (const Dyn& unit : {dyn_one + Dyn::sqrt2(4), Dyn::from_ints(2, std::vector<i64>{1, 1}, 0)}) {
        REQUIRE(unit.is_unit());
        const Dyn q = divide_by_unit(x8, unit);
        REQUIRE(q.precision() == 8);
        REQUIRE(q * unit == x8);
        REQUIRE(divide_exact(x8, unit) == q);
        REQUIRE(divide_by_unit(x8.widen(16), unit) == q);
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// Review of #28: a / -omega^j negated all of a and then rotated it, which
// flagged an INT64_MIN coefficient that the rotation leaves unnegated.
TEST_CASE("divide_by_unit by -omega^j negates only the coefficients that wrap around", "[divide][unit][overflow]") {
    volatile i64 min_value = std::numeric_limits<i64>::min();
    const Acn4 a = Acn4::from_ints({min_value, 1, 0, 0}, 0);
    for (long long j = 0; j < 8; ++j) {
        INFO(j);
        CheckedI64::clear_overflow();
        const Acn4 q = divide_by_unit(a, -Acn4::omega(j));
        const bool flagged = CheckedI64::overflow_seen();
        // a * omega^(4 - j) == a / -omega^j; only the rotation can negate
        // INT64_MIN, when it wraps coefficient 0 around (j >= 1 and j <= 4).
        CheckedI64::clear_overflow();
        const Acn4 expected = a.mul_omega(4 - j);
        REQUIRE(flagged == CheckedI64::overflow_seen());
        if (!flagged)
            REQUIRE(q == expected);
    }
    CheckedI64::clear_overflow();
    const Acn4 q = divide_by_unit(a, -Acn4::omega(2));  // a / -i == a * i
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    REQUIRE(q == Acn4::from_ints({0, 0, min_value, 1}, 0));

    const Dyn dyn_a = Dyn::from_ints(4, std::vector<i64>{min_value, 1, 0, 0}, 0);
    CheckedI64::clear_overflow();
    REQUIRE(divide_by_unit(dyn_a, -Dyn::omega(4, 2)) == Dyn::from_ints(4, std::vector<i64>{0, 0, min_value, 1}, 0));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("divide_by_unit raises std::invalid_argument when the divisor is not a unit", "[divide][unit]") {
    CheckedI64::clear_overflow();
    const Acn4 a = Acn4::from_ints({3, 1, 4, 1}, 0);
    const Acn4 three = Acn4::one() + Acn4::one() + Acn4::one();
    REQUIRE_THROWS_AS(divide_by_unit(a, Acn4::zero()), std::invalid_argument);
    REQUIRE_THROWS_AS(divide_by_unit(a, three), std::invalid_argument);
    REQUIRE_THROWS_AS(divide_by_unit(a * three, three), std::invalid_argument);  // even if it divides
    REQUIRE_THROWS_AS(divide_by_unit(a, Acn4::from_ints({1, 2, 0, 0}, 0)), std::invalid_argument);
    REQUIRE_THROWS_AS(divide_by_unit(Acn2::one(), Acn2::from_ints({2, 1}, 0)), std::invalid_argument);

    const Dyn dyn_a = Dyn::from_ints(4, std::vector<i64>{3, 1, 4, 1}, 0);
    REQUIRE_THROWS_AS(divide_by_unit(dyn_a, Dyn::zero(4)), std::invalid_argument);
    REQUIRE_THROWS_AS(divide_by_unit(dyn_a, Dyn::from_ints(4, std::vector<i64>{3, 0, 0, 0}, 0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(divide_by_unit(dyn_a, Dyn::from_ints(4, std::vector<i64>{1, 2, 0, 0}, 0)),
                      std::invalid_argument);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("divide_by_unit leaves a non-unit divisor to the overflow flag once it is set", "[divide][unit]") {
    // After an overflow the divisor itself may be wrong, and the caller has
    // to redo the computation with a wider Int, where a non-unit raises.
    const Acn4 three = Acn4::one() + Acn4::one() + Acn4::one();
    CheckedI64::clear_overflow();
    CheckedI64::mark_overflow();
    REQUIRE_NOTHROW(divide_by_unit(Acn4::one(), three));
    REQUIRE_NOTHROW(divide_by_unit(Acn4::one(), Acn4::from_ints({1, 2, 0, 0}, 0)));
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
    REQUIRE_THROWS_AS(divide_by_unit(Acn4::one(), three), std::invalid_argument);
}

namespace {

// A unit with its inverse, both built by multiplication only, so they are
// an oracle for is_unit, divide_by_unit and divide_exact, which all go
// through the field norm.
template <class A>
struct UnitAndInverse {
    A unit;
    A inverse;
};

template <class A>
A omega_sum(long long count, long long step) {
    A sum = A::zero();
    for (long long i = 0; i < count; ++i)
        sum = sum + A::omega(i * step);
    return sum;
}

template <std::size_t N, class Int>
std::vector<UnitAndInverse<Acn<N, Int>>> basic_units() {
    using A = Acn<N, Int>;
    constexpr long long two_n = 2 * static_cast<long long>(N);
    std::vector<UnitAndInverse<A>> units = {
        {A::omega(1), A::omega(-1)},
        {-A::omega(3), -A::omega(-3)},
        {A::one().scale(2), A::one().scale(-2)},  // 2
        // (1 - omega) * (1 + omega + ... + omega^(N-1)) == 1 - omega^N == 2
        {A::one() - A::omega(1), omega_sum<A>(static_cast<long long>(N), 1).scale(-2)},
    };
    // Cyclotomic units (1 - omega^a) / (1 - omega) = 1 + omega + ... +
    // omega^(a-1), a odd. With a * b == 1 (mod 2N) the inverse is
    // (1 - omega^(ab)) / (1 - omega^a) = 1 + omega^a + ... + omega^(a(b-1)).
    for (long long a = 3; a < two_n; a += 2) {
        long long b = 1;
        while ((a * b) % two_n != 1)
            b += 2;
        units.push_back({omega_sum<A>(a, 1), omega_sum<A>(b, a)});
    }
    if constexpr (N >= 4) {
        units.push_back({A::sqrt2(), A::inv_sqrt2()});
        units.push_back({A::one() + A::sqrt2(), A::sqrt2() - A::one()});
    }
    return units;
}

// Random products of the basic units: each is a unit, divides exactly, and
// times 3 or 1 + 2 omega (norm 3^N, 2^N + 1) is not a unit any more.
template <std::size_t N, class Int>
void check_unit_products(std::mt19937_64& rng, int trials, int max_factors) {
    using A = Acn<N, Int>;
    using D = AcnDyn<Int>;
    const auto units = basic_units<N, Int>();
    std::uniform_int_distribution<std::size_t> pick(0, units.size() - 1);
    std::uniform_int_distribution<int> factor_count(1, max_factors);
    std::uniform_int_distribution<i64> coefficient(-4, 4);
    const auto to_dyn = [](const A& x) { return D::from_coeffs(static_cast<acn::u32>(N), x.coeffs(), x.scale_exp()); };

    std::vector<A> non_unit_factors = {A::one() + A::one() + A::one()};
    if constexpr (N >= 2)
        non_unit_factors.push_back(A::one() + A::omega(1) + A::omega(1));

    for (int trial = 0; trial < trials; ++trial) {
        A unit = A::one();
        A inverse = A::one();
        for (int f = factor_count(rng); f > 0; --f) {
            const auto& factor = units[pick(rng)];
            unit = unit * factor.unit;
            inverse = inverse * factor.inverse;
        }
        REQUIRE((unit * inverse).is_one());  // the oracle itself
        std::array<i64, N> coeffs{};
        for (auto& c : coeffs)
            c = coefficient(rng);
        auto k = static_cast<acn::ScaleExp>(coefficient(rng));
        if constexpr (N < 4)
            k = 2 * (k / 2);  // no sqrt(2) in the ring: keep a in it
        const A a = A::from_ints(coeffs, k);

        REQUIRE(unit.is_unit());
        REQUIRE(inverse.is_unit());
        REQUIRE(divide_by_unit(a, unit) == a * inverse);
        REQUIRE(divide_exact(a, unit) == a * inverse);
        REQUIRE(to_dyn(unit).is_unit());
        REQUIRE(divide_by_unit(to_dyn(a), to_dyn(unit)) == to_dyn(a * inverse));

        const A non_unit = unit * non_unit_factors[static_cast<std::size_t>(trial) % non_unit_factors.size()];
        REQUIRE_FALSE(non_unit.is_unit());
        REQUIRE_FALSE(divide_exact(A::one(), non_unit).has_value());
        REQUIRE_THROWS_AS(divide_by_unit(a, non_unit), std::invalid_argument);
        REQUIRE_FALSE(to_dyn(non_unit).is_unit());
        REQUIRE_THROWS_AS(divide_by_unit(to_dyn(a), to_dyn(non_unit)), std::invalid_argument);
    }
}

}  // namespace

TEST_CASE("random products of units are units and divide exactly, checked against their inverses",
          "[divide][unit]") {
    std::mt19937_64 rng(505);
    CheckedI64::clear_overflow();
    check_unit_products<1, CheckedI64>(rng, 50, 3);
    check_unit_products<2, CheckedI64>(rng, 100, 3);
    check_unit_products<4, CheckedI64>(rng, 200, 3);
    check_unit_products<8, CheckedI64>(rng, 100, 2);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
#if defined(ACN_WITH_GMP)
    check_unit_products<4, acn::BigInt>(rng, 100, 4);
    check_unit_products<8, acn::BigInt>(rng, 100, 3);
    check_unit_products<16, acn::BigInt>(rng, 40, 3);
#endif
}

namespace {

// P8 (#50): ring::field_norm goes down the tower of quadratic subfields,
// ring::field_norm_by_automorphisms multiplies all n conjugates (the old
// method, kept as the fallback). Both return N(a) and fill the cofactor
// N(a) / a.
template <class Int>
struct NormResult {
    Int norm;
    std::vector<Int> cofactor;
    bool flagged = false;
};

template <class Int, bool Tower>
NormResult<Int> norm_of(const std::vector<Int>& a, bool flag_on_entry = false) {
    const std::size_t n = a.size();
    std::vector<Int> cofactor(n), image(n), product(n);
    Int::clear_overflow();
    if (flag_on_entry) {
        if constexpr (requires { Int::mark_overflow(); })
            Int::mark_overflow();
    }
    NormResult<Int> result;
    if constexpr (Tower)
        result.norm = acn::ring::field_norm<Int>(a, cofactor, image, product);
    else
        result.norm = acn::ring::field_norm_by_automorphisms<Int>(a, cofactor, image, product);
    result.cofactor = cofactor;
    result.flagged = Int::overflow_seen();
    Int::clear_overflow();
    return result;
}

template <class Int>
bool same_result(const NormResult<Int>& x, const NormResult<Int>& y) {
    return x.norm == y.norm && x.cofactor == y.cofactor;
}

template <class Int>
std::vector<Int> random_numerator(std::mt19937_64& rng, std::size_t n, i64 bound) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::vector<Int> a(n);
    do {
        for (auto& v : a)
            v = (rng() % 4 == 0) ? Int(0) : Int(dist(rng));
    } while (std::all_of(a.begin(), a.end(), [](const Int& v) { return v.is_zero(); }));
    return a;
}

}  // namespace

TEST_CASE("field_norm's tower agrees with the product of all conjugates", "[divide][norm]") {
    std::mt19937_64 rng(5001);
    // |N(a)| <= (sum |a_j|)^n: below 48^8 < 2^63 here. Larger n: BigInt.
    for (std::size_t n : {1u, 2u, 4u, 8u}) {
        for (int trial = 0; trial < 300; ++trial) {
            const auto a = random_numerator<CheckedI64>(rng, n, 6);
            const auto tower = norm_of<CheckedI64, true>(a);
            const auto old = norm_of<CheckedI64, false>(a);
            INFO("n = " << n << ", trial " << trial);
            REQUIRE_FALSE(old.flagged);
            REQUIRE_FALSE(tower.flagged);
            REQUIRE(same_result(tower, old));
            REQUIRE_FALSE(tower.norm.is_zero());
        }
    }
#if defined(ACN_WITH_GMP)
    using acn::BigInt;
    for (std::size_t n : {1u, 2u, 4u, 8u, 16u, 32u}) {
        for (int trial = 0; trial < (n >= 16 ? 10 : 60); ++trial) {
            auto a = random_numerator<BigInt>(rng, n, 1000);
            if (trial % 2 == 0)
                a[rng() % n] = BigInt(1).shift_left(100) + BigInt(static_cast<i64>(rng() % 1000));
            INFO("n = " << n << ", trial " << trial);
            REQUIRE(same_result(norm_of<BigInt, true>(a), norm_of<BigInt, false>(a)));
        }
    }
#endif
}

// The overflow contract: the tower falls back to the old method when it
// overflows, so the flag is set only if the old method sets it, and the
// result is the old one bit for bit whenever the old method computes it
// without overflowing (or the flag is set). The one difference: the tower
// may compute exactly a norm whose computation overflows the old way; then
// the flag stays clear and the result is exact.
TEST_CASE("field_norm flags overflow only where the product of all conjugates does", "[divide][norm][overflow]") {
    std::mt19937_64 rng(5002);
    int fallbacks = 0, both_flagged = 0, spared = 0;
    for (std::size_t n : {2u, 4u, 8u, 16u}) {
        for (int trial = 0; trial < 3000; ++trial) {
            // Magnitudes around where N(a), of degree n in the coefficients, leaves i64.
            const int bits = static_cast<int>(rng() % (2 + 126 / n)) + 1;
            const i64 bound = bits >= 62 ? std::numeric_limits<i64>::max() : (i64(1) << bits);
            auto a = random_numerator<CheckedI64>(rng, n, bound);
            if (rng() % 8 == 0)
                a[rng() % n] = CheckedI64((rng() % 2) ? std::numeric_limits<i64>::min() : std::numeric_limits<i64>::max());
            INFO("n = " << n << ", trial " << trial);
            const auto tower = norm_of<CheckedI64, true>(a);
            const auto old = norm_of<CheckedI64, false>(a);
            if (tower.flagged) {
                REQUIRE(old.flagged);
                REQUIRE(same_result(tower, old));  // the fallback's result
                ++fallbacks;
            }
            if (!old.flagged) {
                REQUIRE_FALSE(tower.flagged);
                REQUIRE(same_result(tower, old));
            } else if (!tower.flagged) {
                ++spared;
#if defined(ACN_WITH_GMP)
                std::vector<acn::BigInt> exact(a.size());
                for (std::size_t j = 0; j < a.size(); ++j)
                    exact[j] = acn::BigInt(a[j].value());
                const auto big = norm_of<acn::BigInt, false>(exact);
                REQUIRE(big.norm == acn::BigInt(tower.norm.value()));
                for (std::size_t j = 0; j < a.size(); ++j)
                    REQUIRE(big.cofactor[j] == acn::BigInt(tower.cofactor[j].value()));
#endif
            } else {
                ++both_flagged;
            }
            // A flag set on entry: the old method, unchanged.
            const auto tower_set = norm_of<CheckedI64, true>(a, true);
            const auto old_set = norm_of<CheckedI64, false>(a, true);
            REQUIRE(tower_set.flagged);
            REQUIRE(same_result(tower_set, old_set));
        }
    }
    INFO("fallbacks " << fallbacks << ", both flagged " << both_flagged << ", spared " << spared);
    CHECK(fallbacks > 0);
    CHECK(both_flagged > 0);
}

TEST_CASE("divide_exact by the tower's norm matches divide_exact by the product of all conjugates",
          "[divide][norm]") {
    // The quotient a * cofactor / N(b) is computed the same way from the
    // same cofactor and norm, so divide_exact's results are the old ones.
    std::mt19937_64 rng(5003);
    for (int trial = 0; trial < 300; ++trial) {
        std::uniform_int_distribution<i64> dist(-6, 6);
        std::array<i64, 8> ca{}, cb{};
        for (auto& v : ca)
            v = dist(rng);
        for (auto& v : cb)
            v = dist(rng);
        cb[0] = 7;
        const auto a = Acn<8, CheckedI64>::from_ints(ca, static_cast<acn::ScaleExp>(trial % 5 - 2));
        const auto b = Acn<8, CheckedI64>::from_ints(cb, static_cast<acn::ScaleExp>(trial % 3));
        const auto q = divide_exact(a * b, b);
        REQUIRE(q.has_value());
        REQUIRE(*q == a);
        const auto bc = std::vector<CheckedI64>(b.coeffs().begin(), b.coeffs().end());
        const auto old = norm_of<CheckedI64, false>(bc);
        std::vector<CheckedI64> numerator(8);
        acn::ring::mul<CheckedI64>(numerator, (a * b).coeffs(), std::span<const CheckedI64>(old.cofactor));
        CheckedI64 odd = old.norm;
        int e = 0;
        while (odd.is_even()) {
            odd = odd.halve_exact();
            ++e;
        }
        for (auto& v : numerator) {
            const auto quotient = v.divide_exact(odd);
            REQUIRE(quotient.has_value());
            v = *quotient;
        }
        const auto expected = Acn<8, CheckedI64>::from_coeffs(
            numerator, static_cast<acn::ScaleExp>((a * b).scale_exp() - b.scale_exp() + 2 * e));
        REQUIRE(*q == expected);
        REQUIRE_FALSE(CheckedI64::overflow_seen());
    }
}

namespace {

// divide_by_unit divides by a monomial unit +-omega^j * sqrt(2)^m by
// scaling a, then rotating it; it used to rotate first, then scale. Both
// orders against each other on random and boundary coefficients
// (INT64_MIN wraps to itself when a rotation negates it): the same value
// and k, and the same overflow flag.
i64 boundary_or_small(std::mt19937_64& rng) {
    constexpr i64 kMin = std::numeric_limits<i64>::min();
    constexpr i64 kMax = std::numeric_limits<i64>::max();
    const i64 pool[] = {kMin, kMin + 1, kMax, kMax - 1, -1, 0, 1, 2, 3, -7};
    return (rng() % 2) ? pool[rng() % std::size(pool)] : static_cast<i64>(rng() % 201) - 100;
}

template <class A>
A from_boundary_ints(std::mt19937_64& rng, std::size_t n, acn::ScaleExp k) {
    if constexpr (requires { A::precision(); }) {
        std::array<i64, A::precision()> coeffs{};
        for (auto& c : coeffs)
            c = boundary_or_small(rng);
        return A::from_ints(coeffs, k);
    } else {
        std::vector<i64> coeffs(n);
        for (auto& c : coeffs)
            c = boundary_or_small(rng);
        return A::from_ints(static_cast<acn::u32>(n), std::span<const i64>(coeffs), k);
    }
}

// Returns the number of trials that set the flag.
template <class A>
int check_monomial_unit_order(std::mt19937_64& rng, std::size_t n, const auto& make_omega, int trials) {
    using Int = typename A::int_type;
    int flagged = 0;
    const long long two_n = 2 * static_cast<long long>(n);
    for (int trial = 0; trial < trials; ++trial) {
        const auto k = static_cast<acn::ScaleExp>(static_cast<int>(rng() % 21) - 10);
        const A a = from_boundary_ints<A>(rng, n, k);
        const long long j = static_cast<long long>(rng() % static_cast<unsigned long long>(two_n));
        const auto m = static_cast<acn::ScaleExp>(static_cast<int>(rng() % 13) - 6);
        A u = make_omega(j).scale(m);
        if (rng() % 2)
            u = -u;
        INFO("n = " << n << ", trial " << trial << ", j = " << j << ", m = " << m);
        Int::clear_overflow();
        // The old order: rotate by the inverse of u's monomial, then scale.
        const auto uc = u.coeffs();
        std::size_t index = 0;
        while (uc[index].is_zero())
            ++index;
        const long long rotation =
            (uc[index] == Int(-1) ? static_cast<long long>(n) : 0) - static_cast<long long>(index);
        const A expected = a.mul_omega(rotation).scale(u.scale_exp());
        const bool expected_flag = Int::overflow_seen();
        Int::clear_overflow();
        const A q = divide_by_unit(a, u);
        REQUIRE(Int::overflow_seen() == expected_flag);
        REQUIRE(q == expected);
        REQUIRE(q.scale_exp() == expected.scale_exp());
        REQUIRE(std::equal(q.coeffs().begin(), q.coeffs().end(), expected.coeffs().begin(), expected.coeffs().end()));
        flagged += expected_flag ? 1 : 0;
        Int::clear_overflow();
    }
    return flagged;
}

template <std::size_t N, class Int>
int check_monomial_unit_order_static(std::mt19937_64& rng, int trials) {
    return check_monomial_unit_order<Acn<N, Int>>(rng, N, [](long long j) { return Acn<N, Int>::omega(j); }, trials);
}

}  // namespace

TEST_CASE("divide_by_unit by +-omega^j * sqrt(2)^m matches rotating, then scaling, flag included",
          "[divide][unit][overflow]") {
    std::mt19937_64 rng(5050);
    int flagged = 0;
    flagged += check_monomial_unit_order_static<1, CheckedI64>(rng, 300);
    flagged += check_monomial_unit_order_static<2, CheckedI64>(rng, 600);
    flagged += check_monomial_unit_order_static<4, CheckedI64>(rng, 1500);
    flagged += check_monomial_unit_order_static<8, CheckedI64>(rng, 1500);
    flagged += check_monomial_unit_order_static<16, CheckedI64>(rng, 600);
    check_monomial_unit_order_static<4, acn::CheckedI128>(rng, 600);
    for (std::size_t n : {1u, 2u, 4u, 8u, 16u})
        flagged += check_monomial_unit_order<Dyn>(
            rng, n, [n](long long j) { return Dyn::omega(static_cast<acn::u32>(n), j); }, 300);
    CHECK(flagged > 0);  // the boundary values do reach the flag
#if defined(ACN_WITH_GMP)
    check_monomial_unit_order_static<4, acn::BigInt>(rng, 300);
    check_monomial_unit_order_static<8, acn::BigInt>(rng, 300);
    check_monomial_unit_order<AcnDyn<acn::BigInt>>(
        rng, 8, [](long long j) { return AcnDyn<acn::BigInt>::omega(8, j); }, 200);
#endif
    CheckedI64::clear_overflow();
}
