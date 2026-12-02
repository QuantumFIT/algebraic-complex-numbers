#include <limits>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::CheckedI64;
using acn::i64;
using acn::ScaleExp;

using Acn4 = Acn<4, CheckedI64>;

namespace {

Acn4 random_acn(std::mt19937_64& rng, i64 bound = 8) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
    return Acn4::from_ints(coeffs, 0);
}

}  // namespace

TEST_CASE("layout guarantees", "[static]") {
    STATIC_REQUIRE(std::is_trivially_copyable_v<Acn4>);
    REQUIRE(sizeof(Acn4) <= 40);
}

TEST_CASE("constants", "[static]") {
    REQUIRE((Acn4::inv_sqrt2() * Acn4::sqrt2()) == Acn4::one());
    REQUIRE((Acn4::imag() * Acn4::imag()) == -Acn4::one());
    REQUIRE(Acn4::omega(8) == Acn4::one());   // omega^(2n) == 1
    REQUIRE(Acn4::omega(2) == Acn4::imag());  // omega^(n/2) == i
    REQUIRE(Acn4::omega(4) == -Acn4::one());  // omega^n == -1
    // DESIGN.md §2.2 (D1, #42): 2 == -i (1 + i)^2, not -i sqrt(2)^2.
    const Acn4 one_plus_i = Acn4::one() + Acn4::imag();
    REQUIRE(-Acn4::imag() * one_plus_i * one_plus_i == Acn4::one() + Acn4::one());
    REQUIRE_FALSE(-Acn4::imag() * Acn4::sqrt2() * Acn4::sqrt2() == Acn4::one() + Acn4::one());
}

// D1 (#42): DESIGN.md promised constexpr constants, and gates.hpp said
// C++20 forbids them. They are constexpr now (with a Checked backend).
constexpr Acn4 kInvSqrt2 = Acn4::inv_sqrt2();
static_assert(Acn4::one().is_one() && Acn4::zero().is_zero());
static_assert(Acn4::sqrt2().scale_exp() == -1 && Acn4::sqrt2().coeffs()[0] == CheckedI64(1));
static_assert(kInvSqrt2 != Acn4::sqrt2() && Acn4::sqrt2() < kInvSqrt2);  // (k, c) order: k = -1 < 1
static_assert(Acn4::imag().coeffs()[2] == CheckedI64(1) && !Acn4::imag().is_one());
static_assert(CheckedI64(2) + CheckedI64(3) * CheckedI64(-4) - CheckedI64(1) == CheckedI64(-11));
static_assert(-CheckedI64(5) == CheckedI64(-5));

TEST_CASE("the constexpr constants equal the computed values", "[static]") {
    // sqrt2() writes its canonical form (1, 0, ...)/sqrt2^-1 directly;
    // canonicalizing omega^(N/4) - omega^(3N/4) must give the same.
    REQUIRE(Acn4::sqrt2() == Acn4::from_ints({0, 1, 0, -1}, 0));
    REQUIRE(Acn<8, CheckedI64>::sqrt2() == Acn<8, CheckedI64>::from_ints({0, 0, 1, 0, 0, 0, -1, 0}, 0));
    REQUIRE(Acn<16, CheckedI64>::sqrt2() == Acn<16, CheckedI64>::omega(4) - Acn<16, CheckedI64>::omega(12));
    REQUIRE(kInvSqrt2 * Acn4::sqrt2() == Acn4::one());
    REQUIRE(Acn4::imag() == Acn4::omega(2));
}

// M12 (#25): is_one had no direct test.
TEST_CASE("is_one is true exactly for one", "[static]") {
    REQUIRE(Acn4::one().is_one());
    REQUIRE((Acn4::inv_sqrt2() * Acn4::sqrt2()).is_one());
    REQUIRE((Acn4::omega(3) * Acn4::omega(5)).is_one());
    REQUIRE_FALSE(Acn4::zero().is_one());
    REQUIRE_FALSE((-Acn4::one()).is_one());
    REQUIRE_FALSE(Acn4::imag().is_one());
    REQUIRE_FALSE((Acn4::one() + Acn4::one()).is_one());          // (1, k = -2)
    REQUIRE_FALSE(Acn4::from_ints({1, 0, 0, 0}, 2).is_one());     // 1/2
    REQUIRE_FALSE(Acn4::from_ints({1, 0, 0, 2}, 0).is_one());
    REQUIRE(acn::AcnDyn<CheckedI64>::one(16).is_one());
    REQUIRE_FALSE(acn::AcnDyn<CheckedI64>::sqrt2(16).is_one());
}

TEST_CASE("addition and multiplication with rescaling, sqrt(2) = omega - omega^3", "[static]") {
    // 1/sqrt(2) + 1/sqrt(2) == sqrt(2)
    auto half = Acn4::inv_sqrt2();
    REQUIRE((half + half) == Acn4::sqrt2());

    // 1 + sqrt(2) has k = 0 and is not further reducible.
    auto sum = Acn4::one() + Acn4::sqrt2();
    REQUIRE(sum.scale_exp() == 0);

    // sqrt(2) * sqrt(2) == 2
    auto two = Acn4::sqrt2() * Acn4::sqrt2();
    REQUIRE(two == (Acn4::one() + Acn4::one()));
}

TEST_CASE("is_integer handles negative k (even integers canonicalize with k < 0)", "[static]") {
    // 2 canonicalizes to c=(1,0,0,0), k=-2 (DESIGN.md §4.2's own example) —
    // is_integer must not use a naive "k == 0" test, which would reject it.
    auto two = Acn4::one() + Acn4::one();
    REQUIRE(two.scale_exp() == -2);
    REQUIRE(two.is_integer());

    REQUIRE(Acn4::zero().is_integer());
    REQUIRE(Acn4::one().is_integer());
    REQUIRE_FALSE(Acn4::sqrt2().is_integer());       // irrational, k=-1 with numerator 1
    REQUIRE_FALSE(Acn4::inv_sqrt2().is_integer());    // irrational, k=1
    REQUIRE_FALSE(Acn4::imag().is_integer());         // not real

    auto four = two + two;
    REQUIRE(four.is_integer());
    auto three = Acn4::one() + two;
    REQUIRE(three.scale_exp() == 0);  // odd integers stay at k=0
    REQUIRE(three.is_integer());
}

// M2 (#15): is_integer multiplied the numerator by sqrt2^-k one shift at a
// time: O(|k|), it flagged overflow for integers >= 2^63, and once the
// shifted coefficients had wrapped to 0 it called sqrt2 * 2^64 and
// w * 2^64 integers (and, for N < 4, every odd k).
TEST_CASE("is_integer is exact for large values and never flags overflow", "[static][overflow]") {
    volatile ScaleExp k64 = -128;
    const Acn4 big = Acn4::from_ints({1, 0, 0, 0}, k64);  // 2^64
    CheckedI64::clear_overflow();
    for (int e : {10, 62, 63, 64, 200, 20000}) {
        INFO("2^" << e);
        REQUIRE(Acn4::one().scale(static_cast<ScaleExp>(2 * e)).is_integer());
        REQUIRE((-Acn4::one()).scale(static_cast<ScaleExp>(2 * e)).is_integer());
    }
    REQUIRE(Acn4::from_ints({3, 0, 0, 0}, k64).is_integer());  // 3 * 2^64
    REQUIRE_FALSE(big.scale(1).is_integer());                   // sqrt2 * 2^64
    REQUIRE_FALSE(Acn4::omega(1).scale(128).is_integer());      // w * 2^64
    REQUIRE_FALSE(Acn4::imag().scale(128).is_integer());        // i * 2^64
    REQUIRE_FALSE(Acn4::from_ints({3, 0, 0, 0}, 2).is_integer());  // 3/2

    using Acn2 = Acn<2, CheckedI64>;  // no sqrt(2) in R_2
    REQUIRE(Acn2::from_ints({1, 0}, k64).is_integer());                // 2^64
    REQUIRE_FALSE(Acn2::from_ints({1, 1}, k64).is_integer());          // (1 + i) * 2^64
    REQUIRE_FALSE(Acn2::from_ints({1, 0}, k64 - 1).is_integer());      // sqrt2 * 2^64
    REQUIRE_FALSE(Acn<1, CheckedI64>::from_ints({1}, -1).is_integer());  // sqrt2
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

// M12 (#25): is_real compared c_j with -c_{N-j}, which wraps to -2^63 for
// c_{N-j} = -2^63 (and flags), so -2^63 * (w + w^3), which is not real,
// answered true. A boundary-value differential test (test_boundary) found it.
TEST_CASE("is_real is exact for coefficients at the i64 limits and never flags overflow", "[static][overflow]") {
    volatile i64 min = std::numeric_limits<i64>::min();
    const i64 max = std::numeric_limits<i64>::max();
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(Acn4::from_ints({0, min, 0, min}, 0).is_real());       // -2^63 (w + w^3) = -2^63 i sqrt2
    REQUIRE_FALSE(acn::Acn<2, CheckedI64>::from_ints({1, min}, 0).is_real());
    REQUIRE(Acn4::from_ints({min, max, 0, -max}, 0).is_real());          // -2^63 + max (w - w^3)
    REQUIRE_FALSE(Acn4::from_ints({min, max, 0, min}, 0).is_real());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("negation and commutativity of multiplication", "[static]") {
    std::mt19937_64 rng(11);
    for (int trial = 0; trial < 200; ++trial) {
        auto a = random_acn(rng);
        auto b = random_acn(rng);
        REQUIRE((a * b) == (b * a));
        REQUIRE((a + (-a)) == Acn4::zero());
    }
}

TEST_CASE("every operation returns a canonical value", "[static]") {
    std::array<CheckedI64, 8> scratch{};
    std::mt19937_64 rng(23);
    for (int trial = 0; trial < 500; ++trial) {
        auto a = random_acn(rng);
        auto b = random_acn(rng);
        for (auto value : {a + b, a - b, a * b, -a, a.conj(), a.mul_omega(3), a.scale(2)}) {
            REQUIRE(acn::is_canonical<CheckedI64>(value.coeffs(), value.scale_exp(), scratch));
        }
    }
}

// M12 (#25): this test was named "byte-representation" but compared no
// representation, and its 300 trials computed the same value. Now: values
// derived in different ways are == iff their (c, k) are equal, and equal
// values hash equally.
TEST_CASE("equality matches the representation, and equal values hash equally", "[static]") {
    std::mt19937_64 rng(31);
    auto same_representation = [](const Acn4& x, const Acn4& y) {
        if (x.scale_exp() != y.scale_exp())
            return false;
        for (std::size_t j = 0; j < 4; ++j)
            if (x.coeffs()[j].value() != y.coeffs()[j].value())
                return false;
        return true;
    };
    std::unordered_set<Acn4, std::hash<Acn4>> seen;
    for (int trial = 0; trial < 300; ++trial) {
        const Acn4 x = random_acn(rng, 3), y = random_acn(rng, 3);
        const Acn4 h = Acn4::inv_sqrt2();
        const Acn4 derived = ((x * h) * Acn4::sqrt2() + y) - y;  // == x, derived differently
        REQUIRE(derived == x);
        REQUIRE(same_representation(derived, x));
        REQUIRE(acn::hash_value(derived) == acn::hash_value(x));
        REQUIRE((x == y) == same_representation(x, y));
        seen.insert(derived);
        REQUIRE_FALSE(seen.insert(x).second);  // derived == x is in the set already
    }
    REQUIRE(seen.size() <= 300);
}

// L7 (#33): hash_value started with mix64(mix64(k) ^ mix64(c_0)), which is
// symmetric in k and c_0 and collapses to mix64(0) when k == c_0: 0,
// 1/sqrt2 and -sqrt2 collided, and all 20000 values (j + w)/sqrt2^j had one
// hash, which made inserting them into an unordered_set take seconds.
TEST_CASE("hash_value is not symmetric in k and c_0", "[static][hash]") {
    const Acn4 zero = Acn4::zero(), half_root = Acn4::inv_sqrt2(), minus_root = -Acn4::sqrt2();
    REQUIRE(acn::hash_value(zero) != acn::hash_value(half_root));
    REQUIRE(acn::hash_value(zero) != acn::hash_value(minus_root));
    REQUIRE(acn::hash_value(half_root) != acn::hash_value(minus_root));
    const Acn4 p = Acn4::from_ints({3, -2, -8, -1}, -3), q = Acn4::from_ints({-3, -2, -8, -1}, 3);  // (k, c_0) swapped
    REQUIRE(p != q);
    REQUIRE(acn::hash_value(p) != acn::hash_value(q));
    // Swapping two coefficients does not collide either.
    REQUIRE(acn::hash_value(Acn4::from_ints({1, 2, 0, 0}, 0)) != acn::hash_value(Acn4::from_ints({2, 1, 0, 0}, 0)));

    constexpr int kCount = 4000;
    volatile int opaque_count = kCount;
    std::unordered_set<acn::u64> hashes;
    std::unordered_set<Acn4> values;
    for (int j = 0; j < opaque_count; ++j) {
        const Acn4 v = Acn4::from_ints({j, 1, 0, 0}, static_cast<ScaleExp>(j));  // (j + w)/sqrt2^j
        hashes.insert(acn::hash_value(v));
        values.insert(v);
    }
    REQUIRE(hashes.size() == kCount);
    REQUIRE(values.size() == kCount);
}

TEST_CASE("fma_into matches naive accumulation", "[static]") {
    std::mt19937_64 rng(41);
    Acn4 acc_naive = Acn4::zero();
    Acn4 acc_fma = Acn4::zero();
    for (int i = 0; i < 20; ++i) {
        auto a = random_acn(rng, 4);
        auto b = random_acn(rng, 4);
        acc_naive = acc_naive + (a * b);
        fma_into(acc_fma, a, b);
    }
    REQUIRE(acc_naive == acc_fma);
}

TEST_CASE("fma_into is correct when d aliases a or b", "[static]") {
    // fma_into's single-canonicalize implementation reads a/b (into a
    // fresh `product` buffer and a copy of d's own coefficients) before
    // writing d's storage, so d = d + d*y and d = d + y*d must both be
    // safe even though the naive mul_into-then-add_into decomposition
    // would also have been safe here (mul_into's output can't alias its
    // inputs, but that output was never d itself).
    std::mt19937_64 rng(42);
    for (int trial = 0; trial < 50; ++trial) {
        auto x = random_acn(rng, 4);
        auto y = random_acn(rng, 4);

        auto expected = x + x * y;
        auto d = x;
        fma_into(d, d, y);
        REQUIRE(d == expected);

        auto expected2 = x + y * x;
        auto d2 = x;
        fma_into(d2, y, d2);
        REQUIRE(d2 == expected2);
    }
}

// L6 (#32): ring::mul clears its output before it reads the inputs, so
// mul_into(a, a, b) returned 0 in Release (an assert in Debug).
TEST_CASE("mul_into is correct when d aliases a or b", "[static]") {
    std::mt19937_64 rng(43);
    for (int trial = 0; trial < 50; ++trial) {
        const auto x = random_acn(rng, 4);
        const auto y = random_acn(rng, 4);
        INFO("trial " << trial);

        auto d = x;
        mul_into(d, d, y);
        REQUIRE(d == x * y);
        d = x;
        mul_into(d, y, d);
        REQUIRE(d == y * x);
        d = x;
        mul_into(d, d, d);
        REQUIRE(d == x * x);
    }
    const Acn4 a = Acn4::from_ints({1, 2, 3, 4}, 0), b = Acn4::from_ints({5, 0, 0, 1}, 0);
    Acn4 d = a;
    mul_into(d, d, b);
    REQUIRE_FALSE(d.is_zero());
    REQUIRE(d == a * b);
}

// M1 (#14): zero's canonical k is 0, and add/sub/fma_into aligned to it, so
// x + 0 lifted x = 2^64 = ((1,0,0,0), k=-128) to k = 0: its numerator was
// shifted by 2^64, which flagged overflow and returned 0.
TEST_CASE("a zero operand takes no part in the scale alignment of add, sub and fma_into", "[static][overflow]") {
    volatile ScaleExp k_big = -128, k_mid = -64, k_tiny = 124;
    const Acn4 x = Acn4::from_ints({1, 0, 0, 0}, k_big);      // 2^64
    const Acn4 root = Acn4::from_ints({1, 0, 0, 0}, k_mid);   // 2^32
    const Acn4 tiny = Acn4::from_ints({1, 0, 0, 0}, k_tiny);  // 2^-62
    const Acn4 three = Acn4::from_ints({3, 0, 0, 0}, 0);
    const Acn4 zero = Acn4::zero();
    CheckedI64::clear_overflow();

    SECTION("add and sub") {
        REQUIRE(x + zero == x);
        REQUIRE(x - zero == x);
        REQUIRE(zero + x == x);
        REQUIRE(zero - x == -x);
        REQUIRE(zero + zero == zero);
    }
    SECTION("fma_into with a zero term leaves the accumulator as it is") {
        Acn4 acc = three;
        fma_into(acc, zero, tiny);
        fma_into(acc, tiny, zero);
        REQUIRE(acc == three);
    }
    SECTION("fma_into into a zero accumulator stores the product") {
        Acn4 acc = zero;
        fma_into(acc, root, root);
        REQUIRE(acc == x);
    }
    SECTION("aliased operands") {
        Acn4 d = x;
        add_into(d, d, zero);  // d aliases a
        REQUIRE(d == x);
        sub_into(d, zero, d);  // d aliases b: d = -d
        REQUIRE(d == -x);
        Acn4 z = zero;
        add_into(z, z, x);  // the zero operand aliases d
        REQUIRE(z == x);
        fma_into(z, z, zero);
        REQUIRE(z == x);
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

namespace {

// See the H1 test below. N is 1 or 2.
template <std::size_t N>
void check_small_n_scale_parity() {
    using A = Acn<N, CheckedI64>;
    std::array<i64, N> unit{};
    unit[0] = 1;
    volatile ScaleExp opaque_one = 1;
    const ScaleExp k1 = opaque_one;
    const A root = A::from_ints(unit, static_cast<ScaleExp>(-k1));  // sqrt2, k = -1
    const A half_root = A::from_ints(unit, k1);                     // 1/sqrt2, k = 1
    const A one = A::one();
    const A zero = A::zero();
    std::array<i64, N> three_coeffs = unit;
    three_coeffs[0] = 3;
    CheckedI64::clear_overflow();

    // A zero operand and an even k gap are fine.
    REQUIRE(zero + root == root);
    REQUIRE(root + zero == root);
    REQUIRE(zero - root == -root);
    REQUIRE((root + root).scale_exp() == -3);                     // 2 sqrt2 = sqrt2^3
    REQUIRE(root + half_root == A::from_ints(three_coeffs, k1));  // 3/sqrt2
    A acc = one;
    fma_into(acc, half_root, half_root);  // 1 + 1/2
    REQUIRE(acc == A::from_ints(three_coeffs, 2));
    acc = one;
    fma_into(acc, root, half_root);  // 1 + 1
    REQUIRE(acc == one + one);

    // An odd gap between nonzero terms: x + y*sqrt2, not representable.
    REQUIRE_THROWS_AS(one + half_root, std::domain_error);
    REQUIRE_THROWS_AS(half_root + one, std::domain_error);
    REQUIRE_THROWS_AS(one - half_root, std::domain_error);
    REQUIRE_THROWS_AS(root - one, std::domain_error);
    REQUIRE_THROWS_WITH(one + root, Catch::Contains("not representable at N < 4"));
    A d = one;
    REQUIRE_THROWS_AS(add_into(d, d, half_root), std::domain_error);
    REQUIRE(d == one);  // nothing was written
    REQUIRE_THROWS_AS(sub_into(d, half_root, d), std::domain_error);
    REQUIRE(d == one);
    REQUIRE_THROWS_AS(fma_into(d, half_root, one), std::domain_error);  // 1 + 1/sqrt2
    REQUIRE(d == one);
    REQUIRE_THROWS_AS(fma_into(d, root, one), std::domain_error);  // 1 + sqrt2
    REQUIRE(d == one);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

}  // namespace

// H1 (#8): R_N has no sqrt(2) for N < 4, so an odd scale alignment cannot
// be done there. Release zeroed the operand (1 + 1/sqrt2 gave 1/sqrt2) and
// Debug aborted. Such a sum is not representable at N < 4 and now raises
// std::domain_error in every build. (Zero operands, which Debug aborted on
// in a plain Clifford product, are neutral since #14.)
TEST_CASE("N < 4: a sum of terms whose k differ by an odd amount raises domain_error", "[static]") {
    check_small_n_scale_parity<1>();
    check_small_n_scale_parity<2>();
    CheckedI64::clear_overflow();
}

// H1 (#8), the Clifford case: N = 2 is the Clifford ring, with
// 1/sqrt2 = ((1, 0), k = 1). Debug aborted on H|0> because Matrix::operator*
// aligned its zero accumulator; every sum in H S H |0> has an even k gap.
TEST_CASE("N = 2 runs the Clifford circuit H S H |0>", "[static][matrix]") {
    using A2 = Acn<2, CheckedI64>;
    using M2 = acn::Matrix<A2>;
    volatile ScaleExp opaque_one = 1;
    const A2 s = A2::from_ints({1, 0}, opaque_one);  // 1/sqrt2
    M2 h(2, 2), phase(2, 2), ket0(2, 1);
    h.at(0, 0) = s;
    h.at(0, 1) = s;
    h.at(1, 0) = s;
    h.at(1, 1) = -s;
    phase.at(0, 0) = A2::one();
    phase.at(1, 1) = A2::imag();
    ket0.at(0, 0) = A2::one();

    const M2 plus = h * ket0;
    REQUIRE(plus.at(0, 0) == s);
    REQUIRE(plus.at(1, 0) == s);
    const M2 out = h * (phase * plus);
    REQUIRE(out.at(0, 0) == A2::from_ints({1, 1}, 2));   // (1 + i)/2
    REQUIRE(out.at(1, 0) == A2::from_ints({1, -1}, 2));  // (1 - i)/2
    REQUIRE(h * h == M2::identity(2));
}

TEST_CASE("Acn<4, CheckedI64> owns no storage", "[static]") {
    // The structural guarantee: trivially copyable, so no owning member.
    // test_alloc counts the allocations of a chain of operations.
    STATIC_REQUIRE(std::is_trivially_copyable_v<Acn4>);
    STATIC_REQUIRE(sizeof(Acn4) == 4 * sizeof(i64) + sizeof(ScaleExp) + (sizeof(ScaleExp) == 4 ? 4 : 0));
}
