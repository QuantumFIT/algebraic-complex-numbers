#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <limits>
#include <random>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"
#include "acn/scratch.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;
using acn::NumberContext;

namespace {

template <std::size_t N>
void run_differential(std::mt19937_64& rng) {
    using Static = Acn<N, CheckedI64>;
    using Dyn = AcnDyn<CheckedI64>;

    std::uniform_int_distribution<i64> dist(-6, 6);
    std::uniform_int_distribution<int> op_dist(0, N >= 4 ? 6 : 4);

    auto random_value = [&]() {
        std::array<i64, N> coeffs{};
        for (auto& v : coeffs)
            v = dist(rng);
        Static s = Static::from_ints(coeffs, 0);
        Dyn d = Dyn::from_ints(static_cast<acn::u32>(N), std::span<const i64>(coeffs), 0);
        return std::pair{s, d};
    };

    auto require_equal = [](const Static& s, const Dyn& d) {
        REQUIRE(s.scale_exp() == d.scale_exp());
        auto sc = s.coeffs();
        auto dc = d.coeffs();
        REQUIRE(sc.size() == dc.size());
        for (std::size_t i = 0; i < sc.size(); ++i)
            REQUIRE(sc[i].value() == dc[i].value());
    };

    auto [as, ad] = random_value();
    require_equal(as, ad);

    int compared = 0, restarts = 0;
    for (int step = 0; step < 200; ++step) {
        auto [bs, bd] = random_value();
        require_equal(bs, bd);

        int op = op_dist(rng);
        switch (op) {
            case 0:
                as = as + bs;
                ad = ad + bd;
                break;
            case 1:
                as = as - bs;
                ad = ad - bd;
                break;
            case 2:
                as = as * bs;
                ad = ad * bd;
                break;
            case 3:
                as = -as;
                ad = -ad;
                break;
            case 4:
                as = as.conj();
                ad = ad.conj();
                break;
            case 5:
                as = as.mul_omega(3);
                ad = ad.mul_omega(3);
                break;
            case 6:
                as = as.scale(1);
                ad = ad.scale(1);
                break;
            default:
                break;
        }
        if (CheckedI64::overflow_seen()) {
            // Wrapped values are meaningless; Acn<N> and AcnDyn wrapping
            // alike would prove nothing. Start a new chain instead.
            CheckedI64::clear_overflow();
            std::tie(as, ad) = random_value();
            ++restarts;
            continue;
        }
        require_equal(as, ad);
        ++compared;
    }
    // Most steps compare values that did not overflow.
    REQUIRE(compared >= 150);
    (void)restarts;
}

}  // namespace

TEST_CASE("AcnDyn is bit-identical to Acn<N> across precisions", "[dynamic][differential]") {
    // Long chains of multiplication overflow i64 (values grow roughly
    // exponentially). M12 (#25): the comparison used to go on with wrapped
    // values after the first overflow, up to 113 of 200 steps; now a chain
    // that overflows is replaced by a new one, and only values computed
    // without an overflow are compared.
    CheckedI64::clear_overflow();
    std::mt19937_64 rng(0xD17FEED);
    run_differential<1>(rng);
    run_differential<2>(rng);
    run_differential<4>(rng);
    run_differential<8>(rng);
    run_differential<16>(rng);
    run_differential<32>(rng);
    CheckedI64::clear_overflow();
}

TEST_CASE("AcnDyn copy/move/self-assign semantics", "[dynamic]") {
    auto a = AcnDyn<CheckedI64>::from_ints(4, std::array<i64, 4>{1, 2, 3, 4}, 0);

    // Copy.
    AcnDyn<CheckedI64> b = a;
    REQUIRE(b == a);
    // Self-assign via an alias, so the compiler can't flag the source line
    // as an obvious self-assignment; this is exactly what operator=(const&)
    // must guard against.
    AcnDyn<CheckedI64>& b_ref = b;
    b = b_ref;
    REQUIRE(b == a);

    // Move.
    AcnDyn<CheckedI64> c = std::move(b);
    REQUIRE(c == a);

    AcnDyn<CheckedI64> d = AcnDyn<CheckedI64>::zero(4);
    d = std::move(c);
    REQUIRE(d == a);

    // Move a value into itself (via an alias, so the compiler can't turn
    // this into a no-op self-move warning) must not corrupt state.
    AcnDyn<CheckedI64>* self_ptr = &d;
    AcnDyn<CheckedI64>& self_ref = *self_ptr;
    d = std::move(self_ref);
    REQUIRE(d == a);
}

// L3 (#29): a moved-from AcnDyn kept its old k with zero coefficients
// (heap storage), or its whole value (inline storage). It is now zero() --
// zero at precision 1 with k = 0 -- for both storage kinds, so it compares,
// hashes and round-trips like zero() and can be reused as an accumulator.
TEST_CASE("AcnDyn moved-from values are zero() for inline and heap storage", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    volatile acn::ScaleExp opaque_k = 3;
    const acn::ScaleExp k = opaque_k;
    for (acn::u32 n : {acn::u32{8}, acn::u32{16}}) {  // inline, heap
        CAPTURE(n);
        std::vector<i64> coeffs(n, 0);
        coeffs[0] = 1;
        const Dyn value = Dyn::from_ints(n, coeffs, k);  // 1/sqrt2^3

        auto require_zero = [&](Dyn& moved_from) {
            REQUIRE(moved_from.precision() == 1);
            REQUIRE(moved_from.scale_exp() == 0);
            REQUIRE(moved_from.is_zero());
            REQUIRE(moved_from == Dyn::zero());
            REQUIRE(acn::hash_value(moved_from) == acn::hash_value(Dyn::zero()));
            const auto decoded = acn::deserialize_dyn<CheckedI64>(acn::serialize_dyn(moved_from));
            REQUIRE(decoded.has_value());
            REQUIRE(*decoded == moved_from);
            moved_from += Dyn::one(16);
            REQUIRE(moved_from.precision() == 16);
            REQUIRE(moved_from == Dyn::one(16));
        };

        Dyn source = value;
        Dyn constructed = std::move(source);
        REQUIRE(constructed == value);
        require_zero(source);

        source = value;
        Dyn assigned = Dyn::one(4);
        assigned = std::move(source);
        REQUIRE(assigned == value);
        require_zero(source);
    }
}

TEST_CASE("AcnDyn small-buffer-optimization boundary: n=8 inline, n=16 heap", "[dynamic]") {
    auto inline_value = AcnDyn<CheckedI64>::one(8);
    auto heap_value = AcnDyn<CheckedI64>::one(16);
    REQUIRE(inline_value.precision() == 8);
    REQUIRE(heap_value.precision() == 16);

    // one() + one() == 2, which canonicalizes to numerator 1 at k=-2 (the
    // same "2 = (1,0,...), k=-2" shape as the static-type canonical test).
    auto inline_sum = inline_value + inline_value;
    auto heap_sum = heap_value + heap_value;
    REQUIRE(inline_sum.coeffs()[0].value() == 1);
    REQUIRE(inline_sum.scale_exp() == -2);
    REQUIRE(heap_sum.coeffs()[0].value() == 1);
    REQUIRE(heap_sum.scale_exp() == -2);
    REQUIRE(inline_sum.is_integer());
    REQUIRE(heap_sum.is_integer());

    // Copies at both sizes round-trip correctly.
    auto inline_copy = inline_value;
    auto heap_copy = heap_value;
    REQUIRE(inline_copy == inline_value);
    REQUIRE(heap_copy == heap_value);
}

TEST_CASE("NumberContext factories agree with AcnDyn free factories", "[dynamic]") {
    NumberContext<CheckedI64> ctx(4);
    REQUIRE(ctx.zero() == AcnDyn<CheckedI64>::zero(4));
    REQUIRE(ctx.one() == AcnDyn<CheckedI64>::one(4));
    REQUIRE(ctx.sqrt2() == AcnDyn<CheckedI64>::sqrt2(4));
    REQUIRE((ctx.inv_sqrt2() * ctx.sqrt2()) == ctx.one());
}

TEST_CASE("AcnDyn fma_into matches naive accumulation", "[dynamic]") {
    std::mt19937_64 rng(77);
    std::uniform_int_distribution<i64> dist(-4, 4);
    auto random_value = [&]() {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        return AcnDyn<CheckedI64>::from_ints(4, coeffs, 0);
    };

    AcnDyn<CheckedI64> acc_naive = AcnDyn<CheckedI64>::zero(4);
    AcnDyn<CheckedI64> acc_fma = AcnDyn<CheckedI64>::zero(4);
    for (int i = 0; i < 20; ++i) {
        auto a = random_value();
        auto b = random_value();
        acc_naive = acc_naive + (a * b);
        fma_into(acc_fma, a, b);
    }
    REQUIRE(acc_naive == acc_fma);
}

TEST_CASE("AcnDyn fma_into is correct when d aliases a or b", "[dynamic]") {
    std::mt19937_64 rng(78);
    std::uniform_int_distribution<i64> dist(-4, 4);
    auto random_value = [&]() {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        return AcnDyn<CheckedI64>::from_ints(4, coeffs, 0);
    };

    for (int trial = 0; trial < 50; ++trial) {
        auto x = random_value();
        auto y = random_value();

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

// L6 (#32): see the Acn<N> test in test_static.cpp. n = 4 is inline, and
// n = 16 is on the heap, where the aliased product goes through scratch.
TEST_CASE("AcnDyn mul_into is correct when d aliases a or b", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    const acn::u32 n = GENERATE(4u, 16u);
    std::mt19937_64 rng(79);
    std::uniform_int_distribution<i64> dist(-4, 4);
    auto random_value = [&]() {
        std::vector<i64> coeffs(n);
        for (auto& c : coeffs)
            c = dist(rng);
        return Dyn::from_ints(n, coeffs, 0);
    };

    for (int trial = 0; trial < 50; ++trial) {
        const auto x = random_value();
        const auto y = random_value();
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
}

// L6 (#32): the factories only asserted their minimum precision. In
// Release imag(1) returned 1, sqrt2(2) returned 1 - i, and NumberContext(0)
// made n = 1 values.
TEST_CASE("AcnDyn factories reject a precision without their constant", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    volatile acn::u32 opaque_one = 1;
    const acn::u32 n1 = opaque_one, n2 = 2 * n1, n4 = 4 * n1;
    REQUIRE_THROWS_AS(Dyn::imag(n1), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::sqrt2(n1), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::sqrt2(n2), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::inv_sqrt2(n1), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::inv_sqrt2(n2), std::invalid_argument);
    REQUIRE_THROWS_WITH(Dyn::sqrt2(n2), "acn: sqrt2(n) requires n >= 4");
    REQUIRE(Dyn::imag(n2) == Dyn::omega(n2, 1));
    REQUIRE(Dyn::imag(n2) * Dyn::imag(n2) == -Dyn::one(n2));
    REQUIRE(Dyn::sqrt2(n4) * Dyn::inv_sqrt2(n4) == Dyn::one(n4));

    REQUIRE_THROWS_AS(NumberContext<CheckedI64>(n1 - 1), std::invalid_argument);
    const NumberContext<CheckedI64> ctx2(n2);
    REQUIRE_THROWS_AS(ctx2.sqrt2(), std::invalid_argument);
    REQUIRE_THROWS_AS(ctx2.inv_sqrt2(), std::invalid_argument);
    REQUIRE(ctx2.imag() == Dyn::imag(n2));
    REQUIRE_THROWS_AS(NumberContext<CheckedI64>(n1).imag(), std::invalid_argument);
}

// M6 (#19): n was never checked. For an n that is not a power of two,
// Z[x]/(x^n+1) has zero divisors: at n = 3, 1 - w + w^2 is exactly 0 but
// was not is_zero(). n = 0 silently became 1, widen(0) wrote out of bounds,
// and narrow(0) and narrow(m > n) divided by zero.
TEST_CASE("AcnDyn rejects a precision that is not a power of two in [1, 2^30]", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    volatile acn::u32 opaque_zero = 0;
    const acn::u32 n0 = opaque_zero;
    const std::vector<acn::u32> invalid{n0, n0 + 3, n0 + 5, n0 + 12, n0 + Dyn::kMaxPrecision + 1,
                                        n0 + 2 * Dyn::kMaxPrecision};
    for (const acn::u32 n : invalid) {
        INFO("n = " << n);
        REQUIRE_FALSE(Dyn::is_valid_precision(n));
        REQUIRE_THROWS_AS(Dyn(n), std::invalid_argument);
        REQUIRE_THROWS_AS(Dyn::zero(n), std::invalid_argument);
        REQUIRE_THROWS_AS(Dyn::one(n), std::invalid_argument);
        REQUIRE_THROWS_AS(Dyn::omega(n, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(Dyn::imag(n), std::invalid_argument);
        REQUIRE_THROWS_AS(Dyn::sqrt2(n), std::invalid_argument);
        REQUIRE_THROWS_AS(Dyn::inv_sqrt2(n), std::invalid_argument);
        REQUIRE_THROWS_AS(NumberContext<CheckedI64>(n), std::invalid_argument);
    }
    REQUIRE_THROWS_WITH(Dyn(n0 + 3), "acn: AcnDyn precision n must be a power of two in [1, 2^30]");
    REQUIRE(Dyn::is_valid_precision(n0 + 1));
    REQUIRE(Dyn::is_valid_precision(n0 + Dyn::kMaxPrecision));

    // The MWE's n = 3 and n = 12 zeros, and a coefficient count that does
    // not match n.
    const std::vector<i64> three{1, -1, 1};
    REQUIRE_THROWS_AS(Dyn::from_ints(n0 + 3, three, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(NumberContext<CheckedI64>(n0 + 12), std::invalid_argument);
    const std::vector<CheckedI64> three_coeffs{1, -1, 1};
    REQUIRE_THROWS_AS(Dyn::from_coeffs(three_coeffs, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::from_coeffs(std::span<const CheckedI64>(), 0), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::from_ints(n0 + 4, three, 0), std::invalid_argument);
    REQUIRE_THROWS_AS(Dyn::from_coeffs(n0 + 2, three_coeffs, 0), std::invalid_argument);

    // widen(m) needs a power of two m >= n, narrow(m) one <= n.
    const Dyn a = Dyn::from_ints(4, std::array<i64, 4>{1, 2, 3, 4}, 0);
    for (const acn::u32 m : {n0, n0 + 2, n0 + 6, n0 + 12, n0 + 2 * Dyn::kMaxPrecision})
        REQUIRE_THROWS_AS(a.widen(m), std::invalid_argument);
    for (const acn::u32 m : {n0, n0 + 3, n0 + 8, n0 + 16})
        REQUIRE_THROWS_AS(a.narrow(m), std::invalid_argument);
    REQUIRE(a.widen(n0 + 4) == a);
    REQUIRE(a.widen(n0 + 16).narrow(n0 + 4) == a);
    REQUIRE(a.narrow(n0 + 4) == a);
    REQUIRE_FALSE(a.narrow(n0 + 2).has_value());
}

// M12 (#25): see the Acn<N> test in test_static.cpp.
TEST_CASE("AcnDyn is_real is exact for coefficients at the i64 limits and never flags overflow",
          "[dynamic][overflow]") {
    using Dyn = AcnDyn<CheckedI64>;
    volatile i64 min = std::numeric_limits<i64>::min();
    const i64 max = std::numeric_limits<i64>::max();
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(Dyn::from_ints(4, std::array<i64, 4>{0, min, 0, min}, 0).is_real());
    REQUIRE_FALSE(Dyn::from_ints(2, std::array<i64, 2>{1, min}, 0).is_real());
    REQUIRE(Dyn::from_ints(4, std::array<i64, 4>{min, max, 0, -max}, 0).is_real());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// M2 (#15): see the Acn<N> test in test_static.cpp.
TEST_CASE("AcnDyn is_integer is exact for large values and never flags overflow", "[dynamic][overflow]") {
    using Dyn = AcnDyn<CheckedI64>;
    volatile acn::ScaleExp k64 = -128;
    const Dyn big = Dyn::from_ints(4, std::array<i64, 4>{1, 0, 0, 0}, k64);  // 2^64
    CheckedI64::clear_overflow();
    REQUIRE(big.is_integer());
    REQUIRE((-big).is_integer());
    REQUIRE(Dyn::one(16).scale(40000).is_integer());          // 2^20000
    REQUIRE_FALSE(big.scale(1).is_integer());                 // sqrt2 * 2^64
    REQUIRE_FALSE(Dyn::omega(4, 1).scale(128).is_integer());  // w * 2^64
    REQUIRE_FALSE(Dyn::imag(16).scale(128).is_integer());     // i * 2^64
    REQUIRE_FALSE(Dyn::from_ints(2, std::array<i64, 2>{1, 1}, k64).is_integer());  // (1 + i) * 2^64
    REQUIRE_FALSE(Dyn::from_ints(2, std::array<i64, 2>{1, 0}, -1).is_integer());   // sqrt2
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

// M1 (#14): see the Acn<N> test in test_static.cpp. n = 4 is inline and
// n = 16 is on the heap, where the zero-operand path reuses d's storage.
TEST_CASE("AcnDyn: a zero operand takes no part in the scale alignment of add, sub and fma_into",
          "[dynamic][overflow]") {
    using Dyn = AcnDyn<CheckedI64>;
    const acn::u32 n = GENERATE(4u, 16u);
    volatile acn::ScaleExp k_big = -128, k_mid = -64, k_tiny = 124;
    auto power_of_two = [&](acn::ScaleExp k) {
        std::vector<i64> coeffs(n, 0);
        coeffs[0] = 1;
        return Dyn::from_ints(n, coeffs, k);
    };
    const Dyn x = power_of_two(k_big);      // 2^64
    const Dyn root = power_of_two(k_mid);   // 2^32
    const Dyn tiny = power_of_two(k_tiny);  // 2^-62
    const Dyn three = Dyn::one(n) + Dyn::one(n) + Dyn::one(n);
    const Dyn zero = Dyn::zero(n);
    CheckedI64::clear_overflow();

    REQUIRE(x + zero == x);
    REQUIRE(x - zero == x);
    REQUIRE(zero + x == x);
    REQUIRE(zero - x == -x);

    Dyn acc = three;
    fma_into(acc, zero, tiny);
    fma_into(acc, tiny, zero);
    REQUIRE(acc == three);

    acc = zero;
    fma_into(acc, root, root);
    REQUIRE(acc == x);

    Dyn d = Dyn::one(n);
    const auto* storage = d.coeffs().data();
    add_into(d, x, zero);
    REQUIRE(d == x);
    sub_into(d, zero, d);  // d aliases b: d = -d
    REQUIRE(d == -x);
    add_into(d, d, zero);  // d aliases a
    REQUIRE(d == -x);
    REQUIRE(d.coeffs().data() == storage);  // no reallocation

    REQUIRE_FALSE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

// H2 (#9): operands of different precisions were only asserted equal. In
// Release one(4) + imag(16) returned 1, one(4) == 1 + w^5 (n = 16) was
// true while the reverse was false, imag(16) * one(4) read past the inline
// buffer, and fma_into into a default-constructed AcnDyn returned 0. The
// narrower operand is now widened to the larger precision, which the
// result has.
TEST_CASE("AcnDyn binary operations widen the operand of lower precision", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    volatile acn::u32 opaque_four = 4;
    const acn::u32 n4 = opaque_four, n16 = 4 * n4;
    const Dyn one4 = Dyn::one(n4), i4 = Dyn::imag(n4), i16 = Dyn::imag(n16);
    const Dyn x16 = Dyn::one(n16) + Dyn::omega(n16, 5);  // 1 + w^5
    CheckedI64::clear_overflow();

    const Dyn sum = one4 + i16;
    REQUIRE(sum.precision() == n16);
    REQUIRE(sum == Dyn::one(n16) + i16);
    REQUIRE(i16 + one4 == sum);
    REQUIRE(one4 - i16 == Dyn::one(n16) - i16);
    REQUIRE(i16 - one4 == i16 - Dyn::one(n16));

    REQUIRE_FALSE(one4 == x16);
    REQUIRE_FALSE(x16 == one4);
    REQUIRE(one4 != x16);
    REQUIRE(one4 == Dyn::one(n16));
    REQUIRE(Dyn::one(n16) == one4);
    REQUIRE(Dyn::omega(n4, 1) == Dyn::omega(n16, 4));
    REQUIRE(Dyn::omega(n16, 4) == Dyn::omega(n4, 1));
    REQUIRE_FALSE(Dyn::omega(n16, 2) == Dyn::omega(n4, 1));

    const Dyn product = i16 * one4;
    REQUIRE(product.precision() == n16);
    REQUIRE(product == i16);
    REQUIRE(one4 * x16 == x16);
    REQUIRE(i4 * x16 == Dyn::imag(n16) * x16);

    Dyn acc;  // default-constructed: zero at precision 1
    fma_into(acc, one4, i4);
    REQUIRE(acc.precision() == n4);
    REQUIRE(acc == i4);
    fma_into(acc, i4, x16);  // i + i * (1 + w^5), the accumulator widens to 16
    REQUIRE(acc.precision() == n16);
    REQUIRE(acc == i16 + i16 * x16);

    // A destination of yet another precision takes the result's.
    Dyn d = Dyn::zero(2 * n16);
    add_into(d, one4, i16);
    REQUIRE(d.precision() == n16);
    REQUIRE(d == sum);
    mul_into(d, x16, i4);
    REQUIRE(d.precision() == n16);
    REQUIRE(d == x16 * i16);

    // d aliasing the narrower operand.
    d = one4;
    add_into(d, d, i16);
    REQUIRE(d == sum);
    d = one4;
    mul_into(d, x16, d);
    REQUIRE(d == x16);
    d = i4;
    fma_into(d, d, x16);  // i + i * (1 + w^5)
    REQUIRE(d == i16 + i16 * x16);
    d = i4;
    fma_into(d, x16, d);
    REQUIRE(d == i16 + x16 * i16);

    // divide_exact and divide_by_unit widen too.
    const Dyn one_plus_i = one4 + i4;
    const auto quotient = acn::divide_exact(x16 * one_plus_i, one_plus_i);
    REQUIRE(quotient.has_value());
    REQUIRE(quotient->precision() == n16);
    REQUIRE(*quotient == x16);
    const auto quotient4 = acn::divide_exact(one_plus_i * i4, i16);
    REQUIRE(quotient4.has_value());
    REQUIRE(quotient4->precision() == n16);
    REQUIRE(*quotient4 == one_plus_i);
    REQUIRE(acn::divide_by_unit(x16, Dyn::omega(n4, 1)) == x16.mul_omega(-4));
    REQUIRE(acn::divide_by_unit(Dyn::omega(n4, 1), Dyn::omega(n16, 1)) == Dyn::omega(n16, 3));
    REQUIRE(acn::divide_by_unit(Dyn::omega(n4, 1), Dyn::omega(n16, 1)).precision() == n16);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

namespace {

// A canonical AcnDyn value at precision n with small coefficients and k.
AcnDyn<CheckedI64> small_dyn_value(std::mt19937_64& rng, acn::u32 n, bool odd_k_allowed = true) {
    std::uniform_int_distribution<i64> coeff(-3, 3);
    std::uniform_int_distribution<int> k(-3, 3);
    std::vector<i64> c(n);
    for (auto& v : c)
        v = coeff(rng);
    const int scale = k(rng);
    return AcnDyn<CheckedI64>::from_ints(n, c, static_cast<acn::ScaleExp>(odd_k_allowed ? scale : 2 * scale));
}

}  // namespace

// H2 (#9): with mixed precisions, each operation equals the same operation
// on both operands widened to the larger precision, and == and <=> agree
// with == and <=> on the operands widened to one common precision (so <=>
// is a total order on values, consistent with ==, at every precision).
TEST_CASE("AcnDyn mixed-precision operations agree with operations on widened operands", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    const std::array<acn::u32, 5> precisions{1, 2, 4, 8, 16};
    std::mt19937_64 rng(0x5EED2B);
    std::uniform_int_distribution<std::size_t> pick(0, precisions.size() - 1);
    CheckedI64::clear_overflow();

    for (int trial = 0; trial < 2000; ++trial) {
        const acn::u32 na = precisions[pick(rng)], nb = precisions[pick(rng)], nd = precisions[pick(rng)];
        const Dyn a = small_dyn_value(rng, na), b = small_dyn_value(rng, nb);
        INFO("trial " << trial << ": a = " << a << ", b = " << b);

        // == and <=> against the operands widened to 32 (one precision >= 4).
        const Dyn a32 = a.widen(32), b32 = b.widen(32);
        REQUIRE((a == b) == (a32 == b32));
        REQUIRE((a <=> b) == (a32 <=> b32));
        REQUIRE((a <=> b32) == (a32 <=> b32));
        REQUIRE(a == a32);
        REQUIRE(std::is_eq(a <=> a32));

        // Arithmetic: the result has the larger precision m, computed here
        // at w = max(m, 4), where every sum is representable. Below 4 a sum
        // of nonzero terms whose k differ by an odd amount needs sqrt(2)
        // (H1, #8) and has precision 4.
        const acn::u32 m = std::max(na, nb), w = std::max(m, 4u);
        const Dyn wa = a.widen(w), wb = b.widen(w);
        const bool sum_needs_root = !a.is_zero() && !b.is_zero() && (a.scale_exp() - b.scale_exp()) % 2 != 0;
        const acn::u32 sum_precision = m < 4 && sum_needs_root ? 4 : m;
        const Dyn sum = a + b, difference = a - b, product = a * b;
        REQUIRE(sum.precision() == sum_precision);
        REQUIRE(sum == wa + wb);
        REQUIRE(difference.precision() == sum_precision);
        REQUIRE(difference == wa - wb);
        REQUIRE(product.precision() == m);
        REQUIRE(product == wa * wb);

        const Dyn d0 = small_dyn_value(rng, nd);
        const acn::u32 md = std::max(m, nd), wd = std::max(md, 4u);
        const bool fma_needs_root = !d0.is_zero() && !a.is_zero() && !b.is_zero() &&
                                    (d0.scale_exp() - a.scale_exp() - b.scale_exp()) % 2 != 0;
        Dyn d = d0;
        fma_into(d, a, b);
        Dyn expected = d0.widen(wd);
        fma_into(expected, a.widen(wd), b.widen(wd));
        REQUIRE(d.precision() == (md < 4 && fma_needs_root ? 4 : md));
        REQUIRE(d == expected);
        REQUIRE(d == d0 + a * b);

        if (!b.is_zero()) {
            const auto quotient = acn::divide_exact(product, b);
            REQUIRE(quotient.has_value());
            REQUIRE(quotient->precision() == m);
            REQUIRE(*quotient == a);
        }
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// H2 (#9): at n = 2, a value with both coefficients odd has a different
// canonical form from n = 4 on: 1 + i = ((1, 1), k = 0) at n = 2 widens to
// sqrt2 * w8 = ((0, 1, 0, 0), k = -1) at n = 4.
TEST_CASE("AcnDyn n = 2 values whose numerator 1 + i divides compare equal to their widenings", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    const Dyn one_plus_i = Dyn::from_ints(2, std::array<i64, 2>{1, 1}, 0);
    const Dyn root8 = Dyn::from_ints(4, std::array<i64, 4>{0, 1, 0, 0}, -1);
    REQUIRE(one_plus_i.widen(4).scale_exp() == -1);
    REQUIRE(one_plus_i == root8);
    REQUIRE(root8 == one_plus_i);
    REQUIRE(std::is_eq(one_plus_i <=> root8));
    REQUIRE(one_plus_i == root8.widen(16));
    REQUIRE(one_plus_i + Dyn::one(4) == Dyn::from_ints(4, std::array<i64, 4>{2, 0, 1, 0}, 0));

    // <=> at n = 2 orders like the n = 4 forms: 1 + i has the smaller k
    // there, although ((1, 1), 0) > ((1, 0), 0) componentwise.
    const Dyn one2 = Dyn::one(2);
    REQUIRE(one_plus_i < one2);
    REQUIRE((one_plus_i <=> one2) == (root8 <=> Dyn::one(4)));
    REQUIRE(one_plus_i > -one_plus_i.widen(8));
}

// L7 (#33): == compares AcnDyn values across precisions (#9), so the hash
// must not depend on the precision either: a value and its widenings hash
// equally, and an unordered container that mixes precisions keeps one
// element per value.
TEST_CASE("AcnDyn hash_value depends only on the value, not on the precision", "[dynamic][hash]") {
    using Dyn = AcnDyn<CheckedI64>;
    const std::array<acn::u32, 4> precisions{1, 2, 4, 8};
    std::mt19937_64 rng(0x4A54);
    std::uniform_int_distribution<std::size_t> pick(0, precisions.size() - 1);
    std::unordered_set<Dyn> mixed, at_32;
    for (int trial = 0; trial < 500; ++trial) {
        const Dyn x = small_dyn_value(rng, precisions[pick(rng)]);
        INFO("x = " << x);
        for (acn::u32 m = x.precision(); m <= 32; m *= 2) {
            REQUIRE(acn::hash_value(x.widen(m)) == acn::hash_value(x));
            REQUIRE(std::hash<Dyn>{}(x.widen(m)) == std::hash<Dyn>{}(x));
            mixed.insert(x.widen(m));
        }
        at_32.insert(x.widen(32));
    }
    REQUIRE(mixed.size() == at_32.size());
    for (const Dyn& v : mixed)
        REQUIRE(at_32.count(v) == 1);

    // 1 + i at n = 2 is sqrt2 * w8 = ((0, 1, 0, 0), k = -1) from n = 4 on.
    const Dyn one_plus_i = Dyn::from_ints(2, std::array<i64, 2>{1, 1}, 0);
    const Dyn root8 = Dyn::from_ints(4, std::array<i64, 4>{0, 1, 0, 0}, -1);
    REQUIRE(acn::hash_value(one_plus_i) == acn::hash_value(root8));
    REQUIRE(acn::hash_value(Dyn::zero(1)) == acn::hash_value(Dyn::zero(16)));

    // The family that had a single hash (see the Acn<N> test).
    std::unordered_set<acn::u64> hashes;
    for (int j = 0; j < 1000; ++j)
        hashes.insert(acn::hash_value(Dyn::from_ints(4, std::array<i64, 4>{j, 1, 0, 0}, j)));
    REQUIRE(hashes.size() == 1000);
    REQUIRE(acn::hash_value(Dyn::zero(4)) != acn::hash_value(Dyn::inv_sqrt2(4)));
}

// H1 (#8): for n < 4 an odd scale alignment multiplied the operand by
// 1 - i (n = 2) or 0 (n = 1) in Release: 1 + 1/sqrt2 came out as
// 1.41 - 0.71i. Such a sum is not representable at n < 4, so it is
// computed at n = 4, the smallest precision with sqrt(2).
TEST_CASE("AcnDyn n < 4: a sum of terms whose k differ by an odd amount is computed at n = 4", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    const acn::u32 n = GENERATE(1u, 2u);
    volatile acn::ScaleExp opaque_one = 1;
    std::vector<i64> unit(n, 0);
    unit[0] = 1;
    const Dyn half_root = Dyn::from_ints(n, unit, opaque_one);  // 1/sqrt2
    const Dyn one = Dyn::one(n);
    const Dyn one4 = Dyn::one(4), half_root4 = Dyn::inv_sqrt2(4);
    CheckedI64::clear_overflow();

    const Dyn sum = one + half_root;
    REQUIRE(sum.precision() == 4);
    REQUIRE(sum == one4 + half_root4);
    REQUIRE(sum.to_complex().real() == Approx(1.0 + 1.0 / std::sqrt(2.0)));
    REQUIRE(half_root - one == half_root4 - one4);
    REQUIRE((half_root - one).precision() == 4);
    Dyn d = one;
    fma_into(d, half_root, one);  // 1 + 1/sqrt2
    REQUIRE(d.precision() == 4);
    REQUIRE(d == sum);
    d = half_root;
    fma_into(d, one, one);  // d aliases neither, but its k is the odd one
    REQUIRE(d == sum);
    d = one;
    fma_into(d, d, half_root);  // d aliases a: 1 + 1/sqrt2
    REQUIRE(d == sum);

    // With n = 1 and n = 2 mixed, too, and with sqrt2 itself (k = -1).
    const Dyn root = Dyn::from_ints(n, unit, -opaque_one);
    REQUIRE(Dyn::one(1) + root == one4 + Dyn::sqrt2(4));
    REQUIRE(root - Dyn::imag(2) == Dyn::sqrt2(4) - Dyn::imag(4));

    // A zero operand and an even k gap stay at n.
    REQUIRE(Dyn::zero(n) + half_root == half_root);
    REQUIRE((Dyn::zero(n) + half_root).precision() == n);
    d = one;
    fma_into(d, half_root, half_root);  // 1 + 1/2
    std::vector<i64> three(n, 0);
    three[0] = 3;
    REQUIRE(d.precision() == n);
    REQUIRE(d == Dyn::from_ints(n, three, 2));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("AcnDyn scratch buffers reach a stable capacity (amortized zero allocation)",
          "[dynamic][scratch]") {
    using acn::detail::scratch_capacity;
    using acn::detail::ScratchTag;

    // n = 32 is well above kInlineN (8), so every operation below goes
    // through the heap/scratch path this test is checking.
    constexpr acn::u32 n = 32;
    std::mt19937_64 rng(88);
    std::uniform_int_distribution<i64> dist(-6, 6);
    auto random_value = [&]() {
        std::array<i64, n> coeffs{};
        for (auto& v : coeffs)
            v = dist(rng);
        return AcnDyn<CheckedI64>::from_ints(n, std::span<const i64>(coeffs), 0);
    };

    auto run_workload = [&](int iterations) {
        AcnDyn<CheckedI64> acc = AcnDyn<CheckedI64>::zero(n);
        for (int i = 0; i < iterations; ++i) {
            auto a = random_value();
            auto b = random_value();
            acc = acc + a - b;
            acc = acc * a;
            fma_into(acc, a, b);
            auto normed = acc.norm2();
            (void)normed;
            // sqrt2(n) has an odd canonical k (-1), so adding it forces
            // align_and_combine's odd-delta branch -- and therefore the
            // Sqrt2Rotated/Sqrt2Scratch slots -- to actually run at least
            // once per iteration, not just the even (shift_left-only) path.
            acc = acc + AcnDyn<CheckedI64>::sqrt2(n);
        }
        return acc;
    };

    // Warm up every scratch Tag this workload touches to its steady-state
    // size, then record capacities.
    auto acc = run_workload(5);

    std::size_t cap_ca = scratch_capacity<CheckedI64, ScratchTag::AlignCa>();
    std::size_t cap_cb = scratch_capacity<CheckedI64, ScratchTag::AlignCb>();
    std::size_t cap_rot = scratch_capacity<CheckedI64, ScratchTag::Sqrt2Rotated>();
    std::size_t cap_s2s = scratch_capacity<CheckedI64, ScratchTag::Sqrt2Scratch>();
    std::size_t cap_fp = scratch_capacity<CheckedI64, ScratchTag::FmaProduct>();
    std::size_t cap_fa = scratch_capacity<CheckedI64, ScratchTag::FmaAccumulator>();

    REQUIRE(cap_ca >= n);
    REQUIRE(cap_cb >= n);
    REQUIRE(cap_rot >= n);
    REQUIRE(cap_s2s >= n);
    REQUIRE(cap_fp >= n);
    REQUIRE(cap_fa >= n);

    // Run substantially more of the same workload (same n, so no slot
    // should ever need to grow again) and confirm every capacity is
    // unchanged -- the amortized-zero-allocation property.
    (void)run_workload(500);
    (void)acc;

    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::AlignCa>() == cap_ca);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::AlignCb>() == cap_cb);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::Sqrt2Rotated>() == cap_rot);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::Sqrt2Scratch>() == cap_s2s);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::FmaProduct>() == cap_fp);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::FmaAccumulator>() == cap_fa);
}

namespace {

// The raw state of a value: equal iff the coefficients and k are
// bit-identical (== would treat equal values at different precisions as
// equal, and a value computed after an overflow is meaningless anyway).
template <class Int>
void require_same_state(const AcnDyn<Int>& x, const AcnDyn<Int>& y) {
    REQUIRE(x.precision() == y.precision());
    REQUIRE(x.scale_exp() == y.scale_exp());
    for (std::size_t j = 0; j < x.coeffs().size(); ++j)
        REQUIRE(x.coeffs()[j] == y.coeffs()[j]);
}

// x op= y against the binary operator x op y it replaced (#47): the same
// coefficients, k, precision and overflow flag, also when x aliases y.
// Returns how many of the six operations flagged overflow.
template <class Int>
int require_compound_matches_binary(const AcnDyn<Int>& x, const AcnDyn<Int>& y) {
    using Dyn = AcnDyn<Int>;
    int flagged = 0;
    for (int op = 0; op < 3; ++op) {
        CAPTURE(op);
        for (bool aliased : {false, true}) {
            CAPTURE(aliased);
            const Dyn& rhs = aliased ? x : y;
            Int::clear_overflow();
            const Dyn expected = op == 0 ? x + rhs : op == 1 ? x - rhs : x * rhs;
            const bool expected_flag = Int::overflow_seen();
            Int::clear_overflow();
            Dyn actual = x;
            if (aliased) {
                if (op == 0)
                    actual += actual;
                else if (op == 1)
                    actual -= actual;
                else
                    actual *= actual;
            } else if (op == 0) {
                actual += rhs;
            } else if (op == 1) {
                actual -= rhs;
            } else {
                actual *= rhs;
            }
            REQUIRE(Int::overflow_seen() == expected_flag);
            require_same_state(actual, expected);
            flagged += expected_flag ? 1 : 0;
        }
    }
    Int::clear_overflow();
    return flagged;
}

template <class Int>
AcnDyn<Int> random_dyn(std::mt19937_64& rng, acn::u32 n, i64 lo, i64 hi) {
    std::uniform_int_distribution<i64> dist(lo, hi);
    std::uniform_int_distribution<int> k_dist(-3, 3);
    std::vector<i64> c(n);
    for (auto& v : c)
        v = dist(rng);
    return AcnDyn<Int>::from_ints(n, c, k_dist(rng));
}

template <class Int>
void run_compound_differential() {
    std::mt19937_64 rng(47);
    const acn::u32 precisions[] = {1, 2, 4, 8, 16, 32};
    for (acn::u32 nx : precisions)
        for (acn::u32 ny : precisions)
            for (int trial = 0; trial < 8; ++trial) {
                CAPTURE(nx, ny, trial);
                const auto x = random_dyn<Int>(rng, nx, -9, 9);
                const auto y = trial == 0 ? AcnDyn<Int>::zero(ny) : random_dyn<Int>(rng, ny, -9, 9);
                require_compound_matches_binary(x, y);
                require_compound_matches_binary(y, x);
            }
}

}  // namespace

TEST_CASE("AcnDyn +=, -= and *= match the binary operators", "[dynamic][differential]") {
    run_compound_differential<CheckedI64>();
#if defined(ACN_WITH_GMP)
    run_compound_differential<acn::BigInt>();
#endif
}

// Coefficients at and near the i64 limits, where the scale alignment, the
// sum and the product overflow or just fit: the compound forms must set
// the flag exactly when the binary operators do.
TEST_CASE("AcnDyn compound assignment flags overflow exactly like the binary operators", "[dynamic][overflow]") {
    using Dyn = AcnDyn<CheckedI64>;
    constexpr i64 kMax = std::numeric_limits<i64>::max();
    constexpr i64 kMin = std::numeric_limits<i64>::min();
    const i64 edges[] = {kMin, kMin + 1, kMin / 2, kMin / 2 - 1, -1, 1, kMax / 2, kMax / 2 + 1, kMax - 1, kMax};
    int flagged = 0, cases = 0;
    for (acn::u32 n : {acn::u32{1}, acn::u32{4}, acn::u32{16}}) {
        for (i64 a : edges)
            for (i64 b : edges)
                for (acn::ScaleExp kb : {0, 1, 2, -2}) {
                    CAPTURE(n, a, b, kb);
                    std::vector<i64> ca(n, 0), cb(n, 0);
                    ca[0] = a;
                    ca[n - 1] = n > 1 ? 1 : a;
                    cb[0] = b;
                    if (n >= 4)
                        cb[n / 2] = b;
                    // n = 1 cannot hold sqrt(2): an odd kb would move the sum to n = 4.
                    const acn::ScaleExp k = n < 4 && kb % 2 != 0 ? kb + 1 : kb;
                    CheckedI64::clear_overflow();
                    const Dyn x = Dyn::from_ints(n, ca, 0);
                    const Dyn y = Dyn::from_ints(n, cb, k);
                    REQUIRE_FALSE(CheckedI64::overflow_seen());
                    flagged += require_compound_matches_binary(x, y);
                    cases += 6;
                }
    }
    // Both outcomes occur, so the comparison means something.
    REQUIRE(flagged > 0);
    REQUIRE(flagged < cases);
    CheckedI64::clear_overflow();
}

// A k that leaves ScaleExp's range throws before *this is written, as it
// did when x *= y assigned a temporary.
TEST_CASE("AcnDyn *= with an out-of-range k throws and leaves the value unchanged", "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    for (acn::u32 n : {acn::u32{4}, acn::u32{16}}) {
        std::vector<i64> c(n, 0);
        c[0] = 3;
        c[1] = 1;
        const Dyn big_k = Dyn::from_ints(n, c, std::numeric_limits<acn::ScaleExp>::max());
        Dyn x = big_k;
        REQUIRE_THROWS_AS(x *= big_k, std::overflow_error);
        require_same_state(x, big_k);
        REQUIRE_THROWS_AS(x *= x, std::overflow_error);
        require_same_state(x, big_k);
    }
}

namespace {

template <class Int>
void run_move_round_trip(i64 scale) {
    using Dyn = AcnDyn<Int>;
    for (acn::u32 n : {acn::u32{1}, acn::u32{2}, acn::u32{4}, acn::u32{8}, acn::u32{16}, acn::u32{32}}) {
        for (acn::u32 dst_n : {acn::u32{1}, acn::u32{8}, acn::u32{32}}) {
            CAPTURE(n, dst_n);
            std::vector<Int> c(n);
            for (acn::u32 j = 0; j < n; ++j)
                c[j] = Int(scale) * Int(static_cast<i64>(2 * j + 3)) + Int(static_cast<i64>(j % 2));
            const Dyn value = Dyn::from_coeffs(n, std::span<const Int>(c), 5);

            Dyn source = value;
            Dyn constructed(std::move(source));
            require_same_state(constructed, value);
            require_same_state(source, Dyn::zero());

            source = value;
            Dyn assigned = Dyn::one(dst_n);
            assigned = std::move(source);
            require_same_state(assigned, value);
            require_same_state(source, Dyn::zero());

            // The moved-from value is reusable, at any precision.
            source = Dyn::one(dst_n);
            require_same_state(source, Dyn::one(dst_n));
            source = std::move(assigned);
            require_same_state(source, value);
        }
    }
}

}  // namespace

// #47: inline coefficients are moved with one fixed-size copy (Checked)
// or one by one (BigInt); either way the value moves and the source is
// left as zero().
TEST_CASE("AcnDyn moves keep the value at every precision and storage kind", "[dynamic]") {
    run_move_round_trip<CheckedI64>(std::numeric_limits<i64>::max() / 128);
#if defined(ACN_WITH_GMP)
    run_move_round_trip<acn::BigInt>(std::numeric_limits<i64>::max());
#endif
    std::vector<AcnDyn<CheckedI64>> sorted, expected;
    std::mt19937_64 rng(5);
    for (int i = 0; i < 200; ++i)
        sorted.push_back(random_dyn<CheckedI64>(rng, i % 3 == 0 ? 16 : 4, -3, 3));
    expected = sorted;
    std::sort(sorted.begin(), sorted.end());
    std::stable_sort(expected.begin(), expected.end());
    REQUIRE(std::is_sorted(sorted.begin(), sorted.end()));
    for (std::size_t i = 0; i < sorted.size(); ++i)
        REQUIRE(sorted[i] == expected[i]);
}
