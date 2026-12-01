#include <array>
#include <random>
#include <stdexcept>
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
        require_equal(as, ad);
    }
}

}  // namespace

TEST_CASE("AcnDyn is bit-identical to Acn<N> across precisions", "[dynamic][differential]") {
    // Long chains of multiplication legitimately overflow i64 (values grow
    // roughly exponentially); this test's contract is that Acn<N> and
    // AcnDyn overflow identically and stay bit-identical up to that point,
    // not that they never overflow.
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

// H1 (#8): for n < 4 an odd scale alignment multiplied the operand by
// 1 - i (n = 2) or 0 (n = 1) in Release: 1 + 1/sqrt2 came out as
// 1.41 - 0.71i. Such a sum is not representable at n < 4 and raises
// std::domain_error, like Acn<N>'s.
TEST_CASE("AcnDyn n < 4: a sum of terms whose k differ by an odd amount raises domain_error",
          "[dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    const acn::u32 n = GENERATE(1u, 2u);
    volatile acn::ScaleExp opaque_one = 1;
    std::vector<i64> unit(n, 0);
    unit[0] = 1;
    const Dyn half_root = Dyn::from_ints(n, unit, opaque_one);  // 1/sqrt2
    const Dyn one = Dyn::one(n);
    CheckedI64::clear_overflow();

    REQUIRE_THROWS_AS(one + half_root, std::domain_error);
    REQUIRE_THROWS_AS(half_root - one, std::domain_error);
    Dyn d = one;
    REQUIRE_THROWS_AS(fma_into(d, half_root, one), std::domain_error);
    REQUIRE(d == one);  // nothing was written

    // A zero operand and an even k gap are fine.
    REQUIRE(Dyn::zero(n) + half_root == half_root);
    fma_into(d, half_root, half_root);  // 1 + 1/2
    std::vector<i64> three(n, 0);
    three[0] = 3;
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

    std::size_t cap_canon = scratch_capacity<CheckedI64, ScratchTag::Canonicalize>();
    std::size_t cap_ca = scratch_capacity<CheckedI64, ScratchTag::AlignCa>();
    std::size_t cap_cb = scratch_capacity<CheckedI64, ScratchTag::AlignCb>();
    std::size_t cap_rot = scratch_capacity<CheckedI64, ScratchTag::Sqrt2Rotated>();
    std::size_t cap_s2s = scratch_capacity<CheckedI64, ScratchTag::Sqrt2Scratch>();
    std::size_t cap_fp = scratch_capacity<CheckedI64, ScratchTag::FmaProduct>();
    std::size_t cap_fa = scratch_capacity<CheckedI64, ScratchTag::FmaAccumulator>();
    std::size_t cap_n2 = scratch_capacity<CheckedI64, ScratchTag::Norm2>();

    REQUIRE(cap_canon >= 2 * n);
    REQUIRE(cap_ca >= n);
    REQUIRE(cap_cb >= n);
    REQUIRE(cap_rot >= n);
    REQUIRE(cap_s2s >= n);
    REQUIRE(cap_fp >= n);
    REQUIRE(cap_fa >= n);
    REQUIRE(cap_n2 >= n);

    // Run substantially more of the same workload (same n, so no slot
    // should ever need to grow again) and confirm every capacity is
    // unchanged -- the amortized-zero-allocation property.
    (void)run_workload(500);
    (void)acc;

    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::Canonicalize>() == cap_canon);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::AlignCa>() == cap_ca);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::AlignCb>() == cap_cb);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::Sqrt2Rotated>() == cap_rot);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::Sqrt2Scratch>() == cap_s2s);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::FmaProduct>() == cap_fp);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::FmaAccumulator>() == cap_fa);
    REQUIRE(scratch_capacity<CheckedI64, ScratchTag::Norm2>() == cap_n2);
}
