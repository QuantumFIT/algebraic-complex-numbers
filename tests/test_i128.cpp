// M9 (#22): the 128-bit tier, Checked<i128> (CheckedI128). It did not
// compile in the project's own strict -std=c++20 mode, where the standard
// type traits do not accept __int128, and its hash dropped the high 64
// bits. This file is built in that mode like every test.

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::CheckedI128;
using acn::i128;
using acn::i64;
using acn::u128;

namespace {

// std::numeric_limits is not portable for __int128 in strict ISO mode.
constexpr i128 kMax = static_cast<i128>(~u128(0) >> 1);
constexpr i128 kMin = -kMax - 1;
constexpr i128 kTwo63 = static_cast<i128>(1) << 63;
constexpr i128 kTwo64 = static_cast<i128>(1) << 64;
constexpr i128 kTwo126 = static_cast<i128>(1) << 126;

// Catch2 cannot print __int128.
std::string str(i128 value) { return CheckedI128(value).to_string(); }

// x * 2^amount if it fits in i128, else nullopt, by repeated doubling
// (independent of shift_left's leading-zero test).
std::optional<i128> exact_shift_left(i128 x, int amount) {
    for (int i = 0; i < amount && x != 0; ++i)
        if (__builtin_add_overflow(x, x, &x))
            return std::nullopt;
    return x;
}

}  // namespace

static_assert(acn::IntBackend<CheckedI128>);

TEST_CASE("CheckedI128 arithmetic flags exactly the results outside 128 bits", "[int_backend][i128]") {
    using Op = CheckedI128 (*)(CheckedI128, CheckedI128);
    const Op add = [](CheckedI128 a, CheckedI128 b) { return a + b; };
    const Op sub = [](CheckedI128 a, CheckedI128 b) { return a - b; };
    const Op mul = [](CheckedI128 a, CheckedI128 b) { return a * b; };
    struct Case {
        const char* what;
        Op op;
        i128 a, b;
        std::optional<i128> expected;  // nullopt: does not fit
    };
    const std::vector<Case> cases{
        {"max + 1", add, kMax, 1, std::nullopt},
        {"max - 1 + 1", add, kMax - 1, 1, kMax},
        {"min + max", add, kMin, kMax, -1},
        {"min + -1", add, kMin, -1, std::nullopt},
        {"min - 1", sub, kMin, 1, std::nullopt},
        {"min + 1 - 1", sub, kMin + 1, 1, kMin},
        {"0 - min", sub, 0, kMin, std::nullopt},
        {"-1 - max", sub, -1, kMax, kMin},
        {"max * 2", mul, kMax, 2, std::nullopt},
        {"min * -1", mul, kMin, -1, std::nullopt},
        {"2^63 * 2^63", mul, kTwo63, kTwo63, kTwo126},
        {"2^64 * 2^63", mul, kTwo64, kTwo63, std::nullopt},
        {"-2^64 * 2^63", mul, -kTwo64, kTwo63, kMin},
        {"(2^63 - 1) * (2^64 + 1)", mul, kTwo63 - 1, kTwo64 + 1, kMax - kTwo63},
        {"(2^64 - 1)^2", mul, kTwo64 - 1, kTwo64 - 1, std::nullopt},
    };
    for (const Case& c : cases) {
        INFO(c.what);
        volatile i128 opaque_a = c.a;  // no constant folding in Release
        CheckedI128::clear_overflow();
        const CheckedI128 result = c.op(CheckedI128(opaque_a), CheckedI128(c.b));
        REQUIRE(CheckedI128::overflow_seen() == !c.expected.has_value());
        if (c.expected)
            REQUIRE(str(result.value()) == str(*c.expected));
    }

    volatile i128 opaque_min = kMin;
    CheckedI128::clear_overflow();
    REQUIRE(str((-CheckedI128(opaque_min)).value()) == str(kMin));  // wraps
    REQUIRE(CheckedI128::overflow_seen());
    CheckedI128::clear_overflow();
    REQUIRE(str((-CheckedI128(opaque_min + 1)).value()) == str(kMax));
    REQUIRE_FALSE(CheckedI128::overflow_seen());

    // min / -1 is the one exact quotient that does not fit.
    auto quotient = CheckedI128(opaque_min).divide_exact(CheckedI128(-1));
    REQUIRE(quotient.has_value());
    REQUIRE(CheckedI128::overflow_seen());
    CheckedI128::clear_overflow();
    REQUIRE(str(CheckedI128(opaque_min).divide_exact(CheckedI128(2))->value()) == str(-kTwo126));
    REQUIRE_FALSE(CheckedI128(kMax).divide_exact(CheckedI128(2)).has_value());
    REQUIRE_FALSE(CheckedI128::overflow_seen());

    REQUIRE(CheckedI128(kMin).ctz() == 127);
    REQUIRE(CheckedI128(kTwo64 * 64).ctz() == 70);
    REQUIRE(str(CheckedI128(kMin).shift_right(127).value()) == "-1");
    REQUIRE(str(CheckedI128(kMin).shift_right(200).value()) == "-1");
    REQUIRE(CheckedI128(kTwo64).to_double() == 18446744073709551616.0);
    REQUIRE(CheckedI128(kMin) < CheckedI128(kMax));
    REQUIRE(CheckedI128(-kTwo64) < CheckedI128(1));
}

TEST_CASE("CheckedI128 shift_left is total and flags exactly the shifts that do not fit",
          "[int_backend][i128][overflow]") {
    std::vector<i128> values{0, kMin, kMin + 1, kMin + 2, kMax, kMax - 1};
    for (int bit = 0; bit < 127; ++bit) {
        for (int delta = -1; delta <= 1; ++delta) {
            values.push_back((static_cast<i128>(1) << bit) + delta);
            values.push_back(-(static_cast<i128>(1) << bit) + delta);
        }
    }
    std::vector<int> amounts;
    for (int amount = 0; amount <= 130; ++amount)
        amounts.push_back(amount);
    amounts.insert(amounts.end(), {1000, 0x7fffffff});

    int mismatches = 0;
    for (i128 value : values) {
        for (int amount : amounts) {
            volatile i128 opaque = value;
            CheckedI128::clear_overflow();
            const CheckedI128 shifted = CheckedI128(opaque).shift_left(amount);
            const bool flagged = CheckedI128::overflow_seen();
            const auto expected = exact_shift_left(value, amount);
            if (flagged != !expected.has_value() || (expected && shifted.value() != *expected)) {
                if (++mismatches <= 5)
                    UNSCOPED_INFO(str(value) << " << " << amount << ": flagged " << flagged << ", got "
                                             << str(shifted.value()));
            }
        }
    }
    CheckedI128::clear_overflow();
    REQUIRE(mismatches == 0);
}

TEST_CASE("CheckedI128 text round-trips at the boundaries and rejects numbers outside 128 bits",
          "[int_backend][i128]") {
    const std::string max_text = "170141183460469231731687303715884105727";
    const std::string min_text = "-170141183460469231731687303715884105728";
    REQUIRE(str(kMax) == max_text);
    REQUIRE(str(kMin) == min_text);
    CheckedI128::clear_overflow();
    REQUIRE(str(CheckedI128::parse(max_text)->value()) == max_text);
    REQUIRE(str(CheckedI128::parse(min_text)->value()) == min_text);
    REQUIRE(str(CheckedI128::parse("-18446744073709551617")->value()) == str(-kTwo64 - 1));
    REQUIRE_FALSE(CheckedI128::overflow_seen());

    for (const char* text : {"170141183460469231731687303715884105728", "-170141183460469231731687303715884105729",
                             "340282366920938463463374607431768211456", "340282366920938463463374607431768211457"}) {
        INFO(text);
        CheckedI128::clear_overflow();
        REQUIRE_FALSE(CheckedI128::parse(text).has_value());
        REQUIRE(CheckedI128::overflow_seen());
    }
    CheckedI128::clear_overflow();
}

TEST_CASE("CheckedI128 hashes mix in the high 64 bits", "[int_backend][i128][hash]") {
    using A = acn::Acn<4, CheckedI128>;
    REQUIRE(CheckedI128(1).hash_component() != CheckedI128(1 + kTwo64).hash_component());
    REQUIRE(CheckedI128(1).hash_component() != CheckedI128(1 - kTwo64).hash_component());

    // 1000 values that differ only in the high half all hashed alike.
    std::unordered_set<acn::u64> component_hashes;
    std::unordered_set<std::size_t> value_hashes;
    for (int t = 0; t < 1000; ++t) {
        const CheckedI128 c0(1 + static_cast<i128>(t) * kTwo64);
        component_hashes.insert(c0.hash_component());
        const std::array<CheckedI128, 4> coeffs{c0, CheckedI128(1), CheckedI128(0), CheckedI128(0)};
        value_hashes.insert(std::hash<A>{}(A::from_coeffs(std::span<const CheckedI128>(coeffs), 0)));
    }
    REQUIRE(component_hashes.size() == 1000);
    REQUIRE(value_hashes.size() == 1000);

    // The 64-bit tier's hash is unchanged.
    REQUIRE(acn::CheckedI64(12345).hash_component() == acn::mix64(12345));
}

TEST_CASE("Acn and AcnDyn over CheckedI128: identities and text round trip", "[i128]") {
    using A = acn::Acn<4, CheckedI128>;
    CheckedI128::clear_overflow();
    REQUIRE(A::inv_sqrt2() * A::sqrt2() == A::one());
    REQUIRE(A::imag() * A::imag() == -A::one());
    REQUIRE((A::one() + A::omega(1)).norm2() == A::from_ints({2, 1, 0, -1}, 0));

    // A coefficient beyond 64 bits survives arithmetic and the text format.
    const std::array<CheckedI128, 4> big{CheckedI128(3 * kTwo64 + 1), CheckedI128(-kTwo64), CheckedI128(5),
                                         CheckedI128(0)};
    const A x = A::from_coeffs(std::span<const CheckedI128>(big), 3);
    REQUIRE((x - x).is_zero());
    std::ostringstream text;
    text << x;
    REQUIRE(acn::parse<4, CheckedI128>(text.str()) == x);
    REQUIRE(acn::deserialize<4, CheckedI128>(acn::serialize(x)) == x);

    auto one = acn::AcnDyn<CheckedI128>::one(8);
    auto root = acn::AcnDyn<CheckedI128>::sqrt2(8);
    REQUIRE(acn::AcnDyn<CheckedI128>::inv_sqrt2(8) * root == one);
    REQUIRE_FALSE(CheckedI128::overflow_seen());
}

#if defined(ACN_WITH_GMP)
// Products of 40-bit coefficients reach about 2^82: past CheckedI64, well
// inside CheckedI128. Every result must match the BigInt tier exactly.
TEST_CASE("Acn<4, CheckedI128> agrees with Acn<4, BigInt> past the 64-bit range", "[i128][differential]") {
    using A = acn::Acn<4, CheckedI128>;
    using B = acn::Acn<4, acn::BigInt>;
    const auto same = [](const A& a, const B& b) {
        if (a.scale_exp() != b.scale_exp())
            return false;
        for (std::size_t j = 0; j < 4; ++j)
            if (a.coeffs()[j].to_string() != b.coeffs()[j].to_string())
                return false;
        return true;
    };
    std::mt19937_64 rng(22);
    std::uniform_int_distribution<i64> coeff(-(i64(1) << 40), i64(1) << 40);
    std::uniform_int_distribution<int> scale(-3, 3);
    std::size_t widest = 0;  // bit length of the largest coefficient seen
    for (int trial = 0; trial < 200; ++trial) {
        const std::array<i64, 4> xs{coeff(rng), coeff(rng), coeff(rng), coeff(rng)};
        const std::array<i64, 4> ys{coeff(rng), coeff(rng), coeff(rng), coeff(rng)};
        const acn::ScaleExp kx = scale(rng), ky = scale(rng);
        const A a = A::from_ints(xs, kx), b = A::from_ints(ys, ky);
        const B a_big = B::from_ints(xs, kx), b_big = B::from_ints(ys, ky);

        CheckedI128::clear_overflow();
        const A product = a * b;
        const A sum = product + a;  // aligns a to the product's k
        A accumulated = sum;
        fma_into(accumulated, a, b);
        const A norm = a.norm2();
        REQUIRE_FALSE(CheckedI128::overflow_seen());

        const B product_big = a_big * b_big;
        B accumulated_big = product_big + a_big;
        fma_into(accumulated_big, a_big, b_big);
        REQUIRE(same(product, product_big));
        REQUIRE(same(sum, product_big + a_big));
        REQUIRE(same(accumulated, accumulated_big));
        REQUIRE(same(norm, a_big.norm2()));
        for (const auto& c : accumulated_big.coeffs())
            widest = std::max(widest, c.bit_length());
    }
    REQUIRE(widest > 64);
}
#endif
