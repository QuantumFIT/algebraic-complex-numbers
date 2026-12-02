// Differential tests of the performance kernels (#43 ff.) against simple
// reference implementations: the straightforward algorithm each kernel
// replaced, run on random and boundary values (the i64/i128 limits and
// their neighbours, powers of two). For a Checked backend the result and
// the overflow flag must both match the reference; for BigInt the result.

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI128;
using acn::CheckedI64;
using acn::i128;
using acn::i64;
using acn::ScaleExp;
using acn::u32;

namespace {

constexpr i64 kMin = std::numeric_limits<i64>::min();
constexpr i64 kMax = std::numeric_limits<i64>::max();

// Boundary values and their neighbours, powers of two (+-1), small values
// and random words.
i64 boundary_int(std::mt19937_64& rng) {
    static const std::array<i64, 14> fixed{0,        1,        -1,           2,           -2,         kMin, kMin + 1,
                                           kMax,     kMax - 1, i64(1) << 62, -(i64(1) << 62), 3037000499, -3037000500,
                                           i64(1) << 32};
    switch (rng() % 4) {
        case 0:
            return fixed[rng() % fixed.size()];
        case 1: {
            const i64 power = i64(1) << (rng() % 63);
            const i64 value = (rng() % 2) ? -power : power;
            const int nudge = static_cast<int>(rng() % 3) - 1;
            return (value == kMin && nudge < 0) ? value : value + nudge;
        }
        case 2:
            return static_cast<i64>(rng() % 17) - 8;
        default:
            return static_cast<i64>(rng());
    }
}

// Runs op() with a clear overflow flag and returns whether it set it.
template <class Int, class Op>
bool flags(Op&& op) {
    Int::clear_overflow();
    op();
    const bool flagged = Int::overflow_seen();
    Int::clear_overflow();
    return flagged;
}

// The scale alignment before #43: amount shifts by one bit. A Checked
// value is zero after bit_width of them, and stays zero, so the reference
// stops there (it could not run 2^31 iterations).
template <class Int>
Int shift_left_bitwise(Int value, long long amount) {
    const long long steps = amount < 200 ? amount : 200;
    for (long long i = 0; i < steps; ++i)
        value = value.shift_left(1);
    return value;
}

template <class Int>
void check_shift_left_against_bitwise(std::mt19937_64& rng, Int value) {
    const long long int_max = std::numeric_limits<int>::max();
    const std::array<long long, 8> large{int_max - 1, int_max, int_max + 1, 2 * int_max, 2 * int_max + 2,
                                         i64(1) << 40, std::numeric_limits<long long>::max() / 2,
                                         std::numeric_limits<long long>::max()};
    std::vector<long long> amounts;
    for (long long a = 0; a <= 130; ++a)
        amounts.push_back(a);
    amounts.push_back(large[rng() % large.size()]);
    for (long long amount : amounts) {
        Int expected{};
        const bool expected_flag = flags<Int>([&] { expected = shift_left_bitwise(value, amount); });
        std::array<Int, 1> got{value};
        const bool got_flag = flags<Int>([&] { acn::ring::shift_left<Int>(std::span<Int>(got), amount); });
        INFO("value " << value.to_string() << " << " << amount);
        REQUIRE(got[0] == expected);
        REQUIRE(got_flag == expected_flag);
    }
}

}  // namespace

// #43: the scale alignment shifts each coefficient once by delta/2 bits.
TEST_CASE("ring::shift_left matches single-bit shifts in value and overflow flag", "[kernels][overflow]") {
    std::mt19937_64 rng(43);
    for (int round = 0; round < 300; ++round) {
        const i64 low = boundary_int(rng);
        check_shift_left_against_bitwise(rng, CheckedI64(low));
        const auto high = static_cast<acn::u128>(static_cast<i128>(boundary_int(rng)));
        const auto wide = static_cast<i128>((high << (rng() % 65)) + static_cast<acn::u128>(static_cast<i128>(low)));
        check_shift_left_against_bitwise(rng, CheckedI128(wide));
    }
}

TEST_CASE("scale alignment across a large k gap is exact and fast", "[kernels][overflow]") {
    constexpr ScaleExp k = 4000000;
#if defined(ACN_WITH_GMP)
    // 1 + 1/sqrt(2)^k for even k is (2^(k/2) + 1) / sqrt(2)^k. Aligning one
    // took k/2 single-bit shifts of a growing BigInt (minutes for k = 10^7).
    using Big4 = Acn<4, acn::BigInt>;
    const Big4 sum = Big4::one() + Big4::one().scale(-k);
    REQUIRE(sum.scale_exp() == k);
    REQUIRE(sum.coeffs()[0] == acn::BigInt(1).shift_left(k / 2) + acn::BigInt(1));
    for (std::size_t j = 1; j < 4; ++j)
        REQUIRE(sum.coeffs()[j].is_zero());
    const auto dyn = AcnDyn<acn::BigInt>::one(8) - AcnDyn<acn::BigInt>::one(8).scale(-(k + 1));
    REQUIRE(dyn.scale_exp() == k + 1);
    REQUIRE(acn::try_narrow(dyn) == std::nullopt);
#endif

    // CheckedI64: the lifted 1 does not fit, flagged, and k is kept.
    using Checked4 = Acn<4, CheckedI64>;
    for (ScaleExp gap : {ScaleExp(126), ScaleExp(127), ScaleExp(128), ScaleExp(1000), k,
                         std::numeric_limits<ScaleExp>::max()}) {
        INFO("gap " << gap);
        Checked4 result;
        REQUIRE(flags<CheckedI64>([&] { result = Checked4::one().scale(-gap) + Checked4::one(); }));
        REQUIRE(result.scale_exp() <= gap);
    }
    Checked4 fits;
    REQUIRE_FALSE(flags<CheckedI64>([&] { fits = Checked4::one().scale(-124) + Checked4::one(); }));
    REQUIRE(fits.coeffs()[0] == CheckedI64((i64(1) << 62) + 1));
    REQUIRE(fits.scale_exp() == 124);
}
