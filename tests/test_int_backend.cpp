#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/int_backend.hpp"

using acn::CheckedI64;
using acn::i64;

TEST_CASE("Checked<i64> basic arithmetic", "[int_backend]") {
    CheckedI64::clear_overflow();
    CheckedI64 a(3), b(5);
    REQUIRE((a + b).value() == 8);
    REQUIRE((a - b).value() == -2);
    REQUIRE((a * b).value() == 15);
    REQUIRE((-a).value() == -3);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("Checked<i64> overflow is flagged, not UB", "[int_backend]") {
    CheckedI64::clear_overflow();
    CheckedI64 huge(std::numeric_limits<i64>::max());
    auto result = huge + CheckedI64(1);
    REQUIRE(CheckedI64::overflow_seen());
    (void)result;
    CheckedI64::clear_overflow();
}

TEST_CASE("Checked<i64> parity and halving", "[int_backend]") {
    REQUIRE(CheckedI64(4).is_even());
    REQUIRE_FALSE(CheckedI64(3).is_even());
    REQUIRE(CheckedI64(6).halve_exact().value() == 3);
    REQUIRE(CheckedI64(-6).halve_exact().value() == -3);
}

TEST_CASE("Checked<i64> ctz agrees for x and -x", "[int_backend]") {
    for (i64 x : {1, 2, 4, 6, 8, 12, 96, 1024}) {
        REQUIRE(CheckedI64(x).ctz() == CheckedI64(-x).ctz());
    }
    REQUIRE(CheckedI64(12).ctz() == 2);
    REQUIRE(CheckedI64(1).ctz() == 0);
}

TEST_CASE("Checked<i64> shift_left matches multiplication by a power of two", "[int_backend]") {
    CheckedI64::clear_overflow();
    REQUIRE(CheckedI64(3).shift_left(4).value() == 48);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("Checked<i64> ordering and equality", "[int_backend]") {
    REQUIRE(CheckedI64(3) == CheckedI64(3));
    REQUIRE(CheckedI64(3) != CheckedI64(4));
    REQUIRE(CheckedI64(3) < CheckedI64(4));
}

namespace {

constexpr i64 kMin = std::numeric_limits<i64>::min();
constexpr i64 kMax = std::numeric_limits<i64>::max();

// x * 2^amount if it fits in i64, else nullopt (computed in i128).
std::optional<i64> exact_shift_left(i64 x, int amount) {
    if (x == 0)
        return 0;
    if (amount >= 64)
        return std::nullopt;
    const acn::i128 product = static_cast<acn::i128>(x) * (static_cast<acn::i128>(1) << amount);
    if (product < kMin || product > kMax)
        return std::nullopt;
    return static_cast<i64>(product);
}

}  // namespace

// C1 (#6): shift_left negated INT64_MIN to get a magnitude (signed-overflow
// UB), and at -O1 and above GCC used that to drop the overflow check, so
// INT64_MIN.shift_left(1) returned 0 with the flag clear. The opaque
// (volatile) inputs keep the Release build from constant-folding the check.
TEST_CASE("Checked<i64> shift_left flags exactly the shifts that do not fit, INT64_MIN included",
          "[int_backend][overflow]") {
    std::vector<i64> values{0, kMin, kMin + 1, kMin + 2, kMax, kMax - 1};
    for (int bit = 0; bit < 63; ++bit) {
        for (i64 delta = -1; delta <= 1; ++delta) {
            values.push_back((i64(1) << bit) + delta);
            values.push_back(-(i64(1) << bit) + delta);
        }
    }
    for (i64 value : values) {
        for (int amount = 0; amount <= 66; ++amount) {
            volatile i64 opaque = value;
            CheckedI64::clear_overflow();
            const CheckedI64 shifted = CheckedI64(opaque).shift_left(amount);
            const bool flagged = CheckedI64::overflow_seen();
            const auto expected = exact_shift_left(value, amount);
            INFO("value " << value << " << " << amount);
            REQUIRE(flagged == !expected.has_value());
            if (expected)
                REQUIRE(shifted.value() == *expected);
        }
    }
    CheckedI64::clear_overflow();
}

TEST_CASE("Checked<i64> shift_left accepts any amount", "[int_backend][overflow]") {
    volatile i64 opaque_one = 1;
    volatile i64 opaque_zero = 0;
    for (int amount : {64, 65, 127, 1000, std::numeric_limits<int>::max()}) {
        CheckedI64::clear_overflow();
        REQUIRE(CheckedI64(opaque_zero).shift_left(amount).value() == 0);
        REQUIRE_FALSE(CheckedI64::overflow_seen());
        REQUIRE(CheckedI64(opaque_one).shift_left(amount).value() == 0);  // wraps to 0
        REQUIRE(CheckedI64::overflow_seen());
    }
    CheckedI64::clear_overflow();
}

TEST_CASE("Checked<i64> negation of INT64_MIN is flagged", "[int_backend][overflow]") {
    volatile i64 opaque_min = kMin;
    CheckedI64::clear_overflow();
    REQUIRE((-CheckedI64(opaque_min)).value() == kMin);  // wraps
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
    REQUIRE((-CheckedI64(opaque_min + 1)).value() == kMax);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("Checked<i64> divide_exact(INT64_MIN, -1) is flagged instead of trapping", "[int_backend][overflow]") {
    // A compile-time-constant divisor used to fold to INT64_MIN with the flag
    // clear; a runtime divisor raised SIGFPE.
    CheckedI64::clear_overflow();
    auto folded = CheckedI64(kMin).divide_exact(CheckedI64(-1));
    REQUIRE(folded.has_value());
    REQUIRE(CheckedI64::overflow_seen());

    volatile i64 opaque_divisor = -1;
    CheckedI64::clear_overflow();
    auto runtime = CheckedI64(kMin).divide_exact(CheckedI64(opaque_divisor));
    REQUIRE(runtime.has_value());
    REQUIRE(CheckedI64::overflow_seen());

    CheckedI64::clear_overflow();
    auto in_range = CheckedI64(kMin + 1).divide_exact(CheckedI64(opaque_divisor));
    REQUIRE(in_range.has_value());
    REQUIRE(in_range->value() == kMax);
    REQUIRE(CheckedI64(-12).divide_exact(CheckedI64(opaque_divisor)) == CheckedI64(12));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("Checked<i64> shift_right accepts any amount (floor division)", "[int_backend]") {
    REQUIRE(CheckedI64(0).shift_right(64).value() == 0);
    REQUIRE(CheckedI64(0).shift_right(1000).value() == 0);
    REQUIRE(CheckedI64(kMin).shift_right(63).value() == -1);
    REQUIRE(CheckedI64(kMin).shift_right(64).value() == -1);
    REQUIRE(CheckedI64(-8).shift_right(3).value() == -1);
    REQUIRE(CheckedI64(8).shift_right(3).value() == 1);
}

TEST_CASE("Checked<i64>::parse reads INT64_MIN without negating it in i64", "[int_backend]") {
    CheckedI64::clear_overflow();
    auto parsed = CheckedI64::parse("-9223372036854775808");
    REQUIRE(parsed.has_value());
    REQUIRE(parsed->value() == kMin);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// H4 (#11): parse accumulated the magnitude modulo 2^64, so out-of-range
// text wrapped ("9223372036854775808" read as INT64_MIN, 2^64 + 1 as 1).
TEST_CASE("Checked<i64>::parse rejects out-of-range numbers and flags them", "[int_backend][overflow]") {
    for (const char* text : {"9223372036854775808", "-9223372036854775809", "18446744073709551616",
                             "18446744073709551617", "-18446744073709551617", "99999999999999999999999999"}) {
        INFO(text);
        CheckedI64::clear_overflow();
        REQUIRE_FALSE(CheckedI64::parse(text).has_value());
        REQUIRE(CheckedI64::overflow_seen());
    }
    CheckedI64::clear_overflow();
    REQUIRE(CheckedI64::parse("9223372036854775807") == CheckedI64(kMax));
    REQUIRE(CheckedI64::parse("-9223372036854775808") == CheckedI64(kMin));
    REQUIRE(CheckedI64::parse("-0") == CheckedI64(0));
    REQUIRE(CheckedI64::parse("00000000000000000000000000042") == CheckedI64(42));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// Review of #11: for a Word narrower than int the range limit was computed
// in int, so Checked<int16_t> read "40000" as -25536 and rejected every
// negative number.
template <class Word>
void check_narrow_parse() {
    using C = acn::Checked<Word>;
    constexpr long long lo = std::numeric_limits<Word>::min();
    constexpr long long hi = std::numeric_limits<Word>::max();
    std::vector<long long> values;
    for (long long d = -3; d <= 3; ++d) {
        values.push_back(lo + d);
        values.push_back(hi + d);
        values.push_back(d);
    }
    for (long long v = lo; v <= hi; v += (hi - lo) / 1000 + 1)
        values.push_back(v);
    for (const long long v : values) {
        const std::string text = std::to_string(v);
        INFO(text);
        C::clear_overflow();
        const auto parsed = C::parse(text);
        if (v < lo || v > hi) {
            REQUIRE_FALSE(parsed.has_value());
            REQUIRE(C::overflow_seen());
        } else {
            REQUIRE(parsed.has_value());
            REQUIRE(static_cast<long long>(parsed->value()) == v);
            REQUIRE_FALSE(C::overflow_seen());
        }
    }
    // 2^bits - 1 and 2^bits, whose low bits read back as -1 and 0 in Word.
    for (const std::string& text : {std::to_string(2 * hi + 1), std::to_string(2 * hi + 2),
                                    std::to_string(-(2 * hi + 1)), std::string("99999999999")}) {
        INFO(text);
        C::clear_overflow();
        REQUIRE_FALSE(C::parse(text).has_value());
        REQUIRE(C::overflow_seen());
    }
    C::clear_overflow();
}

TEST_CASE("Checked<Word>::parse range-checks a Word narrower than int", "[int_backend][overflow]") {
    check_narrow_parse<std::int8_t>();
    check_narrow_parse<std::int16_t>();
    check_narrow_parse<std::int32_t>();
}

TEST_CASE("Checked<i64>::parse rejects malformed text without flagging", "[int_backend]") {
    CheckedI64::clear_overflow();
    for (const char* text : {"", "-", "+1", "1-", "12a", "99999999999999999999999999x", " 1"}) {
        INFO(text);
        REQUIRE_FALSE(CheckedI64::parse(text).has_value());
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// L1 (#27): canonicalize's 1/sqrt(2) step halves sums and differences of
// two coefficients of equal parity. The halves always fit; the sums need
// not, so half_sum/half_difference must not form them (and must not flag).
TEST_CASE("Checked<i64> half_sum and half_difference are exact at the limits and never flag",
          "[int_backend][overflow]") {
    const i64 p62 = i64(1) << 62;
    std::vector<i64> values{kMin, kMin + 1, kMin + 2, kMin + 3, -p62 - 1, -p62, -p62 + 1, -3, -2, -1, 0,
                            1, 2, 3, p62 - 1, p62, p62 + 1, kMax - 3, kMax - 2, kMax - 1, kMax};
    std::mt19937_64 rng(27);
    for (int i = 0; i < 100; ++i)
        values.push_back(static_cast<i64>(rng()));
    CheckedI64::clear_overflow();
    for (i64 a : values) {
        for (i64 b : values) {
            if (((a ^ b) & 1) != 0)
                continue;
            const i64 sum = static_cast<i64>((static_cast<acn::i128>(a) + b) / 2);
            const i64 difference = static_cast<i64>((static_cast<acn::i128>(a) - b) / 2);
            INFO(a << ", " << b);
            REQUIRE(CheckedI64::half_sum(CheckedI64(a), CheckedI64(b)).value() == sum);
            REQUIRE(CheckedI64::half_difference(CheckedI64(a), CheckedI64(b)).value() == difference);
        }
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}
