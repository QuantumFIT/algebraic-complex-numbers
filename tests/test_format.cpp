#include <array>
#include <cstdint>
#include <iomanip>
#include <ios>
#include <limits>
#include <locale>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;

using Acn4 = Acn<4, CheckedI64>;

namespace {

Acn4 random_acn(std::mt19937_64& rng, i64 bound = 20) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
    return Acn4::from_ints(coeffs, 0);
}

// Groups thousands with ',' like en_US, without needing a system locale.
struct GroupingPunct : std::numpunct<char> {
    char do_thousands_sep() const override { return ','; }
    std::string do_grouping() const override { return "\3"; }
};

}  // namespace

TEST_CASE("operator<< then parse round-trips for Acn<4, CheckedI64>", "[format]") {
    std::mt19937_64 rng(11);
    for (int trial = 0; trial < 300; ++trial) {
        auto a = random_acn(rng);
        std::ostringstream out;
        out << a;
        auto parsed = acn::parse<4, CheckedI64>(out.str());
        REQUIRE(parsed.has_value());
        REQUIRE(*parsed == a);
    }
}

TEST_CASE("parse ignores the trailing approximation comment", "[format]") {
    auto a = Acn4::from_ints({1, -2, 3, 0}, 0);
    std::ostringstream out;
    out << a;
    std::string text = out.str();
    REQUIRE(text.find('#') != std::string::npos);
    auto parsed = acn::parse<4, CheckedI64>(text);
    REQUIRE(parsed.has_value());
    REQUIRE(*parsed == a);
}

TEST_CASE("parse rejects malformed text", "[format]") {
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("not a value").has_value());
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1, 2, 3)/sqrt2^0").has_value());  // wrong coeff count
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1, 2, 3, 4)/sqrt2^").has_value());  // missing exponent
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1, 2, 3, x)/sqrt2^0").has_value());  // bad coefficient
}

// H4 (#11): a coefficient outside the Checked<i64> range used to wrap
// (2^64 + 1 decoded as exactly 1, no flag). It is now rejected and flagged,
// so a driver can retry the decode with BigInt.
TEST_CASE("parse/deserialize reject an out-of-range Checked<i64> coefficient and flag it", "[format][overflow]") {
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(18446744073709551617, 0, 0, 0)/sqrt2^0").has_value());
    REQUIRE(CheckedI64::overflow_seen());

    // The same value in the binary form: varint(n), zigzag(k), then a
    // length-prefixed decimal string per coefficient.
    std::vector<std::uint8_t> bytes{4, 0};
    for (std::string digits : {"18446744073709551617", "0", "0", "0"}) {
        bytes.push_back(static_cast<std::uint8_t>(digits.size()));
        bytes.insert(bytes.end(), digits.begin(), digits.end());
    }
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(bytes).has_value());
    REQUIRE(CheckedI64::overflow_seen());

    CheckedI64::clear_overflow();
    auto largest = acn::parse<4, CheckedI64>("(9223372036854775807, 0, 0, 0)/sqrt2^0");
    REQUIRE(largest.has_value());
    REQUIRE(largest->coeffs()[0].value() == std::numeric_limits<i64>::max());
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(18446744073709551617x, 0, 0, 0)/sqrt2^0").has_value());
    REQUIRE_FALSE(CheckedI64::overflow_seen());  // malformed is not an overflow
}

// Review of #11: the flag means "retry with BigInt", so the decoders must
// not set it for coefficients that fit, however many digits they have.
TEST_CASE("the decoders accept large in-range Checked<i64> coefficients without flagging", "[format][overflow]") {
    constexpr i64 kMin = std::numeric_limits<i64>::min();
    constexpr i64 kMax = std::numeric_limits<i64>::max();
    for (const auto& c : {std::array<i64, 4>{kMax, kMin, i64(1) << 62, -(i64(1) << 62)},
                          std::array<i64, 4>{4611686018427387905, 0, 0, 0},
                          std::array<i64, 4>{1000000000000000001, -999999999999999999, kMin + 1, kMax - 1}}) {
        const Acn4 x = Acn4::from_ints(c, 7);
        const auto y = AcnDyn<CheckedI64>::from_ints(4, c, -7);
        std::ostringstream text_x, text_y;
        text_x << x;
        text_y << y;
        INFO(text_x.str());
        CheckedI64::clear_overflow();
        REQUIRE(acn::parse<4, CheckedI64>(text_x.str()) == x);
        REQUIRE(acn::parse_dyn<CheckedI64>(text_y.str()) == y);
        REQUIRE(acn::deserialize<4, CheckedI64>(acn::serialize(x)) == x);
        REQUIRE(acn::deserialize_dyn<CheckedI64>(acn::serialize_dyn(y)) == y);
        REQUIRE_FALSE(CheckedI64::overflow_seen());
    }
}

// H4 (#11): k went through static_cast<ScaleExp>, so 1/sqrt2^(2^32)
// decoded as exactly 1, and read_varint dropped the bits of a 10th byte, so
// an n of 4 + 2^64 decoded as 4.
TEST_CASE("the decoders reject a k outside ScaleExp and varints beyond 64 bits", "[format][overflow]") {
    // The k range of a 32-bit ScaleExp; test_format_untrusted64 covers the
    // 64-bit one (a build with ACN_SCALE_EXP_64 skips this part).
    if constexpr (sizeof(acn::ScaleExp) == 4) {
        REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1, 0, 0, 0)/sqrt2^4294967296").has_value());
        REQUIRE_FALSE(acn::parse_dyn<CheckedI64>("(1, 0, 0, 0)/sqrt2^4294967296").has_value());
        REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1, 0, 0, 0)/sqrt2^-2147483649").has_value());
        const std::vector<std::uint8_t> k_2_32{4, 0x80, 0x80, 0x80, 0x80, 0x20, 1, '1', 1, '0', 1, '0', 1, '0'};
        REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(k_2_32).has_value());
        REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(k_2_32).has_value());
    }

    const std::vector<std::uint8_t> one{4, 0, 1, '1', 1, '0', 1, '0', 1, '0'};
    REQUIRE(*acn::deserialize<4, CheckedI64>(one) == Acn4::one());
    // Each varint of `one` written in 10 bytes: fine while the 10th byte is
    // 0 or 1, rejected when it carries bits above 2^64 (0x7e and 0x02 were
    // dropped, leaving n = 4, k = 0 and a first length of 1).
    const std::vector<std::uint8_t> padding(8, 0x80);
    auto spread = [&](std::size_t index, std::uint8_t first, std::uint8_t last) {
        std::vector<std::uint8_t> bytes(one.begin(), one.begin() + static_cast<std::ptrdiff_t>(index));
        bytes.push_back(first);
        bytes.insert(bytes.end(), padding.begin(), padding.end());
        bytes.push_back(last);
        bytes.insert(bytes.end(), one.begin() + static_cast<std::ptrdiff_t>(index) + 1, one.end());
        return bytes;
    };
    REQUIRE(*acn::deserialize<4, CheckedI64>(spread(0, 0x84, 0x00)) == Acn4::one());
    REQUIRE(*acn::deserialize_dyn<CheckedI64>(spread(1, 0x80, 0x00)) == AcnDyn<CheckedI64>::one(4));
    REQUIRE(*acn::deserialize<4, CheckedI64>(spread(2, 0x81, 0x00)) == Acn4::one());
    for (std::uint8_t last : std::array<std::uint8_t, 5>{0x02, 0x7e, 0x7f, 0x80, 0xff}) {
        INFO("10th byte " << int(last));
        REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(spread(0, 0x84, last)).has_value());  // n
        REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(spread(0, 0x84, last)).has_value());
        REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(spread(1, 0x80, last)).has_value());  // k
        REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(spread(2, 0x81, last)).has_value());  // first length
    }
}

// H4 (#11): a coefficient was parsed as soon as it was read, so a malformed
// encoding that also held a number beyond i64 set the overflow flag, telling
// the driver to retry with BigInt, which then fails as well.
TEST_CASE("the decoders set the overflow flag only for a well-formed encoding", "[format][overflow]") {
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(18446744073709551617, x, 0, 0)/sqrt2^0").has_value());
    REQUIRE_FALSE(acn::parse_dyn<CheckedI64>("(18446744073709551617, 0, 0, 0 )/sqrt2^0").has_value());
    // A k beyond every ScaleExp width (2^64): the encoding is malformed.
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(18446744073709551617, 0, 0, 0)/sqrt2^18446744073709551616").has_value());

    std::vector<std::uint8_t> bytes{4, 0};
    for (std::string digits : {"18446744073709551617", "x", "0", "0"}) {
        bytes.push_back(static_cast<std::uint8_t>(digits.size()));
        bytes.insert(bytes.end(), digits.begin(), digits.end());
    }
    REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(bytes).has_value());
    REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(bytes).has_value());
    REQUIRE_FALSE(CheckedI64::overflow_seen());

    bytes[2 + 1 + 20 + 1] = '0';  // the second coefficient: "x" -> "0"
    REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(bytes).has_value());
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

// M8 (#21): operator<< wrote k through the stream, so a locale that groups
// digits printed k = 1235 as "1,235", and parse read that as k = 1: a
// silently different value. std::hex or std::showpos broke it too.
TEST_CASE("the text form does not depend on the stream's locale or flags", "[format]") {
    const Acn4 x = Acn4::from_ints({1, 0, 0, 0}, 1235);
    const auto y = AcnDyn<CheckedI64>::from_ints(4, std::array<i64, 4>{-1234567, 0, 2, 0}, -98765);
    auto lines = [](const std::ostringstream& out) {
        const std::string text = out.str();
        const std::size_t newline = text.find('\n');
        return std::pair{text.substr(0, newline), text.substr(newline + 1)};
    };
    auto value_part = [](const std::string& line) { return line.substr(0, line.find("  #")); };

    std::ostringstream plain, grouped, flagged, left, zero_fill;
    plain << x << '\n' << y;
    grouped.imbue(std::locale(std::locale::classic(), new GroupingPunct));
    grouped << x << '\n' << y;
    flagged << std::hex << std::showpos << std::uppercase << x << '\n' << y;
    // The field width padded '(' itself: std::left put the fill between
    // '(' and c0, and a '0' fill before '(' (review of #21).
    left << std::left << std::setw(40) << x << '\n' << std::setw(40) << y;
    zero_fill << std::setfill('0') << std::setw(40) << x << '\n' << std::internal << std::setw(40) << y;
    const auto [plain_x, plain_y] = lines(plain);
    REQUIRE(value_part(plain_x) == "(1, 0, 0, 0)/sqrt2^1235");
    REQUIRE(value_part(plain_y) == "(-1234567, 0, 2, 0)/sqrt2^-98765");
    for (const std::ostringstream* out : {&grouped, &flagged, &left, &zero_fill}) {
        const auto [text_x, text_y] = lines(*out);
        INFO(text_x << '\n' << text_y);
        REQUIRE(value_part(text_x) == value_part(plain_x));
        REQUIRE(value_part(text_y) == value_part(plain_y));
        REQUIRE(*acn::parse<4, CheckedI64>(text_x) == x);
        REQUIRE(*acn::parse_dyn<CheckedI64>(text_y) == y);
    }

    // What the grouping stream wrote before: rejected, not read as k = 1.
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1, 0, 0, 0)/sqrt2^1,235  # ~1.3001e-186+0i").has_value());
    const std::string prefix = "(1, 0, 0, 0)/sqrt2^";
    for (const char* rest : {"1 235", "1.235", "1'235", "-1,235", "5 junk", "5x", "5)", "5,", "5/", "+5"}) {
        INFO("k text: " << rest);
        REQUIRE_FALSE(acn::parse<4, CheckedI64>(prefix + rest).has_value());
        REQUIRE_FALSE(acn::parse_dyn<CheckedI64>(prefix + rest).has_value());
    }
    for (const char* rest : {"5", "5  # ~1+0i", "5#", "5\n", "5 \t\r\n", "5 \t # a # b"}) {
        const std::string text = prefix + rest;
        INFO("text: " << text);
        REQUIRE(*acn::parse<4, CheckedI64>(text) == Acn4::from_ints({1, 0, 0, 0}, 5));
    }
}

TEST_CASE("operator<< then parse_dyn round-trips for AcnDyn<CheckedI64>", "[format][dynamic]") {
    std::mt19937_64 rng(12);
    std::uniform_int_distribution<i64> dist(-20, 20);
    for (int trial = 0; trial < 100; ++trial) {
        std::array<i64, 8> coeffs{};
        for (auto& v : coeffs)
            v = dist(rng);
        auto a = AcnDyn<CheckedI64>::from_ints(8, coeffs, 0);
        std::ostringstream out;
        out << a;
        auto parsed = acn::parse_dyn<CheckedI64>(out.str());
        REQUIRE(parsed.has_value());
        REQUIRE(*parsed == a);
    }
}

// M6 (#19): the AcnDyn decoders accepted any precision n, but only for a
// power of two is Z[x]/(x^n + 1) free of zero divisors: at n = 3, (1, -1, 1)
// is exactly 0 yet decoded as a nonzero value, an n = 5 value changed k when
// decoded again, and n = 0 became 1.
TEST_CASE("the AcnDyn decoders accept only power-of-two precisions up to 2^30", "[format][dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    using Bytes = std::vector<std::uint8_t>;
    REQUIRE_FALSE(acn::parse_dyn<CheckedI64>("(1, -1, 1)/sqrt2^0").has_value());
    REQUIRE_FALSE(acn::parse_dyn<CheckedI64>("(1, 0, 0, 0, -1, 0, 0, 0, 1, 0, 0, 0)/sqrt2^0").has_value());
    REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(Bytes{5, 2, 2, '-', '3', 2, '-', '1', 2, '-', '3', 2, '-', '1', 2, '-', '3'})
                      .has_value());
    REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(Bytes{0, 0}).has_value());
    REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(Bytes{3, 0, 1, '1', 1, '0', 1, '0'}).has_value());

    for (acn::u32 n = 1; n <= 64; n *= 2) {
        INFO("n = " << n);
        std::vector<i64> coeffs(n, 0);
        coeffs[0] = 3;
        coeffs[n - 1] = -1;
        const Dyn value = Dyn::from_ints(n, coeffs, 5);
        std::ostringstream out;
        out << value;
        REQUIRE(*acn::parse_dyn<CheckedI64>(out.str()) == value);
        REQUIRE(*acn::deserialize_dyn<CheckedI64>(acn::serialize_dyn(value)) == value);
    }

    // A large power of two, as zeros: "(0, 0, ...)".
    const acn::u32 n = acn::u32{1} << 16;
    std::string text = "(0";
    Bytes bytes{0x80, 0x80, 0x04, 0};  // varint(2^16), k = 0
    for (acn::u32 j = 1; j < n; ++j)
        text += ", 0";
    text += ")/sqrt2^0";
    for (acn::u32 j = 0; j < n; ++j)
        bytes.insert(bytes.end(), {1, '0'});
    REQUIRE(*acn::parse_dyn<CheckedI64>(text) == Dyn::zero(n));
    REQUIRE(*acn::deserialize_dyn<CheckedI64>(bytes) == Dyn::zero(n));

    // The limit itself (2^30 coefficients take 2 GiB of input or more).
    STATIC_REQUIRE(Dyn::kMaxPrecision == acn::u32{1} << 30);
    STATIC_REQUIRE(Dyn::is_valid_precision(std::uint64_t{1} << 30));
    STATIC_REQUIRE_FALSE(Dyn::is_valid_precision(std::uint64_t{1} << 31));
    STATIC_REQUIRE_FALSE(Dyn::is_valid_precision(0));
    STATIC_REQUIRE_FALSE(Dyn::is_valid_precision(12));
}

TEST_CASE("binary serialize/deserialize round-trips for Acn<4, CheckedI64>", "[format]") {
    std::mt19937_64 rng(13);
    for (int trial = 0; trial < 300; ++trial) {
        auto a = random_acn(rng);
        auto bytes = acn::serialize(a);
        auto restored = acn::deserialize<4, CheckedI64>(bytes);
        REQUIRE(restored.has_value());
        REQUIRE(*restored == a);
    }
}

TEST_CASE("binary deserialize rejects truncated or mismatched-precision input", "[format]") {
    std::mt19937_64 rng(14);
    auto a = random_acn(rng);
    auto bytes = acn::serialize(a);

    REQUIRE_FALSE(acn::deserialize<8, CheckedI64>(bytes).has_value());  // precision mismatch

    auto truncated = bytes;
    truncated.pop_back();
    REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(truncated).has_value());
}

TEST_CASE("binary serialize_dyn/deserialize_dyn round-trips for AcnDyn<CheckedI64>", "[format][dynamic]") {
    std::mt19937_64 rng(15);
    std::uniform_int_distribution<i64> dist(-20, 20);
    for (int trial = 0; trial < 100; ++trial) {
        std::array<i64, 8> coeffs{};
        for (auto& v : coeffs)
            v = dist(rng);
        auto a = AcnDyn<CheckedI64>::from_ints(8, coeffs, 0);
        auto bytes = acn::serialize_dyn(a);
        auto restored = acn::deserialize_dyn<CheckedI64>(bytes);
        REQUIRE(restored.has_value());
        REQUIRE(*restored == a);
    }
}

#if defined(ACN_WITH_GMP)

#include "acn/bigint.hpp"

using acn::BigInt;
using Acn4Big = Acn<4, BigInt>;

TEST_CASE("format round-trips for BigInt beyond i64 range", "[format][bigint]") {
    // 10^30 doesn't fit in an i64; from_coeffs (not from_ints) is required
    // to construct it directly as BigInt.
    BigInt huge = BigInt(1);
    for (int i = 0; i < 30; ++i)
        huge = huge * BigInt(10);
    std::array<BigInt, 4> coeffs{huge, -huge, BigInt(0), BigInt(1)};
    auto a = Acn4Big::from_coeffs(std::span<const BigInt>(coeffs), 0);

    std::ostringstream out;
    out << a;
    auto parsed = acn::parse<4, BigInt>(out.str());
    REQUIRE(parsed.has_value());
    REQUIRE(*parsed == a);

    auto bytes = acn::serialize(a);
    auto restored = acn::deserialize<4, BigInt>(bytes);
    REQUIRE(restored.has_value());
    REQUIRE(*restored == a);
}

// H4 (#11): a value written by the BigInt tier and read back by the
// Checked<i64> tier must not decode as a different value.
TEST_CASE("the Checked<i64> tier rejects a BigInt-tier value it cannot hold", "[format][bigint][overflow]") {
    std::array<BigInt, 4> coeffs{BigInt(1).shift_left(64) + BigInt(1), BigInt(0), BigInt(0), BigInt(0)};
    auto big = Acn4Big::from_coeffs(std::span<const BigInt>(coeffs), 0);
    std::ostringstream out;
    out << big;

    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::parse<4, CheckedI64>(out.str()).has_value());
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(acn::serialize(big)).has_value());
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::try_narrow(big).has_value());
}

// L8 (#34): BigInt coefficients went through mpz_set_str, which skips
// whitespace and stops at a NUL, so these decoded where Checked<i64> refused.
TEST_CASE("the BigInt decoders accept the same coefficient text as Checked<i64>", "[format][bigint]") {
    REQUIRE_FALSE(acn::parse<4, BigInt>("(1 2, 0, 0, 0)/sqrt2^0").has_value());  // was 12
    REQUIRE_FALSE(acn::parse_dyn<BigInt>("(1, 0, 0, 0 )/sqrt2^0").has_value());
    REQUIRE_FALSE(acn::parse<4, CheckedI64>("(1 2, 0, 0, 0)/sqrt2^0").has_value());

    // c0 = "1\0xyz": was 1.
    const std::vector<std::uint8_t> bytes{4, 0, 5, '1', 0, 'x', 'y', 'z', 1, '0', 1, '0', 1, '0'};
    REQUIRE_FALSE(acn::deserialize<4, BigInt>(bytes).has_value());
    REQUIRE_FALSE(acn::deserialize_dyn<BigInt>(bytes).has_value());
    REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(bytes).has_value());
}

#endif
