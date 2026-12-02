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
    REQUIRE(acn::deserialize<4, CheckedI64>(one) == Acn4::one());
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
    REQUIRE(acn::deserialize<4, CheckedI64>(spread(0, 0x84, 0x00)) == Acn4::one());
    REQUIRE(acn::deserialize_dyn<CheckedI64>(spread(1, 0x80, 0x00)) == AcnDyn<CheckedI64>::one(4));
    REQUIRE(acn::deserialize<4, CheckedI64>(spread(2, 0x81, 0x00)) == Acn4::one());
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
        REQUIRE(acn::parse<4, CheckedI64>(text_x) == x);
        REQUIRE(acn::parse_dyn<CheckedI64>(text_y) == y);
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
        REQUIRE(acn::parse<4, CheckedI64>(text) == Acn4::from_ints({1, 0, 0, 0}, 5));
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
        REQUIRE(acn::parse_dyn<CheckedI64>(out.str()) == value);
        REQUIRE(acn::deserialize_dyn<CheckedI64>(acn::serialize_dyn(value)) == value);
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
    REQUIRE(acn::parse_dyn<CheckedI64>(text) == Dyn::zero(n));
    REQUIRE(acn::deserialize_dyn<CheckedI64>(bytes) == Dyn::zero(n));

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

// #54: the binary form writes each coefficient as a zigzag varint instead
// of decimal text, behind a 0 byte and the format version 1.
namespace {

using Bytes = std::vector<std::uint8_t>;

std::uint64_t zigzag_of(i64 v) { return (static_cast<std::uint64_t>(v) << 1) ^ static_cast<std::uint64_t>(v >> 63); }

Bytes varint_of(std::uint64_t v) {
    Bytes out;
    for (; v >= 0x80; v >>= 7)
        out.push_back(static_cast<std::uint8_t>(v | 0x80));
    out.push_back(static_cast<std::uint8_t>(v));
    return out;
}

// The versioned encoding of (c, k) at n = c.size(), written directly.
Bytes versioned_bytes(const std::vector<Bytes>& coefficients, i64 k) {
    Bytes out{0, 1};
    for (const Bytes& field : {varint_of(coefficients.size()), varint_of(zigzag_of(k))})
        out.insert(out.end(), field.begin(), field.end());
    for (const Bytes& c : coefficients)
        out.insert(out.end(), c.begin(), c.end());
    return out;
}

template <class Codec, class Int>
Bytes encoded(const Int& c) {
    Bytes out;
    Codec::write(out, c);
    return out;
}

// Coefficients around every varint length boundary and the ends of i64.
std::vector<i64> edge_coefficients() {
    std::vector<i64> values{0, 1, -1, 63, -64, 64, -65, 8191, -8192, 8192, -8193};
    for (int bits = 13; bits < 63; bits += 7)
        for (i64 v : {(i64{1} << bits) - 1, i64{1} << bits, -(i64{1} << bits), -(i64{1} << bits) - 1})
            values.push_back(v);
    for (i64 v : {std::numeric_limits<i64>::max(), std::numeric_limits<i64>::max() - 1,
                  std::numeric_limits<i64>::min(), std::numeric_limits<i64>::min() + 1})
        values.push_back(v);
    std::mt19937_64 rng(54);
    for (int i = 0; i < 2000; ++i)
        values.push_back(static_cast<i64>(rng() >> (1 + rng() % 63)) * (rng() % 2 ? 1 : -1));
    return values;
}

}  // namespace

TEST_CASE("the binary form of a value is its versioned zigzag-varint encoding", "[format]") {
    // The value of the #54 MWE: 43 bytes in the decimal form, 22 now.
    const Acn4 x = Acn4::from_ints({-123456789012345, 7, 0, i64{1} << 61}, 3);
    const Bytes expected{0x00, 0x01, 0x04, 0x06, 0xf1, 0xfd, 0xee, 0xe0, 0x90, 0x92, 0x38,
                         0x0e, 0x00, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x40};
    REQUIRE(acn::serialize(x) == expected);
    const std::array<i64, 4> c{-123456789012345, 7, 0, i64{1} << 61};
    REQUIRE(acn::serialize_dyn(AcnDyn<CheckedI64>::from_ints(4, c, 3)) == expected);
    REQUIRE(acn::deserialize<4, CheckedI64>(expected) == x);

    // Zero: n = 1, k = 0, one coefficient 0.
    REQUIRE(acn::serialize_dyn(AcnDyn<CheckedI64>::zero()) == Bytes{0, 1, 1, 0, 0});
    REQUIRE(acn::serialize(Acn4::from_ints({0, -1, 0, 0}, -5)) == Bytes{0, 1, 4, 9, 0, 1, 0, 0});

    // Each field has one encoding, but (c, k) need not be canonical: 1 as
    // (2, 0, 0, 0)/sqrt2^2 decodes too, and serializes as (1, 0, 0, 0)/sqrt2^0.
    const Bytes one{0, 1, 4, 0, 2, 0, 0, 0};
    REQUIRE(acn::serialize(Acn4::one()) == one);
    for (const Bytes& bytes : {one, Bytes{0, 1, 4, 4, 4, 0, 0, 0}})
        REQUIRE(acn::deserialize<4, CheckedI64>(bytes) == Acn4::one());
}

// The Checked<Word> codec against a varint of zigzag(c) written here, and,
// for any backend, the generic codec through to_string/parse (what a
// backend without its own codec uses): equal bytes, and each reads back
// what the others wrote.
TEST_CASE("the coefficient codecs write and read the same zigzag varints", "[format]") {
    using acn::format_detail::DecimalZigzagCodec;
    using acn::format_detail::ZigzagCodec;
    for (const i64 v : edge_coefficients()) {
        INFO("c = " << v);
        const Bytes expected = varint_of(zigzag_of(v));
        REQUIRE(encoded<ZigzagCodec<CheckedI64>>(CheckedI64(v)) == expected);
        REQUIRE(encoded<DecimalZigzagCodec<CheckedI64>>(CheckedI64(v)) == expected);
        REQUIRE(ZigzagCodec<CheckedI64>::read(expected) == CheckedI64(v));
        REQUIRE(DecimalZigzagCodec<CheckedI64>::read(expected) == CheckedI64(v));
        REQUIRE(encoded<ZigzagCodec<acn::CheckedI128>>(acn::CheckedI128(v)) == expected);
        REQUIRE(ZigzagCodec<acn::CheckedI128>::read(expected) == acn::CheckedI128(v));
#if defined(ACN_WITH_GMP)
        REQUIRE(encoded<ZigzagCodec<acn::BigInt>>(acn::BigInt(v)) == expected);
        REQUIRE(encoded<DecimalZigzagCodec<acn::BigInt>>(acn::BigInt(v)) == expected);
        REQUIRE(ZigzagCodec<acn::BigInt>::read(expected) == acn::BigInt(v));
        REQUIRE(DecimalZigzagCodec<acn::BigInt>::read(expected) == acn::BigInt(v));
#endif
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

namespace {

// What DecimalZigzagCodec::write uses of a backend whose to_string() writes
// zero as "-0" (parse() must accept -?[0-9]+; to_string() is not
// constrained further).
struct NegativeZeroText {
    bool is_zero() const { return true; }
    std::string to_string() const { return "-0"; }
};

// A backend for the generic codec's read() that records the length of
// each text it is asked to parse, and holds what CheckedI64 holds.
struct ParseLog {
    inline static std::vector<std::size_t> lengths;
    static std::optional<ParseLog> parse(std::string_view text) {
        lengths.push_back(text.size());
        if (!CheckedI64::parse(text))
            return std::nullopt;
        return ParseLog{};
    }
};

}  // namespace

// The generic codec converted a varint of any length to decimal, in time
// quadratic in its length, before Int::parse could reject it: 16000 bytes
// took a second. A probe for 10^m <= |c| now rejects it for a fixed-width
// backend in linear time, and lets through any value that the backend holds.
TEST_CASE("the generic coefficient codec rejects a long varint without converting it", "[format][overflow]") {
    using acn::format_detail::DecimalZigzagCodec;
    Bytes huge(100000, 0xff);  // z = 2^700000 - 1, a negative c
    huge.back() = 0x7f;
    for (const bool negative : {true, false}) {
        INFO("negative: " << negative);
        huge.front() = negative ? 0xff : 0xfe;
        ParseLog::lengths.clear();
        CheckedI64::clear_overflow();
        REQUIRE_FALSE(DecimalZigzagCodec<ParseLog>::read(huge).has_value());
        REQUIRE(CheckedI64::overflow_seen());
        CheckedI64::clear_overflow();
        // Only the probe was parsed: -10^m or 10^m, m = (7 * 100000 - 8) * 3/10
        // = 209997 (the decimal conversion would have ~210000 digits too, but
        // take minutes).
        REQUIRE(ParseLog::lengths == std::vector<std::size_t>{209997 + (negative ? 2u : 1u)});
    }

    // Values that the backend holds pass the probe: the ends of i128 and two
    // values below them, in 18 and 19 bytes, and BigInt values of any length.
    const auto i128_min = static_cast<acn::i128>(acn::u128{1} << 127);  // no numeric_limits in strict mode
    for (const acn::i128 v : {i128_min, ~i128_min, i128_min / 3, ~i128_min / 5}) {
        const Bytes bytes = encoded<acn::format_detail::ZigzagCodec<acn::CheckedI128>>(acn::CheckedI128(v));
        REQUIRE(bytes.size() > DecimalZigzagCodec<acn::CheckedI128>::kProbeAbove);
        REQUIRE(DecimalZigzagCodec<acn::CheckedI128>::read(bytes) == acn::CheckedI128(v));
    }
    REQUIRE_FALSE(acn::CheckedI128::overflow_seen());
    // A rejected probe means c does not fit, but not the other way round: a
    // c just beyond i128 passes the probe (10^37 in 19 bytes), and the full
    // conversion rejects it. From 20 bytes on, the probe (10^39) fails.
    Bytes beyond(18, 0x80);  // z = 2^129, c = 2^128
    beyond.push_back(0x08);
    REQUIRE_FALSE(DecimalZigzagCodec<acn::CheckedI128>::read(beyond).has_value());
    REQUIRE(acn::CheckedI128::overflow_seen());
    acn::CheckedI128::clear_overflow();
#if defined(ACN_WITH_GMP)
    for (const int bits : {120, 121, 127, 128, 1000, 4097}) {
        const acn::BigInt power = acn::BigInt(1).shift_left(bits);
        for (const acn::BigInt& v : {power - acn::BigInt(1), -power}) {
            const Bytes bytes = encoded<acn::format_detail::ZigzagCodec<acn::BigInt>>(v);
            REQUIRE(DecimalZigzagCodec<acn::BigInt>::read(bytes) == v);
        }
    }
#endif
}

// The generic codec borrowed past the end of its groups for "-0" (a heap
// overflow under ASan); zero is one 0 byte whatever its text.
TEST_CASE("the generic coefficient codec writes zero as one 0 byte whatever its text", "[format]") {
    REQUIRE(encoded<acn::format_detail::DecimalZigzagCodec<NegativeZeroText>>(NegativeZeroText{}) == Bytes{0});
    REQUIRE(encoded<acn::format_detail::DecimalZigzagCodec<CheckedI64>>(CheckedI64(0)) == Bytes{0});
}

// A coefficient decodes into Checked<Word> iff it fits; otherwise the
// decoder flags overflow, like Checked<Word>::parse, so a driver can retry
// with BigInt. z = 2^bits - 1 is the minimum, -2^(bits-1).
TEST_CASE("Checked<Word> decodes exactly the coefficient varints that fit and flags the rest",
          "[format][overflow]") {
    using acn::format_detail::DecimalZigzagCodec;
    using acn::format_detail::ZigzagCodec;
    using Short = acn::Checked<std::int16_t>;
    // The minimal varint of z = 2^bits - 1 (plus_one: z = 2^bits).
    auto z_varint = [](int bits, int plus_one) {
        Bytes groups;
        if (plus_one == 0) {
            for (int remaining = bits; remaining > 0; remaining -= 7)
                groups.push_back(static_cast<std::uint8_t>(remaining >= 7 ? 0x7f : (1 << remaining) - 1));
        } else {
            groups.assign(static_cast<std::size_t>(bits / 7), 0);
            groups.push_back(static_cast<std::uint8_t>(1 << (bits % 7)));
        }
        for (std::size_t i = 0; i + 1 < groups.size(); ++i)
            groups[i] |= 0x80;
        return groups;
    };
    REQUIRE(z_varint(64, 0) == varint_of(~std::uint64_t{0}));
    REQUIRE(z_varint(63, 1) == varint_of(std::uint64_t{1} << 63));

    CheckedI64::clear_overflow();
    REQUIRE(ZigzagCodec<CheckedI64>::read(z_varint(64, 0)) == CheckedI64(std::numeric_limits<i64>::min()));
    REQUIRE(ZigzagCodec<Short>::read(z_varint(16, 0)) == Short(std::numeric_limits<std::int16_t>::min()));
    const auto i128_min = static_cast<acn::i128>(acn::u128{1} << 127);  // no numeric_limits in strict mode
    REQUIRE(ZigzagCodec<acn::CheckedI128>::read(z_varint(128, 0)) == acn::CheckedI128(i128_min));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    REQUIRE_FALSE(Short::overflow_seen());
    REQUIRE_FALSE(acn::CheckedI128::overflow_seen());

    // 2^bits (= 2^(bits-1) as a value), and far beyond, in each codec.
    for (const Bytes& too_big : {z_varint(64, 1), z_varint(70, 0), z_varint(200, 1)}) {
        INFO(too_big.size() << " bytes");
        CheckedI64::clear_overflow();
        REQUIRE_FALSE(ZigzagCodec<CheckedI64>::read(too_big).has_value());
        REQUIRE(CheckedI64::overflow_seen());
        CheckedI64::clear_overflow();
        REQUIRE_FALSE(DecimalZigzagCodec<CheckedI64>::read(too_big).has_value());
        REQUIRE(CheckedI64::overflow_seen());
        CheckedI64::clear_overflow();
    }
    Short::clear_overflow();
    REQUIRE_FALSE(ZigzagCodec<Short>::read(z_varint(16, 1)).has_value());
    REQUIRE(Short::overflow_seen());
    Short::clear_overflow();
    acn::CheckedI128::clear_overflow();
    REQUIRE_FALSE(ZigzagCodec<acn::CheckedI128>::read(z_varint(128, 1)).has_value());
    REQUIRE(acn::CheckedI128::overflow_seen());
    acn::CheckedI128::clear_overflow();

    // Through deserialize: rejected and flagged when well-formed, rejected
    // without the flag when not.
    const Bytes zero = varint_of(0);
    CheckedI64::clear_overflow();
    REQUIRE(acn::deserialize<4, CheckedI64>(versioned_bytes({z_varint(64, 0), varint_of(1), zero, zero}, 0)) ==
            Acn4::from_ints({std::numeric_limits<i64>::min(), -1, 0, 0}, 0));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    const Bytes too_big = versioned_bytes({z_varint(64, 1), zero, zero, zero}, 0);
    REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(too_big).has_value());
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(too_big).has_value());
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
    Bytes not_minimal = z_varint(200, 1);
    not_minimal.back() |= 0x80;
    not_minimal.push_back(0);
    for (const Bytes& malformed : {versioned_bytes({z_varint(200, 1), zero, zero}, 0),           // 3 coefficients
                                   versioned_bytes({z_varint(200, 1), zero, zero, zero, zero}, 0),  // 5
                                   versioned_bytes({not_minimal, zero, zero, zero}, 0)}) {
        REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(malformed).has_value());
        REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(malformed).has_value());
        REQUIRE_FALSE(CheckedI64::overflow_seen());
    }
#if defined(ACN_WITH_GMP)
    // BigInt reads it: 2^64 is the zigzag of 2^63.
    const std::array<acn::BigInt, 4> two_63{acn::BigInt(1).shift_left(63), acn::BigInt(0), acn::BigInt(0),
                                            acn::BigInt(0)};
    REQUIRE(acn::deserialize<4, acn::BigInt>(too_big) ==
            Acn<4, acn::BigInt>::from_coeffs(std::span<const acn::BigInt>(two_63), 0));
#endif
}

// A coefficient beyond i64 asks for a BigInt retry only if that retry can
// succeed: a value whose canonical k is below the minimum is malformed, so
// the versioned decoders do not set the flag for it. Canonicalizing lowers
// k by 2t + s (t shared trailing zeros, s the sqrt(2) step).
TEST_CASE("the versioned decoders flag no BigInt retry for a canonical k out of range", "[format][overflow]") {
    const Bytes zero{0};
    Bytes two_63(9, 0x80);  // zigzag(2^63) = 2^64
    two_63.push_back(0x02);
    Bytes minus_two_64(9, 0xff);  // zigzag(-2^64) = 2^65 - 1
    minus_two_64.push_back(0x03);
    // k in i128: with ACN_SCALE_EXP_64, k_min - 1 and 0 - k_min leave i64.
    const acn::i128 k_min = std::numeric_limits<acn::ScaleExp>::min();
    const struct {
        std::vector<Bytes> c;
        i64 reduction;  // 2t + s
    } cases[] = {
        {{two_63, zero, zero, zero}, 126},          // t = 63
        {{two_63, zero, two_63, zero}, 127},        // t = 63, s = 1
        {{minus_two_64, zero, zero, zero}, 128},    // t = 64
        {{two_63, varint_of(2), zero, zero}, 0},    // c1 = 1: t = 0
        {{minus_two_64, zero, two_63, zero}, 126},  // t = 63: c0 / 2^t even, c2 / 2^t odd
    };
    for (const auto& c : cases)
        for (const acn::i128 k : {k_min, k_min + c.reduction - 1, k_min + c.reduction, acn::i128{0}}) {
            if (k < k_min)
                continue;
            const Bytes bytes = versioned_bytes(c.c, static_cast<i64>(k));
            const bool retry = k - k_min >= c.reduction;  // the canonical k is in range
            INFO("2t + s = " << c.reduction << ", k = min + " << static_cast<std::uint64_t>(k - k_min));
            CheckedI64::clear_overflow();
            REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(bytes).has_value());
            REQUIRE(CheckedI64::overflow_seen() == retry);
            CheckedI64::clear_overflow();
            REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(bytes).has_value());
            REQUIRE(CheckedI64::overflow_seen() == retry);
            // A flag the caller had set stays set.
            CheckedI64::mark_overflow();
            REQUIRE_FALSE(acn::deserialize<4, CheckedI64>(bytes).has_value());
            REQUIRE_FALSE(acn::deserialize_dyn<CheckedI64>(bytes).has_value());
            REQUIRE(CheckedI64::overflow_seen());
            CheckedI64::clear_overflow();
#if defined(ACN_WITH_GMP)
            REQUIRE(acn::deserialize<4, acn::BigInt>(bytes).has_value() == retry);
            REQUIRE(acn::deserialize_dyn<acn::BigInt>(bytes).has_value() == retry);
#endif
        }
}

// The unversioned decimal form that serialize() wrote before #54 still
// decodes, to the same value as the versioned form of it.
TEST_CASE("the decoders still read the unversioned binary form", "[format]") {
    const Acn4 x = Acn4::from_ints({-123456789012345, 7, 0, i64{1} << 61}, 3);
    const Bytes unversioned{0x04, 0x06, 0x10, 0x2d, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
                            0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x01, 0x37, 0x01, 0x30, 0x13, 0x32, 0x33,
                            0x30, 0x35, 0x38, 0x34, 0x33, 0x30, 0x30, 0x39, 0x32, 0x31, 0x33, 0x36, 0x39,
                            0x33, 0x39, 0x35, 0x32};  // the #54 MWE's output before
    REQUIRE(acn::deserialize<4, CheckedI64>(unversioned) == x);
    const auto dyn = acn::deserialize_dyn<CheckedI64>(unversioned);
    REQUIRE(dyn.has_value());
    REQUIRE(acn::serialize_dyn(*dyn) == acn::serialize(x));
#if defined(ACN_WITH_GMP)
    REQUIRE(acn::deserialize<4, acn::BigInt>(unversioned).has_value());
#endif
}

TEST_CASE("the versioned binary form round-trips edge coefficients at every precision", "[format][dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    const std::vector<i64> edges = edge_coefficients();
    std::mt19937_64 rng(5454);
    CheckedI64::clear_overflow();
    for (acn::u32 n = 1; n <= 64; n *= 2)
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<i64> c(n);
            for (auto& v : c)
                v = edges[rng() % edges.size()];
            const Dyn value = Dyn::from_ints(n, c, static_cast<acn::ScaleExp>(rng() % 101) - 50);
            const Bytes bytes = acn::serialize_dyn(value);
            REQUIRE(acn::deserialize_dyn<CheckedI64>(bytes) == value);
            if (n == 4) {
                const auto back = acn::deserialize<4, CheckedI64>(bytes);
                REQUIRE(back.has_value());
                REQUIRE(acn::serialize(*back) == bytes);
            }
        }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

#if defined(ACN_WITH_GMP)

// The bytes do not depend on the backend: BigInt writes what Checked<i64>
// writes for a value that fits, and each reads the other's encoding.
TEST_CASE("Checked<i64> and BigInt write the same binary form", "[format][bigint]") {
    std::mt19937_64 rng(545);
    const std::vector<i64> edges = edge_coefficients();
    for (int trial = 0; trial < 500; ++trial) {
        std::array<i64, 4> c{};
        for (auto& v : c)
            v = edges[rng() % edges.size()];
        const auto k = static_cast<acn::ScaleExp>(rng() % 41) - 20;
        const Acn4 checked = Acn4::from_ints(c, k);
        std::array<acn::BigInt, 4> big_c;
        for (std::size_t j = 0; j < 4; ++j)
            big_c[j] = acn::BigInt(c[j]);
        const auto big = Acn<4, acn::BigInt>::from_coeffs(std::span<const acn::BigInt>(big_c), k);
        const Bytes bytes = acn::serialize(checked);
        REQUIRE(acn::serialize(big) == bytes);
        REQUIRE(acn::deserialize<4, acn::BigInt>(bytes) == big);
        REQUIRE(acn::deserialize<4, CheckedI64>(acn::serialize(big)) == checked);
    }
}

TEST_CASE("BigInt coefficients of any width round-trip through the versioned form", "[format][bigint]") {
    using acn::BigInt;
    std::mt19937_64 rng(5455);
    for (int bits : {1, 6, 7, 8, 62, 63, 64, 65, 127, 128, 129, 1000, 4096, 4097}) {
        for (int trial = 0; trial < 10; ++trial) {
            std::array<BigInt, 4> c;
            for (auto& v : c) {
                v = BigInt(1).shift_left(bits - 1);
                for (int b = 0; b + 62 < bits; b += 62)
                    v = v + BigInt(static_cast<i64>(rng() >> 2)).shift_left(b);
                if (rng() % 2)
                    v = -v;
                if (rng() % 4 == 0)
                    v = v + BigInt(-1);
            }
            const auto value = Acn<4, BigInt>::from_coeffs(std::span<const BigInt>(c), 1);
            INFO("bits = " << bits);
            const Bytes bytes = acn::serialize(value);
            REQUIRE(acn::deserialize<4, BigInt>(bytes) == value);
            REQUIRE(bytes.size() <= 4 + 4 * (static_cast<std::size_t>(bits) / 7 + 2));
            for (std::size_t j = 0; j < 4; ++j)  // the generic codec agrees
                REQUIRE(encoded<acn::format_detail::DecimalZigzagCodec<BigInt>>(value.coeffs()[j]) ==
                        encoded<acn::format_detail::ZigzagCodec<BigInt>>(value.coeffs()[j]));
        }
    }
}

#endif
