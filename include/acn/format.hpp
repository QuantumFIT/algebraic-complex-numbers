#pragma once

// PLAN.md §7.4: a readable canonical text form plus a round-tripping parser,
// and a binary serialization for caching verification results. Works for
// any Int backend that supplies to_string()/parse() (Checked<Word>,
// BigInt), so it's usable with Acn<N,Int> and AcnDyn<Int> alike. parse()
// must accept exactly the decimal integers -?[0-9]+, as theirs do.
//
// Text form: "(c0, c1, ..., c_{n-1})/sqrt2^k", optionally followed by a
// "  # ~a+bi" numeric-approximation comment that operator<< appends and
// parse() ignores (only whitespace and a '#' comment may follow k; the
// comment is not part of the round-trip contract -- it's for humans reading
// logs, in the stream's locale). The coefficients and k are plain ASCII
// decimal whatever the stream's locale and flags; the field width does not
// apply to them (operator<< resets it), so no fill is written into them.
//
// Binary form: varint(n), zigzag-varint(k), then per coefficient a
// varint-prefixed decimal-ASCII string (reusing Int::to_string()/parse()
// rather than a machine-word-width encoding, since BigInt coefficients are
// not bounded to a fixed width).
//
// The decoders take untrusted input: malformed input is nullopt rather than
// an exception, and the binary decoders allocate only in proportion to the
// input, whatever sizes it claims. A k outside ScaleExp's range, as given
// or after canonicalizing, is nullopt too. A well-formed coefficient that a
// Checked<Word> backend cannot hold is nullopt and sets its overflow flag,
// so a driver can retry with BigInt; malformed input never sets the flag.
// An AcnDyn precision must be valid (AcnDyn<Int>::is_valid_precision: a
// power of two of at most 2^30); any other is nullopt.

#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "acn/acn_dynamic.hpp"
#include "acn/acn_static.hpp"
#include "acn/config.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

namespace format_detail {

inline void write_varint(std::vector<std::uint8_t>& out, std::uint64_t v) {
    while (v >= 0x80) {
        out.push_back(static_cast<std::uint8_t>(v) | 0x80);
        v >>= 7;
    }
    out.push_back(static_cast<std::uint8_t>(v));
}

// Fails on truncated input and on a value beyond 64 bits: the 10th byte
// holds bit 63 only, so it must be 0 or 1 (its other bits used to be
// dropped, and with them the value's high bits).
inline bool read_varint(const std::vector<std::uint8_t>& in, std::size_t& pos, std::uint64_t& out) {
    out = 0;
    int shift = 0;
    while (true) {
        if (pos >= in.size())
            return false;
        std::uint8_t byte = in[pos++];
        if (shift == 63 && byte > 1)
            return false;
        out |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
        if ((byte & 0x80) == 0)
            return true;
        shift += 7;
    }
}

inline void write_zigzag(std::vector<std::uint8_t>& out, std::int64_t v) {
    write_varint(out, (static_cast<std::uint64_t>(v) << 1) ^ static_cast<std::uint64_t>(v >> 63));
}

inline bool read_zigzag(const std::vector<std::uint8_t>& in, std::size_t& pos, std::int64_t& out) {
    std::uint64_t raw = 0;
    if (!read_varint(in, pos, raw))
        return false;
    out = static_cast<std::int64_t>(raw >> 1) ^ -static_cast<std::int64_t>(raw & 1);
    return true;
}

// A zigzag-varint k; fails if it is outside ScaleExp's range (it used to be
// truncated, so 2^32 decoded as 0).
inline bool read_scale_exp(const std::vector<std::uint8_t>& in, std::size_t& pos, ScaleExp& out) {
    std::int64_t k = 0;
    if (!read_zigzag(in, pos, k) || !std::in_range<ScaleExp>(k))
        return false;
    out = static_cast<ScaleExp>(k);
    return true;
}

// The coefficient syntax of both forms, -?[0-9]+: exactly what
// Checked<Word>::parse and BigInt::parse accept, so the decoders leave it
// to Int::parse except where parse_coefficients() fails.
constexpr bool is_decimal(std::string_view text) {
    std::size_t i = !text.empty() && text.front() == '-' ? 1 : 0;
    if (i == text.size())
        return false;
    for (; i < text.size(); ++i)
        if (text[i] < '0' || text[i] > '9')
            return false;
    return true;
}

// The next varint-prefixed coefficient text, as a view into in. The length
// is checked against what is left, not as pos + len, which can wrap.
inline bool read_text(const std::vector<std::uint8_t>& in, std::size_t& pos, std::string_view& text) {
    std::uint64_t len = 0;
    if (!read_varint(in, pos, len) || len > in.size() - pos)
        return false;
    text = std::string_view(reinterpret_cast<const char*>(in.data()) + pos, static_cast<std::size_t>(len));
    pos += static_cast<std::size_t>(len);
    return true;
}

// Whether the rest of in, from pos on, is exactly n coefficient texts.
// Checked before anything is allocated for the coefficients: each text
// takes at least one byte, so an n that the input cannot hold (a few bytes
// claiming n = 2^40) fails within in.size() steps.
inline bool well_formed_coefficients(const std::vector<std::uint8_t>& in, std::size_t pos, std::uint64_t n) {
    std::string_view text;
    for (std::uint64_t j = 0; j < n; ++j)
        if (!read_text(in, pos, text))
            return false;
    return pos == in.size();
}

// The coefficient texts that well_formed_coefficients() accepted, from pos
// on, one per call: a next_text for parse_coefficients().
inline auto text_reader(const std::vector<std::uint8_t>& in, std::size_t pos) {
    return [&in, pos]() mutable {
        std::string_view text;
        read_text(in, pos, text);  // cannot fail: checked by well_formed_coefficients()
        return text;
    };
}

// The coefficient tokens of the text form, one per call.
template <class Tokens>
auto token_reader(const Tokens& tokens) {
    return [&tokens, j = std::size_t{0}]() mutable { return std::string_view(tokens[j++]); };
}

// Clears Int's overflow flag if one of the next count coefficient texts is
// malformed; see parse_coefficients().
template <class Int, class NextText>
ACN_COLD void unflag_if_malformed(std::size_t count, NextText& next_text) {
    for (; count > 0; --count)
        if (!is_decimal(next_text())) {
            Int::clear_overflow();
            return;
        }
}

// Parses out.size() coefficient texts, each from next_text(), into out;
// false if Int::parse rejects one. It rejects a malformed text, and with
// the overflow flag a well-formed number it cannot hold. A malformed input
// must not leave the flag set, even if it also holds such a number: after
// that failure the remaining texts are checked too, off the hot path, and
// the flag (clear before) is cleared again if one of them is malformed.
template <class Int, class NextText>
bool parse_coefficients(std::span<Int> out, NextText next_text) {
    const bool flagged_before = Int::overflow_seen();
    for (std::size_t j = 0; j < out.size(); ++j) {
        auto v = Int::parse(next_text());
        if (!v) {
            if (!flagged_before && Int::overflow_seen())
                unflag_if_malformed<Int>(out.size() - j - 1, next_text);
            return false;
        }
        out[j] = std::move(*v);
    }
    return true;
}

// Value::from_coeffs(c, k) for decoded (c, k), or nullopt if the value's
// canonical k is outside ScaleExp's range. Canonicalizing lowers k by
// 2t + s, t the trailing zero bits all coefficients share and s <= 1, so it
// can leave the range for an encoding that is not canonical although its
// own k is in it: (2, 0, 0, 0)/sqrt2^k is 1/sqrt2^(k - 2), and from_coeffs
// raises std::overflow_error for it at the minimum k.
template <class Value, class Int>
std::optional<Value> decoded_value(std::span<const Int> c, ScaleExp k) {
    int shared_ctz = -1;
    for (const auto& coeff : c) {
        if (coeff.is_zero())
            continue;
        const int t = coeff.ctz();
        if (shared_ctz < 0 || t < shared_ctz)
            shared_ctz = t;
        if (shared_ctz == 0)
            break;
    }
    ScaleExp lowest;
    if (shared_ctz < 0 || !__builtin_sub_overflow(k, 2LL * shared_ctz + 1, &lowest))
        return Value::from_coeffs(c, k);
    // Rare: k is within 2t + 1 of the minimum. Canonicalize at the maximum k
    // instead, which a lowering by at most 2t + 1 < 2^32 cannot take out of
    // range, and then move the canonical value to its actual k.
    constexpr ScaleExp kMaxK = std::numeric_limits<ScaleExp>::max();
    const Value at_max = Value::from_coeffs(c, kMaxK);
    ScaleExp canonical_k;
    if (__builtin_sub_overflow(k, static_cast<long long>(kMaxK) - at_max.scale_exp(), &canonical_k))
        return std::nullopt;
    return Value::from_coeffs(at_max.coeffs(), canonical_k);
}

struct ParsedFields {
    std::vector<std::string_view> coeff_tokens;  // views into the parsed text
    ScaleExp k = 0;
};

// ASCII whitespace; std::isspace depends on the C locale.
constexpr bool is_space(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\v' || ch == '\f' || ch == '\r';
}

// Writes k in plain decimal. Through the stream, k would follow its locale
// (a grouping numpunct writes 1235 as "1,235") and flags (std::hex,
// std::showpos), which parse() cannot read back.
inline void write_scale_exp(std::ostream& os, ScaleExp k) {
    char digits[24];
    const char* const end = std::to_chars(digits, digits + sizeof(digits), k).ptr;
    os.write(digits, end - digits);
}

// Parses "(c0, c1, ..., c_{n-1})/sqrt2^k", which only whitespace and a '#'
// comment (as operator<< appends) may follow. More than max_coeffs
// coefficients is nullopt, as soon as the next one starts.
inline std::optional<ParsedFields> parse_fields(std::string_view text, std::size_t max_coeffs) {
    std::size_t i = 0;
    while (i < text.size() && is_space(text[i]))
        ++i;
    if (i >= text.size() || text[i] != '(')
        return std::nullopt;
    ++i;

    ParsedFields result;
    std::size_t start = i;
    bool closed = false;
    while (i < text.size()) {
        char ch = text[i];
        if (ch == ')' || ch == ',') {
            if (result.coeff_tokens.size() == max_coeffs)
                return std::nullopt;
            result.coeff_tokens.push_back(text.substr(start, i - start));
            ++i;
            if (ch == ')') {
                closed = true;
                break;
            }
            while (i < text.size() && text[i] == ' ')
                ++i;
            start = i;
            continue;
        }
        ++i;
    }
    if (!closed || result.coeff_tokens.empty())
        return std::nullopt;

    constexpr std::string_view marker = "/sqrt2^";
    if (text.substr(i, marker.size()) != marker)
        return std::nullopt;
    i += marker.size();

    // k is -?[0-9]+ within ScaleExp's range: from_chars reports anything
    // larger as out of range (it used to be truncated, so 2^32 parsed as 0).
    const auto [k_end, ec] = std::from_chars(text.data() + i, text.data() + text.size(), result.k);
    if (ec != std::errc())
        return std::nullopt;
    // A grouped k such as "1,235" (which operator<< wrote under a grouping
    // locale) must not parse as k = 1, so nothing else may follow.
    i = static_cast<std::size_t>(k_end - text.data());
    while (i < text.size() && is_space(text[i]))
        ++i;
    if (i < text.size() && text[i] != '#')
        return std::nullopt;
    return result;
}

}  // namespace format_detail

/// Writes "(c0,...,c_{n-1})/sqrt2^k  # ~a+bi"; round-trips through parse()
/// whatever the stream's locale.
template <std::size_t N, class Int>
std::ostream& operator<<(std::ostream& os, const Acn<N, Int>& value) {
    os.width(0);  // the width would pad before '(' or, std::left, after it
    os << '(';
    auto c = value.coeffs();
    for (std::size_t j = 0; j < N; ++j) {
        if (j)
            os << ", ";
        os << c[j].to_string();
    }
    os << ")/sqrt2^";
    format_detail::write_scale_exp(os, value.scale_exp());
    auto approx = value.to_complex();
    os << "  # ~" << approx.real() << (approx.imag() < 0.0 ? "" : "+") << approx.imag() << 'i';
    return os;
}

/// Writes "(c0,...,c_{n-1})/sqrt2^k  # ~a+bi"; round-trips through
/// parse_dyn() whatever the stream's locale.
template <class Int>
std::ostream& operator<<(std::ostream& os, const AcnDyn<Int>& value) {
    os.width(0);  // see the Acn overload
    os << '(';
    auto c = value.coeffs();
    for (std::size_t j = 0; j < c.size(); ++j) {
        if (j)
            os << ", ";
        os << c[j].to_string();
    }
    os << ")/sqrt2^";
    format_detail::write_scale_exp(os, value.scale_exp());
    auto approx = value.to_complex();
    os << "  # ~" << approx.real() << (approx.imag() < 0.0 ? "" : "+") << approx.imag() << 'i';
    return os;
}

/// Inverse of operator<<; nullopt on malformed text or wrong precision.
template <std::size_t N, class Int>
std::optional<Acn<N, Int>> parse(std::string_view text) {
    auto fields = format_detail::parse_fields(text, N);
    if (!fields || fields->coeff_tokens.size() != N)
        return std::nullopt;
    std::array<Int, N> coeffs{};
    if (!format_detail::parse_coefficients<Int>(std::span<Int>(coeffs), format_detail::token_reader(fields->coeff_tokens)))
        return std::nullopt;
    return format_detail::decoded_value<Acn<N, Int>, Int>(std::span<const Int>(coeffs), fields->k);
}

/// Inverse of operator<< for AcnDyn; nullopt on malformed text, including
/// a number of coefficients that is not a power of two of at most 2^30.
template <class Int>
std::optional<AcnDyn<Int>> parse_dyn(std::string_view text) {
    auto fields = format_detail::parse_fields(text, AcnDyn<Int>::kMaxPrecision);
    if (!fields || !AcnDyn<Int>::is_valid_precision(fields->coeff_tokens.size()))
        return std::nullopt;
    std::vector<Int> coeffs(fields->coeff_tokens.size());
    if (!format_detail::parse_coefficients<Int>(std::span<Int>(coeffs), format_detail::token_reader(fields->coeff_tokens)))
        return std::nullopt;
    return format_detail::decoded_value<AcnDyn<Int>, Int>(std::span<const Int>(coeffs), fields->k);
}

/// Binary encoding: varint(N), zigzag-varint(k), varint-prefixed decimal
/// coefficients. See deserialize().
template <std::size_t N, class Int>
std::vector<std::uint8_t> serialize(const Acn<N, Int>& value) {
    std::vector<std::uint8_t> out;
    format_detail::write_varint(out, static_cast<std::uint64_t>(N));
    format_detail::write_zigzag(out, static_cast<std::int64_t>(value.scale_exp()));
    auto c = value.coeffs();
    for (std::size_t j = 0; j < N; ++j) {
        std::string text = c[j].to_string();
        format_detail::write_varint(out, static_cast<std::uint64_t>(text.size()));
        out.insert(out.end(), text.begin(), text.end());
    }
    return out;
}

/// Inverse of serialize(); nullopt on truncated/malformed/mismatched-N
/// input, including bytes after the last coefficient.
template <std::size_t N, class Int>
std::optional<Acn<N, Int>> deserialize(const std::vector<std::uint8_t>& bytes) {
    std::size_t pos = 0;
    std::uint64_t n = 0;
    if (!format_detail::read_varint(bytes, pos, n) || n != N)
        return std::nullopt;
    ScaleExp k = 0;
    if (!format_detail::read_scale_exp(bytes, pos, k) || !format_detail::well_formed_coefficients(bytes, pos, N))
        return std::nullopt;
    std::array<Int, N> coeffs{};
    if (!format_detail::parse_coefficients<Int>(std::span<Int>(coeffs), format_detail::text_reader(bytes, pos)))
        return std::nullopt;
    return format_detail::decoded_value<Acn<N, Int>, Int>(std::span<const Int>(coeffs), k);
}

/// Binary encoding for AcnDyn; see serialize()/deserialize_dyn().
template <class Int>
std::vector<std::uint8_t> serialize_dyn(const AcnDyn<Int>& value) {
    std::vector<std::uint8_t> out;
    format_detail::write_varint(out, static_cast<std::uint64_t>(value.precision()));
    format_detail::write_zigzag(out, static_cast<std::int64_t>(value.scale_exp()));
    auto c = value.coeffs();
    for (std::size_t j = 0; j < c.size(); ++j) {
        std::string text = c[j].to_string();
        format_detail::write_varint(out, static_cast<std::uint64_t>(text.size()));
        out.insert(out.end(), text.begin(), text.end());
    }
    return out;
}

/// Inverse of serialize_dyn(); nullopt on truncated/malformed input,
/// including bytes after the last coefficient and an n that is not a power
/// of two of at most 2^30. Allocates only for the coefficients the input
/// holds, never for the n it claims.
template <class Int>
std::optional<AcnDyn<Int>> deserialize_dyn(const std::vector<std::uint8_t>& bytes) {
    std::size_t pos = 0;
    std::uint64_t n = 0;
    // Checked before anything else: AcnDyn<Int>::is_valid_precision (#19).
    if (!format_detail::read_varint(bytes, pos, n) || !AcnDyn<Int>::is_valid_precision(n))
        return std::nullopt;
    ScaleExp k = 0;
    if (!format_detail::read_scale_exp(bytes, pos, k) || !format_detail::well_formed_coefficients(bytes, pos, n))
        return std::nullopt;
    std::vector<Int> coeffs(static_cast<std::size_t>(n));
    if (!format_detail::parse_coefficients<Int>(std::span<Int>(coeffs), format_detail::text_reader(bytes, pos)))
        return std::nullopt;
    return format_detail::decoded_value<AcnDyn<Int>, Int>(std::span<const Int>(coeffs), k);
}

}  // namespace acn
