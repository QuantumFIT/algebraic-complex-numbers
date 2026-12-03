#pragma once

// PLAN.md §7.4: a readable canonical text form plus a round-tripping parser,
// and a binary serialization for caching verification results. Works for
// any Int backend that supplies to_string()/parse() (Checked<Word>,
// BigInt), so it's usable with Acn<N,Int> and AcnDyn<Int> alike. parse()
// must accept exactly the decimal integers -?[0-9]+, as theirs do. The
// binary form converts coefficients through them too, unless the backend
// has a coefficient codec of its own (Checked<Word> and BigInt do; see
// format_detail::ZigzagCodec).
//
// Text form: "(c0, c1, ..., c_{n-1})/sqrt2^k", optionally followed by a
// "  # ~a+bi" numeric-approximation comment that operator<< appends and
// parse() ignores (only whitespace and a '#' comment may follow k; the
// comment is not part of the round-trip contract -- it's for humans reading
// logs, in the stream's locale). The coefficients and k are plain ASCII
// decimal whatever the stream's locale and flags; the field width does not
// apply to them (operator<< resets it), so no fill is written into them.
//
// Binary form (#54): a 0 byte, the format version (1), varint(n),
// zigzag-varint(k), then each coefficient as a zigzag varint of any length:
// z = 2|c| - (c < 0) in 7-bit groups, least significant first, with the top
// bit set on every byte but the last (Protocol Buffers' sint64, without its
// 64-bit limit, since BigInt coefficients are unbounded). Every varint must
// be minimal (no trailing zero group), so each integer field has exactly one
// encoding, and serialize() writes the canonical (c, k), so equal values
// serialize to equal bytes. The decoders also accept a (c, k) that is not
// canonical and canonicalize it, so more than one input decodes to a value:
// (2, 0, 0, 0)/sqrt2^2 as well as (1, 0, 0, 0)/sqrt2^0.
// The bytes do not depend on the backend: a Checked<Word> decoder reads what
// a BigInt encoder wrote whenever the value fits, and vice versa.
//
// The decoders also read the older, unversioned binary form: varint(n),
// zigzag-varint(k), then per coefficient a varint-prefixed decimal-ASCII
// string (which serialize() wrote before #54; its varints need not be
// minimal). Its first byte, that of varint(n) with n >= 1, is never 0, so
// the first byte tells the two apart.
//
// The decoders take untrusted input: malformed input is nullopt rather than
// an exception, and the binary decoders allocate only in proportion to the
// input, whatever sizes it claims. A k outside ScaleExp's range, as given
// or after canonicalizing, is nullopt too. A well-formed coefficient that a
// Checked<Word> backend cannot hold is nullopt and sets its overflow flag,
// so a driver can retry with BigInt; malformed input never sets the flag.
// In the versioned binary form that includes a value whose canonical k is
// out of range, which the decoders work out from the bytes when a
// coefficient does not fit. The text form and the unversioned binary form
// check the canonical k only after all coefficients have been parsed, so
// for them such a value sets the flag, and the BigInt retry is nullopt.
// An AcnDyn precision must be valid (AcnDyn<Int>::is_valid_precision: a
// power of two of at most 2^30); any other is nullopt.

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <concepts>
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
#include "acn/int_backend.hpp"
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

// The first byte of the versioned binary form (no unversioned encoding
// starts with it), and the version serialize() writes.
inline constexpr std::uint8_t kVersionMarker = 0x00;
inline constexpr std::uint8_t kFormatVersion = 1;

inline bool is_versioned(const std::vector<std::uint8_t>& in) { return !in.empty() && in[0] == kVersionMarker; }

// read_varint, failing also unless the varint is minimal: its last byte is
// 0 only if it is the only one.
inline bool read_minimal_varint(const std::vector<std::uint8_t>& in, std::size_t& pos, std::uint64_t& out) {
    const std::size_t begin = pos;
    return read_varint(in, pos, out) && (in[pos - 1] != 0 || pos - begin == 1);
}

// The marker, version, n and k of a versioned encoding; pos is then at its
// first coefficient. Fails for a k outside ScaleExp's range.
inline bool read_versioned_header(const std::vector<std::uint8_t>& in, std::size_t& pos, std::uint64_t& n,
                                  ScaleExp& k) {
    std::uint64_t zigzag_k = 0;
    pos = 2;
    if (in.size() < 2 || in[0] != kVersionMarker || in[1] != kFormatVersion || !read_minimal_varint(in, pos, n) ||
        !read_minimal_varint(in, pos, zigzag_k))
        return false;
    const std::int64_t k_value = static_cast<std::int64_t>(zigzag_k >> 1) ^ -static_cast<std::int64_t>(zigzag_k & 1);
    if (!std::in_range<ScaleExp>(k_value))
        return false;
    k = static_cast<ScaleExp>(k_value);
    return true;
}

// The size of the minimal varint of any length at pos, or 0 if it is
// truncated or not minimal.
inline std::size_t varint_size(const std::vector<std::uint8_t>& in, std::size_t pos) {
    for (std::size_t end = pos; end < in.size(); ++end)
        if ((in[end] & 0x80) == 0)
            return in[end] != 0 || end == pos ? end - pos + 1 : 0;
    return 0;
}

// Whether the rest of in, from pos on, is exactly n minimal varints.
// Checked before anything is allocated for the coefficients: each takes at
// least one byte, so an n that the input cannot hold fails within
// in.size() steps.
inline bool well_formed_varints(const std::vector<std::uint8_t>& in, std::size_t pos, std::uint64_t n) {
    for (std::uint64_t j = 0; j < n; ++j) {
        const std::size_t size = varint_size(in, pos);
        if (size == 0)
            return false;
        pos += size;
    }
    return pos == in.size();
}

// The coefficient codec of the versioned binary form: write(out, c)
// appends c's zigzag varint; read(bytes) decodes the bytes of one minimal
// varint, or is nullopt, with Int's overflow flag set, if Int cannot hold
// the value. This one works for any IntBackend, through to_string() and
// parse(): the digits are converted to and from 7-bit groups in O(d^2) for
// d digits, so a backend for wide numbers should bring its own codec.
// Before it converts a long varint, read() asks Int::parse for a power of
// ten that |c| is known to reach, of c's sign. For a fixed-width backend,
// whose values form a range around 0, a rejected probe means it cannot
// hold c either. The converse does not hold, but the power grows with the
// varint's length, so such a backend rejects the probe, in O(d), for any
// varint more than a few bytes longer than its width (for i128: from 20
// bytes on), and a long varint in untrusted input costs it no conversion.
// Checked<Word>, and a backend with its own
// append_zigzag_varint/from_zigzag_varint (BigInt), use those below.
template <class Int>
struct DecimalZigzagCodec {
    // Varints up to this long are converted without the probe.
    static constexpr std::size_t kProbeAbove = 16;

    static void write(std::vector<std::uint8_t>& out, const Int& c) {
        // Zero first: its text could be "-0", which the borrow below for a
        // negative c would take past the end of groups.
        if (c.is_zero()) {
            out.push_back(0);
            return;
        }
        const std::string text = c.to_string();
        const bool negative = text.front() == '-';
        std::vector<std::uint8_t> digits;  // of |c|, most significant first
        for (std::size_t i = negative ? 1 : 0; i < text.size(); ++i)
            digits.push_back(static_cast<std::uint8_t>(text[i] - '0'));
        // |c| in 7-bit groups, least significant first: repeated division by 128.
        std::vector<std::uint8_t> groups;
        for (std::size_t first = 0; first < digits.size();) {
            unsigned remainder = 0;
            for (std::size_t i = first; i < digits.size(); ++i) {
                const unsigned current = remainder * 10 + digits[i];
                digits[i] = static_cast<std::uint8_t>(current / 128);
                remainder = current % 128;
            }
            groups.push_back(static_cast<std::uint8_t>(remainder));
            while (first < digits.size() && digits[first] == 0)
                ++first;
        }
        // z = 2|c| - negative: shift up by one bit, then subtract (|c| >= 1
        // if c is negative).
        unsigned carry = 0;
        for (auto& group : groups) {
            const unsigned shifted = (unsigned{group} << 1) | carry;
            group = static_cast<std::uint8_t>(shifted & 0x7f);
            carry = shifted >> 7;
        }
        if (carry != 0)
            groups.push_back(static_cast<std::uint8_t>(carry));
        if (negative) {
            std::size_t i = 0;
            for (; groups[i] == 0; ++i)
                groups[i] = 0x7f;
            --groups[i];
        }
        while (groups.size() > 1 && groups.back() == 0)
            groups.pop_back();
        for (std::size_t i = 0; i + 1 < groups.size(); ++i)
            groups[i] |= 0x80;
        out.insert(out.end(), groups.begin(), groups.end());
    }

    static std::optional<Int> read(std::span<const std::uint8_t> bytes) {
        if (bytes.size() > kProbeAbove) {
            // The varint is minimal, so z >= 2^(7(g - 1)) for g bytes, and
            // |c| >= z / 2 >= 2^(7g - 8) >= 10^m for m = (7g - 8) * 3/10.
            const std::size_t m = (7 * bytes.size() - 8) * 3 / 10;
            std::string probe((bytes[0] & 1) != 0 ? "-1" : "1");
            probe.append(m, '0');
            if (!Int::parse(probe))  // flags the number it cannot hold
                return std::nullopt;
        }
        std::vector<std::uint8_t> groups;  // z, least significant first
        for (const std::uint8_t byte : bytes)
            groups.push_back(static_cast<std::uint8_t>(byte & 0x7f));
        // |c| = (z + negative) / 2.
        const bool negative = (groups[0] & 1) != 0;
        if (negative) {
            std::size_t i = 0;
            for (; i < groups.size() && groups[i] == 0x7f; ++i)
                groups[i] = 0;
            if (i == groups.size())
                groups.push_back(1);
            else
                ++groups[i];
        }
        for (std::size_t i = 0; i < groups.size(); ++i) {
            const unsigned high = i + 1 < groups.size() ? groups[i + 1] & 1u : 0u;
            groups[i] = static_cast<std::uint8_t>((groups[i] >> 1) | (high << 6));
        }
        // To decimal digits, least significant first, by Horner's rule.
        std::vector<std::uint8_t> digits{0};
        for (std::size_t i = groups.size(); i-- > 0;) {
            unsigned carry = groups[i];
            for (auto& digit : digits) {
                const unsigned current = digit * 128u + carry;
                digit = static_cast<std::uint8_t>(current % 10);
                carry = current / 10;
            }
            for (; carry != 0; carry /= 10)
                digits.push_back(static_cast<std::uint8_t>(carry % 10));
        }
        while (digits.size() > 1 && digits.back() == 0)
            digits.pop_back();
        std::string text = negative ? "-" : "";
        for (std::size_t i = digits.size(); i-- > 0;)
            text.push_back(static_cast<char>('0' + digits[i]));
        return Int::parse(text);  // flags a number beyond a fixed-width Int
    }
};

template <class Int>
struct ZigzagCodec : DecimalZigzagCodec<Int> {};

template <class Word>
struct ZigzagCodec<Checked<Word>> {
    using Unsigned = typename detail::unsigned_word<Word>::type;
    static constexpr std::size_t kBits = sizeof(Word) * 8;
    static constexpr std::size_t kMaxSize = kBits / 7 + 1;  // bytes of the longest varint

    static Unsigned zigzag(Checked<Word> c) {
        const Word w = c.value();
        return static_cast<Unsigned>(static_cast<Unsigned>(static_cast<Unsigned>(w) << 1) ^
                                     static_cast<Unsigned>(w >> (kBits - 1)));
    }

    static void write(std::vector<std::uint8_t>& out, Checked<Word> c) {
        Unsigned z = zigzag(c);
        std::uint8_t buffer[kMaxSize];
        std::size_t size = 0;
        for (; z >= 0x80; z = static_cast<Unsigned>(z >> 7))
            buffer[size++] = static_cast<std::uint8_t>(static_cast<std::uint8_t>(z) | 0x80);
        buffer[size++] = static_cast<std::uint8_t>(z);
        out.insert(out.end(), buffer, buffer + size);
    }

    // z fits in Unsigned iff c fits in Word (zigzag is a bijection). The
    // varint is minimal, so a group at bit kBits or above is nonzero.
    // nullopt, without the overflow flag, if c does not fit: the decoders
    // decide whether to set it (see decode_varint_coefficients).
    static std::optional<Checked<Word>> read_unflagged(std::span<const std::uint8_t> bytes) {
        Unsigned z = 0;
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            const Unsigned group = static_cast<Unsigned>(bytes[i] & 0x7f);
            const std::size_t shift = 7 * i;
            if (shift >= kBits || (kBits - shift < 7 && (group >> (kBits - shift)) != 0))
                return std::nullopt;
            z = static_cast<Unsigned>(z | static_cast<Unsigned>(group << shift));
        }
        const auto negative_mask = static_cast<Unsigned>(Unsigned(0) - (z & 1u));
        return Checked<Word>(static_cast<Word>(static_cast<Unsigned>(z >> 1) ^ negative_mask));
    }

    static std::optional<Checked<Word>> read(std::span<const std::uint8_t> bytes) {
        auto value = read_unflagged(bytes);
        if (!value)
            Checked<Word>::mark_overflow();
        return value;
    }
};

template <class Int>
    requires requires(const Int& c, std::vector<std::uint8_t>& out, std::span<const std::uint8_t> bytes) {
        c.append_zigzag_varint(out);
        { Int::from_zigzag_varint(bytes) } -> std::same_as<std::optional<Int>>;
    }
struct ZigzagCodec<Int> {
    static void write(std::vector<std::uint8_t>& out, const Int& c) { c.append_zigzag_varint(out); }
    static std::optional<Int> read(std::span<const std::uint8_t> bytes) { return Int::from_zigzag_varint(bytes); }
};

// The versioned binary form of (c, k).
template <class Int>
std::vector<std::uint8_t> encode_versioned(std::span<const Int> c, ScaleExp k) {
    // The header is assembled on the stack, so that out is allocated once.
    std::uint8_t header[22] = {kVersionMarker, kFormatVersion};
    std::size_t size = 2;
    auto put = [&](std::uint64_t v) {
        for (; v >= 0x80; v >>= 7)
            header[size++] = static_cast<std::uint8_t>(v | 0x80);
        header[size++] = static_cast<std::uint8_t>(v);
    };
    put(c.size());
    const auto signed_k = static_cast<std::int64_t>(k);
    put((static_cast<std::uint64_t>(signed_k) << 1) ^ static_cast<std::uint64_t>(signed_k >> 63));
    // Room for the longest coefficients if the codec has a bound
    // (Checked<Word>) and there are few, else two bytes per coefficient.
    std::size_t total = size;
    if constexpr (requires { ZigzagCodec<Int>::kMaxSize; })
        total += c.size() <= 64 ? ZigzagCodec<Int>::kMaxSize * c.size() : 2 * c.size();
    else
        total += 2 * c.size();
    std::vector<std::uint8_t> out;
    out.reserve(total);
    out.insert(out.end(), header, header + size);
    for (const Int& x : c)
        ZigzagCodec<Int>::write(out, x);
    return out;
}

// The trailing zero bits of |c| for the minimal varint at pos of a nonzero
// c's zigzag z = 2|c| - (c < 0), with size its size: z's lowest bit is
// c < 0, and |c| = (z + (c < 0)) / 2, so they are one less than the run of
// trailing bits of z equal to its lowest. The varint is minimal, so a run
// of zeros ends within it.
inline std::uint64_t varint_coefficient_ctz(const std::vector<std::uint8_t>& in, std::size_t pos, std::size_t size) {
    const bool negative = (in[pos] & 1) != 0;
    std::uint64_t run = 0;
    for (std::size_t i = pos; i < pos + size; ++i) {
        const unsigned group = negative ? ~unsigned{in[i]} & 0x7fu : in[i] & 0x7fu;
        if (group != 0)
            return run + static_cast<std::uint64_t>(std::countr_zero(group)) - 1;
        run += 7;
    }
    return run - 1;  // negative, with z = 2^run - 1
}

// Whether the canonical k of the value that the n coefficient varints from
// pos on (well_formed_varints() accepted them) and k encode is in
// ScaleExp's range, worked out from the bytes, so also for coefficients that
// Int cannot hold. Canonicalizing lowers k by 2t + s: t is the trailing zero
// bits all nonzero coefficients share, and s = 1 iff n >= 4 and
// c[j] / 2^t and c[j + n/2] / 2^t have the same parity for every j < n/2
// (sqrt2_divides); c[j] / 2^t is odd iff c[j] has exactly t trailing zeros.
// Zero keeps k = 0. For decode_varint_coefficients, off the hot path.
ACN_COLD inline bool canonical_k_in_range(const std::vector<std::uint8_t>& in, std::size_t pos, std::size_t n,
                                          ScaleExp k) {
    constexpr std::uint64_t kZero = std::numeric_limits<std::uint64_t>::max();
    auto ctz_at = [&in](std::size_t at, std::size_t size) {
        return in[at] == 0 ? kZero : varint_coefficient_ctz(in, at, size);
    };
    std::uint64_t t = kZero;
    std::size_t half_pos = pos;  // the varint of c[n/2]
    for (std::size_t j = 0, at = pos; j < n; ++j) {
        if (j == n / 2)
            half_pos = at;
        const std::size_t size = varint_size(in, at);
        t = std::min(t, ctz_at(at, size));
        at += size;
    }
    if (t == kZero)
        return true;
    bool sqrt2_step = n >= 4;
    for (std::size_t j = 0, low = pos, high = half_pos; sqrt2_step && j < n / 2; ++j) {
        const std::size_t low_size = varint_size(in, low), high_size = varint_size(in, high);
        sqrt2_step = (ctz_at(low, low_size) == t) == (ctz_at(high, high_size) == t);
        low += low_size;
        high += high_size;
    }
    // k - min, which fits in 64 unsigned bits for a 32- or 64-bit ScaleExp.
    const std::uint64_t room =
        static_cast<std::uint64_t>(k) - static_cast<std::uint64_t>(std::numeric_limits<ScaleExp>::min());
    return t <= room / 2 && 2 * t + (sqrt2_step ? 1 : 0) <= room;
}

// A codec whose read_unflagged() rejects a value Int cannot hold without
// setting the overflow flag (Checked<Word>'s).
template <class Int>
concept UnflaggedZigzagCodec = requires(std::span<const std::uint8_t> bytes) {
    { ZigzagCodec<Int>::read_unflagged(bytes) } -> std::same_as<std::optional<Int>>;
};

// decode_varint_coefficients() after Int could not hold a coefficient of
// the versioned encoding in: the overflow flag is to be set, so that a
// driver retries with BigInt, unless the value's canonical k is out of
// range, which makes the input malformed (that retry would reject it too).
// With read_unflagged() the flag is set here, or not; otherwise Int::parse
// has set it, and it is cleared again unless it was set before, as
// parse_coefficients() does for a malformed text. The header is read again
// here, so that the decoding loop keeps nothing live for this.
template <class Int>
ACN_COLD void flag_overflow_unless_malformed(const std::vector<std::uint8_t>& in, bool flagged_before) {
    std::size_t pos = 0;
    std::uint64_t n = 0;
    ScaleExp k = 0;
    read_versioned_header(in, pos, n, k);  // cannot fail: the decoder has read it
    const bool retry = canonical_k_in_range(in, pos, static_cast<std::size_t>(n), k);
    if constexpr (UnflaggedZigzagCodec<Int>) {
        if (retry)
            Int::mark_overflow();
    } else if (!retry && !flagged_before) {
        Int::clear_overflow();
    }
}

// ZigzagCodec<Int>::read_unflagged() if it has one, else read().
template <class Int>
ACN_INLINE std::optional<Int> read_coefficient(std::span<const std::uint8_t> bytes) {
    if constexpr (UnflaggedZigzagCodec<Int>)
        return ZigzagCodec<Int>::read_unflagged(bytes);
    else
        return ZigzagCodec<Int>::read(bytes);
}

// Decodes out.size() coefficient varints of the versioned encoding in from
// pos on, which well_formed_varints() accepted; false if Int cannot hold
// one. The input is well-formed, so that is the only failure, and it sets
// the overflow flag unless the canonical k is out of range (see
// flag_overflow_unless_malformed). Forced inline: GCC 15 kept it out of
// line, which cost deserialize<4, CheckedI64> about 5% more instructions.
template <class Int>
ACN_INLINE bool decode_varint_coefficients(std::span<Int> out, const std::vector<std::uint8_t>& in, std::size_t pos) {
    bool flagged_before = false;
    if constexpr (!UnflaggedZigzagCodec<Int>)
        flagged_before = Int::overflow_seen();
    for (Int& c : out) {
        const std::size_t size = varint_size(in, pos);
        auto value = read_coefficient<Int>(std::span<const std::uint8_t>(in.data() + pos, size));
        if (!value) {
            flag_overflow_unless_malformed<Int>(in, flagged_before);
            return false;
        }
        c = std::move(*value);
        pos += size;
    }
    return true;
}

// The coefficient syntax of the text form and the unversioned binary form,
// -?[0-9]+: exactly what Checked<Word>::parse and BigInt::parse accept, so
// the decoders leave it to Int::parse except where parse_coefficients()
// fails.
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

/// Binary encoding: a 0 byte, the format version 1, varint(N),
/// zigzag-varint(k), then a zigzag varint per coefficient (see the file
/// comment). The same bytes for every backend. See deserialize().
template <std::size_t N, class Int>
std::vector<std::uint8_t> serialize(const Acn<N, Int>& value) {
    return format_detail::encode_versioned<Int>(value.coeffs(), value.scale_exp());
}

/// Inverse of serialize(); nullopt on truncated/malformed/mismatched-N
/// input, including bytes after the last coefficient and a varint that is
/// not minimal. Also reads the unversioned form serialize() wrote before.
template <std::size_t N, class Int>
std::optional<Acn<N, Int>> deserialize(const std::vector<std::uint8_t>& bytes) {
    std::size_t pos = 0;
    std::uint64_t n = 0;
    ScaleExp k = 0;
    // In both forms the coefficients are constructed only once the framing
    // is known to be well-formed, so that malformed input costs no N Int
    // constructions.
    if (format_detail::is_versioned(bytes)) {
        if (!format_detail::read_versioned_header(bytes, pos, n, k) || n != N ||
            !format_detail::well_formed_varints(bytes, pos, N))
            return std::nullopt;
        std::array<Int, N> coeffs{};
        if (!format_detail::decode_varint_coefficients<Int>(std::span<Int>(coeffs), bytes, pos))
            return std::nullopt;
        return format_detail::decoded_value<Acn<N, Int>, Int>(std::span<const Int>(coeffs), k);
    }
    if (!format_detail::read_varint(bytes, pos, n) || n != N)
        return std::nullopt;
    if (!format_detail::read_scale_exp(bytes, pos, k) || !format_detail::well_formed_coefficients(bytes, pos, N))
        return std::nullopt;
    std::array<Int, N> coeffs{};
    if (!format_detail::parse_coefficients<Int>(std::span<Int>(coeffs), format_detail::text_reader(bytes, pos)))
        return std::nullopt;
    return format_detail::decoded_value<Acn<N, Int>, Int>(std::span<const Int>(coeffs), k);
}

/// Binary encoding for AcnDyn, the same as serialize()'s with n =
/// value.precision(); see deserialize_dyn().
template <class Int>
std::vector<std::uint8_t> serialize_dyn(const AcnDyn<Int>& value) {
    return format_detail::encode_versioned<Int>(value.coeffs(), value.scale_exp());
}

/// Inverse of serialize_dyn(); nullopt on truncated/malformed input,
/// including bytes after the last coefficient, a varint that is not
/// minimal, and an n that is not a power of two of at most 2^30. Allocates
/// only for the coefficients the input holds, never for the n it claims.
/// Also reads the unversioned form serialize_dyn() wrote before.
template <class Int>
std::optional<AcnDyn<Int>> deserialize_dyn(const std::vector<std::uint8_t>& bytes) {
    std::size_t pos = 0;
    std::uint64_t n = 0;
    ScaleExp k = 0;
    if (format_detail::is_versioned(bytes)) {
        // n is checked before anything is allocated for it: a valid
        // precision (#19) that the input holds (#12).
        if (!format_detail::read_versioned_header(bytes, pos, n, k) || !AcnDyn<Int>::is_valid_precision(n) ||
            !format_detail::well_formed_varints(bytes, pos, n))
            return std::nullopt;
        std::vector<Int> coeffs(static_cast<std::size_t>(n));
        if (!format_detail::decode_varint_coefficients<Int>(std::span<Int>(coeffs), bytes, pos))
            return std::nullopt;
        return format_detail::decoded_value<AcnDyn<Int>, Int>(std::span<const Int>(coeffs), k);
    }
    // Checked before anything else: AcnDyn<Int>::is_valid_precision (#19).
    if (!format_detail::read_varint(bytes, pos, n) || !AcnDyn<Int>::is_valid_precision(n))
        return std::nullopt;
    if (!format_detail::read_scale_exp(bytes, pos, k) || !format_detail::well_formed_coefficients(bytes, pos, n))
        return std::nullopt;
    std::vector<Int> coeffs(static_cast<std::size_t>(n));
    if (!format_detail::parse_coefficients<Int>(std::span<Int>(coeffs), format_detail::text_reader(bytes, pos)))
        return std::nullopt;
    return format_detail::decoded_value<AcnDyn<Int>, Int>(std::span<const Int>(coeffs), k);
}

}  // namespace acn
