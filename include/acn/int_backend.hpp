#pragma once

#include <algorithm>
#include <bit>
#include <compare>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>

#include "acn/config.hpp"
#include "acn/hash_mix.hpp"
#include "acn/stats.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

namespace detail {

// Number of leading zero bits of an unsigned word. std::countl_zero does not
// accept unsigned __int128 in strict ISO mode, so wider words are counted
// over their two 64-bit halves.
template <class Unsigned>
constexpr int leading_zeros(Unsigned bits) {
    if constexpr (sizeof(Unsigned) <= sizeof(u64)) {
        return std::countl_zero(bits);
    } else {
        static_assert(sizeof(Unsigned) == 2 * sizeof(u64));
        const u64 high = static_cast<u64>(bits >> 64);
        return high != 0 ? std::countl_zero(high) : 64 + std::countl_zero(static_cast<u64>(bits));
    }
}

// Number of trailing zero bits of a nonzero unsigned word, over two 64-bit
// halves for a wider word (as leading_zeros).
template <class Unsigned>
constexpr int trailing_zeros(Unsigned bits) {
    if constexpr (sizeof(Unsigned) <= sizeof(u64)) {
        return std::countr_zero(bits);
    } else {
        static_assert(sizeof(Unsigned) == 2 * sizeof(u64));
        const u64 low = static_cast<u64>(bits);
        return low != 0 ? std::countr_zero(low) : 64 + std::countr_zero(static_cast<u64>(bits >> 64));
    }
}

// The unsigned type of the same width as a signed machine word. In strict
// ISO mode (-std=c++20, which this project builds with) the standard type
// traits do not treat __int128 as an integer type: std::is_signed_v is
// false and std::make_unsigned_t does not compile for it, so i128 is
// mapped to u128 by hand.
template <class Word>
struct unsigned_word {
    static_assert(std::is_integral_v<Word> && std::is_signed_v<Word>, "Checked<Word> needs a signed integer Word");
    using type = std::make_unsigned_t<Word>;
};

template <>
struct unsigned_word<i128> {
    using type = u128;
};

}  // namespace detail

// A machine-word integer wrapped with overflow-checked arithmetic. Overflow
// does not throw or abort; it sets a thread-local sticky flag that a driver
// polls at a checkpoint and reacts to (typically: restart the computation
// with a bignum backend). This keeps the checked type usable as a drop-in
// operand in expressions without threading a status through every operator.
// The flag is per thread and per Word: CheckedI64 and CheckedI128 have
// separate flags, and a parallel driver polls the flag in every worker.
template <class Word>
/// Machine-word integer with overflow-checked arithmetic; overflow sets a
/// thread-local sticky flag (see overflow_seen()) rather than trapping.
class Checked {
    Word word_ = 0;

    using Unsigned = typename detail::unsigned_word<Word>::type;
    static constexpr int bit_width = static_cast<int>(sizeof(Word) * 8);

    static bool& overflow_flag() {
        thread_local bool flag = false;
        return flag;
    }

public:
    using word_type = Word;

    constexpr Checked() = default;
    constexpr Checked(Word value) : word_(value) {}

    constexpr Word value() const { return word_; }

    static bool overflow_seen() { return overflow_flag(); }
    static void clear_overflow() { overflow_flag() = false; }
    static void mark_overflow() {
        overflow_flag() = true;
        ACN_STAT_INC(overflow_flags_seen);
    }

    friend constexpr Checked operator+(Checked a, Checked b) {
        Word result;
        if (__builtin_add_overflow(a.word_, b.word_, &result))
            mark_overflow();
        return Checked(result);
    }

    friend constexpr Checked operator-(Checked a, Checked b) {
        Word result;
        if (__builtin_sub_overflow(a.word_, b.word_, &result))
            mark_overflow();
        return Checked(result);
    }

    friend constexpr Checked operator*(Checked a, Checked b) {
        Word result;
        if (__builtin_mul_overflow(a.word_, b.word_, &result))
            mark_overflow();
        return Checked(result);
    }

    // -min does not fit: flagged, and the result wraps to min (computed as
    // 0 - word_ with the overflow builtin, so there is no signed-overflow UB).
    // The operators are constexpr: an overflow in a constant expression is
    // a compile error (mark_overflow is not constexpr).
    constexpr Checked operator-() const {
        Word result;
        if (__builtin_sub_overflow(Word(0), word_, &result))
            mark_overflow();
        return Checked(result);
    }

    constexpr Checked& operator+=(Checked other) { return *this = *this + other; }
    constexpr Checked& operator-=(Checked other) { return *this = *this - other; }
    constexpr Checked& operator*=(Checked other) { return *this = *this * other; }

    friend bool operator==(Checked a, Checked b) = default;
    friend std::strong_ordering operator<=>(Checked a, Checked b) = default;

    constexpr bool is_zero() const { return word_ == 0; }
    constexpr bool is_even() const { return (word_ & 1) == 0; }

    // Requires is_even(); C++20 guarantees arithmetic (sign-preserving)
    // right shift on signed integers, and division is exact here so the
    // rounding direction of >> cannot matter.
    Checked halve_exact() const {
        ACN_ASSERT(is_even());
        return Checked(static_cast<Word>(word_ >> 1));
    }

    // Same requirements and guarantees as halve_exact.
    // Exact division by 2^shift where shift >= 0. Total: a shift by
    // bit_width or more is floor division too (0, or -1 for a negative value).
    Checked shift_right(int amount) const {
        ACN_ASSERT(is_even());
        ACN_ASSERT(amount >= 0);
        if (amount <= 0)
            return *this;
        return Checked(static_cast<Word>(word_ >> (amount < bit_width ? amount : bit_width - 1)));
    }

    // (a + b) / 2 and (a - b) / 2 for a and b of equal parity (canonicalize's
    // 1/sqrt(2) step). The results always fit in Word but a + b and a - b
    // may not, so those are never formed: >> is floor division by 2, and
    // with a = 2h + p, b = 2l + p (p the shared low bit) the results are
    // h + l + p and h - l. Never flags overflow.
    static Checked half_sum(Checked a, Checked b) {
        ACN_ASSERT(((a.word_ ^ b.word_) & 1) == 0);
        return Checked(static_cast<Word>((a.word_ >> 1) + (b.word_ >> 1) + (a.word_ & 1)));
    }

    static Checked half_difference(Checked a, Checked b) {
        ACN_ASSERT(((a.word_ ^ b.word_) & 1) == 0);
        return Checked(static_cast<Word>((a.word_ >> 1) - (b.word_ >> 1)));
    }

    // Multiplication by 2^amount, amount >= 0, flagging overflow like *.
    // Total: any amount is accepted (a nonzero value shifted by bit_width or
    // more overflows and wraps to 0).
    Checked shift_left(int amount) const {
        ACN_ASSERT(amount >= 0);
        if (amount <= 0 || word_ == 0)
            return *this;
        // word_ * 2^amount fits iff amount is less than the leading zeros of
        // word_ ^ sign, which is |word_| for word_ >= 0 and |word_| - 1 (no
        // negation, so no overflow at min) for word_ < 0.
        const Unsigned bits = static_cast<Unsigned>(word_);
        const Unsigned sign = static_cast<Unsigned>(word_ >> (bit_width - 1));
        if (amount >= detail::leading_zeros(static_cast<Unsigned>(bits ^ sign))) {
            mark_overflow();
            if (amount >= bit_width)
                return Checked(Word(0));
        }
        return Checked(static_cast<Word>(bits << amount));
    }

    // Number of trailing zero bits of the two's-complement representation.
    // Equal for x and -x when x != 0, so the sign of word_ does not matter.
    int ctz() const {
        ACN_ASSERT(!is_zero());
        return detail::trailing_zeros(static_cast<Unsigned>(word_));
    }

    // General exact division (used by divide.hpp): nullopt if divisor
    // does not evenly divide this value. Unlike halve_exact, the divisor
    // need not be 2.
    std::optional<Checked> divide_exact(Checked divisor) const {
        ACN_ASSERT(!divisor.is_zero());
        // min / -1 does not fit (and traps on x86): negate, which flags it.
        if (divisor.word_ == Word(-1))
            return -*this;
        Word quotient = word_ / divisor.word_;
        Word remainder = word_ % divisor.word_;
        if (remainder != 0)
            return std::nullopt;
        return Checked(quotient);
    }

    double to_double() const { return static_cast<double>(word_); }

    // A word wider than 64 bits mixes in its high half too, so values that
    // differ only there (1 and 1 + 2^64) do not collide.
    u64 hash_component() const {
        if constexpr (sizeof(Word) > sizeof(u64)) {
            const Unsigned bits = static_cast<Unsigned>(word_);
            return mix64(static_cast<u64>(bits) ^ mix64(static_cast<u64>(bits >> 64)));
        } else {
            return mix64(static_cast<u64>(word_));
        }
    }

    // hash_value's term for this coefficient: hash_component() mixed with
    // the seed of its position, in one mix64 for a word of up to 64 bits.
    u64 hash_component(u64 seed) const {
        if constexpr (sizeof(Word) <= sizeof(u64))
            return mix64(static_cast<u64>(word_) ^ seed);
        else
            return mix64(hash_component() ^ seed);
    }

    // Decimal text conversion for format.hpp. Written against plain +/-/%
    // on Word rather than std::to_chars/from_chars so it also works for
    // Word == i128, which those standard facilities don't support.
    std::string to_string() const {
        Unsigned magnitude = static_cast<Unsigned>(word_ < 0 ? -static_cast<Unsigned>(word_) : static_cast<Unsigned>(word_));
        std::string digits;
        if (magnitude == 0)
            digits = "0";
        else
            while (magnitude != 0) {
                digits.push_back(static_cast<char>('0' + static_cast<int>(magnitude % 10)));
                magnitude /= 10;
            }
        if (word_ < 0)
            digits.push_back('-');
        std::reverse(digits.begin(), digits.end());
        return digits;
    }

    // nullopt for malformed text. A well-formed number outside Word's range
    // marks the overflow flag and is nullopt too (the caller can retry with
    // BigInt), rather than wrapping.
    static std::optional<Checked> parse(std::string_view text) {
        if (text.empty())
            return std::nullopt;
        bool negative = text.front() == '-';
        std::size_t start = negative ? 1 : 0;
        if (start >= text.size())
            return std::nullopt;
        // Unsigned holds every magnitude up to max + 1 (the magnitude of min).
        // Each step is cast back to Unsigned: a Word narrower than int
        // promotes to int, where ~Unsigned(0) is -1.
        const Unsigned max_magnitude = static_cast<Unsigned>(static_cast<Unsigned>(~Unsigned(0)) >> 1);
        const Unsigned limit = static_cast<Unsigned>(max_magnitude + (negative ? 1u : 0u));
        Unsigned magnitude = 0;
        bool out_of_range = false;
        for (std::size_t i = start; i < text.size(); ++i) {
            char ch = text[i];
            if (ch < '0' || ch > '9')
                return std::nullopt;
            if (__builtin_mul_overflow(magnitude, Unsigned(10), &magnitude) ||
                __builtin_add_overflow(magnitude, static_cast<Unsigned>(ch - '0'), &magnitude))
                out_of_range = true;
        }
        if (out_of_range || magnitude > limit) {
            mark_overflow();
            return std::nullopt;
        }
        // Negate in Unsigned: the magnitude of min does not fit in Word.
        return Checked(static_cast<Word>(negative ? Unsigned(0) - magnitude : magnitude));
    }
};

namespace detail {

// True for Checked<Word>: canonical.hpp then works on the machine words.
template <class Int>
inline constexpr bool is_checked_int = false;

template <class Word>
inline constexpr bool is_checked_int<Checked<Word>> = true;

}  // namespace detail

using CheckedI64 = Checked<i64>;
using CheckedI128 = Checked<i128>;

}  // namespace acn
