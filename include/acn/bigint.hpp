#pragma once

// BigInt: an RAII wrapper over GMP's mpz_t, conforming to the same
// IntBackend shape as Checked<Word> (see concepts.hpp), so Acn<N, BigInt>
// and AcnDyn<BigInt> are drop-in fallbacks when a Checked<i64> computation
// overflows (DESIGN.md §3.4's "two-tier execution"). mpz_t is never exposed
// in the public API (the prototype leaked mpz_t& out of at(), which is
// exactly what this wrapper exists to avoid).
//
// Requires ACN_WITH_GMP (the CMake option links GMP and defines this).

#include <algorithm>
#include <bit>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <gmp.h>

#include "acn/config.hpp"
#include "acn/hash_mix.hpp"
#include "acn/types.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

// BigInt(i64), fits_i64 and to_i64_unchecked go through GMP's *_si
// functions, which take a long: on an LLP64 platform (64-bit Windows, a
// 32-bit long) they would silently truncate.
static_assert(sizeof(long) == sizeof(i64), "acn::BigInt needs a 64-bit long (an LP64 platform)");

/// Arbitrary-precision integer backend (GMP mpz_t RAII wrapper);
/// IntBackend-conforming, drop-in for Checked<Word> when it overflows.
class BigInt {
    mpz_t value_;

public:
    using word_type = i64;

    // mpz_init does not allocate (GMP >= 6.2) and GMP aborts rather than
    // throws, so zero is noexcept, as IntBackend requires.
    BigInt() noexcept { mpz_init(value_); }

    // mpz_init_set_si and mpz_init_set allocate a limb even for zero, and
    // mpz_init does not, so a zero is built without allocating.
    BigInt(i64 v) {
        if (v == 0)
            mpz_init(value_);
        else
            mpz_init_set_si(value_, v);
    }

    BigInt(const BigInt& other) {
        if (mpz_sgn(other.value_) == 0)
            mpz_init(value_);
        else
            mpz_init_set(value_, other.value_);
    }

    BigInt(BigInt&& other) noexcept {
        // Standard GMP move idiom: steal the struct's contents, then
        // re-init the source so its destructor still has something valid
        // (and cheap) to mpz_clear.
        std::memcpy(value_, other.value_, sizeof(mpz_t));
        mpz_init(other.value_);
    }

    // noexcept for the same reason as BigInt(): mpz_set aborts rather than
    // throws. AcnDyn's copy assignment relies on it to reuse the limbs of
    // a destination at the same precision (#30).
    BigInt& operator=(const BigInt& other) noexcept {
        if (this != &other)
            mpz_set(value_, other.value_);
        return *this;
    }

    BigInt& operator=(BigInt&& other) noexcept {
        if (this != &other) {
            mpz_swap(value_, other.value_);
        }
        return *this;
    }

    ~BigInt() { mpz_clear(value_); }

    friend void swap(BigInt& a, BigInt& b) noexcept { mpz_swap(a.value_, b.value_); }

    static bool overflow_seen() { return false; }
    static void clear_overflow() {}
    static void mark_overflow() { ACN_ASSERT(false && "BigInt arithmetic cannot overflow"); }

    friend BigInt operator+(const BigInt& a, const BigInt& b) {
        BigInt result;
        mpz_add(result.value_, a.value_, b.value_);
        return result;
    }

    friend BigInt operator-(const BigInt& a, const BigInt& b) {
        BigInt result;
        mpz_sub(result.value_, a.value_, b.value_);
        return result;
    }

    friend BigInt operator*(const BigInt& a, const BigInt& b) {
        BigInt result;
        mpz_mul(result.value_, a.value_, b.value_);
        return result;
    }

    BigInt operator-() const {
        BigInt result;
        mpz_neg(result.value_, value_);
        return result;
    }

    BigInt& operator+=(const BigInt& other) {
        mpz_add(value_, value_, other.value_);
        return *this;
    }
    BigInt& operator-=(const BigInt& other) {
        mpz_sub(value_, value_, other.value_);
        return *this;
    }
    BigInt& operator*=(const BigInt& other) {
        mpz_mul(value_, value_, other.value_);
        return *this;
    }

    // In-place kernels, used through acn::detail::set_sum and friends
    // (ring.hpp): they write into this value's limbs instead of building a
    // temporary and moving it in, which costs an allocation (and frees the
    // old limbs) per coefficient operation. GMP lets the output alias
    // either input.
    void set_sum(const BigInt& a, const BigInt& b) { mpz_add(value_, a.value_, b.value_); }
    void set_difference(const BigInt& a, const BigInt& b) { mpz_sub(value_, a.value_, b.value_); }
    void set_negation(const BigInt& a) { mpz_neg(value_, a.value_); }
    void set_product(const BigInt& a, const BigInt& b) { mpz_mul(value_, a.value_, b.value_); }
    void add_product(const BigInt& a, const BigInt& b) { mpz_addmul(value_, a.value_, b.value_); }
    void sub_product(const BigInt& a, const BigInt& b) { mpz_submul(value_, a.value_, b.value_); }
    void set_zero() { mpz_set_ui(value_, 0); }
    void set_shift_left(const BigInt& a, int amount) {
        ACN_ASSERT(amount >= 0);
        mpz_mul_2exp(value_, a.value_, static_cast<mp_bitcnt_t>(amount));
    }
    // Exact, like shift_right: a must be divisible by 2^amount.
    void set_shift_right(const BigInt& a, int amount) {
        ACN_ASSERT(amount >= 0);
        ACN_ASSERT(a.is_zero() || a.ctz() >= amount);
        mpz_tdiv_q_2exp(value_, a.value_, static_cast<mp_bitcnt_t>(amount));
    }
    // (a - b) / 2 for a and b of equal parity, like half_difference.
    void set_half_difference(const BigInt& a, const BigInt& b) {
        mpz_sub(value_, a.value_, b.value_);
        ACN_ASSERT(is_even());
        mpz_tdiv_q_2exp(value_, value_, 1);
    }

    friend bool operator==(const BigInt& a, const BigInt& b) { return mpz_cmp(a.value_, b.value_) == 0; }

    friend std::strong_ordering operator<=>(const BigInt& a, const BigInt& b) {
        int cmp = mpz_cmp(a.value_, b.value_);
        if (cmp < 0)
            return std::strong_ordering::less;
        if (cmp > 0)
            return std::strong_ordering::greater;
        return std::strong_ordering::equal;
    }

    bool is_zero() const { return mpz_sgn(value_) == 0; }
    bool is_even() const { return mpz_even_p(value_) != 0; }

    // Requires is_even(). Exact, so the rounding direction of mpz_tdiv_q_2exp
    // cannot matter.
    BigInt halve_exact() const {
        ACN_ASSERT(is_even());
        BigInt result;
        mpz_tdiv_q_2exp(result.value_, value_, 1);
        return result;
    }

    // Same requirements and guarantees as halve_exact.
    // Exact division by 2^shift where shift >= 0.
    BigInt shift_right(int amount) const {
        ACN_ASSERT(is_even());
        ACN_ASSERT(amount >= 0);
        BigInt result;
        mpz_tdiv_q_2exp(result.value_, value_, static_cast<mp_bitcnt_t>(amount));
        return result;
    }

    // (a + b) / 2 and (a - b) / 2 for a and b of equal parity, as
    // Checked<Word>::half_sum/half_difference. Exact, like halve_exact.
    static BigInt half_sum(const BigInt& a, const BigInt& b) {
        BigInt result;
        mpz_add(result.value_, a.value_, b.value_);
        ACN_ASSERT(result.is_even());
        mpz_tdiv_q_2exp(result.value_, result.value_, 1);
        return result;
    }

    static BigInt half_difference(const BigInt& a, const BigInt& b) {
        BigInt result;
        mpz_sub(result.value_, a.value_, b.value_);
        ACN_ASSERT(result.is_even());
        mpz_tdiv_q_2exp(result.value_, result.value_, 1);
        return result;
    }

    BigInt shift_left(int amount) const {
        ACN_ASSERT(amount >= 0);
        BigInt result;
        mpz_mul_2exp(result.value_, value_, static_cast<mp_bitcnt_t>(amount));
        return result;
    }

    // GMP considers negative operands in an infinite two's-complement
    // representation for scan1, so this is correct (and matches
    // Checked<Word>::ctz's contract) for negative values too.
    int ctz() const {
        ACN_ASSERT(!is_zero());
        return static_cast<int>(mpz_scan1(value_, 0));
    }

    // Bit-length of the magnitude (mpz_sizeinbase's own convention: 1 for
    // zero, ignores sign otherwise). Used by echelon.hpp's coefficient-
    // growth regression test to check fraction-free elimination doesn't
    // blow up exponentially, and by to_complex()/to_interval() once per
    // coefficient (approx.hpp), so it is computed inline from the top limb.
    std::size_t bit_length() const {
        const std::size_t limbs = mpz_size(value_);
        if (limbs == 0)
            return 1;
        const mp_limb_t top = mpz_getlimbn(value_, static_cast<mp_size_t>(limbs - 1));
        return (limbs - 1) * GMP_NUMB_BITS + static_cast<std::size_t>(std::bit_width(top));
    }

    // General exact division (used by divide.hpp).
    std::optional<BigInt> divide_exact(const BigInt& divisor) const {
        ACN_ASSERT(!divisor.is_zero());
        if (mpz_divisible_p(value_, divisor.value_) == 0)
            return std::nullopt;
        BigInt result;
        mpz_divexact(result.value_, value_, divisor.value_);
        return result;
    }

    // Rounded to nearest, ties to even, like Checked<Word>::to_double()
    // (mpz_get_d truncates, so the backends would disagree); +-inf beyond
    // the double range.
    double to_double() const {
        long scale = 0;
        double magnitude = rounded_top_bits(scale);
        if (scale != 0)
            magnitude = std::ldexp(magnitude, static_cast<int>(std::min(scale, 2048L)));
        return mpz_sgn(value_) < 0 ? -magnitude : magnitude;
    }

    // Like mpz_get_d_2exp, but rounded like to_double() instead of
    // truncated: returns m with 0.5 <= |m| < 1 and sets exp so that m * 2^exp
    // is the value rounded to 53 significant bits (0.0 and exp = 0 for zero).
    double to_double_2exp(long& exp) const {
        long scale = 0;
        int binary_exp = 0;
        const double mantissa = std::frexp(rounded_top_bits(scale), &binary_exp);
        exp = mantissa == 0.0 ? 0 : binary_exp + scale;
        return mpz_sgn(value_) < 0 ? -mantissa : mantissa;
    }

    // For the promotion/narrowing driver (convert.hpp): whether this value
    // fits in an i64, and the (unchecked) conversion. `long` is 64 bits on
    // the platforms this library targets, so mpz_fits_slong_p is the right
    // fixed-width test.
    bool fits_i64() const { return mpz_fits_slong_p(value_) != 0; }
    i64 to_i64_unchecked() const {
        ACN_ASSERT(fits_i64());
        return static_cast<i64>(mpz_get_si(value_));
    }

    // Decimal text conversion for format.hpp, via GMP's own base-10
    // conversion (never mpz_get_si, which the prototype used and which
    // silently truncates for values outside a machine word).
    std::string to_string() const {
        char* buf = mpz_get_str(nullptr, 10, value_);
        std::string result(buf);
        // GMP's mpz_get_str allocates with its configured allocator
        // (the default malloc unless the caller overrides it), so a
        // matching free() is correct rather than freeing through the
        // library's own free-function hook.
        void (*freefn)(void*, std::size_t);
        mp_get_memory_functions(nullptr, nullptr, &freefn);
        freefn(buf, std::strlen(buf) + 1);
        return result;
    }

    // Sets the value from an already existing mpz number
    static BigInt from_mpz(mpz_srcptr z) {
        BigInt r;
        mpz_set(r.value_, z);
        return r;
    }

    // Accepts exactly what Checked<Word>::parse accepts, -?[0-9]+, so that
    // whether parse()/deserialize() accept an input does not depend on the
    // backend. mpz_set_str alone would also skip whitespace anywhere in the
    // text ("1 2" is 12), and c_str() would end it at an embedded NUL.
    static std::optional<BigInt> parse(std::string_view text) {
        const std::size_t start = !text.empty() && text.front() == '-' ? 1 : 0;
        if (start == text.size())
            return std::nullopt;
        for (std::size_t i = start; i < text.size(); ++i)
            if (text[i] < '0' || text[i] > '9')
                return std::nullopt;
        std::string owned(text);
        BigInt result;
        if (mpz_set_str(result.value_, owned.c_str(), 10) != 0)
            return std::nullopt;
        return result;
    }

    // The coefficient encoding of format.hpp's binary form, a zigzag varint
    // of any length: z = 2|x| - (x < 0) in 7-bit groups, least significant
    // first, with the top bit set on every byte but the last, and no
    // trailing zero group. mpz_export and mpz_import with one nail bit per
    // byte write and read the groups directly.
    void append_zigzag_varint(std::vector<std::uint8_t>& out) const {
        if (is_zero()) {
            out.push_back(0);
            return;
        }
        BigInt z;
        mpz_abs(z.value_, value_);
        mpz_mul_2exp(z.value_, z.value_, 1);
        if (mpz_sgn(value_) < 0)
            mpz_sub_ui(z.value_, z.value_, 1);
        const std::size_t size = (mpz_sizeinbase(z.value_, 2) + 6) / 7;
        const std::size_t begin = out.size();
        out.resize(begin + size);
        std::size_t written = 0;
        mpz_export(out.data() + begin, &written, -1, 1, 0, 1, z.value_);
        ACN_ASSERT(written == size);
        for (std::size_t i = begin; i + 1 < out.size(); ++i)
            out[i] |= 0x80;
    }

    // The value of one such varint, given all its bytes (mpz_import skips
    // their top bits). An exact backend holds every value, so it is never
    // nullopt.
    static std::optional<BigInt> from_zigzag_varint(std::span<const std::uint8_t> bytes) {
        BigInt result;
        mpz_import(result.value_, bytes.size(), -1, 1, 0, 1, bytes.data());
        const bool negative = mpz_odd_p(result.value_) != 0;
        if (negative)
            mpz_add_ui(result.value_, result.value_, 1);
        mpz_tdiv_q_2exp(result.value_, result.value_, 1);
        if (negative)
            mpz_neg(result.value_, result.value_);
        return result;
    }

    u64 hash_component() const {
        u64 h = mix64(static_cast<u64>(mpz_sgn(value_)) + 1);
        std::size_t limb_count = static_cast<std::size_t>(mpz_size(value_));
        for (std::size_t i = 0; i < limb_count; ++i)
            h = mix64(h ^ mix64(static_cast<u64>(mpz_getlimbn(value_, static_cast<mp_size_t>(i)))));
        return h;
    }

private:
    // |value| = (t + f) * 2^scale with 0 <= f < 1, for t, the returned top
    // 128 bits of the magnitude (all of it if it is shorter). f > 0 is
    // folded into t's lowest bit as a sticky bit: a wider t has at least 65
    // significant bits, so that bit lies below a double's rounding position
    // and the conversion of t to double, which rounds to nearest, rounds
    // |value| * 2^-scale correctly.
    u128 top_bits(long& scale) const {
        constexpr std::size_t kTopLimbs = 128 / GMP_NUMB_BITS;
        const std::size_t limbs = mpz_size(value_);
        const std::size_t low = limbs > kTopLimbs ? limbs - kTopLimbs : 0;
        u128 top = 0;
        for (std::size_t i = limbs; i-- > low;)
            top = (top << GMP_NUMB_BITS) | mpz_getlimbn(value_, static_cast<mp_size_t>(i));
        for (std::size_t i = 0; i < low; ++i)
            if (mpz_getlimbn(value_, static_cast<mp_size_t>(i)) != 0) {
                top |= 1;
                break;
            }
        scale = static_cast<long>(low * GMP_NUMB_BITS);
        return top;
    }

    // top_bits() rounded to nearest: the conversions from unsigned integers
    // round to nearest (the one from 64 bits is the cheaper).
    double rounded_top_bits(long& scale) const {
        const u128 top = top_bits(scale);
        return (top >> 64) == 0 ? static_cast<double>(static_cast<u64>(top)) : static_cast<double>(top);
    }
};

}  // namespace acn
