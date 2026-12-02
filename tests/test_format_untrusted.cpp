// The decoders take untrusted bytes: they must return nullopt for anything
// malformed, never throw, and allocate only in proportion to their input
// (H5, #12). This executable replaces the global operator new, and GMP's
// allocation functions, to count the bytes the decoders have allocated at
// once; see peak_allocation().

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

#if defined(ACN_WITH_GMP)
#include <gmp.h>
#endif

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;

using Bytes = std::vector<std::uint8_t>;

namespace {

// What the decoders allocate, through operator new and, with GMP, through
// GMP's allocation functions: the bytes live at once, at most, since
// tracking started (a block allocated before then and freed during it
// lowers the count, hence signed). While tracking, an operator new request
// above kAllocationCap fails, so a decoder that sizes a buffer from an
// unchecked length fails at once instead of taking gigabytes first. (GMP
// cannot fail an allocation; it aborts.)
bool g_tracking = false;
long long g_live = 0;    // bytes live now, counted from the first allocation
long long g_base = 0;    // g_live when tracking started
long long g_peak = 0;    // the most bytes above g_base since then
constexpr std::size_t kAllocationCap = std::size_t{1} << 20;

void note_allocated(std::size_t size) noexcept {
    g_live += static_cast<long long>(size);
    if (g_tracking)
        g_peak = std::max(g_peak, g_live - g_base);
}

void note_freed(std::size_t size) noexcept { g_live -= static_cast<long long>(size); }

// operator new keeps each block's size in a header in front of it, for
// operator delete (unsized forms too) to subtract. kHeader keeps the
// block aligned for any fundamental type.
constexpr std::size_t kHeader = alignof(std::max_align_t);

void* allocate_nothrow(std::size_t size) noexcept {
    if (g_tracking && size > kAllocationCap)
        return nullptr;
    if (size > std::numeric_limits<std::size_t>::max() - kHeader)
        return nullptr;
    auto* block = static_cast<unsigned char*>(std::malloc(kHeader + size));
    if (!block)
        return nullptr;
    *reinterpret_cast<std::size_t*>(block) = size;
    note_allocated(size);
    return block + kHeader;
}

void* allocate(std::size_t size) {
    if (void* p = allocate_nothrow(size))
        return p;
    throw std::bad_alloc();
}

void deallocate(void* p) noexcept {
    if (!p)
        return;
    auto* block = static_cast<unsigned char*>(p) - kHeader;
    note_freed(*reinterpret_cast<const std::size_t*>(block));
    std::free(block);
}

#if defined(ACN_WITH_GMP)
// GMP passes the sizes itself. Installed before main(), before this
// program's first GMP allocation; GMP's own functions are malloc,
// realloc and free as well, so a block from before still frees correctly.
void* gmp_allocate(std::size_t size) {
    void* p = std::malloc(size);
    if (!p)
        std::abort();
    note_allocated(size);
    return p;
}

void* gmp_reallocate(void* p, std::size_t old_size, std::size_t new_size) {
    void* q = std::realloc(p, new_size);
    if (!q)
        std::abort();
    note_freed(old_size);
    note_allocated(new_size);
    return q;
}

void gmp_free(void* p, std::size_t size) {
    note_freed(size);
    std::free(p);
}

const bool g_gmp_counted = [] {
    mp_set_memory_functions(gmp_allocate, gmp_reallocate, gmp_free);
    return true;
}();
#endif

}  // namespace

// Every replaceable (non-aligned) form, so that all of them carry the
// header (ASan reports a mix of its own operator new and our free).
void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return allocate_nothrow(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return allocate_nothrow(size); }
void operator delete(void* p) noexcept { deallocate(p); }
void operator delete[](void* p) noexcept { deallocate(p); }
void operator delete(void* p, std::size_t) noexcept { deallocate(p); }
void operator delete[](void* p, std::size_t) noexcept { deallocate(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { deallocate(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { deallocate(p); }

namespace {

// Runs f and returns the most bytes it had allocated at once (at least its
// largest single allocation).
template <class F>
std::size_t peak_allocation(F&& f) {
    g_base = g_live;
    g_peak = 0;
    g_tracking = true;
    try {
        f();
    } catch (...) {
        g_tracking = false;
        throw;
    }
    g_tracking = false;
    return static_cast<std::size_t>(g_peak);
}

// Whether deserialize<4> and deserialize_dyn accept bytes; CHECKs that
// neither throws nor has more than 64 bytes per input byte allocated at
// once.
template <class Int>
std::array<bool, 2> decode_bounded(const Bytes& bytes) {
    std::array<bool, 2> decoded{};
    std::size_t peak = 0;
    CHECK_NOTHROW(peak = peak_allocation([&] {
                      decoded[0] = acn::deserialize<4, Int>(bytes).has_value();
                      decoded[1] = acn::deserialize_dyn<Int>(bytes).has_value();
                  }));
    CHECK(peak <= 64 * bytes.size());
    return decoded;
}

// varint(n), zigzag(k) = 0, then the coefficient texts.
Bytes encoding(std::uint64_t n, std::initializer_list<const char*> coefficients) {
    Bytes bytes;
    for (; n >= 0x80; n >>= 7)
        bytes.push_back(static_cast<std::uint8_t>(n | 0x80));
    bytes.push_back(static_cast<std::uint8_t>(n));
    bytes.push_back(0);
    for (std::string_view text : coefficients) {
        bytes.push_back(static_cast<std::uint8_t>(text.size()));
        bytes.insert(bytes.end(), text.begin(), text.end());
    }
    return bytes;
}

}  // namespace

// The H5 MWE: an n read from a varint sized a std::vector before any
// coefficient was read, and pos + len wrapped for a huge length. 5 bytes
// took 1 GiB; 7, 11 and 12 bytes threw std::bad_alloc or std::length_error.
TEST_CASE("deserialize rejects a size the input cannot hold without allocating for it", "[format][untrusted]") {
    const Bytes max_len{0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01};  // varint(2^64 - 1)
    Bytes len_wrap{4, 0};
    len_wrap.insert(len_wrap.end(), max_len.begin(), max_len.end());
    Bytes last_len_wrap = encoding(4, {"1", "0", "0"});
    last_len_wrap.insert(last_len_wrap.end(), max_len.begin(), max_len.end());
    Bytes n_max = max_len;
    n_max.push_back(0);
    // pos + len would wrap back to the varint's last byte, 1, which reads as
    // the next length; then '5' and '1' read as the lengths 53 and 49. The
    // walk would end exactly at the end of the input, and parsing the first
    // coefficient, 2^64 - 1 bytes, would run past it (all digits).
    Bytes wrap_back = len_wrap;
    wrap_back.insert(wrap_back.end(), {'0', '5'});
    wrap_back.insert(wrap_back.end(), 53, '7');
    wrap_back.push_back('1');
    wrap_back.insert(wrap_back.end(), 49, '7');

    const struct {
        const char* label;
        Bytes bytes;
    } cases[] = {
        {"n = 2^64 - 1, 11 bytes", n_max},
        {"n = 2^40, 7 bytes", {0x80, 0x80, 0x80, 0x80, 0x80, 0x20, 0x00}},
        {"n = 2^27, 5 bytes", {0x80, 0x80, 0x80, 0x40, 0x00}},
        {"n = 2^20, one coefficient", encoding(std::uint64_t{1} << 20, {"1"})},
        {"n = 4, first coefficient 2^64 - 1 bytes long", len_wrap},
        {"n = 4, last coefficient 2^64 - 1 bytes long", last_len_wrap},
        {"n = 4, a length that wraps back into its own varint", wrap_back},
        {"n = 4, a coefficient longer than the rest", {4, 0, 1, '1', 1, '0', 1, '0', 3, '0', '0'}},
    };
    for (const auto& c : cases) {
        INFO(c.label);
        CHECK(decode_bounded<CheckedI64>(c.bytes) == std::array<bool, 2>{false, false});
#if defined(ACN_WITH_GMP)
        CHECK(decode_bounded<acn::BigInt>(c.bytes) == std::array<bool, 2>{false, false});
#endif
    }
    REQUIRE(decode_bounded<CheckedI64>(encoding(4, {"1", "0", "0", "-7"})) == std::array<bool, 2>{true, true});

    // The walk over the coefficient texts that the decoders run first, on
    // its own: in Release, Int::parse of the overlong view of wrap_back
    // stops at the first non-digit past the input and rejects it, so the
    // checks above only see the overrun under a sanitizer (review of #12).
    for (const Bytes* bytes : {&len_wrap, &last_len_wrap, &wrap_back})
        REQUIRE_FALSE(acn::format_detail::well_formed_coefficients(*bytes, 2, 4));
    REQUIRE(acn::format_detail::well_formed_coefficients(encoding(4, {"1", "0", "0", "-7"}), 2, 4));
}

// The same for the versioned binary form (#54): the n it claims is checked
// against the input before anything is allocated for it, and a coefficient
// varint of any length is walked, not decoded, until the whole input is
// known to be well-formed.
TEST_CASE("deserialize of the versioned form rejects a size the input cannot hold", "[format][untrusted]") {
    auto versioned = [](std::initializer_list<std::uint8_t> rest) {
        Bytes bytes{0, 1};
        bytes.insert(bytes.end(), rest.begin(), rest.end());
        return bytes;
    };
    Bytes long_coefficient = versioned({4, 0});
    long_coefficient.insert(long_coefficient.end(), 100000, 0xff);  // never ends
    Bytes n_2_20 = versioned({0x80, 0x80, 0x40, 0, 2});
    const struct {
        const char* label;
        Bytes bytes;
    } cases[] = {
        {"n = 2^64 - 1", versioned({0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01, 0})},
        {"n = 2^40", versioned({0x80, 0x80, 0x80, 0x80, 0x80, 0x20, 0x00})},
        {"n = 2^20, one coefficient", n_2_20},
        {"n = 4, a coefficient that runs to the end", long_coefficient},
        {"n = 4, three coefficients", versioned({4, 0, 2, 0, 0})},
        {"n = 4, five coefficients", versioned({4, 0, 2, 0, 0, 1, 3})},
        {"n = 4, a coefficient that is not minimal", versioned({4, 0, 2, 0, 0, 0x81, 0x00})},
        {"n written with a zero group", versioned({0x84, 0x00, 0, 2, 0, 0, 0})},
        {"k written with a zero group", versioned({4, 0x80, 0x00, 2, 0, 0, 0})},
        {"version 2", Bytes{0, 2, 4, 0, 2, 0, 0, 0}},
        {"version 0", Bytes{0, 0, 4, 0, 2, 0, 0, 0}},
        {"the marker alone", Bytes{0}},
    };
    for (const auto& c : cases) {
        INFO(c.label);
        CHECK(decode_bounded<CheckedI64>(c.bytes) == std::array<bool, 2>{false, false});
#if defined(ACN_WITH_GMP)
        CHECK(decode_bounded<acn::BigInt>(c.bytes) == std::array<bool, 2>{false, false});
#endif
    }
    REQUIRE(decode_bounded<CheckedI64>(versioned({4, 0, 2, 0, 0, 1})) == std::array<bool, 2>{true, true});
    REQUIRE(acn::format_detail::well_formed_varints(versioned({4, 0, 2, 0, 0, 1}), 4, 4));
    REQUIRE_FALSE(acn::format_detail::well_formed_varints(long_coefficient, 4, 4));
}

// Every proper prefix of an encoding is truncated, and anything after the
// last coefficient is not part of it (deserialize used to ignore it).
TEST_CASE("deserialize rejects truncated input and trailing bytes", "[format][untrusted]") {
    std::mt19937_64 rng(12);
    std::uniform_int_distribution<i64> dist(-1'000'000'000'000, 1'000'000'000'000);
    for (int trial = 0; trial < 20; ++trial) {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        const auto value = Acn<4, CheckedI64>::from_ints(coeffs, static_cast<acn::ScaleExp>(dist(rng) % 100));
        const Bytes bytes = acn::serialize(value);
        REQUIRE(decode_bounded<CheckedI64>(bytes) == std::array<bool, 2>{true, true});
        REQUIRE(acn::deserialize<4, CheckedI64>(bytes) == value);
        for (std::size_t size = 0; size < bytes.size(); ++size) {
            INFO("prefix of " << size << " of " << bytes.size() << " bytes");
            REQUIRE(decode_bounded<CheckedI64>(Bytes(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(size))) ==
                    std::array<bool, 2>{false, false});
        }
        for (std::uint8_t extra : std::array<std::uint8_t, 5>{0x00, 0x01, 0x30, 0x80, 0xff}) {
            Bytes longer = bytes;
            longer.push_back(extra);
            INFO("trailing byte " << int(extra));
            REQUIRE(decode_bounded<CheckedI64>(longer) == std::array<bool, 2>{false, false});
        }
    }
}

namespace {

std::uint64_t below(std::mt19937_64& rng, std::uint64_t bound) { return rng() % bound; }

i64 random_coefficient(std::mt19937_64& rng) {
    switch (below(rng, 6)) {
    case 0:
        return 0;
    case 1:
        return static_cast<i64>(below(rng, 41)) - 20;
    case 2:
        return static_cast<i64>(rng() >> below(rng, 64));  // any magnitude
    case 3:
        return -static_cast<i64>(rng() >> (1 + below(rng, 63)));
    case 4:
        return static_cast<i64>(rng());
    default:
        return below(rng, 2) ? std::numeric_limits<i64>::max() : std::numeric_limits<i64>::min();
    }
}

acn::ScaleExp random_k(std::mt19937_64& rng) {
    using Limits = std::numeric_limits<acn::ScaleExp>;
    const auto offset = static_cast<acn::ScaleExp>(below(rng, 2) == 0 ? below(rng, 3) : below(rng, 300));
    switch (below(rng, 4)) {
    case 0:
        return static_cast<acn::ScaleExp>(below(rng, 41)) - 20;
    case 1:
        return static_cast<acn::ScaleExp>(Limits::min() + offset);
    case 2:
        return static_cast<acn::ScaleExp>(Limits::max() - offset);
    default:
        return static_cast<acn::ScaleExp>(rng());
    }
}

template <class T>
constexpr bool kIsDyn = false;
template <class Int>
constexpr bool kIsDyn<AcnDyn<Int>> = true;

// from_coeffs(c, k), or at k = 0 where canonicalizing takes k out of range.
template <class Value, class Int = typename Value::int_type>
Value value_from(const std::vector<Int>& c, acn::ScaleExp k) {
    try {
        return Value::from_coeffs(std::span<const Int>(c), k);
    } catch (const std::overflow_error&) {
        return Value::from_coeffs(std::span<const Int>(c), 0);
    }
}

void put_varint(Bytes& out, std::uint64_t v) {
    for (; v >= 0x80; v >>= 7)
        out.push_back(static_cast<std::uint8_t>(v | 0x80));
    out.push_back(static_cast<std::uint8_t>(v));
}

std::uint64_t zigzag_of(i64 v) { return (static_cast<std::uint64_t>(v) << 1) ^ static_cast<std::uint64_t>(v >> 63); }

// The unversioned binary form that serialize() wrote before #54: varint(n),
// zigzag-varint(k), then varint-prefixed decimal coefficients.
template <class Value>
Bytes unversioned_encoding(const Value& value) {
    Bytes out;
    put_varint(out, value.coeffs().size());
    put_varint(out, zigzag_of(value.scale_exp()));
    for (const auto& x : value.coeffs()) {
        const std::string digits = x.to_string();
        put_varint(out, digits.size());
        out.insert(out.end(), digits.begin(), digits.end());
    }
    return out;
}

// (c, k) written out directly, so it need not be canonical: in the
// versioned binary form (0, 1, then varints of n, k and each coefficient,
// zigzag-encoded but for n) or the unversioned one.
template <class Input>
Input raw_encoding(const std::vector<i64>& c, i64 k, bool versioned) {
    if constexpr (std::is_same_v<Input, Bytes>) {
        Bytes out;
        if (versioned)
            out = {0, 1};
        put_varint(out, c.size());
        put_varint(out, zigzag_of(k));
        for (const i64 x : c) {
            if (versioned) {
                put_varint(out, zigzag_of(x));
                continue;
            }
            const std::string digits = std::to_string(x);
            put_varint(out, digits.size());
            out.insert(out.end(), digits.begin(), digits.end());
        }
        return out;
    } else {
        (void)versioned;
        std::string out = "(";
        for (std::size_t j = 0; j < c.size(); ++j)
            out += (j != 0 ? ", " : "") + std::to_string(c[j]);
        return out + ")/sqrt2^" + std::to_string(k);
    }
}

// The binary or text form of a random value: Acn<4, CheckedI64>,
// AcnDyn<CheckedI64> with n from 1 to 32, or (with GMP) Acn<4, BigInt>
// with coefficients up to about 2^260; or an encoding that is not
// canonical, with k near the minimum, where canonicalizing can leave the
// range. A binary form is the versioned one, or a quarter of the time the
// unversioned one.
template <class Input>
Input random_encoding(std::mt19937_64& rng) {
    const bool versioned = below(rng, 4) != 0;
    auto encode = [versioned](const auto& value) {
        (void)versioned;  // the text form has no versions
        if constexpr (std::is_same_v<Input, Bytes>) {
            if (!versioned)
                return unversioned_encoding(value);
            if constexpr (kIsDyn<std::decay_t<decltype(value)>>)
                return acn::serialize_dyn(value);
            else
                return acn::serialize(value);
        } else {
            std::ostringstream out;
            out << value;
            return out.str();
        }
    };
    std::vector<CheckedI64> c(std::size_t{1} << below(rng, 6));
    for (auto& x : c)
        x = random_coefficient(rng);
    const acn::ScaleExp k = random_k(rng);
    switch (below(rng, 4)) {
    case 0:
        return encode(value_from<AcnDyn<CheckedI64>>(c, k));
#if defined(ACN_WITH_GMP)
    case 1: {
        std::vector<acn::BigInt> big(4);
        if constexpr (std::is_same_v<Input, Bytes>) {
            // Half of the time a versioned (c, k) as written, with shared
            // trailing zeros and k near the minimum, so that canonicalizing
            // can leave the range although a coefficient is beyond i64.
            if (versioned && below(rng, 2) == 0) {
                const auto shift = static_cast<int>(below(rng, 200));
                for (auto& x : big)
                    x = acn::BigInt(random_coefficient(rng)).shift_left(shift + static_cast<int>(below(rng, 3)));
                const std::uint64_t reach = 2 * static_cast<std::uint64_t>(shift) + 8;  // 2t + s >= 2 * shift
                const auto above_min = static_cast<acn::ScaleExp>(below(rng, reach));
                const auto near_min = static_cast<acn::ScaleExp>(std::numeric_limits<acn::ScaleExp>::min() + above_min);
                return acn::format_detail::encode_versioned<acn::BigInt>(std::span<const acn::BigInt>(big), near_min);
            }
        }
        for (auto& x : big)
            x = acn::BigInt(random_coefficient(rng)).shift_left(static_cast<int>(below(rng, 200))) +
                acn::BigInt(random_coefficient(rng));
        return encode(value_from<Acn<4, acn::BigInt>>(big, k));
    }
#endif
    case 2: {
        // Small coefficients times 2^t, and with equal parities in the two
        // halves (so that sqrt2 divides them) half of the time.
        std::vector<i64> raw(c.size());
        const int t = static_cast<int>(below(rng, 3));
        for (std::size_t j = 0; j < raw.size(); ++j)
            raw[j] = (static_cast<i64>(below(rng, 2001)) - 1000) * (i64{1} << t);
        if (below(rng, 2) == 0 && raw.size() >= 4)
            for (std::size_t j = 0; j < raw.size() / 2; ++j)
                raw[j + raw.size() / 2] += (raw[j] - raw[j + raw.size() / 2]) % 2;
        const i64 near_min = i64{std::numeric_limits<acn::ScaleExp>::min()} + static_cast<i64>(below(rng, 5));
        return raw_encoding<Input>(raw, below(rng, 4) == 0 ? i64{k} : near_min, versioned);
    }
    default:
        c.resize(4);
        return encode(value_from<Acn<4, CheckedI64>>(c, k));
    }
}

// Edge values for a varint: small, around the precision limit 2^30, the
// zigzag encodings of k at the ends of a 32- and a 64-bit ScaleExp and
// just beyond, and the ends of 64 bits.
constexpr std::uint64_t kEdgeVarints[] = {0,
                                          1,
                                          2,
                                          3,
                                          4,
                                          5,
                                          8,
                                          (1u << 30) - 1,
                                          1u << 30,
                                          (1u << 30) + 1,
                                          1u << 31,
                                          (std::uint64_t{1} << 32) - 4,
                                          (std::uint64_t{1} << 32) - 3,
                                          (std::uint64_t{1} << 32) - 2,
                                          (std::uint64_t{1} << 32) - 1,
                                          std::uint64_t{1} << 32,
                                          (std::uint64_t{1} << 32) + 1,
                                          (std::uint64_t{1} << 63) - 1,
                                          std::uint64_t{1} << 63,
                                          ~std::uint64_t{0} - 2,
                                          ~std::uint64_t{0} - 1,
                                          ~std::uint64_t{0}};

// The same as decimal text, for a coefficient or k in the text form:
// around the ends of i32 and i64, and 2^64.
constexpr const char* kEdgeNumbers[] = {"0",
                                        "-1",
                                        "2147483646",
                                        "2147483647",
                                        "2147483648",
                                        "-2147483647",
                                        "-2147483648",
                                        "-2147483649",
                                        "9223372036854775807",
                                        "9223372036854775808",
                                        "-9223372036854775807",
                                        "-9223372036854775808",
                                        "-9223372036854775809",
                                        "18446744073709551616"};

// A varint for a mutation: an edge value or a random one; minimal, padded
// with 0x80 bytes, or 10 bytes long with a random last byte.
Bytes random_varint(std::mt19937_64& rng) {
    std::uint64_t v = below(rng, 3) != 0 ? kEdgeVarints[below(rng, std::size(kEdgeVarints))] : rng();
    Bytes out;
    if (below(rng, 4) == 0) {
        for (int i = 0; i < 9; ++i, v >>= 7)
            out.push_back(static_cast<std::uint8_t>(v | 0x80));
        out.push_back(static_cast<std::uint8_t>(below(rng, 0x100)));
        return out;
    }
    put_varint(out, v);
    for (std::uint64_t pad = below(rng, 3); pad > 0; --pad) {
        out.back() |= 0x80;
        out.push_back(0);
    }
    return out;
}

// Where the varints of a binary encoding are: n, k, then each coefficient
// (versioned) or its length (unversioned), as [begin, end) offsets, as far
// as the encoding can be followed.
std::vector<std::pair<std::size_t, std::size_t>> varint_fields(const Bytes& b) {
    std::vector<std::pair<std::size_t, std::size_t>> fields;
    const bool versioned = !b.empty() && b[0] == 0;
    for (std::size_t pos = versioned ? 2 : 0; pos < b.size();) {
        const std::size_t begin = pos;
        std::uint64_t value = 0;
        for (int shift = 0; pos < b.size(); shift += 7) {
            const std::uint8_t byte = b[pos++];
            if (shift < 64)
                value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
            if ((byte & 0x80) == 0)
                break;
        }
        if ((b[pos - 1] & 0x80) != 0)  // runs to the end
            break;
        fields.emplace_back(begin, pos);
        if (!versioned && fields.size() > 2) {  // a length: skip its text
            if (value > b.size() - pos)
                break;
            pos += static_cast<std::size_t>(value);
        }
    }
    return fields;
}

// The [begin, end) of each number -?[0-9]+ in a text.
std::vector<std::pair<std::size_t, std::size_t>> number_fields(const std::string& t) {
    std::vector<std::pair<std::size_t, std::size_t>> fields;
    for (std::size_t i = 0; i < t.size();) {
        const std::size_t begin = i;
        if (t[i] == '-')
            ++i;
        const std::size_t digits = i;
        while (i < t.size() && t[i] >= '0' && t[i] <= '9')
            ++i;
        if (i > digits)
            fields.emplace_back(begin, i);
        else
            i = begin + 1;
    }
    return fields;
}

// One random change: a bit flip, a byte set to a boundary or random value,
// an insertion, a deletion, a truncation, a repeated slice, a byte replaced
// by a varint, a field (n, k or a length; in text a number) replaced by an
// edge value, or (as often as all of these) a digit replaced by another
// one, which keeps the syntax valid.
template <class Input>
void mutate(Input& data, std::mt19937_64& rng) {
    using Byte = typename Input::value_type;
    static constexpr unsigned char kSpecial[] = {0x00, 0x01, 0x02, 0x7e, 0x7f, 0x80, 0x81, 0xff, '-',
                                                 '0',  '9',  ' ',  ',',  '(',  ')',  '#',  '^'};
    const std::size_t size = data.size();
    auto at = [&](std::size_t bound) { return static_cast<std::ptrdiff_t>(below(rng, bound)); };
    auto replace = [&](std::pair<std::size_t, std::size_t> field, const auto& with) {
        const auto begin = data.begin() + static_cast<std::ptrdiff_t>(field.first);
        data.erase(begin, data.begin() + static_cast<std::ptrdiff_t>(field.second));
        data.insert(data.begin() + static_cast<std::ptrdiff_t>(field.first), with.begin(), with.end());
    };
    switch (below(rng, 18)) {
    case 0:
        if (size != 0)
            data[static_cast<std::size_t>(at(size))] ^= static_cast<Byte>(1u << below(rng, 8));
        break;
    case 1:
        if (size != 0)
            data[static_cast<std::size_t>(at(size))] = static_cast<Byte>(kSpecial[below(rng, std::size(kSpecial))]);
        break;
    case 2:
        data.insert(data.begin() + at(size + 1), static_cast<Byte>(kSpecial[below(rng, std::size(kSpecial))]));
        break;
    case 3:
        if (size != 0)
            data.erase(data.begin() + at(size));
        break;
    case 4:
        data.resize(static_cast<std::size_t>(at(size + 1)));
        break;
    case 5:
        if (size != 0) {
            const auto from = at(size);
            const auto length = 1 + at(std::min<std::size_t>(size - static_cast<std::size_t>(from), 16));
            const Input slice(data.begin() + from, data.begin() + from + length);
            data.insert(data.begin() + at(size + 1), slice.begin(), slice.end());
        }
        break;
    case 6: {
        const auto pos = static_cast<std::size_t>(at(size + 1));
        replace({pos, std::min(pos + 1, size)}, random_varint(rng));
        break;
    }
    case 7:
        if (size != 0)
            data[static_cast<std::size_t>(at(size))] = static_cast<Byte>(rng());
        break;
    case 8:
    case 9:
        if constexpr (std::is_same_v<Input, Bytes>) {
            // n and k as often as all the lengths
            const auto fields = varint_fields(data);
            if (!fields.empty())
                replace(fields[below(rng, 2) == 0 ? below(rng, std::min<std::size_t>(fields.size(), 2))
                                                  : below(rng, fields.size())],
                        random_varint(rng));
        } else {
            const auto fields = number_fields(data);
            if (!fields.empty())
                replace(fields[below(rng, fields.size())], std::string_view(kEdgeNumbers[below(rng, std::size(kEdgeNumbers))]));
        }
        break;
    default: {
        std::vector<std::size_t> digits;
        for (std::size_t i = 0; i < size; ++i)
            if (data[i] >= '0' && data[i] <= '9')
                digits.push_back(i);
        if (!digits.empty())
            data[digits[below(rng, digits.size())]] = static_cast<Byte>('0' + below(rng, 10));
    }
    }
}

template <class Int>
struct Decoded {
    std::optional<Acn<4, Int>> fixed;
    std::optional<AcnDyn<Int>> dyn;
    bool fixed_flagged = false;  // the overflow flag was set while decoding
    bool dyn_flagged = false;
};

// Both decoders of one backend on input, the binary or the text form:
// neither may throw, nor have more than 64 bytes per input byte allocated
// at once.
template <class Int, class Input>
Decoded<Int> decode(const Input& input) {
    constexpr bool binary = std::is_same_v<Input, Bytes>;
    Decoded<Int> out;
    std::size_t peak = 0;
    REQUIRE_NOTHROW(peak = peak_allocation([&] {
                        Int::clear_overflow();
                        if constexpr (binary)
                            out.fixed = acn::deserialize<4, Int>(input);
                        else
                            out.fixed = acn::parse<4, Int>(input);
                        out.fixed_flagged = Int::overflow_seen();
                        Int::clear_overflow();
                        if constexpr (binary)
                            out.dyn = acn::deserialize_dyn<Int>(input);
                        else
                            out.dyn = acn::parse_dyn<Int>(input);
                        out.dyn_flagged = Int::overflow_seen();
                    }));
    Int::clear_overflow();
    REQUIRE(peak <= 64 * input.size());
    return out;
}

template <class A, class B>
bool same_value(const A& a, const B& b) {
    if (a.scale_exp() != b.scale_exp() || a.coeffs().size() != b.coeffs().size())
        return false;
    for (std::size_t j = 0; j < a.coeffs().size(); ++j)
        if (a.coeffs()[j].to_string() != b.coeffs()[j].to_string())
            return false;
    return true;
}

template <class Value>
std::string text_of(const Value& value) {
    std::ostringstream out;
    out << value;
    return out.str();
}

// What every accepted input must satisfy: the static decoder accepts
// exactly the n = 4 inputs that the dynamic one does, with the same value,
// the overflow flag is clear (it is set only for a rejected coefficient),
// and the value is canonical and its own encodings decode back to it.
template <class Int>
void check_decoded(const Decoded<Int>& d) {
    REQUIRE(d.fixed.has_value() == (d.dyn && d.dyn->precision() == 4));
    if (d.fixed)
        REQUIRE(same_value(*d.fixed, *d.dyn));
    if (d.fixed) {
        REQUIRE_FALSE(d.fixed_flagged);
        REQUIRE(Acn<4, Int>::from_coeffs(d.fixed->coeffs(), d.fixed->scale_exp()) == *d.fixed);
        REQUIRE(acn::deserialize<4, Int>(acn::serialize(*d.fixed)) == d.fixed);
        REQUIRE(acn::parse<4, Int>(text_of(*d.fixed)) == d.fixed);
    }
    if (d.dyn) {
        REQUIRE_FALSE(d.dyn_flagged);
        REQUIRE(AcnDyn<Int>::from_coeffs(d.dyn->coeffs(), d.dyn->scale_exp()) == *d.dyn);
        REQUIRE(acn::deserialize_dyn<Int>(acn::serialize_dyn(*d.dyn)) == d.dyn);
        REQUIRE(acn::parse_dyn<Int>(text_of(*d.dyn)) == d.dyn);
    }
}

#if defined(ACN_WITH_GMP)

using acn::BigInt;

// An encoding's fields as written, read independently of format.hpp and
// without range limits (n and k may be any integer), or nullopt where the
// syntax is wrong: what the decoders' answers are checked against.
struct Fields {
    BigInt n;
    BigInt k;
    std::vector<BigInt> coeffs;
    bool versioned = false;  // the versioned binary form
};

std::optional<BigInt> decimal(std::string_view text) {
    const std::size_t start = !text.empty() && text[0] == '-' ? 1 : 0;
    if (start == text.size() || text.find_first_not_of("0123456789", start) != std::string_view::npos)
        return std::nullopt;
    return BigInt::parse(text);
}

BigInt unzigzag(const BigInt& z) { return z.is_even() ? z.halve_exact() : -(z + BigInt(1)).halve_exact(); }

// The versioned binary form (#54): 0, 1, then minimal varints up to exactly
// the end of the input: n, zigzag(k), and zigzag(c) for each coefficient.
// A varint may have any length here; check_against() rejects an n or k out
// of range, and the decoders read neither beyond 64 bits.
std::optional<Fields> reference_versioned_fields(const Bytes& b) {
    if (b.size() < 2 || b[0] != 0 || b[1] != 1)
        return std::nullopt;
    std::size_t pos = 2;
    auto varint = [&](BigInt& out) {
        out = BigInt(0);
        const std::size_t begin = pos;
        for (int shift = 0; pos < b.size(); shift += 7) {
            const std::uint8_t byte = b[pos++];
            out = out + BigInt(byte & 0x7f).shift_left(shift);
            if ((byte & 0x80) == 0)
                return byte != 0 || pos - begin == 1;  // minimal
        }
        return false;
    };
    Fields f;
    f.versioned = true;
    BigInt z;
    if (!varint(f.n) || !varint(z))
        return std::nullopt;
    f.k = unzigzag(z);
    while (pos < b.size()) {
        if (!varint(z))
            return std::nullopt;
        f.coeffs.push_back(unzigzag(z));
    }
    return f;
}

// The unversioned binary form: varint(n), zigzag-varint(k), then
// varint-prefixed coefficient texts up to exactly the end of the input. A
// varint has at most 10 bytes, the 10th holding bit 63 only (as in Protocol
// Buffers).
std::optional<Fields> reference_fields(const Bytes& b) {
    if (!b.empty() && b[0] == 0)
        return reference_versioned_fields(b);
    std::size_t pos = 0;
    auto varint = [&](BigInt& out) {
        out = BigInt(0);
        for (int shift = 0; pos < b.size(); shift += 7) {
            const std::uint8_t byte = b[pos++];
            if (shift == 63 && byte > 1)
                return false;
            out = out + BigInt(byte & 0x7f).shift_left(shift);
            if ((byte & 0x80) == 0)
                return true;
        }
        return false;
    };
    Fields f;
    BigInt zigzag;
    if (!varint(f.n) || !varint(zigzag))
        return std::nullopt;
    f.k = unzigzag(zigzag);
    while (pos < b.size()) {
        BigInt length;
        if (!varint(length) || length > BigInt(static_cast<i64>(b.size() - pos)))
            return std::nullopt;
        const auto size = static_cast<std::size_t>(length.to_i64_unchecked());
        auto value = decimal(std::string_view(reinterpret_cast<const char*>(b.data()) + pos, size));
        if (!value)
            return std::nullopt;
        f.coeffs.push_back(*value);
        pos += size;
    }
    return f;
}

// The text form: ASCII whitespace, '(', decimal coefficients separated by
// a ',' and any spaces after it, ")/sqrt2^", a decimal k, and then only
// ASCII whitespace, possibly followed by a comment starting with '#'.
std::optional<Fields> reference_fields(const std::string& t) {
    const auto space = [](char ch) { return std::string_view(" \t\n\v\f\r").find(ch) != std::string_view::npos; };
    std::size_t i = 0;
    while (i < t.size() && space(t[i]))
        ++i;
    const std::size_t close = t.find(')', i);
    if (i == t.size() || t[i] != '(' || close == std::string::npos)
        return std::nullopt;
    Fields f;
    for (std::size_t start = i + 1;;) {
        const std::size_t end = std::min(t.find(',', start), close);
        auto value = decimal(std::string_view(t).substr(start, end - start));
        if (!value)
            return std::nullopt;
        f.coeffs.push_back(*value);
        if (end == close)
            break;
        for (start = end + 1; t[start] == ' ';)  // t[close] == ')' ends this
            ++start;
    }
    f.n = BigInt(static_cast<i64>(f.coeffs.size()));
    std::size_t j = close + 1;
    if (t.compare(j, 7, "/sqrt2^") != 0)
        return std::nullopt;
    j += 7;
    const std::size_t k_end = std::min(t.find_first_not_of("0123456789", j + (j < t.size() && t[j] == '-')), t.size());
    auto k = decimal(std::string_view(t).substr(j, k_end - j));
    if (!k)
        return std::nullopt;
    f.k = *k;
    for (j = k_end; j < t.size() && space(t[j]);)
        ++j;
    if (j < t.size() && t[j] != '#')
        return std::nullopt;
    return f;
}

// Checks one decoder's answer against the fields read by the reference.
// fixed: Acn<4>, which needs n = 4; AcnDyn needs a power of two up to 2^30.
template <class Value>
void check_against(const std::optional<Value>& got, bool flagged, const std::optional<Fields>& f, bool fixed) {
    using Int = typename Value::int_type;
    using Limits = std::numeric_limits<acn::ScaleExp>;
    const BigInt k_min(Limits::min()), k_max(Limits::max());
    const std::size_t n = f ? f->coeffs.size() : 0;
    const bool precision_ok =
        f && f->n == BigInt(static_cast<i64>(n)) && (fixed ? n == 4 : std::has_single_bit(n) && n <= (std::size_t{1} << 30));
    // Rejected before any coefficient is parsed: never flagged.
    if (!precision_ok || f->k < k_min || f->k > k_max) {
        REQUIRE_FALSE(got.has_value());
        REQUIRE_FALSE(flagged);
        return;
    }
    // The canonical value, canonicalized at k = 0 so that its k cannot
    // leave the range, then moved to the k as written (zero keeps k = 0).
    const auto canonical = AcnDyn<BigInt>::from_coeffs(std::span<const BigInt>(f->coeffs), 0);
    const BigInt k = canonical.is_zero() ? BigInt(0) : f->k + BigInt(canonical.scale_exp());
    if constexpr (!std::is_same_v<Int, BigInt>) {
        // A well-formed number beyond i64: nullopt, flagged so that a
        // driver retries with BigInt -- but not in the versioned form if
        // that retry would reject the canonical k (malformed input).
        if (!std::all_of(f->coeffs.begin(), f->coeffs.end(), [](const BigInt& c) { return c.fits_i64(); })) {
            REQUIRE_FALSE(got.has_value());
            REQUIRE(flagged == (!f->versioned || (k_min <= k && k <= k_max)));
            return;
        }
        // Every coefficient fits, and canonicalize never flags (#27): a
        // flag here would send a driver to a needless BigInt retry.
        REQUIRE_FALSE(flagged);
    }
    if (k < k_min || k > k_max) {
        REQUIRE_FALSE(got.has_value());
        return;
    }
    REQUIRE(got.has_value());
    REQUIRE(BigInt(static_cast<i64>(got->scale_exp())) == k);
    for (std::size_t j = 0; j < n; ++j)
        REQUIRE(got->coeffs()[j].to_string() == canonical.coeffs()[j].to_string());
}

#endif

template <class Input>
std::string printable(const Input& input) {
    std::ostringstream out;
    out << std::hex;
    for (const auto byte : input)
        out << static_cast<unsigned>(static_cast<unsigned char>(byte)) << ' ';
    return out.str();
}

template <class Input>
void fuzz_decoders(std::uint64_t seed, int rounds) {
    std::mt19937_64 rng(seed);
    for (int round = 0; round < rounds; ++round) {
        Input input = random_encoding<Input>(rng);
        for (std::uint64_t m = below(rng, 4) == 0 ? 2 + below(rng, 3) : 1; m > 0; --m)
            mutate(input, rng);
        INFO("round " << round << ": " << printable(input));
        const Decoded<CheckedI64> checked = decode<CheckedI64>(input);
        check_decoded(checked);
#if defined(ACN_WITH_GMP)
        const Decoded<BigInt> big = decode<BigInt>(input);
        check_decoded(big);
        const std::optional<Fields> fields = reference_fields(input);
        check_against(checked.fixed, checked.fixed_flagged, fields, true);
        check_against(checked.dyn, checked.dyn_flagged, fields, false);
        check_against(big.fixed, big.fixed_flagged, fields, true);
        check_against(big.dyn, big.dyn_flagged, fields, false);
#endif
    }
}

}  // namespace

// Mutated encodings of random values through every decoder (#11, #12, #19,
// #21, #34). With GMP, each answer is checked against an independent
// reading of the input, so a value decoded wrongly but consistently (such
// as a truncated k) fails too. The sanitizer build runs this as well.
TEST_CASE("the decoders survive mutated binary encodings", "[format][untrusted][fuzz]") {
    fuzz_decoders<Bytes>(2026, 4000);
}

TEST_CASE("the decoders survive mutated text", "[format][untrusted][fuzz]") {
    fuzz_decoders<std::string>(2027, 4000);
}

#if defined(ACN_WITH_GMP)
// L8 (#34): the decoders leave the coefficient syntax to Int::parse. Here
// the two backend parsers meet random strings directly, mostly digits:
// short strings that the decoder fuzzing above rarely produces.
TEST_CASE("BigInt::parse and Checked<i64>::parse agree on random text", "[format][bigint][fuzz]") {
    static constexpr char kOther[] = {'-', '-', '+', ' ', '\t', '\n', '\0', 'x', ',', '.'};
    std::mt19937_64 rng(34);
    for (int round = 0; round < 20000; ++round) {
        std::string text(below(rng, 25), '0');
        for (auto& ch : text)
            ch = below(rng, 4) != 0 ? static_cast<char>('0' + below(rng, 10)) : kOther[below(rng, std::size(kOther))];
        INFO(printable(text));
        CheckedI64::clear_overflow();
        const auto checked = CheckedI64::parse(text);
        const bool flagged = CheckedI64::overflow_seen();  // well-formed, beyond i64
        const auto big = acn::BigInt::parse(text);
        REQUIRE(big.has_value() == (checked.has_value() || flagged));
        if (checked)
            REQUIRE(*big == acn::BigInt(checked->value()));
        if (flagged)
            REQUIRE_FALSE(big->fits_i64());
    }
    CheckedI64::clear_overflow();
}
#endif
