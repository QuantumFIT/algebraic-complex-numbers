// The decoders take untrusted bytes: they must return nullopt for anything
// malformed, never throw, and allocate only in proportion to their input
// (H5, #12). This executable replaces the global operator new to see the
// decoders' allocations; see largest_allocation().

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <new>
#include <random>
#include <string_view>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;

using Bytes = std::vector<std::uint8_t>;

namespace {

// The largest single allocation since tracking started. While tracking, a
// request above kAllocationCap fails, so a decoder that sizes a buffer from
// an unchecked length fails at once instead of taking gigabytes first.
bool g_tracking = false;
std::size_t g_largest = 0;
constexpr std::size_t kAllocationCap = std::size_t{1} << 20;

// Records an allocation of size bytes; false if it is over the cap.
bool note_allocation(std::size_t size) noexcept {
    if (!g_tracking)
        return true;
    g_largest = std::max(g_largest, size);
    return size <= kAllocationCap;
}

void* allocate(std::size_t size) {
    if (note_allocation(size))
        if (void* p = std::malloc(size == 0 ? 1 : size))
            return p;
    throw std::bad_alloc();
}

void* allocate_nothrow(std::size_t size) noexcept {
    return note_allocation(size) ? std::malloc(size == 0 ? 1 : size) : nullptr;
}

}  // namespace

// Every replaceable (non-aligned) form, so that all of them pair malloc
// with free (ASan reports a mix of its own operator new and our free).
void* operator new(std::size_t size) { return allocate(size); }
void* operator new[](std::size_t size) { return allocate(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return allocate_nothrow(size); }
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept { return allocate_nothrow(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {

// Runs f and returns the largest single allocation it made.
template <class F>
std::size_t largest_allocation(F&& f) {
    g_largest = 0;
    g_tracking = true;
    try {
        f();
    } catch (...) {
        g_tracking = false;
        throw;
    }
    g_tracking = false;
    return g_largest;
}

// Whether deserialize<4> and deserialize_dyn accept bytes; CHECKs that
// neither throws nor makes an allocation larger than 64 bytes per input
// byte.
template <class Int>
std::array<bool, 2> decode_bounded(const Bytes& bytes) {
    std::array<bool, 2> decoded{};
    std::size_t largest = 0;
    CHECK_NOTHROW(largest = largest_allocation([&] {
                      decoded[0] = acn::deserialize<4, Int>(bytes).has_value();
                      decoded[1] = acn::deserialize_dyn<Int>(bytes).has_value();
                  }));
    CHECK(largest <= 64 * bytes.size());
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
        for (std::uint8_t extra : {0x00, 0x01, 0x30, 0x80, 0xff}) {
            Bytes longer = bytes;
            longer.push_back(extra);
            INFO("trailing byte " << int(extra));
            REQUIRE(decode_bounded<CheckedI64>(longer) == std::array<bool, 2>{false, false});
        }
    }
}
