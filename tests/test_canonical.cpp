#include <array>
#include <limits>
#include <random>

#include <catch2/catch.hpp>

#include "acn/canonical.hpp"
#include "acn/int_backend.hpp"
#include "acn/ring.hpp"

using acn::CheckedI64;
using acn::i64;
using acn::ScaleExp;

namespace {

template <std::size_t N>
std::array<CheckedI64, N> random_nonzero(std::mt19937_64& rng, i64 bound = 30) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<CheckedI64, N> out{};
    do {
        for (auto& v : out)
            v = CheckedI64(dist(rng));
    } while (acn::all_zero<CheckedI64>(out));
    return out;
}

}  // namespace

TEST_CASE("canonicalize idempotence", "[canonical]") {
    std::mt19937_64 rng(1);
    for (int trial = 0; trial < 500; ++trial) {
        auto c = random_nonzero<4>(rng);
        ScaleExp k = 3;
        std::array<CheckedI64, 8> scratch{};
        acn::canonicalize<CheckedI64>(c, k, scratch);

        auto c2 = c;
        ScaleExp k2 = k;
        acn::canonicalize<CheckedI64>(c2, k2, scratch);
        REQUIRE(c2 == c);
        REQUIRE(k2 == k);
    }
}

TEST_CASE("canonicalize produces a canonical value", "[canonical]") {
    std::mt19937_64 rng(2);
    for (int trial = 0; trial < 500; ++trial) {
        auto c = random_nonzero<4>(rng);
        ScaleExp k = 0;
        std::array<CheckedI64, 8> scratch{};
        acn::canonicalize<CheckedI64>(c, k, scratch);
        REQUIRE(acn::is_canonical<CheckedI64>(c, k, scratch));
    }
}

TEST_CASE("uniqueness: multiplying numerator and k by matching sqrt2 power canonicalizes to the same value",
          "[canonical]") {
    std::mt19937_64 rng(3);
    for (int trial = 0; trial < 300; ++trial) {
        auto x = random_nonzero<4>(rng, 10);
        ScaleExp kx = 0;
        std::array<CheckedI64, 8> scratch{};
        acn::canonicalize<CheckedI64>(x, kx, scratch);

        std::uniform_int_distribution<int> d_dist(0, 6);
        int d = d_dist(rng);

        std::array<CheckedI64, 4> scaled = x;
        for (int i = 0; i < d; ++i) {
            std::array<CheckedI64, 4> next{}, sq_scratch{};
            acn::ring::mul_by_sqrt2<CheckedI64>(next, scaled, sq_scratch);
            scaled = next;
        }
        ScaleExp k_scaled = static_cast<ScaleExp>(kx + d);
        acn::canonicalize<CheckedI64>(scaled, k_scaled, scratch);

        REQUIRE(scaled == x);
        REQUIRE(k_scaled == kx);
    }
}

TEST_CASE("known canonical scale exponents", "[canonical]") {
    std::array<CheckedI64, 8> scratch{};

    // 1/sqrt(2): numerator 1, k = 1.
    {
        std::array<CheckedI64, 4> c{CheckedI64(1), CheckedI64(0), CheckedI64(0), CheckedI64(0)};
        ScaleExp k = 1;
        acn::canonicalize<CheckedI64>(c, k, scratch);
        REQUIRE(k == 1);
        REQUIRE(c[0].value() == 1);
    }

    // sqrt(2) = omega - omega^3 at k=0 is itself divisible by sqrt(2) (quotient 1),
    // so it must canonicalize down to numerator 1 at k = -1.
    {
        std::array<CheckedI64, 4> c{CheckedI64(0), CheckedI64(1), CheckedI64(0), CheckedI64(-1)};
        ScaleExp k = 0;
        acn::canonicalize<CheckedI64>(c, k, scratch);
        REQUIRE(k == -1);
        REQUIRE(c[0].value() == 1);
        REQUIRE(c[1].is_zero());
        REQUIRE(c[2].is_zero());
        REQUIRE(c[3].is_zero());
    }

    // 2 = (1,0,0,0) at k=-2.
    {
        std::array<CheckedI64, 4> c{CheckedI64(2), CheckedI64(0), CheckedI64(0), CheckedI64(0)};
        ScaleExp k = 0;
        acn::canonicalize<CheckedI64>(c, k, scratch);
        REQUIRE(k == -2);
        REQUIRE(c[0].value() == 1);
    }

    // zero always canonicalizes to k = 0.
    {
        std::array<CheckedI64, 4> c{};
        ScaleExp k = 17;
        acn::canonicalize<CheckedI64>(c, k, scratch);
        REQUIRE(k == 0);
    }
}

TEST_CASE("is_canonical rejects constructed non-canonical inputs", "[canonical]") {
    std::array<CheckedI64, 8> scratch{};
    // (2,0,0,0) at k=0 is not canonical: 2 = sqrt2 * sqrt2, so sqrt2 divides it.
    std::array<CheckedI64, 4> c{CheckedI64(2), CheckedI64(0), CheckedI64(0), CheckedI64(0)};
    REQUIRE_FALSE(acn::is_canonical<CheckedI64>(c, 0, scratch));
}

namespace {

using acn::i128;

// The pre-#27 algorithm in i128, where nothing built from i64 coefficients
// can overflow: divide out the shared power of two, then form
// t = sqrt(2) * u = omega^(N/4) * u - omega^(3N/4) * u by rotations and
// take t / 2 if every coefficient of t is even.
template <std::size_t N>
void reference_canonicalize(std::array<i128, N>& c, long long& k) {
    bool zero = true;
    for (i128 v : c)
        zero = zero && v == 0;
    if (zero) {
        k = 0;
        return;
    }
    for (;;) {
        bool even = true;
        for (i128 v : c)
            even = even && v % 2 == 0;
        if (!even)
            break;
        for (i128& v : c)
            v /= 2;
        k -= 2;
    }
    if (N < 4)
        return;
    auto rotate = [](const std::array<i128, N>& a, std::size_t j) {
        std::array<i128, N> out{};
        for (std::size_t t = 0; t < N; ++t)
            out[(t + j) % N] = t + j >= N ? -a[t] : a[t];  // omega^N = -1
        return out;
    };
    const std::array<i128, N> r1 = rotate(c, N / 4), r3 = rotate(c, 3 * N / 4);
    std::array<i128, N> t{};
    bool even = true;
    for (std::size_t j = 0; j < N; ++j) {
        t[j] = r1[j] - r3[j];
        even = even && t[j] % 2 == 0;
    }
    if (even) {
        for (std::size_t j = 0; j < N; ++j)
            c[j] = t[j] / 2;
        k -= 1;
    }
}

// Coefficients from the ends of the i64 range, random words and small
// values. Half of the vectors get c[j] and c[j + N/2] of equal parity, so
// that sqrt(2) divides them, and some get shared factors of two.
template <std::size_t N>
std::array<i64, N> extreme_coefficients(std::mt19937_64& rng) {
    const i64 min = std::numeric_limits<i64>::min(), max = std::numeric_limits<i64>::max();
    const i64 p62 = i64(1) << 62;
    const std::array<i64, 12> edges{min, min + 1, max, max - 1, p62, p62 + 1, -p62, -p62 - 1, 0, 1, -1, 3};
    std::array<i64, N> c{};
    for (auto& v : c) {
        switch (rng() % 3) {
            case 0:
                v = edges[rng() % edges.size()];
                break;
            case 1:
                v = static_cast<i64>(rng());
                break;
            default:
                v = static_cast<i64>(rng() % 17) - 8;
                break;
        }
    }
    if (rng() % 2 == 0)
        for (std::size_t j = 0; j < N / 2; ++j)
            if (((c[j] ^ c[j + N / 2]) & 1) != 0)
                c[j + N / 2] ^= 1;
    if (rng() % 4 == 0) {
        const int shift = static_cast<int>(rng() % 8);
        for (auto& v : c)
            v = static_cast<i64>(static_cast<acn::u64>(v) >> shift << shift);  // clear the low bits
    }
    return c;
}

template <std::size_t N>
void check_canonicalize_near_limits(std::mt19937_64& rng) {
    std::array<CheckedI64, 2 * N> scratch{};
    for (int trial = 0; trial < 2000; ++trial) {
        const std::array<i64, N> input = extreme_coefficients<N>(rng);
        const ScaleExp k_in = static_cast<ScaleExp>(static_cast<int>(rng() % 2001) - 1000);
        std::array<CheckedI64, N> c{};
        std::array<i128, N> expected{};
        for (std::size_t j = 0; j < N; ++j) {
            c[j] = CheckedI64(input[j]);
            expected[j] = input[j];
        }
        ScaleExp k = k_in;
        long long expected_k = k_in;
        CheckedI64::clear_overflow();
        acn::canonicalize<CheckedI64>(c, k, scratch);
        REQUIRE_FALSE(CheckedI64::overflow_seen());
        REQUIRE(acn::is_canonical<CheckedI64>(c, k, scratch));
        REQUIRE_FALSE(CheckedI64::overflow_seen());
        reference_canonicalize<N>(expected, expected_k);
        REQUIRE(k == expected_k);
        for (std::size_t j = 0; j < N; ++j)
            REQUIRE(c[j].value() == static_cast<i64>(expected[j]));
    }
}

}  // namespace

// L1 (#27): canonicalize formed sqrt(2) * c with checked adds only to test
// its parity, so coefficients >= 2^62 raised a spurious overflow flag, and
// a value that does reduce came out corrupted (with the flag set) although
// its canonical form fits.
TEST_CASE("canonicalize never flags overflow and matches an i128 reference near the i64 limits",
          "[canonical][overflow]") {
    std::mt19937_64 rng(27);
    check_canonicalize_near_limits<4>(rng);
    check_canonicalize_near_limits<8>(rng);
    check_canonicalize_near_limits<16>(rng);
    CheckedI64::clear_overflow();
}

TEST_CASE("canonicalize reduces (P+1)(1 + i), P = 2^62, without overflow", "[canonical][overflow]") {
    const i64 p = i64(1) << 62;
    std::array<CheckedI64, 4> c{CheckedI64(p + 1), CheckedI64(0), CheckedI64(p + 1), CheckedI64(0)};
    std::array<CheckedI64, 8> scratch{};
    ScaleExp k = 0;
    CheckedI64::clear_overflow();
    REQUIRE_FALSE(acn::is_canonical<CheckedI64>(c, k, scratch));
    acn::canonicalize<CheckedI64>(c, k, scratch);
    // (P+1)(1 + i) = (P+1) * sqrt2 * omega: numerator (P+1) * omega at k = -1.
    REQUIRE(k == -1);
    REQUIRE(c[0].value() == 0);
    REQUIRE(c[1].value() == p + 1);
    REQUIRE(c[2].value() == 0);
    REQUIRE(c[3].value() == 0);
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}
