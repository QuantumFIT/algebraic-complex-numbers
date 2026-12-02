#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::BigInt;
using acn::CheckedI64;
using acn::i64;

// M12 (#25): from_mpz had no test.
TEST_CASE("BigInt::from_mpz copies the value of an existing mpz_t", "[bigint]") {
    mpz_t z;
    mpz_init_set_str(z, "-123456789012345678901234567890", 10);
    const BigInt b = BigInt::from_mpz(z);
    mpz_set_si(z, 7);  // b is a copy, not a view
    mpz_clear(z);
    REQUIRE(b.to_string() == "-123456789012345678901234567890");
    REQUIRE(BigInt::parse("-123456789012345678901234567890") == b);
}

TEST_CASE("BigInt basic arithmetic", "[bigint]") {
    BigInt a(3), b(5);
    REQUIRE((a + b) == BigInt(8));
    REQUIRE((a - b) == BigInt(-2));
    REQUIRE((a * b) == BigInt(15));
    REQUIRE(-a == BigInt(-3));
    REQUIRE(BigInt::overflow_seen() == false);
}

TEST_CASE("BigInt actually exceeds i64 without overflowing", "[bigint]") {
    // 2^100, far outside i64 range: this is the whole point of the backend.
    BigInt value(1);
    BigInt two(2);
    for (int i = 0; i < 100; ++i)
        value = value * two;
    REQUIRE_FALSE(value.fits_i64());
    REQUIRE(value.is_even());
    BigInt halved = value.halve_exact();
    REQUIRE((halved * two) == value);
}

TEST_CASE("BigInt parity, ctz and halving agree with Checked<i64> in range", "[bigint]") {
    for (i64 x : {1, 2, 4, 6, 8, 12, 96, 1024, -6, -96}) {
        BigInt b(x);
        CheckedI64 c(x);
        REQUIRE(b.is_even() == c.is_even());
        if (x != 0)
            REQUIRE(b.ctz() == c.ctz());
    }
    REQUIRE(BigInt(6).halve_exact() == BigInt(3));
    REQUIRE(BigInt(-6).halve_exact() == BigInt(-3));
}

TEST_CASE("BigInt half_sum and half_difference halve the sum and the difference", "[bigint]") {
    const BigInt big = BigInt(1).shift_left(100);  // 2^100
    for (const BigInt& a : {big + BigInt(3), -big - BigInt(1), BigInt(7), BigInt(-5)}) {
        for (const BigInt& b : {big - BigInt(1), BigInt(1), -big + BigInt(3), BigInt(-9)}) {
            REQUIRE(BigInt::half_sum(a, b) == (a + b).halve_exact());
            REQUIRE(BigInt::half_difference(a, b) == (a - b).halve_exact());
            REQUIRE(BigInt::half_sum(a * BigInt(2), b * BigInt(4)) == a + b * BigInt(2));
            REQUIRE(BigInt::half_difference(a * BigInt(2), b * BigInt(4)) == a - b * BigInt(2));
        }
    }
}

TEST_CASE("BigInt shift_left matches multiplication by a power of two", "[bigint]") {
    REQUIRE(BigInt(3).shift_left(4) == BigInt(48));
}

TEST_CASE("BigInt bit_length counts the bits of the magnitude", "[bigint]") {
    REQUIRE(BigInt(0).bit_length() == 1);  // mpz_sizeinbase's convention
    REQUIRE(BigInt(1).bit_length() == 1);
    REQUIRE(BigInt(-5).bit_length() == 3);
    for (int e : {1, 62, 63, 64, 65, 127, 128, 1000}) {
        const BigInt p = BigInt(1).shift_left(e);
        REQUIRE(p.bit_length() == static_cast<std::size_t>(e) + 1);
        REQUIRE((p - BigInt(1)).bit_length() == static_cast<std::size_t>(e));
        REQUIRE((-p).bit_length() == static_cast<std::size_t>(e) + 1);
    }
}

TEST_CASE("BigInt ordering and equality", "[bigint]") {
    REQUIRE(BigInt(3) == BigInt(3));
    REQUIRE(BigInt(3) != BigInt(4));
    REQUIRE(BigInt(3) < BigInt(4));
    REQUIRE(BigInt(-100000) < BigInt(3));
}

TEST_CASE("BigInt copy/move semantics", "[bigint]") {
    BigInt a(42);
    BigInt b = a;
    REQUIRE(b == a);
    BigInt c = std::move(b);
    REQUIRE(c == a);
    BigInt d(0);
    d = c;
    REQUIRE(d == a);
    BigInt e(0);
    e = std::move(d);
    REQUIRE(e == a);
}

namespace {

// Values around the limb boundaries (2^64), far beyond them, and zero.
std::vector<BigInt> kernel_operands() {
    std::vector<BigInt> values{BigInt(0), BigInt(1), BigInt(-1), BigInt(6), BigInt(-6),
                               BigInt(std::numeric_limits<i64>::max()), BigInt(std::numeric_limits<i64>::min())};
    const BigInt limb = BigInt(1).shift_left(64);
    for (const BigInt& v : {limb, limb - BigInt(1), limb + BigInt(2), BigInt(3).shift_left(190) - BigInt(5)}) {
        values.push_back(v);
        values.push_back(-v);
    }
    std::mt19937_64 rng(77);
    for (int i = 0; i < 6; ++i)
        values.push_back(BigInt(static_cast<i64>(rng())) * BigInt(static_cast<i64>(rng())));
    return values;
}

}  // namespace

// P4 (#46): the in-place kernels against the value-returning operators,
// with the output a fresh value, a value with other limbs, or either input.
TEST_CASE("BigInt in-place kernels agree with the operators, also when the output aliases an input", "[bigint]") {
    const auto values = kernel_operands();
    for (const BigInt& a : values) {
        for (const BigInt& b : values) {
            INFO("a = " << a.to_string() << ", b = " << b.to_string());
            BigInt out(123456789);
            out.set_sum(a, b);
            REQUIRE(out == a + b);
            out.set_difference(a, b);
            REQUIRE(out == a - b);
            out.set_product(a, b);
            REQUIRE(out == a * b);
            out.set_negation(a);
            REQUIRE(out == -a);

            BigInt acc = b;
            acc.add_product(a, b);
            REQUIRE(acc == b + a * b);
            acc = b;
            acc.sub_product(a, b);
            REQUIRE(acc == b - a * b);
            acc = a;
            acc.add_product(acc, acc);  // acc += acc * acc
            REQUIRE(acc == a + a * a);
            acc = a;
            acc.sub_product(acc, b);
            REQUIRE(acc == a - a * b);

            BigInt x = a;
            x.set_sum(x, b);
            REQUIRE(x == a + b);
            x = b;
            x.set_difference(a, x);
            REQUIRE(x == a - b);
            x = a;
            x.set_product(x, x);
            REQUIRE(x == a * a);
            x = a;
            x += b;
            REQUIRE(x == a + b);
            x -= b;
            REQUIRE(x == a);
            x *= b;
            REQUIRE(x == a * b);
            x = a;
            x += x;
            REQUIRE(x == a + a);

            if (a.is_even() == b.is_even()) {
                x = a;
                x.set_half_difference(x, b);
                REQUIRE(x == BigInt::half_difference(a, b));
                x = b;
                x.set_half_difference(a, x);
                REQUIRE(x == BigInt::half_difference(a, b));
            }
            BigInt y = a;
            BigInt z = b;
            swap(y, z);
            REQUIRE(y == b);
            REQUIRE(z == a);
        }
        for (int amount : {0, 1, 5, 64, 130}) {
            BigInt x = a;
            x.set_shift_left(x, amount);
            REQUIRE(x == a.shift_left(amount));
            BigInt shifted = a.shift_left(amount);
            x.set_shift_right(shifted, amount);
            REQUIRE(x == a);
            shifted.set_shift_right(shifted, amount);
            REQUIRE(shifted == a);
        }
        BigInt x = a;
        x.set_zero();
        REQUIRE(x.is_zero());
        REQUIRE(x == BigInt());
        x.add_product(a, a);  // the kept limbs are reused
        REQUIRE(x == a * a);
    }
}

TEST_CASE("BigInt zero is built without a value, like BigInt()", "[bigint]") {
    const BigInt zero(0);
    const BigInt copy(zero);
    REQUIRE(zero.is_zero());
    REQUIRE(copy.is_zero());
    REQUIRE(copy == BigInt());
    REQUIRE(copy.to_string() == "0");
    REQUIRE(copy.hash_component() == BigInt().hash_component());
    BigInt grown(copy);
    grown += BigInt(1).shift_left(100);
    REQUIRE(grown == BigInt(1).shift_left(100));
}

// Review of #30: AcnDyn's copy assignment assigns the coefficients in place
// only when that cannot throw; a throwing BigInt copy assignment sent every
// AcnDyn<BigInt> assignment through a temporary copy.
TEST_CASE("BigInt copy assignment is noexcept, so AcnDyn<BigInt> assigns in place", "[bigint][dynamic]") {
    STATIC_REQUIRE(std::is_nothrow_copy_assignable_v<BigInt>);
    STATIC_REQUIRE(std::is_nothrow_move_assignable_v<BigInt>);

    const auto big = BigInt(1).shift_left(200) + BigInt(7);
    for (const acn::u32 n : {4u, 16u}) {
        std::vector<BigInt> src(n), dst(n);
        for (acn::u32 j = 0; j < n; ++j) {
            src[j] = big * BigInt(static_cast<i64>(j) + 1);
            dst[j] = BigInt(-static_cast<i64>(j));
        }
        const auto a = AcnDyn<BigInt>::from_coeffs(n, src, 3);
        auto d = AcnDyn<BigInt>::from_coeffs(n, dst, 0);
        d = a;
        REQUIRE(d == a);
        REQUIRE(d.scale_exp() == a.scale_exp());
        auto e = AcnDyn<BigInt>::from_coeffs(2 * n, std::vector<BigInt>(2 * n, BigInt(5)), 1);
        e = a;  // a different precision
        REQUIRE(e.precision() == n);
        REQUIRE(e == a);
    }
}

TEST_CASE("Acn<4, BigInt> passes the same identities as Acn<4, Checked<i64>>", "[bigint][static]") {
    using Acn4Big = Acn<4, BigInt>;
    REQUIRE((Acn4Big::inv_sqrt2() * Acn4Big::sqrt2()) == Acn4Big::one());
    REQUIRE((Acn4Big::imag() * Acn4Big::imag()) == -Acn4Big::one());
    REQUIRE(Acn4Big::omega(8) == Acn4Big::one());

    auto half = Acn4Big::inv_sqrt2();
    REQUIRE((half + half) == Acn4Big::sqrt2());

    auto two = Acn4Big::sqrt2() * Acn4Big::sqrt2();
    REQUIRE(two == (Acn4Big::one() + Acn4Big::one()));
    REQUIRE(two.is_integer());
    REQUIRE(two.scale_exp() == -2);  // same canonical shape as the i64 backend
}

TEST_CASE("Acn<4, BigInt> and Acn<4, Checked<i64>> agree for in-range values", "[bigint][differential]") {
    std::mt19937_64 rng(2026);
    std::uniform_int_distribution<i64> dist(-20, 20);
    for (int trial = 0; trial < 300; ++trial) {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        auto small = Acn<4, CheckedI64>::from_ints(coeffs, 0);
        auto big = Acn<4, BigInt>::from_ints(coeffs, 0);
        REQUIRE(small.scale_exp() == big.scale_exp());
        auto sc = small.coeffs();
        auto bc = big.coeffs();
        for (std::size_t j = 0; j < 4; ++j)
            REQUIRE(sc[j].value() == bc[j].to_i64_unchecked());
    }
}

TEST_CASE("AcnDyn<BigInt> works the same as AcnDyn<Checked<i64>> for in-range values", "[bigint][dynamic]") {
    auto small = AcnDyn<CheckedI64>::from_ints(4, std::array<i64, 4>{1, -2, 3, 0}, 0);
    auto big = AcnDyn<BigInt>::from_ints(4, std::array<i64, 4>{1, -2, 3, 0}, 0);
    auto small_sum = small + small;
    auto big_sum = big + big;
    REQUIRE(small_sum.scale_exp() == big_sum.scale_exp());
    for (std::size_t j = 0; j < 4; ++j)
        REQUIRE(small_sum.coeffs()[j].value() == big_sum.coeffs()[j].to_i64_unchecked());
}

// L6 (#32): mul_into with d aliasing a or b, for a backend whose
// coefficients own memory (the aliased product goes through a temporary).
// L3 (#29): see the CheckedI64 test in test_dynamic.cpp. With BigInt the
// inline coefficients are non-trivial objects that are moved one by one.
TEST_CASE("AcnDyn<BigInt> moved-from values are zero() for inline and heap storage", "[bigint][dynamic]") {
    using Dyn = AcnDyn<BigInt>;
    for (acn::u32 n : {acn::u32{8}, acn::u32{16}}) {  // inline, heap
        CAPTURE(n);
        std::vector<i64> coeffs(n, 0);
        coeffs[0] = 1;
        coeffs[1] = 5;
        const Dyn value = Dyn::from_ints(n, coeffs, 3);
        Dyn source = value;
        Dyn constructed = std::move(source);
        REQUIRE(constructed == value);
        REQUIRE(source.precision() == 1);
        REQUIRE(source.scale_exp() == 0);
        REQUIRE(source == Dyn::zero());
        source = value;
        Dyn assigned = Dyn::one(4);
        assigned = std::move(source);
        REQUIRE(assigned == value);
        REQUIRE(source == Dyn::zero());
        REQUIRE(acn::hash_value(source) == acn::hash_value(Dyn::zero()));
    }
}

TEST_CASE("mul_into with BigInt coefficients is correct when d aliases a or b", "[bigint]") {
    const auto x = Acn<4, BigInt>::from_ints({1, -2, 3, 4}, 0);
    const auto y = Acn<4, BigInt>::from_ints({5, 0, -7, 1}, 1);
    auto d = x;
    mul_into(d, d, y);
    REQUIRE(d == x * y);
    mul_into(d, d, d);
    REQUIRE(d == (x * y) * (x * y));

    const auto xd = AcnDyn<BigInt>::from_ints(16, std::vector<i64>(16, 3), 0);
    const auto yd = AcnDyn<BigInt>::omega(16, 5) + AcnDyn<BigInt>::one(16);
    auto dd = xd;
    mul_into(dd, yd, dd);
    REQUIRE(dd == yd * xd);
}

TEST_CASE("hash_value agrees between equal Checked<i64> and BigInt values only via same-type comparison",
          "[bigint][hash]") {
    // hash_value is only meaningful within one backend (the two backends
    // have different hash_component() implementations by design); this
    // just checks BigInt-backed hashing is well-defined and stable.
    auto a = Acn<4, BigInt>::from_ints({1, 2, 3, 4}, 0);
    auto b = Acn<4, BigInt>::from_ints({1, 2, 3, 4}, 0);
    REQUIRE(acn::hash_value(a) == acn::hash_value(b));
}

// L7 (#33): see test_static.cpp. BigInt has no hash_component(seed), so
// hash_value mixes its hash_component() with the position's seed.
TEST_CASE("BigInt hash_value is not symmetric in k and c_0 and is precision-independent for AcnDyn",
          "[bigint][hash]") {
    using A = Acn<4, BigInt>;
    using D = AcnDyn<BigInt>;
    REQUIRE(acn::hash_value(A::zero()) != acn::hash_value(A::inv_sqrt2()));
    REQUIRE(acn::hash_value(A::zero()) != acn::hash_value(-A::sqrt2()));
    std::vector<acn::u64> hashes;
    for (int j = 0; j < 500; ++j)
        hashes.push_back(acn::hash_value(A::from_ints({j, 1, 0, 0}, j)));
    std::sort(hashes.begin(), hashes.end());
    REQUIRE(std::adjacent_find(hashes.begin(), hashes.end()) == hashes.end());

    // AcnDyn<BigInt>: equal values hash equally at every precision,
    // including 1 + i at n = 2, whose canonical form from n = 4 on is
    // sqrt2 * w8.
    const D one_plus_i = D::from_ints(2, std::vector<i64>{1, 1}, 0);
    const D x = D::from_ints(4, std::vector<i64>{1, -2, 3, 5}, 3);
    for (const D& v : {one_plus_i, x, D::one(1), D::zero(2)})
        for (acn::u32 m = 4; m <= 32; m *= 2) {
            REQUIRE(v.widen(m) == v);
            REQUIRE(acn::hash_value(v.widen(m)) == acn::hash_value(v));
        }
}

// L9 (#35): to_double() truncated (mpz_get_d) while Checked<i64> rounds to
// nearest, so the backends disagreed, e.g. on to_complex() of 2^54 + 3.
TEST_CASE("BigInt::to_double rounds to nearest like Checked<i64>", "[bigint]") {
    std::mt19937_64 rng(35);
    for (int trial = 0; trial < 20000; ++trial) {
        const int bits = 1 + static_cast<int>(rng() % 63);  // every magnitude, most need rounding
        const i64 magnitude = static_cast<i64>(rng() >> (64 - bits));
        const i64 x = (rng() & 1) != 0 ? magnitude : -magnitude;
        REQUIRE(BigInt(x).to_double() == CheckedI64(x).to_double());
    }
    const i64 p53 = i64(1) << 53;
    const i64 p54 = i64(1) << 54;
    for (i64 x : {p53 + 1, p53 + 3, p54 + 2, p54 + 3, p54 + 6, -(p53 + 1), -(p54 + 6),
                  std::numeric_limits<i64>::max(), std::numeric_limits<i64>::min()}) {
        INFO("x = " << x);
        REQUIRE(BigInt(x).to_double() == CheckedI64(x).to_double());
    }
    REQUIRE(BigInt(p54 + 3).to_double() == 18014398509481988.0);  // was ...984
}

TEST_CASE("BigInt::to_double rounds ties to even beyond i64, and overflows to inf", "[bigint]") {
    std::mt19937_64 rng(36);
    for (int trial = 0; trial < 5000; ++trial) {
        // m * 2^s plus a remainder below 2^s, m a 53-bit mantissa.
        const i64 m = (i64(1) << 52) | static_cast<i64>(rng() >> 12);
        const int s = 1 + static_cast<int>(rng() % 960);
        const BigInt base = BigInt(m).shift_left(s);
        const BigInt half = BigInt(1).shift_left(s - 1);
        const double down = std::ldexp(static_cast<double>(m), s);
        const double up = std::ldexp(static_cast<double>(m + 1), s);
        auto check = [](const BigInt& x, double expected) {
            REQUIRE(x.to_double() == expected);
            REQUIRE((-x).to_double() == -expected);
        };
        INFO("m = " << m << ", s = " << s);
        check(base, down);
        check(base + half - BigInt(1), down);
        check(base + half, m % 2 == 0 ? down : up);  // exactly halfway
        check(base + half + BigInt(1), up);
    }

    const double max = std::numeric_limits<double>::max();  // 2^1024 - 2^971
    const double inf = std::numeric_limits<double>::infinity();
    const BigInt top = BigInt(1).shift_left(1024);
    const BigInt half_ulp = BigInt(1).shift_left(970);
    REQUIRE((top - half_ulp - half_ulp).to_double() == max);
    REQUIRE((top - half_ulp - BigInt(1)).to_double() == max);
    REQUIRE((top - half_ulp).to_double() == inf);  // halfway; max has an odd mantissa
    REQUIRE((-top).to_double() == -inf);
    REQUIRE(BigInt(1).shift_left(5000).to_double() == inf);
}

TEST_CASE("BigInt::to_double_2exp returns the rounded mantissa and exponent", "[bigint]") {
    long exp = -1;
    REQUIRE(BigInt(0).to_double_2exp(exp) == 0.0);
    REQUIRE(exp == 0);
    REQUIRE(BigInt(-3).to_double_2exp(exp) == -0.75);
    REQUIRE(exp == 2);
    // 2^54 + 3 rounds to 2^54 + 4 = (0.5 + 2^-53) * 2^55.
    REQUIRE(BigInt((i64(1) << 54) + 3).to_double_2exp(exp) == 0.5 + 0x1p-53);
    REQUIRE(exp == 55);
    // 2^5000 - 1 rounds up to 2^5000 = 0.5 * 2^5001.
    REQUIRE((BigInt(1).shift_left(5000) - BigInt(1)).to_double_2exp(exp) == 0.5);
    REQUIRE(exp == 5001);
}

TEST_CASE("to_complex and to_interval agree between BigInt and Checked<i64>", "[bigint][differential]") {
    // The L9 MWE: 2^54 + 3 alone.
    const i64 x = (i64(1) << 54) + 3;
    REQUIRE(Acn<4, BigInt>::from_ints({x, 0, 0, 0}, 0).to_complex() ==
            Acn<4, CheckedI64>::from_ints({x, 0, 0, 0}, 0).to_complex());

    std::mt19937_64 rng(37);
    std::uniform_int_distribution<i64> dist(-(i64(1) << 61), i64(1) << 61);
    std::uniform_int_distribution<int> k_dist(-40, 40);
    for (int trial = 0; trial < 500; ++trial) {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        const acn::ScaleExp k = k_dist(rng);
        auto small = Acn<4, CheckedI64>::from_ints(coeffs, k);
        auto big = Acn<4, BigInt>::from_ints(coeffs, k);
        REQUIRE(small.to_complex() == big.to_complex());
        auto small_iv = acn::to_interval(small);
        auto big_iv = acn::to_interval(big);
        REQUIRE(small_iv.re.lo == big_iv.re.lo);
        REQUIRE(small_iv.re.hi == big_iv.re.hi);
        REQUIRE(small_iv.im.lo == big_iv.im.lo);
        REQUIRE(small_iv.im.hi == big_iv.im.hi);
    }
}

// L8 (#34): BigInt::parse went straight to mpz_set_str, which skips
// whitespace anywhere in the text and stops at an embedded NUL: "1 2"
// parsed as 12 and "3\0xyz" as 3, where Checked<i64>::parse returns nullopt.
// Both now accept exactly -?[0-9]+; the table runs through both.
TEST_CASE("BigInt::parse accepts exactly the decimal integers Checked<i64>::parse accepts", "[bigint][format]") {
    using namespace std::string_view_literals;
    const std::string_view inputs[] = {
        // Well-formed and within i64.
        "0", "-0", "7", "-7", "00042", "-00042", "9223372036854775807", "-9223372036854775808",
        // Malformed.
        "", "-", "--1", "+5", "-+5", " 7", "7 ", "1 2", "- 1", "\t1", "1\n", "3\0xyz"sv, "\0"sv, "\0" "1"sv,
        "1-", "0x10", "1e3", "1.0", "1,000", "\xef\xbc\x91" /* fullwidth 1 */};
    for (std::size_t i = 0; i < std::size(inputs); ++i) {
        INFO("input #" << i);
        CheckedI64::clear_overflow();
        const auto big = BigInt::parse(inputs[i]);
        const auto checked = CheckedI64::parse(inputs[i]);
        REQUIRE_FALSE(CheckedI64::overflow_seen());
        REQUIRE(big.has_value() == checked.has_value());
        if (checked)
            REQUIRE(*big == BigInt(checked->value()));
    }
    REQUIRE_FALSE(BigInt::parse("1 2").has_value());  // the L8 MWE: was 12
    REQUIRE_FALSE(BigInt::parse("3\0xyz"sv).has_value());  // was 3

    // Beyond i64 only BigInt holds the value (Checked<i64> flags it).
    REQUIRE(BigInt::parse("18446744073709551617") == BigInt(1).shift_left(64) + BigInt(1));
    REQUIRE(BigInt::parse("-18446744073709551617") == -(BigInt(1).shift_left(64) + BigInt(1)));
    REQUIRE_FALSE(BigInt::parse("18446744073709551617 ").has_value());
}
