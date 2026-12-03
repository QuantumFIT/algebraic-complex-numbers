#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <latch>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;
using acn::to_interval;

using Acn4 = Acn<4, CheckedI64>;
using Acn8 = Acn<8, CheckedI64>;
using Acn16 = Acn<16, CheckedI64>;

namespace {

// Independent long-double oracle (same shape as test_ring.cpp's), included
// here rather than shared so this file doesn't need tests/reference/ (which
// needs GMP).
template <std::size_t N, class Int>
std::complex<long double> oracle_value(const Acn<N, Int>& a) {
    std::complex<long double> sum(0.0L, 0.0L);
    auto c = a.coeffs();
    for (std::size_t j = 0; j < N; ++j) {
        long double angle =
            std::numbers::pi_v<long double> * static_cast<long double>(j) / static_cast<long double>(N);
        sum += static_cast<long double>(c[j].value()) * std::complex<long double>(std::cos(angle), std::sin(angle));
    }
    long double factor = std::pow(1.0L / std::numbers::sqrt2_v<long double>, static_cast<long double>(a.scale_exp()));
    return sum * factor;
}

Acn4 random_acn4(std::mt19937_64& rng, i64 bound = 30) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
    return Acn4::from_ints(coeffs, 0);
}

template <std::size_t N>
Acn<N, CheckedI64> random_acn(std::mt19937_64& rng, i64 bound = 30) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, N> coeffs{};
    for (auto& v : coeffs)
        v = dist(rng);
    return Acn<N, CheckedI64>::from_ints(coeffs, 0);
}

}  // namespace

TEST_CASE("to_interval contains the oracle value for random Acn<4>", "[interval]") {
    std::mt19937_64 rng(21);
    for (int trial = 0; trial < 500; ++trial) {
        auto a = random_acn4(rng);
        auto iv = to_interval(a);
        auto expected = oracle_value(a);
        REQUIRE(iv.re.contains(static_cast<double>(expected.real())));
        REQUIRE(iv.im.contains(static_cast<double>(expected.imag())));
    }
}

TEST_CASE("to_interval contains the oracle value across several precisions", "[interval]") {
    std::mt19937_64 rng(22);
    {
        auto a = random_acn<8>(rng);
        auto iv = to_interval(a);
        auto expected = oracle_value(a);
        REQUIRE(iv.re.contains(static_cast<double>(expected.real())));
        REQUIRE(iv.im.contains(static_cast<double>(expected.imag())));
    }
    {
        auto a = random_acn<16>(rng);
        auto iv = to_interval(a);
        auto expected = oracle_value(a);
        REQUIRE(iv.re.contains(static_cast<double>(expected.real())));
        REQUIRE(iv.im.contains(static_cast<double>(expected.imag())));
    }
}

TEST_CASE("to_interval handles rescaling (negative and positive k) correctly", "[interval]") {
    auto sqrt2 = Acn4::sqrt2();
    auto sqrt2_iv = to_interval(sqrt2);
    REQUIRE(sqrt2_iv.re.contains(std::numbers::sqrt2));
    REQUIRE(sqrt2_iv.im.contains(0.0));

    auto inv_sqrt2 = Acn4::inv_sqrt2();
    auto inv_sqrt2_iv = to_interval(inv_sqrt2);
    REQUIRE(inv_sqrt2_iv.re.contains(1.0 / std::numbers::sqrt2));
    REQUIRE(inv_sqrt2_iv.im.contains(0.0));

    // 2 canonicalizes to c=(1,0,0,0), k=-2 (a large negative k).
    auto two = Acn4::one() + Acn4::one();
    REQUIRE(two.scale_exp() == -2);
    auto two_iv = to_interval(two);
    REQUIRE(two_iv.re.contains(2.0));
}

TEST_CASE("to_interval of zero contains zero exactly", "[interval]") {
    auto iv = to_interval(Acn4::zero());
    REQUIRE(iv.re.contains(0.0));
    REQUIRE(iv.im.contains(0.0));
    REQUIRE(iv.contains(0));  // D1 (#42): interval.hpp's contract, as written there
    REQUIRE(iv.may_be_zero());
}

// D1 (#42): interval.hpp stated its contract as to_interval(x).contains(0),
// which did not compile: ComplexInterval had no contains().
TEST_CASE("ComplexInterval::contains and may_be_zero", "[interval]") {
    const auto i = to_interval(Acn4::imag());
    REQUIRE(i.contains(std::complex<double>(0.0, 1.0)));
    REQUIRE_FALSE(i.contains(std::complex<double>(1.0, 0.0)));
    REQUIRE_FALSE(i.contains(0));
    REQUIRE_FALSE(i.may_be_zero());
    const auto h = to_interval(Acn4::inv_sqrt2());
    REQUIRE(h.contains(std::complex<double>(1.0 / std::numbers::sqrt2, 0.0)));
    REQUIRE_FALSE(h.may_be_zero());
}

TEST_CASE("to_interval excludes zero for random nonzero values (soundness for pruning)", "[interval][property]") {
    std::mt19937_64 rng(23);
    int checked = 0;
    for (int trial = 0; trial < 500; ++trial) {
        Acn4 a;
        do {
            a = random_acn4(rng);
        } while (a.is_zero());
        auto iv = to_interval(a);
        // The interval must contain the true (nonzero) value...
        auto expected = oracle_value(a);
        REQUIRE(iv.re.contains(static_cast<double>(expected.real())));
        REQUIRE(iv.im.contains(static_cast<double>(expected.imag())));
        // ...and, since these are generic random values (not deliberately
        // near-cancelling), at least one component's interval should
        // exclude zero.
        if (!iv.re.contains_zero() || !iv.im.contains_zero())
            ++checked;
    }
    REQUIRE(checked == 500);
}

namespace {

// The long-double value of (c, k) at precision n.
template <class Int>
std::complex<long double> oracle_value(std::span<const Int> c, acn::ScaleExp k) {
    const std::size_t n = c.size();
    std::complex<long double> sum(0.0L, 0.0L);
    for (std::size_t j = 0; j < n; ++j) {
        const long double angle =
            std::numbers::pi_v<long double> * static_cast<long double>(j) / static_cast<long double>(n);
        sum += static_cast<long double>(c[j].value()) * std::complex<long double>(std::cos(angle), std::sin(angle));
    }
    return sum * std::pow(1.0L / std::numbers::sqrt2_v<long double>, static_cast<long double>(k));
}

// x, x + conj(x) (real) or x - conj(x) (purely imaginary), with
// coefficients up to 2^40 and k in [-60, 60]: to_interval encloses the
// long-double value up to the oracle's own error (cos(pi/2) is not 0 in
// long double), at most sum|c_j| / sqrt2^k * 2^-58 here, which is 1/17 of
// a double rounding of cos(pi/2) (C2's error); and the zero component of
// a real or imaginary value is enclosed exactly.
template <class Value, class Make>
void check_complex_values(std::mt19937_64& rng, std::size_t n, Make make) {
    std::uniform_int_distribution<i64> dist(-(i64(1) << 40), i64(1) << 40);
    std::uniform_int_distribution<int> k_dist(-60, 60);
    for (int trial = 0; trial < 200; ++trial) {
        std::vector<i64> c(n);
        for (auto& v : c)
            v = (rng() % 4 == 0) ? 0 : dist(rng);
        const Value x = make(c, static_cast<acn::ScaleExp>(k_dist(rng)));
        const int shape = trial % 3;
        const Value value = shape == 0 ? x : shape == 1 ? x + x.conj() : x - x.conj();
        INFO("value " << value);
        const auto iv = to_interval(value);
        const auto expected = oracle_value(value.coeffs(), value.scale_exp());
        long double magnitude = 0.0L;
        for (const auto& coeff : value.coeffs())
            magnitude += std::fabs(static_cast<long double>(coeff.value()));
        const long double tolerance = std::ldexp(
            magnitude * std::pow(1.0L / std::numbers::sqrt2_v<long double>, static_cast<long double>(value.scale_exp())),
            -58);
        REQUIRE(static_cast<long double>(iv.re.lo) - tolerance <= expected.real());
        REQUIRE(expected.real() <= static_cast<long double>(iv.re.hi) + tolerance);
        REQUIRE(static_cast<long double>(iv.im.lo) - tolerance <= expected.imag());
        REQUIRE(expected.imag() <= static_cast<long double>(iv.im.hi) + tolerance);
        if (shape == 1)
            REQUIRE(iv.im.contains_zero());
        if (shape == 2)
            REQUIRE(iv.re.contains_zero());
        if (!value.is_zero())
            REQUIRE((!iv.re.contains_zero() || !iv.im.contains_zero()));
    }
}

}  // namespace

// M12 (#25): the oracle tests above use k = 0 and |c_j| <= 30 only, and
// never a purely imaginary value, which is where C2 (#7) showed (an
// unsound Re of i-multiples).
TEST_CASE("to_interval encloses complex, real and purely imaginary values at k != 0", "[interval]") {
    std::mt19937_64 rng(25);
    auto make_static = [](auto tag) {
        using A = decltype(tag);
        return [](const std::vector<i64>& c, acn::ScaleExp k) {
            std::array<i64, A::precision()> coeffs{};
            std::copy(c.begin(), c.end(), coeffs.begin());
            return A::from_ints(coeffs, k);
        };
    };
    check_complex_values<Acn4>(rng, 4, make_static(Acn4{}));
    check_complex_values<Acn8>(rng, 8, make_static(Acn8{}));
    check_complex_values<Acn16>(rng, 16, make_static(Acn16{}));
    check_complex_values<Acn<32, CheckedI64>>(rng, 32, make_static(Acn<32, CheckedI64>{}));
    for (acn::u32 n : {64u, 256u})
        check_complex_values<AcnDyn<CheckedI64>>(rng, n, [n](const std::vector<i64>& c, acn::ScaleExp k) {
            return AcnDyn<CheckedI64>::from_ints(n, c, k);
        });
}

TEST_CASE("to_interval agrees between Acn<N> and AcnDyn", "[interval][dynamic]") {
    std::mt19937_64 rng(24);
    std::uniform_int_distribution<i64> dist(-30, 30);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<i64, 8> coeffs{};
        for (auto& v : coeffs)
            v = dist(rng);
        auto a_static = Acn<8, CheckedI64>::from_ints(coeffs, 0);
        auto a_dyn = AcnDyn<CheckedI64>::from_ints(8, coeffs, 0);

        auto iv_static = to_interval(a_static);
        auto iv_dyn = to_interval(a_dyn);
        REQUIRE(iv_static.re.lo == iv_dyn.re.lo);
        REQUIRE(iv_static.re.hi == iv_dyn.re.hi);
        REQUIRE(iv_static.im.lo == iv_dyn.im.lo);
        REQUIRE(iv_static.im.hi == iv_dyn.im.hi);
    }
}

// C2 (#7): the roots were cos/sin(fl(pi*j/n)) widened by 4 ulps, which
// did not cover the rounding of the angle itself. cos(fl(pi)/2) is
// 6.1e-17, so Re(i) came out as [6.1e-17, 6.1e-17] and a large
// i-coefficient shifted Re, even past 0.
TEST_CASE("to_interval's real part of a multiple of i contains 0", "[interval]") {
    volatile i64 one = 1;  // keeps the Release build from folding the values
    REQUIRE(to_interval(Acn<2, CheckedI64>::from_ints({0, one}, 0)).re.contains(0.0));
    REQUIRE(to_interval(Acn4::from_ints({0, 0, one, 0}, 0)).re.contains(0.0));
    REQUIRE(to_interval(Acn8::imag()).re.contains(0.0));
    REQUIRE(to_interval(Acn16::imag()).re.contains(0.0));
    REQUIRE(to_interval(AcnDyn<CheckedI64>::imag(256)).re.contains(0.0));

    // <1|S H|0> = i/sqrt2.
    acn::Matrix<Acn4> psi(2, 1);
    psi.at(0, 0) = Acn4::from_ints({one, 0, 0, 0}, 0);
    auto out = acn::gates::S<4>() * (acn::gates::H<4>() * psi);
    REQUIRE(to_interval(out.at(1, 0)).re.contains(0.0));

    // Was [282.4, 282.4] = (2^62 - 1) * 6.1e-17.
    REQUIRE(to_interval(Acn4::from_ints({0, 0, (one << 62) - 1, 0}, 0)).re.contains(0.0));
}

TEST_CASE("to_interval gets the sign of Re right next to a large i-coefficient", "[interval]") {
    volatile i64 c0 = 1393;
    // Re = 1393 - 1970/sqrt2 = -0.000359; the shift by 2^50 * 6.1e-17 made
    // the old interval [0.0686, 0.0686].
    auto iv = to_interval(Acn4::from_ints({c0, 0, i64(1) << 50, 1970}, 0));
    const long double exact = 1393.0L - 1970.0L / std::sqrt(2.0L);
    REQUIRE(iv.re.hi < 0.0);
    REQUIRE(iv.re.contains(static_cast<double>(exact)));
}

TEST_CASE("to_interval encloses roots whose angle rounding exceeded the old margin", "[interval]") {
    // Im(omega^15) at N = 16 is sin(15pi/16) = sin(pi/16).
    const long double sin_pi_16 = std::sqrt(2.0L - std::sqrt(2.0L + std::sqrt(2.0L))) / 2;
    auto iv = to_interval(Acn16::omega(15));
    REQUIRE(iv.im.contains(static_cast<double>(sin_pi_16)));
    REQUIRE(iv.re.contains(static_cast<double>(-std::sqrt(1.0L - sin_pi_16 * sin_pi_16))));

    // omega - omega^255 = 2cos(pi/256) at n = 256 is real.
    using Dyn = AcnDyn<CheckedI64>;
    REQUIRE(to_interval(Dyn::omega(256, 1) - Dyn::omega(256, 255)).im.contains(0.0));
}

TEST_CASE("to_complex uses exact roots for 1 and i", "[interval]") {
    volatile i64 one = 1;
    const auto i = Acn4::from_ints({0, 0, one, 0}, 0).to_complex();
    REQUIRE(i.real() == 0.0);
    REQUIRE(i.imag() == 1.0);
    const auto minus_i = AcnDyn<CheckedI64>::omega(8, 12).to_complex();
    REQUIRE(minus_i.real() == 0.0);
    REQUIRE(minus_i.imag() == -1.0);
}

// The root table of a precision is built on first use and shared: threads
// that race to build it must all get the same table.
TEST_CASE("to_interval agrees across threads that first use a precision together", "[interval][dynamic]") {
    using Dyn = AcnDyn<CheckedI64>;
    constexpr int kThreads = 8;
    const std::array<acn::u32, 3> precisions{512, 1024, 2048};  // used nowhere else in this file
    std::vector<std::vector<acn::ComplexInterval>> results(kThreads);
    // The workers wait here until all have started, so that they reach the
    // cold tables together rather than one after another.
    std::latch start(kThreads);
    std::vector<std::thread> threads;
    auto join_all = [&threads] {
        for (std::thread& thread : threads)
            thread.join();
    };
    try {
        for (int t = 0; t < kThreads; ++t)
            threads.emplace_back([&results, &precisions, &start, t] {
                start.arrive_and_wait();
                for (acn::u32 n : precisions)
                    for (long long j : {1LL, n / 2 + 1LL, n - 1LL})
                        results[static_cast<std::size_t>(t)].push_back(to_interval(Dyn::omega(n, j)));
            });
    } catch (...) {  // a thread failed to start: release and join the others
        start.count_down(kThreads - static_cast<std::ptrdiff_t>(threads.size()));
        join_all();
        throw;
    }
    join_all();
    for (const auto& result : results) {
        REQUIRE(result.size() == results[0].size());
        for (std::size_t i = 0; i < result.size(); ++i) {
            REQUIRE(result[i].re.lo == results[0][i].re.lo);
            REQUIRE(result[i].re.hi == results[0][i].re.hi);
            REQUIRE(result[i].im.lo == results[0][i].im.lo);
            REQUIRE(result[i].im.hi == results[0][i].im.hi);
        }
    }
}

TEST_CASE("to_complex and to_interval reject a precision that is not a power of two", "[interval][dynamic]") {
    REQUIRE_THROWS_AS(AcnDyn<CheckedI64>::one(3).to_complex(), std::invalid_argument);
    REQUIRE_THROWS_AS(to_interval(AcnDyn<CheckedI64>::one(12)), std::invalid_argument);
}

// H6 (#13): a bound product 0 * inf is NaN in IEEE arithmetic; when it
// was the first candidate, min/max_element returned NaN, i.e. [NaN, NaN].
TEST_CASE("Interval multiplication takes 0 * inf as 0", "[interval]") {
    using I = acn::Interval<double>;
    volatile double inf_v = std::numeric_limits<double>::infinity();
    const double inf = inf_v;
    const I a(-inf, 1.0);
    const I b(0.0, 1.0);
    for (const I& p : {a * b, b * a}) {
        REQUIRE(p.lo == -inf);
        REQUIRE(p.hi >= 1.0);
        REQUIRE(p.hi < 2.0);
    }

    // Every combination of signs, zeros and infinities: the product of any
    // two finite members of the operands lies in the result.
    const std::vector<double> bounds = {-inf, -2.0, -0.5, -0.0, 0.0, 0.5, 2.0, inf};
    const std::vector<double> probes = {-3.0, -2.0, -0.5, 0.0, 0.5, 2.0, 3.0};
    for (double a_lo : bounds)
        for (double a_hi : bounds)
            for (double b_lo : bounds)
                for (double b_hi : bounds) {
                    if (a_hi < a_lo || b_hi < b_lo)
                        continue;
                    const I x(a_lo, a_hi);
                    const I y(b_lo, b_hi);
                    const I p = x * y;
                    REQUIRE_FALSE(std::isnan(p.lo));
                    REQUIRE_FALSE(std::isnan(p.hi));
                    for (double s : probes)
                        for (double t : probes)
                            if (x.contains(s) && y.contains(t))
                                REQUIRE(p.contains(s * t));
                }
}

// Review of #7: + and * round outward. Each step of to_interval widens by
// an ulp, so one widening fewer still enclosed every value the other tests
// try; these check each primitive on its own, with inexact results.
TEST_CASE("Interval + and * round outward when the result is inexact", "[interval]") {
    using I = acn::Interval<double>;
    volatile double tiny_v = 0x1p-60, eps_v = 0x1p-52;
    const double tiny = tiny_v, eps = eps_v;

    const I sum = I::exact(1.0) + I::exact(tiny);  // 1 + 2^-60 rounds to 1
    REQUIRE(sum.hi > 1.0);
    REQUIRE(sum.lo <= 1.0);
    const I difference = I::exact(1.0) - I::exact(tiny);
    REQUIRE(difference.lo < 1.0 - tiny);
    REQUIRE(difference.hi >= 1.0);

    // (1 + 2^-52)^2 = 1 + 2^-51 + 2^-104 rounds to 1 + 2^-51.
    const I product = I::exact(1.0 + eps) * I::exact(1.0 + eps);
    REQUIRE(product.hi > 1.0 + 2 * eps);
    REQUIRE(product.lo <= 1.0 + 2 * eps);
    const I negative = I::exact(-1.0 - eps) * I::exact(1.0 + eps);
    REQUIRE(negative.lo < -1.0 - 2 * eps);
    REQUIRE(negative.hi >= -1.0 - 2 * eps);

    for (const double v : {1.0 / 3.0, -std::numbers::pi, 0x1p-1074, 1e308}) {
        const I r = I::rounded(v);
        REQUIRE(r.lo < v);
        REQUIRE(r.hi > v);
        const I r4 = I::rounded(v, 4);
        REQUIRE(r4.lo < r.lo);
        REQUIRE(r4.hi > r.hi);
    }
}

// Review of #7: precisions above detail::kMaxRootTable compute each root
// instead of caching a table; computed_root reduces j the same way, so it
// gives the table's entries bit for bit, and the widened value gives the
// same enclosure at a precision that is not cached.
TEST_CASE("computed roots equal the root table's entries", "[interval]") {
    auto same = [](const acn::detail::RootComponent& a, const acn::detail::RootComponent& b) {
        return a.estimate == b.estimate && a.lo == b.lo && a.hi == b.hi;
    };
    for (std::size_t n = 1; n <= (std::size_t{1} << 12); n *= 2) {
        const acn::detail::RootEntry* table = acn::detail::root_table(n);
        for (std::size_t j = 0; j < n; ++j) {
            INFO("n = " << n << ", j = " << j);
            const acn::detail::RootEntry computed = acn::detail::computed_root(j, n);
            REQUIRE(same(computed.cos, table[j].cos));
            REQUIRE(same(computed.sin, table[j].sin));
        }
    }

    constexpr acn::u32 cached = acn::detail::kMaxRootTable;
    std::mt19937_64 rng(7);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<i64> c(cached);
        for (int t = 0; t < 4; ++t)
            c[rng() % cached] = static_cast<i64>(rng() % 2001) - 1000;
        const auto x = AcnDyn<CheckedI64>::from_ints(cached, std::span<const i64>(c), 3);
        const auto wide = x.widen(2 * cached);
        const acn::ComplexInterval a = to_interval(x), b = to_interval(wide);
        REQUIRE(a.re.lo == b.re.lo);
        REQUIRE(a.re.hi == b.re.hi);
        REQUIRE(a.im.lo == b.im.lo);
        REQUIRE(a.im.hi == b.im.hi);
        REQUIRE(x.to_complex() == wide.to_complex());
    }
}

// M7 (#20): to_complex() multiplied the coefficient sum by
// pow(1/sqrt2, k) and to_interval() by an interval power of sqrt2: values
// of moderate size came out as NaN, +-inf, 0 or [-inf, inf], and 2^-1000
// was 800 ulps off.
TEST_CASE("to_complex and to_interval scale 1/sqrt2^2000 exactly", "[interval]") {
    volatile i64 one = 1;
    const std::array<i64, 4> c{one, 0, 0, 0};
    for (const auto& z : {Acn4::from_ints(c, 2000).to_complex(), AcnDyn<CheckedI64>::from_ints(4, c, 2000).to_complex()})
        REQUIRE(z == std::complex<double>(0x1p-1000, 0.0));  // was 0x1.ffffffffff9c3p-1001
    auto iv = to_interval(Acn4::from_ints(c, 2000));
    REQUIRE(iv.re.contains(0x1p-1000));
    REQUIRE(iv.re.hi - iv.re.lo < 0x1p-1045);
}

TEST_CASE("to_complex and to_interval of a Checked<i64> value near DBL_MAX are finite", "[interval]") {
    // (sqrt2 - 1)^7 * sqrt2^2050 = (169 sqrt2 - 239) * 2^1025 ~ 7.52e305:
    // pow(1/sqrt2, -2050) alone overflowed to inf. The reference is
    // 2^1025 / (239 + 169 sqrt2), the same number ((169 sqrt2)^2 - 239^2 =
    // 1): 2^1025 itself overflows where long double is binary64, and
    // 169 sqrt2 - 239 loses 17 bits to cancellation.
    const Acn4 s = Acn4::sqrt2() - Acn4::one();
    Acn4 u = Acn4::one();
    for (int i = 0; i < 7; ++i)
        u = u * s;
    const Acn4 x = u.scale(2050);
    const double exact = static_cast<double>(std::ldexp(1.0L / (239.0L + 169.0L * std::sqrt(2.0L)), 1025));
    const auto z = x.to_complex();
    REQUIRE(std::abs(z.real() / exact - 1.0) < 1e-9);
    REQUIRE(z.imag() == 0.0);
    const auto iv = to_interval(x);
    REQUIRE(iv.re.contains(exact));
    REQUIRE(iv.re.hi - iv.re.lo < 1e-9 * exact);
    REQUIRE(iv.im.contains(0.0));
}

#if defined(ACN_WITH_GMP)

#include "acn/bigint.hpp"

using acn::BigInt;

TEST_CASE("to_interval contains the oracle value for BigInt coefficients beyond i64", "[interval][bigint]") {
    BigInt huge = BigInt(1);
    for (int i = 0; i < 25; ++i)
        huge = huge * BigInt(10);  // 10^25, well beyond i64 range and beyond exact double precision
    std::array<BigInt, 4> coeffs{huge, -huge, BigInt(0), BigInt(3)};
    auto a = Acn<4, BigInt>::from_coeffs(std::span<const BigInt>(coeffs), 0);

    const auto iv = to_interval(a);
    // Oracle in long double: 10^25 = 2^25 * 5^25 is exact in a 64-bit
    // mantissa, and the oracle's error, ~2^-64 relatively, is far inside
    // the enclosure's width of a few double ulps.
    const long double h = 1e25L;
    const long double half_sqrt2 = std::sqrt(2.0L) / 2;
    const long double re = h - h * half_sqrt2 - 3 * half_sqrt2;  // h*w^0 - h*w^1 + 3*w^3
    const long double im = -h * half_sqrt2 + 3 * half_sqrt2;
    REQUIRE(static_cast<long double>(iv.re.lo) <= re);
    REQUIRE(re <= static_cast<long double>(iv.re.hi));
    REQUIRE(static_cast<long double>(iv.im.lo) <= im);
    REQUIRE(im <= static_cast<long double>(iv.im.hi));
    REQUIRE(iv.re.hi - iv.re.lo < std::abs(static_cast<double>(re)) * 1e-14);
}

// H6: a coefficient beyond DBL_MAX converts to [DBL_MAX, inf]; at k = 2148
// the scale's lower bound was +0, and inf * 0 made both parts [NaN, NaN].
TEST_CASE("to_interval of a BigInt value at k = 2148 has no NaN bound", "[interval][bigint]") {
    const BigInt h = BigInt(1).shift_left(1074) + BigInt(1);  // (2^1074 + 1) / sqrt2^2148 = 1 + 2^-1074
    for (const BigInt& c0 : {h, -h}) {
        std::array<BigInt, 4> coeffs{c0, BigInt(0), BigInt(0), BigInt(0)};
        auto x = Acn<4, BigInt>::from_coeffs(std::span<const BigInt>(coeffs), 2148);
        REQUIRE(x.scale_exp() == 2148);
        auto iv = to_interval(x);
        REQUIRE_FALSE(std::isnan(iv.re.lo));
        REQUIRE_FALSE(std::isnan(iv.re.hi));
        REQUIRE_FALSE(std::isnan(iv.im.lo));
        REQUIRE_FALSE(std::isnan(iv.im.hi));
        REQUIRE(iv.im.contains(0.0));
        REQUIRE(iv.re.contains(c0 == h ? 1.0 : -1.0));
    }
}

// M7: coefficients beyond DBL_MAX converted to inf before the scale was
// applied: NaN from to_complex, [-inf, inf] or a useless bound from
// to_interval, though the values are near 1.
TEST_CASE("to_complex and to_interval of BigInt values with coefficients beyond DBL_MAX", "[interval][bigint]") {
    const BigInt h = BigInt(1).shift_left(1100) + BigInt(1);
    // (2^1100 + 1)(1 + 2i) / sqrt2^2200 = (1 + 2^-1100)(1 + 2i)
    const std::array<BigInt, 4> c{h, BigInt(0), BigInt(2) * h, BigInt(0)};
    const auto x = Acn<4, BigInt>::from_coeffs(std::span<const BigInt>(c), 2200);
    const auto x_dyn = AcnDyn<BigInt>::from_coeffs(4, std::span<const BigInt>(c), 2200);
    REQUIRE(x.scale_exp() == 2200);
    REQUIRE(x.to_complex() == std::complex<double>(1.0, 2.0));
    REQUIRE(x_dyn.to_complex() == std::complex<double>(1.0, 2.0));
    for (const acn::ComplexInterval& iv : {to_interval(x), to_interval(x_dyn)}) {
        REQUIRE(iv.re.lo <= 1.0);  // the exact 1 + 2^-1100 lies between 1 and the next double
        REQUIRE(iv.re.hi > 1.0);
        REQUIRE(iv.re.hi - iv.re.lo < 1e-14);
        REQUIRE(iv.im.lo <= 2.0);
        REQUIRE(iv.im.hi > 2.0);
        REQUIRE(iv.im.hi - iv.im.lo < 1e-14);
    }
    std::ostringstream out;
    out << x;
    REQUIRE(out.str().substr(out.str().find("  # ")) == "  # ~1+2i");

    // (2^1000 + 1) / sqrt2^2160 = 2^-80 + 2^-1080: was 0.
    const std::array<BigInt, 4> d{BigInt(1).shift_left(1000) + BigInt(1), BigInt(0), BigInt(0), BigInt(0)};
    const auto y = Acn<4, BigInt>::from_coeffs(std::span<const BigInt>(d), 2160);
    REQUIRE(y.to_complex() == std::complex<double>(0x1p-80, 0.0));
    const auto iv = to_interval(y);
    REQUIRE(iv.re.lo <= 0x1p-80);
    REQUIRE(iv.re.hi > 0x1p-80);
    REQUIRE(iv.re.hi - iv.re.lo < 0x1p-120);

    // H6's (2^1074 + 1) / sqrt2^2148 = 1 + 2^-1074, now tight.
    const std::array<BigInt, 4> e{BigInt(1).shift_left(1074) + BigInt(1), BigInt(0), BigInt(0), BigInt(0)};
    const auto one = to_interval(Acn<4, BigInt>::from_coeffs(std::span<const BigInt>(e), 2148));
    REQUIRE(one.re.lo <= 1.0);
    REQUIRE(one.re.hi > 1.0);
    REQUIRE(one.re.hi - one.re.lo < 1e-14);
}

#endif

namespace {

// Same bits, or both NaN (nextafter may return a different NaN).
bool same_double(double x, double y) {
    if (std::isnan(x) || std::isnan(y))
        return std::isnan(x) && std::isnan(y);
    return std::bit_cast<acn::u64>(x) == std::bit_cast<acn::u64>(y);
}

void require_next_matches_nextafter(double v) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    INFO("v = " << v << " (bits " << std::bit_cast<acn::u64>(v) << ")");
    REQUIRE(same_double(acn::detail::next_up(v), std::nextafter(v, inf)));
    REQUIRE(same_double(acn::detail::next_down(v), std::nextafter(v, -inf)));
}

}  // namespace

// #51: next_up/next_down replace std::nextafter (an out-of-line libm call)
// in every outward rounding, so they must agree with it bit for bit:
// across zero (both signs), the subnormal range, the normal range's ends
// and the infinities.
TEST_CASE("next_up and next_down equal std::nextafter bit for bit", "[interval]") {
    using limits = std::numeric_limits<double>;
    const double denorm = limits::denorm_min();
    const double specials[] = {0.0,
                               denorm,
                               2 * denorm,
                               3 * denorm,
                               limits::min() - denorm,  // the largest subnormal
                               limits::min(),
                               limits::min() + denorm,
                               0x1p-1000,
                               0.5,
                               1.0 - limits::epsilon() / 2,
                               1.0,
                               1.0 + limits::epsilon(),
                               1.5,
                               2.0,
                               1e300,
                               limits::max() / 2,
                               limits::max() - 0x1p970,
                               limits::max(),
                               limits::infinity(),
                               limits::quiet_NaN()};
    for (double v : specials) {
        require_next_matches_nextafter(v);
        require_next_matches_nextafter(-v);
        // Applied repeatedly, as rounded(v, ulps) does, crossing zero and
        // the subnormal/normal boundary.
        double up = v, down = v;
        for (int i = 0; i < 4; ++i) {
            up = acn::detail::next_up(up);
            down = acn::detail::next_down(down);
            require_next_matches_nextafter(up);
            require_next_matches_nextafter(down);
        }
    }
    // Random bit patterns: every exponent, both signs, NaN payloads.
    std::mt19937_64 rng(51);
    for (int i = 0; i < 200000; ++i)
        require_next_matches_nextafter(std::bit_cast<double>(rng()));
}

#ifdef FE_INVALID
// next_up/next_down promise not to touch the floating-point exception
// flags. A relational operator on a NaN (v < inf) is a signaling
// comparison and raised FE_INVALID with GCC (comisd). The inputs and
// results are volatile so that the steps stay between feclearexcept and
// fetestexcept. A signaling NaN is left out on purpose: it raises
// FE_INVALID in next_up/next_down as it does in std::nextafter.
TEST_CASE("next_up and next_down raise no floating-point exception", "[interval]") {
    using limits = std::numeric_limits<double>;
    const double values[] = {limits::quiet_NaN(),
                             std::bit_cast<double>(acn::u64{0x7ff8'0000'0000'1234}),  // NaN with a payload
                             limits::infinity(),
                             limits::max(),
                             1.0,
                             limits::min(),
                             limits::denorm_min(),
                             0.0};
    for (double value : values) {
        for (bool negate : {false, true}) {
            volatile double v = negate ? -value : value;
            const acn::u64 bits = std::bit_cast<acn::u64>(static_cast<double>(v));
            INFO("v = " << v << " (bits 0x" << std::hex << bits << std::dec << ")");
            std::feclearexcept(FE_ALL_EXCEPT);
            volatile double up = acn::detail::next_up(v);
            const int up_flags = std::fetestexcept(FE_ALL_EXCEPT);
            std::feclearexcept(FE_ALL_EXCEPT);
            volatile double down = acn::detail::next_down(v);
            const int down_flags = std::fetestexcept(FE_ALL_EXCEPT);
            CHECK(up_flags == 0);
            CHECK(down_flags == 0);
            (void)up;
            (void)down;
        }
    }
}
#endif

// The interval primitives with the inlined steps against the same
// formulas written with std::nextafter, bit for bit, for random bounds
// of every magnitude (products that overflow or underflow included).
TEST_CASE("Interval rounding equals the std::nextafter formulas bit for bit", "[interval]") {
    using I = acn::Interval<double>;
    constexpr double inf = std::numeric_limits<double>::infinity();
    auto down = [](double v) { return std::nextafter(v, -inf); };
    auto up = [](double v) { return std::nextafter(v, inf); };
    auto product = [](double x, double y) { return (x == 0.0 || y == 0.0) ? 0.0 : x * y; };
    std::mt19937_64 rng(5151);
    std::uniform_int_distribution<int> exponent(-1080, 1030);
    std::uniform_real_distribution<double> mantissa(-2.0, 2.0);
    auto random_double = [&]() {
        switch (rng() % 8) {
        case 0:
            return 0.0;
        case 1:
            return -0.0;
        case 2:
            return (rng() % 2 ? 1 : -1) * std::numeric_limits<double>::denorm_min() * static_cast<double>(rng() % 5);
        default:
            return std::ldexp(mantissa(rng), exponent(rng));
        }
    };
    for (int i = 0; i < 100000; ++i) {
        double a = random_double(), b = random_double(), c = random_double(), d = random_double();
        if (b < a)
            std::swap(a, b);
        if (d < c)
            std::swap(c, d);
        const I x(a, b), y(c, d);
        INFO("[" << a << ", " << b << "] and [" << c << ", " << d << "]");

        const I r = I::rounded(a);
        REQUIRE(same_double(r.lo, down(a)));
        REQUIRE(same_double(r.hi, up(a)));
        const I r4 = I::rounded(a, 4);
        REQUIRE(same_double(r4.lo, down(down(down(down(a))))));
        REQUIRE(same_double(r4.hi, up(up(up(up(a))))));

        const I sum = x + y;
        REQUIRE(same_double(sum.lo, down(a + c)));
        REQUIRE(same_double(sum.hi, up(b + d)));

        const double p[] = {product(a, c), product(a, d), product(b, c), product(b, d)};
        const I prod = x * y;
        REQUIRE(same_double(prod.lo, down(std::min({p[0], p[1], p[2], p[3]}))));
        REQUIRE(same_double(prod.hi, up(std::max({p[0], p[1], p[2], p[3]}))));

        // times_pow2: exact unless the result leaves the normal range.
        const int e = exponent(rng);
        double lo = std::ldexp(a, e), hi = std::ldexp(b, e);
        if (a != 0.0 && !std::isnormal(lo))
            lo = a > 0.0 ? std::max(down(lo), 0.0) : down(lo);
        if (b != 0.0 && !std::isnormal(hi))
            hi = b < 0.0 ? std::min(up(hi), 0.0) : up(hi);
        const I scaled = acn::interval_detail::times_pow2(x, e);
        REQUIRE(same_double(scaled.lo, lo));
        REQUIRE(same_double(scaled.hi, hi));
    }
}
