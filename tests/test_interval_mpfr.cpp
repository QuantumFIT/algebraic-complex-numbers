// C2 (#7), H6 (#13): to_interval() must enclose the exact value, and
// (M7, #20) be tight, and to_complex() close to it, wherever the terms are
// of moderate size, however wide the coefficients or large |k|. A
// randomized check against an MPFR reference (only built when MPFR is
// found).
//
// With w = e^(i*pi/n), pairing conjugate roots writes both components of
// (sum_j c_j w^j) over the Q-basis cos(pi*m/n), 0 <= m < n/2, of the real
// subfield (sin(pi*j/n) = cos(pi*(n/2 - j)/n)):
//   Re = sum_m a_m cos(pi*m/n),  a_0 = c_0,     a_m = c_m - c_(n-m)
//   Im = sum_m b_m cos(pi*m/n),  b_0 = c_(n/2), b_m = c_(n/2-m) + c_(n/2+m)
// So a component is exactly zero iff its integer coefficients all are,
// and is otherwise evaluated to kPrecision bits; scaled by 1/sqrt2^k.

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include <gmp.h>
#include <mpfr.h>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;
using acn::Interval;

namespace {

constexpr mpfr_prec_t kPrecision = 2048;

class Mpfr {
public:
    Mpfr() { mpfr_init2(value_, kPrecision); }
    Mpfr(const Mpfr&) = delete;
    Mpfr& operator=(const Mpfr&) = delete;
    ~Mpfr() { mpfr_clear(value_); }
    mpfr_ptr get() { return value_; }
    mpfr_srcptr get() const { return value_; }

private:
    mpfr_t value_;
};

// An Mpfr holding a double exactly.
class ExactMpfr : public Mpfr {
public:
    explicit ExactMpfr(double v) { mpfr_set_d(get(), v, MPFR_RNDN); }
};

class Mpz {
public:
    Mpz() { mpz_init(value_); }
    Mpz(const Mpz& other) { mpz_init_set(value_, other.value_); }
    Mpz& operator=(const Mpz&) = delete;
    ~Mpz() { mpz_clear(value_); }
    mpz_ptr get() { return value_; }
    mpz_srcptr get() const { return value_; }

private:
    mpz_t value_;
};

// cos(pi*m/n) for 0 <= m < n/2, computed once per n.
const std::vector<Mpfr>& cos_basis(std::size_t n) {
    static std::vector<std::vector<Mpfr>> cache(64);
    std::vector<Mpfr>& basis = cache[static_cast<std::size_t>(std::countr_zero(n))];
    if (basis.empty() && n >= 2) {
        basis = std::vector<Mpfr>(n / 2);
        Mpfr pi;
        mpfr_const_pi(pi.get(), MPFR_RNDN);
        for (std::size_t m = 0; m < n / 2; ++m) {
            Mpfr angle;
            mpfr_mul_ui(angle.get(), pi.get(), static_cast<unsigned long>(m), MPFR_RNDN);
            mpfr_div_ui(angle.get(), angle.get(), static_cast<unsigned long>(n), MPFR_RNDN);
            mpfr_cos(basis[m].get(), angle.get(), MPFR_RNDN);
        }
    }
    return basis;
}

template <class Int>
Mpz to_mpz(const Int& value) {
    Mpz result;
    if constexpr (std::is_same_v<Int, CheckedI64>)
        mpz_set_si(result.get(), static_cast<long>(value.value()));
    else
        mpz_set_str(result.get(), value.to_string().c_str(), 10);
    return result;
}

// A component sum_m coeff[m] cos(pi*m/n) / sqrt2^k: exactly zero, or a
// kPrecision-bit approximation.
struct Component {
    bool zero = true;
    Mpfr value;
};

void divide_by_sqrt2_power(mpfr_ptr x, long long k) {
    // 1/sqrt2^k = 2^-(k >> 1) / sqrt2^(k & 1)
    mpfr_mul_2si(x, x, static_cast<long>(-(k >> 1)), MPFR_RNDN);
    if ((k & 1) != 0) {
        Mpfr root;
        mpfr_set_ui(root.get(), 2, MPFR_RNDN);
        mpfr_sqrt(root.get(), root.get(), MPFR_RNDN);
        mpfr_div(x, x, root.get(), MPFR_RNDN);
    }
}

void evaluate(Component& out, const std::vector<Mpz>& coeff, std::size_t n, long long k) {
    out.zero = true;
    for (const Mpz& c : coeff)
        if (mpz_sgn(c.get()) != 0)
            out.zero = false;
    mpfr_set_zero(out.value.get(), 1);
    if (out.zero)
        return;
    const std::vector<Mpfr>& basis = cos_basis(n);
    Mpfr term;
    for (std::size_t m = 0; m < coeff.size(); ++m) {
        if (mpz_sgn(coeff[m].get()) == 0)
            continue;
        if (n == 1)
            mpfr_set_z(term.get(), coeff[m].get(), MPFR_RNDN);  // cos(0)
        else
            mpfr_mul_z(term.get(), basis[m].get(), coeff[m].get(), MPFR_RNDN);
        mpfr_add(out.value.get(), out.value.get(), term.get(), MPFR_RNDN);
    }
    divide_by_sqrt2_power(out.value.get(), k);
}

bool encloses(const Interval<double>& iv, const Component& exact) {
    if (std::isnan(iv.lo) || std::isnan(iv.hi) || iv.hi < iv.lo)
        return false;
    if (exact.zero)
        return iv.contains(0.0);
    return mpfr_cmp_d(exact.value.get(), iv.lo) >= 0 && mpfr_cmp_d(exact.value.get(), iv.hi) <= 0;
}

// Where the terms are of moderate size, size = sum_j |c_j| / sqrt2^k, the
// interval is at most 2^-36 * size wide and to_complex's component is
// within as much of the exact value: the error is a few ulps per term, so
// cancellation between terms is allowed for. The value 0 (size 0) has the
// interval [0, 0] and the component 0 exactly.
bool tight(const Interval<double>& iv, double approx, const Component& exact, const Mpfr& size) {
    if (mpfr_zero_p(size.get()))
        return iv.lo == 0.0 && iv.hi == 0.0 && approx == 0.0;
    if (mpfr_get_exp(size.get()) < -900 || mpfr_get_exp(size.get()) > 900)
        return true;
    const double tolerance = std::ldexp(mpfr_get_d(size.get(), MPFR_RNDN), -36);
    const double value = mpfr_get_d(exact.value.get(), MPFR_RNDN);
    return iv.hi - iv.lo <= tolerance && std::isfinite(approx) && std::abs(approx - value) <= tolerance;
}

std::string describe(std::span<const std::string> coeffs, long long k) {
    std::string text = "(";
    for (std::size_t j = 0; j < coeffs.size(); ++j)
        text += (j ? ", " : "") + coeffs[j];
    return text + ")/sqrt2^" + std::to_string(k);
}

// Checks to_interval(x) and x.to_complex() against the reference value of
// x's own (c, k).
template <class AcnT>
void check_against_mpfr(const AcnT& x) {
    auto c = x.coeffs();
    const std::size_t n = c.size();
    const long long k = x.scale_exp();
    std::vector<Mpz> c_mpz;
    std::vector<std::string> text;
    for (const auto& v : c) {
        c_mpz.push_back(to_mpz(v));
        text.push_back(v.to_string());
    }
    std::vector<Mpz> a(n == 1 ? 1 : n / 2);
    std::vector<Mpz> b(n == 1 ? 1 : n / 2);
    if (n == 1) {
        mpz_set(a[0].get(), c_mpz[0].get());  // Im = 0: b stays 0
    } else {
        mpz_set(a[0].get(), c_mpz[0].get());
        mpz_set(b[0].get(), c_mpz[n / 2].get());
        for (std::size_t m = 1; m < n / 2; ++m) {
            mpz_sub(a[m].get(), c_mpz[m].get(), c_mpz[n - m].get());
            mpz_add(b[m].get(), c_mpz[n / 2 - m].get(), c_mpz[n / 2 + m].get());
        }
    }
    Component re;
    Component im;
    evaluate(re, a, n, k);
    evaluate(im, b, n, k);
    Mpz abs_sum;
    for (const Mpz& v : c_mpz)
        if (mpz_sgn(v.get()) < 0)
            mpz_sub(abs_sum.get(), abs_sum.get(), v.get());
        else
            mpz_add(abs_sum.get(), abs_sum.get(), v.get());
    Mpfr size;
    mpfr_set_z(size.get(), abs_sum.get(), MPFR_RNDN);
    divide_by_sqrt2_power(size.get(), k);

    const acn::ComplexInterval iv = acn::to_interval(x);
    const std::complex<double> approx = x.to_complex();
    INFO("value " << describe(text, k) << "  re=[" << iv.re.lo << ", " << iv.re.hi << "] im=[" << iv.im.lo << ", "
                  << iv.im.hi << "]  to_complex=" << approx);
    REQUIRE(encloses(iv.re, re));
    REQUIRE(encloses(iv.im, im));
    REQUIRE(tight(iv.re, approx.real(), re, size));
    REQUIRE(tight(iv.im, approx.imag(), im, size));
}

std::mt19937_64& rng() {
    static std::mt19937_64 generator(20261201);
    return generator;
}

i64 uniform(i64 lo, i64 hi) { return std::uniform_int_distribution<i64>(lo, hi)(rng()); }

// Coefficients dense, sparse or one to three terms; then possibly made
// purely imaginary (a = 0) or real (b = 0), so that a zero component must
// be enclosed.
template <class Int, class Draw>
std::vector<Int> random_coeffs(std::size_t n, Draw draw) {
    std::vector<Int> c(n, Int(0));
    const i64 density = uniform(0, 2);
    if (density == 2) {
        for (i64 terms = uniform(1, 3); terms > 0; --terms)
            c[static_cast<std::size_t>(uniform(0, static_cast<i64>(n) - 1))] = draw();
    } else {
        for (std::size_t j = 0; j < n; ++j)
            if (density == 0 || uniform(0, 2) == 0)
                c[j] = draw();
    }
    const i64 symmetry = n >= 2 ? uniform(0, 2) : 0;
    if (symmetry == 1) {  // purely imaginary: c_0 = 0, c_(n-j) = c_j
        c[0] = Int(0);
        for (std::size_t j = 1; j < n / 2; ++j)
            c[n - j] = c[j];
    } else if (symmetry == 2) {  // real: c_(n/2) = 0, c_(n-j) = -c_j
        c[n / 2] = Int(0);
        for (std::size_t j = 1; j < n / 2; ++j)
            c[n - j] = -c[j];
    }
    return c;
}

i64 random_k() { return uniform(0, 3) == 0 ? uniform(-2100, 2100) : uniform(-60, 60); }

template <std::size_t N>
void fuzz_checked(int trials) {
    check_against_mpfr(Acn<N, CheckedI64>::zero());
    for (int t = 0; t < trials; ++t) {
        const i64 bound = uniform(0, 1) ? 1000 : (i64(1) << 61);
        auto c = random_coeffs<i64>(N, [&] { return uniform(-bound, bound); });
        std::array<i64, N> coeffs{};
        for (std::size_t j = 0; j < N; ++j)
            coeffs[j] = c[j];
        check_against_mpfr(Acn<N, CheckedI64>::from_ints(coeffs, static_cast<acn::ScaleExp>(random_k())));
    }
}

}  // namespace

namespace {

// One component of a root against its value v = cos or sin of pi*j/n:
// [lo, hi] contains v, is not a point unless v is 0 or +-1, and (for the
// entries libm computes) covers every value within the documented error
// bound of the estimate, (2 + 1.52)*2^-53 relatively (approx.hpp), so the
// margin does not rely on this libm being more accurate than assumed.
void check_root_component(const acn::detail::RootComponent& r, mpfr_srcptr v, bool libm) {
    REQUIRE(r.lo <= r.estimate);
    REQUIRE(r.estimate <= r.hi);
    REQUIRE(mpfr_cmp_d(v, r.lo) >= 0);
    REQUIRE(mpfr_cmp_d(v, r.hi) <= 0);
    const bool point = mpfr_zero_p(v) || mpfr_cmp_si(v, 1) == 0 || mpfr_cmp_si(v, -1) == 0;
    REQUIRE((r.lo < r.hi) == !point);
    if (!libm)
        return;
    Mpfr bound, edge;
    mpfr_set_d(bound.get(), std::fabs(r.estimate), MPFR_RNDN);
    mpfr_mul_d(bound.get(), bound.get(), 3.52, MPFR_RNDU);
    mpfr_mul_2si(bound.get(), bound.get(), -53, MPFR_RNDU);
    mpfr_sub(edge.get(), ExactMpfr(r.estimate).get(), bound.get(), MPFR_RNDD);
    REQUIRE(mpfr_cmp_d(edge.get(), r.lo) >= 0);
    mpfr_add(edge.get(), ExactMpfr(r.estimate).get(), bound.get(), MPFR_RNDU);
    REQUIRE(mpfr_cmp_d(edge.get(), r.hi) <= 0);
}

void check_root(const acn::detail::RootEntry& root, std::size_t j, std::size_t n) {
    INFO("n = " << n << ", j = " << j);
    Mpfr angle, c, s;
    // Multiples of pi/4 are exact (0, +-1) or the rounded sqrt2/2; MPFR's
    // cos(pi/2) is not exactly 0, so their values are set here.
    const bool libm = (4 * j) % n != 0;
    if (libm) {
        mpfr_const_pi(angle.get(), MPFR_RNDN);
        mpfr_mul_ui(angle.get(), angle.get(), static_cast<unsigned long>(j), MPFR_RNDN);
        mpfr_div_ui(angle.get(), angle.get(), static_cast<unsigned long>(n), MPFR_RNDN);
        mpfr_sin_cos(s.get(), c.get(), angle.get(), MPFR_RNDN);
    } else {
        Mpfr half_sqrt2;
        mpfr_sqrt_ui(half_sqrt2.get(), 2, MPFR_RNDN);
        mpfr_div_2ui(half_sqrt2.get(), half_sqrt2.get(), 1, MPFR_RNDN);
        switch (4 * j / n) {  // the angle is (4j/n) * pi/4 < pi
        case 0:
            mpfr_set_ui(c.get(), 1, MPFR_RNDN);
            mpfr_set_ui(s.get(), 0, MPFR_RNDN);
            break;
        case 1:
            mpfr_set(c.get(), half_sqrt2.get(), MPFR_RNDN);
            mpfr_set(s.get(), half_sqrt2.get(), MPFR_RNDN);
            break;
        case 2:
            mpfr_set_ui(c.get(), 0, MPFR_RNDN);
            mpfr_set_ui(s.get(), 1, MPFR_RNDN);
            break;
        default:
            mpfr_neg(c.get(), half_sqrt2.get(), MPFR_RNDN);
            mpfr_set(s.get(), half_sqrt2.get(), MPFR_RNDN);
            break;
        }
    }
    check_root_component(root.cos, c.get(), libm);
    check_root_component(root.sin, s.get(), libm);
}

}  // namespace

// Review of #7: the soundness margins of the roots (kRootUlpMargin and the
// pi/4 widening) are redundant with the widening of every sum and product
// in to_interval, so the value-level tests above pass without them. Every
// table entry up to n = 2^12, and roots of larger tabled and computed
// precisions, against MPFR.
TEST_CASE("every root encloses cos and sin of pi*j/n with the documented margin", "[interval][mpfr]") {
    for (std::size_t n = 1; n <= (std::size_t{1} << 12); n *= 2) {
        const acn::detail::RootEntry* table = acn::detail::root_table(n);
        for (std::size_t j = 0; j < n; ++j)
            check_root(table[j], j, n);
    }
    std::mt19937_64 rng(77);
    for (const std::size_t n : {std::size_t{1} << 16, std::size_t{1} << 17, std::size_t{1} << 30}) {
        for (int t = 0; t < 2000; ++t) {
            const std::size_t j = static_cast<std::size_t>(rng() % n);
            check_root(acn::detail::computed_root(j, n), j, n);
        }
        for (const std::size_t j : {std::size_t{1}, n / 4 - 1, n / 4, n / 4 + 1, n / 2 - 1, n / 2, n - 1})
            check_root(acn::detail::computed_root(j, n), j, n);
    }
}

TEST_CASE("to_interval encloses the MPFR value of random Acn<N, CheckedI64>", "[interval][mpfr]") {
    fuzz_checked<1>(100);
    fuzz_checked<2>(200);
    fuzz_checked<4>(600);
    fuzz_checked<8>(300);
    fuzz_checked<16>(300);
    fuzz_checked<32>(150);
}

TEST_CASE("to_interval encloses the MPFR value of random AcnDyn<CheckedI64>", "[interval][mpfr][dynamic]") {
    for (acn::u32 n : {64u, 128u, 256u}) {
        check_against_mpfr(AcnDyn<CheckedI64>::zero(n));
        for (int t = 0; t < 60; ++t) {
            const i64 bound = uniform(0, 1) ? 1000 : (i64(1) << 61);
            auto c = random_coeffs<i64>(n, [&] { return uniform(-bound, bound); });
            check_against_mpfr(AcnDyn<CheckedI64>::from_ints(n, std::span<const i64>(c), static_cast<acn::ScaleExp>(random_k())));
        }
    }
}

#if defined(ACN_WITH_GMP)

using acn::BigInt;

namespace {

// Up to ~1340-bit coefficients, so some exceed DBL_MAX.
BigInt random_big() {
    return BigInt(uniform(-(i64(1) << 40), i64(1) << 40)).shift_left(static_cast<int>(uniform(0, 1300))) +
           BigInt(uniform(-1000, 1000));
}

// Scales around where sqrt2^-k leaves the double range, and beyond.
i64 random_big_k() {
    switch (uniform(0, 3)) {
    case 0:
        return uniform(2140, 2160);
    case 1:
        return uniform(2160, 2400);
    case 2:
        return uniform(-2200, -2000);
    default:
        return uniform(-3000, 3000);
    }
}

template <std::size_t N>
void fuzz_big(int trials) {
    for (int t = 0; t < trials; ++t) {
        auto c = random_coeffs<BigInt>(N, random_big);
        check_against_mpfr(Acn<N, BigInt>::from_coeffs(std::span<const BigInt>(c), static_cast<acn::ScaleExp>(random_big_k())));
    }
}

}  // namespace

TEST_CASE("to_interval encloses the MPFR value of random Acn<N, BigInt> with huge coefficients and k",
          "[interval][mpfr][bigint]") {
    fuzz_big<2>(100);
    fuzz_big<4>(300);
    fuzz_big<8>(100);
    fuzz_big<16>(60);
    for (int t = 0; t < 30; ++t) {
        auto c = random_coeffs<BigInt>(32, random_big);
        check_against_mpfr(AcnDyn<BigInt>::from_coeffs(32, std::span<const BigInt>(c), static_cast<acn::ScaleExp>(random_big_k())));
    }
}

#endif
