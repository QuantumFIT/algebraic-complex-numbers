#include <algorithm>
#include <array>
#include <random>
#include <unordered_map>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;
using acn::ScaleExp;

using Acn4 = Acn<4, CheckedI64>;
using Acn8 = Acn<8, CheckedI64>;
using Acn16 = Acn<16, CheckedI64>;

TEST_CASE("widen is a ring homomorphism: preserves +, *, 1", "[convert]") {
    auto a = Acn4::from_ints({1, -2, 3, 0}, 0);
    auto b = Acn4::from_ints({0, 1, -1, 2}, 0);

    auto wa = a.widen<8>();
    auto wb = b.widen<8>();

    REQUIRE((a + b).widen<8>() == (wa + wb));
    REQUIRE((a * b).widen<8>() == (wa * wb));
    REQUIRE(Acn4::one().widen<8>() == Acn8::one());
    REQUIRE(Acn4::zero().widen<8>() == Acn8::zero());
}

TEST_CASE("widen then narrow is the identity", "[convert]") {
    std::mt19937_64 rng(5);
    std::uniform_int_distribution<i64> dist(-10, 10);
    for (int trial = 0; trial < 200; ++trial) {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        auto a = Acn4::from_ints(coeffs, 0);
        auto widened = a.widen<16>();
        auto narrowed = widened.narrow<4>();
        REQUIRE(narrowed.has_value());
        REQUIRE(*narrowed == a);
    }
}

TEST_CASE("narrow fails when off-sublattice coefficients are nonzero", "[convert]") {
    // omega_8 itself (index 1 at n=8) is not in the image of R_4 -> R_8
    // (which only ever populates even indices), so it must not narrow.
    auto not_narrowable = Acn8::omega(1);
    REQUIRE_FALSE(not_narrowable.narrow<4>().has_value());
}

// M4 (#17): R_2 = Z[i] has no sqrt(2), but at N >= 4 sqrt(2) divides
// 1 + i = sqrt(2) * omega_8, so widen's canonicalize moved such a
// numerator off the sublattice (with k - 1) and narrow<2> rejected it:
// 1 + i and omega_8 did not narrow back, nor did about 40% of small Z[i]
// values.
TEST_CASE("narrow<2> inverts widen from N >= 4, where the canonical k differs", "[convert]") {
    using Acn2 = Acn<2, CheckedI64>;
    using Dyn = AcnDyn<CheckedI64>;
    volatile ScaleExp opaque_zero = 0;
    const ScaleExp k0 = opaque_zero;
    CheckedI64::clear_overflow();

    const Acn2 one_plus_i = Acn2::from_ints({1, 1}, k0);
    REQUIRE(one_plus_i.widen<4>() == Acn4::from_ints({0, 1, 0, 0}, -1));  // sqrt2 * omega_8
    REQUIRE(one_plus_i.widen<4>().narrow<2>() == one_plus_i);
    REQUIRE(one_plus_i.widen<8>().narrow<2>() == one_plus_i);
    REQUIRE(one_plus_i.widen<16>().narrow<2>() == one_plus_i);

    const Acn2 omega8 = Acn2::from_ints({1, 1}, static_cast<ScaleExp>(k0 + 1));  // (1 + i)/sqrt2
    REQUIRE(omega8.widen<4>() == Acn4::omega(1));
    REQUIRE(Acn4::omega(1).narrow<2>() == omega8);
    REQUIRE(Acn8::omega(2).narrow<2>() == omega8);
    REQUIRE(Acn4::omega(3).narrow<2>() == Acn2::from_ints({-1, 1}, 1));

    const Dyn dyn = Dyn::from_ints(2, std::array<i64, 2>{1, 1}, k0);
    REQUIRE(dyn.widen(4).narrow(2) == dyn);
    REQUIRE(Dyn::omega(8, 2).narrow(2) == Dyn::from_ints(2, std::array<i64, 2>{1, 1}, 1));

    // Not representable at M: x + y*sqrt2 with x, y nonzero, or not real.
    REQUIRE_FALSE((Acn4::one() + Acn4::omega(1)).narrow<2>().has_value());
    REQUIRE_FALSE((Acn8::one() + Acn8::omega(2)).narrow<2>().has_value());
    REQUIRE_FALSE(Acn8::omega(1).narrow<2>().has_value());
    REQUIRE_FALSE(Acn4::omega(1).narrow<1>().has_value());
    REQUIRE_FALSE(Acn4::imag().narrow<1>().has_value());
    REQUIRE_FALSE(Dyn::omega(4, 1).narrow(1).has_value());
    REQUIRE_FALSE((Dyn::one(4) + Dyn::omega(4, 1)).narrow(2).has_value());
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// The new path computes the M = 2 coefficients a - b and a + b only for a
// value in widen's image: a value outside it never flags overflow, and one
// inside flags it exactly when those coefficients do not fit.
TEST_CASE("narrow<2> from N >= 4 flags overflow only when the result does not fit", "[convert][overflow]") {
    using Acn2 = Acn<2, CheckedI64>;
    volatile i64 opaque_p = i64(1) << 62;
    const i64 p = opaque_p;
    CheckedI64::clear_overflow();

    // Off the image. Multiplying by sqrt2 to test it would form p + (p + 1).
    REQUIRE_FALSE(Acn4::from_ints({p + 1, p, 0, p + 1}, 0).narrow<2>().has_value());
    REQUIRE_FALSE(AcnDyn<CheckedI64>::from_ints(4, std::array<i64, 4>{p + 1, p, 0, p + 1}, 0).narrow(2).has_value());
    REQUIRE_FALSE(CheckedI64::overflow_seen());

    // In the image: (0, a, 0, b) = v / sqrt2 for v = (a - b) + (a + b) i.
    const i64 a = p / 2 + 1, b = p / 2;
    const Acn4 fits = Acn4::from_ints({0, a, 0, b}, 0);
    const auto narrowed = fits.narrow<2>();
    REQUIRE(narrowed == Acn2::from_ints({1, a + b}, 1));
    REQUIRE(narrowed->widen<4>() == fits);
    REQUIRE_FALSE(CheckedI64::overflow_seen());

    // In the image, but a + b = 2^63 + 1 does not fit.
    (void)Acn4::from_ints({0, p, 0, p + 1}, 0).narrow<2>();
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

namespace {

// Calls visit(c) for every c in [-bound, bound]^size.
template <class Visit>
void for_each_coeffs(std::size_t size, i64 bound, Visit&& visit) {
    std::vector<i64> c(size, -bound);
    for (;;) {
        visit(static_cast<const std::vector<i64>&>(c));
        std::size_t j = 0;
        while (j < size && c[j] == bound)
            c[j++] = -bound;
        if (j == size)
            return;
        ++c[j];
    }
}

template <std::size_t N>
Acn<N, CheckedI64> acn_from(const std::vector<i64>& c, ScaleExp k) {
    std::array<i64, N> coeffs{};
    std::copy_n(c.begin(), N, coeffs.begin());
    return Acn<N, CheckedI64>::from_ints(coeffs, k);
}

template <std::size_t N>
bool same_value(const std::optional<AcnDyn<CheckedI64>>& d, const Acn<N, CheckedI64>& s) {
    if (!d || d->precision() != N || d->scale_exp() != s.scale_exp())
        return false;
    for (std::size_t j = 0; j < N; ++j)
        if (!(d->coeffs()[j] == s.coeffs()[j]))
            return false;
    return true;
}

// widen<N> and narrow<M> are inverse bijections between the values at M
// and widen's image at N, for Acn and AcnDyn alike:
// - narrow<M>(widen<N>(x)) == x for every x at M with coefficients in
//   [-2, 2] (M <= 2) or [-1, 1] (M >= 4) and k in [-3, 3];
// - for every y at N with coefficients in [-1, 1] and k in [-2, 2]
//   (N <= 8; for N = 16 a sample of those widen<N>(x), half of them with
//   one coefficient moved by 1): if narrow<M> succeeds, widen<N> takes the
//   result back to y, so narrow accepts nothing outside the image, and if
//   y is one of the widen<N>(x), narrow<M> returns that x. For N <= 8 that
//   covers widen's whole image in y's range: a preimage has the same
//   coefficients and k, or, from N >= 4 to M = 2, coefficients a - b and
//   a + b and k + 1.
template <std::size_t M, std::size_t N>
void check_narrow_inverts_widen() {
    using Small = Acn<M, CheckedI64>;
    using Large = Acn<N, CheckedI64>;
    using Dyn = AcnDyn<CheckedI64>;
    constexpr acn::u32 m = static_cast<acn::u32>(M), n = static_cast<acn::u32>(N);
    INFO("M = " << M << ", N = " << N);
    std::unordered_map<Large, Small, std::hash<Large>> preimage;
    std::size_t failures = 0;
    for_each_coeffs(M, M <= 2 ? 2 : 1, [&](const std::vector<i64>& c) {
        for (ScaleExp k = -3; k <= 3; ++k) {
            const Small x = acn_from<M>(c, k);
            const Large y = x.template widen<N>();
            preimage.emplace(y, x);
            if (!(y.template narrow<M>() == x) || !same_value(Dyn::from_ints(m, c, k).widen(n).narrow(m), x))
                ++failures;
        }
    });
    REQUIRE(failures == 0);

    std::size_t accepted = 0;
    auto check = [&](const std::vector<i64>& c, ScaleExp k) {
        const Large y = acn_from<N>(c, k);
        const auto narrowed = y.template narrow<M>();
        const auto narrowed_dyn = Dyn::from_ints(n, c, k).narrow(m);
        if (narrowed ? !same_value(narrowed_dyn, *narrowed) || !(narrowed->template widen<N>() == y)
                     : narrowed_dyn.has_value())
            ++failures;
        const auto it = preimage.find(y);
        if (it != preimage.end() && !(narrowed == it->second))
            ++failures;
        accepted += narrowed.has_value();
    };
    if constexpr (N <= 8) {
        for_each_coeffs(N, 1, [&](const std::vector<i64>& c) {
            for (ScaleExp k = -2; k <= 2; ++k)
                check(c, k);
        });
    } else {
        std::vector<Large> images;
        for (const auto& entry : preimage)
            images.push_back(entry.first);
        std::mt19937_64 rng(17 * N + M);
        std::uniform_int_distribution<std::size_t> pick(0, images.size() - 1), index(0, N - 1);
        std::uniform_int_distribution<int> move(-1, 1);
        std::vector<i64> c(N);
        for (int trial = 0; trial < 4000; ++trial) {
            const Large& y = images[pick(rng)];
            for (std::size_t j = 0; j < N; ++j)
                c[j] = y.coeffs()[j].value();
            c[index(rng)] += move(rng);
            check(c, y.scale_exp());
        }
    }
    REQUIRE(failures == 0);
    REQUIRE(accepted > 0);
}

}  // namespace

TEST_CASE("narrow is exactly the inverse of widen for every precision pair", "[convert][dynamic]") {
    CheckedI64::clear_overflow();
    check_narrow_inverts_widen<1, 1>();
    check_narrow_inverts_widen<1, 2>();
    check_narrow_inverts_widen<2, 2>();
    check_narrow_inverts_widen<1, 4>();
    check_narrow_inverts_widen<2, 4>();
    check_narrow_inverts_widen<4, 4>();
    check_narrow_inverts_widen<1, 8>();
    check_narrow_inverts_widen<2, 8>();
    check_narrow_inverts_widen<4, 8>();
    check_narrow_inverts_widen<8, 8>();
    check_narrow_inverts_widen<1, 16>();
    check_narrow_inverts_widen<2, 16>();
    check_narrow_inverts_widen<4, 16>();
    check_narrow_inverts_widen<8, 16>();
    // (16, 16) on a sample: the helper's sweep over every coefficient
    // vector in [-1, 1]^16 would take 3^16 of them. At the same precision
    // widen and narrow are the identity.
    {
        std::mt19937_64 rng(1616);
        std::uniform_int_distribution<i64> coeff(-3, 3);
        std::uniform_int_distribution<ScaleExp> scale(-3, 3);
        std::vector<i64> c(16);
        std::size_t failures = 0;
        for (int trial = 0; trial < 2000; ++trial) {
            for (i64& cj : c)
                cj = coeff(rng);
            const ScaleExp k = scale(rng);
            const Acn16 x = acn_from<16>(c, k);
            const auto dyn = AcnDyn<CheckedI64>::from_ints(16, c, k);
            if (!(x.widen<16>() == x) || !(x.narrow<16>() == x) || !same_value(dyn.narrow(16), x) ||
                !same_value(std::optional{dyn.widen(16)}, x))
                ++failures;
        }
        REQUIRE(failures == 0);
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("AcnDyn widen/narrow agree with Acn<N>", "[convert][dynamic]") {
    std::mt19937_64 rng(6);
    std::uniform_int_distribution<i64> dist(-10, 10);
    for (int trial = 0; trial < 100; ++trial) {
        std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
        auto static_a = Acn4::from_ints(coeffs, 0);
        auto dyn_a = AcnDyn<CheckedI64>::from_ints(4, coeffs, 0);

        auto static_widened = static_a.widen<16>();
        auto dyn_widened = dyn_a.widen(16);
        REQUIRE(static_widened.scale_exp() == dyn_widened.scale_exp());
        for (std::size_t j = 0; j < 16; ++j)
            REQUIRE(static_widened.coeffs()[j].value() == dyn_widened.coeffs()[j].value());

        auto dyn_narrowed = dyn_widened.narrow(4);
        REQUIRE(dyn_narrowed.has_value());
        REQUIRE(*dyn_narrowed == dyn_a);
    }
}

TEST_CASE("is_rational and is_unit", "[convert]") {
    REQUIRE(Acn4::zero().is_rational());
    REQUIRE(Acn4::one().is_rational());
    REQUIRE((Acn4::one() + Acn4::one()).is_rational());  // 2, canonical k=-2
    REQUIRE_FALSE(Acn4::sqrt2().is_rational());
    REQUIRE_FALSE(Acn4::inv_sqrt2().is_rational());
    REQUIRE_FALSE(Acn4::imag().is_rational());  // rational reals only, i is not real

    REQUIRE(Acn4::one().is_unit());
    REQUIRE((-Acn4::one()).is_unit());
    REQUIRE(Acn4::imag().is_unit());
    REQUIRE(Acn4::sqrt2().is_unit());
    REQUIRE(Acn4::inv_sqrt2().is_unit());
    REQUIRE(Acn4::omega(3).is_unit());
    // 2 == sqrt(2)^2 *is* a unit here: allowing negative k adjoins 1/sqrt(2)
    // (DESIGN.md §4.2), so 1/2 = (1/sqrt(2))^2 is representable too.
    REQUIRE((Acn4::one() + Acn4::one()).is_unit());
    // 3 is a genuine non-unit: its canonical form stays c=(3,0,0,0), k=0.
    auto three = Acn4::one() + Acn4::one() + Acn4::one();
    REQUIRE(three.scale_exp() == 0);
    REQUIRE_FALSE(three.is_unit());
    REQUIRE_FALSE(Acn4::zero().is_unit());
    // 1+i *is* a unit (== sqrt(2)*omega, canonicalizes to a single
    // coefficient) so it's not a counterexample; 2+i has norm 5, not a
    // unit, and stays genuinely two-coefficient after canonicalizing.
    REQUIRE((Acn4::one() + Acn4::imag()).is_unit());
    auto two_plus_i = Acn4::one() + Acn4::one() + Acn4::imag();
    REQUIRE_FALSE(two_plus_i.is_unit());
}
