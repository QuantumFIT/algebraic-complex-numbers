// Differential test between the real library and tests/reference's
// independent oracle (PLAN.md §9.5). See reference.hpp for why this is a
// meaningfully different check than the numeric (long double / interval)
// cross-checks used elsewhere: those catch a wrong *value*; this catches
// the specific failure mode PLAN.md calls out (ring.hpp/canonical.hpp
// having a shared bug that "independent" test code accidentally
// reproduces) by using genuinely separately-written arithmetic.

#include <array>
#include <random>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"
#include "reference.hpp"

using acn::Acn;
using acn::BigInt;
using acn::CheckedI64;
using acn::i64;
using acn::reference::canonicalize_ref;
using acn::reference::ref_mul_by_sqrt2;
using acn::reference::ref_add;
using acn::reference::ref_conj;
using acn::reference::ref_mul;
using acn::reference::ref_neg;
using acn::reference::ref_sub;
using acn::reference::RefValue;

using Acn4 = Acn<4, CheckedI64>;

namespace {

BigInt to_big(const CheckedI64& c) { return BigInt(c.value()); }
BigInt to_big(const BigInt& c) { return c; }

// A library value as a RefValue.
template <class Value>
RefValue as_ref(const Value& value) {
    RefValue result;
    for (const auto& c : value.coeffs())
        result.coeffs.push_back(to_big(c));
    result.k = value.scale_exp();
    return result;
}

// The library value is the oracle's raw result (compared as values, with
// no canonical form involved) and is in the oracle's canonical form
// (computed independently of canonical.hpp).
template <class Value>
void expect_matches(const RefValue& ref, const Value& value) {
    const RefValue lib = as_ref(value);
    REQUIRE(acn::reference::ref_same_value(ref, lib));
    auto [canon_coeffs, canon_k] = canonicalize_ref(ref);
    REQUIRE(canon_k == lib.k);
    REQUIRE(canon_coeffs == lib.coeffs);
}

Acn4 random_acn(std::mt19937_64& rng, i64 bound = 5) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
    return Acn4::from_ints(coeffs, 0);
}

}  // namespace

TEST_CASE("reference oracle agrees with Acn<4,CheckedI64> on individual operations", "[reference]") {
    std::mt19937_64 rng(501);
    for (int trial = 0; trial < 200; ++trial) {
        auto ints_a = random_acn(rng);
        auto ints_b = random_acn(rng);
        std::array<i64, 4> a_raw{ints_a.coeffs()[0].value(), ints_a.coeffs()[1].value(),
                                  ints_a.coeffs()[2].value(), ints_a.coeffs()[3].value()};
        std::array<i64, 4> b_raw{ints_b.coeffs()[0].value(), ints_b.coeffs()[1].value(),
                                  ints_b.coeffs()[2].value(), ints_b.coeffs()[3].value()};
        // Rebuild both operands from the *same* raw ints at k=0 (not the
        // already-canonicalized Acn4 above) so the oracle and the real
        // value start from an identical, uncanonicalized representation.
        RefValue ref_a = RefValue::from_ints(4, a_raw, 0);
        RefValue ref_b = RefValue::from_ints(4, b_raw, 0);
        Acn4 a = Acn4::from_ints(a_raw, 0);
        Acn4 b = Acn4::from_ints(b_raw, 0);

        expect_matches(ref_add(ref_a, ref_b), a + b);
        expect_matches(ref_sub(ref_a, ref_b), a - b);
        expect_matches(ref_mul(ref_a, ref_b), a * b);
        expect_matches(ref_neg(ref_a), -a);
        expect_matches(ref_conj(ref_a), a.conj());
    }
}

TEST_CASE("reference oracle agrees with Acn<4,CheckedI64> across a chained random sequence", "[reference]") {
    std::mt19937_64 rng(502);
    auto start = random_acn(rng, 4);
    std::array<i64, 4> start_raw{start.coeffs()[0].value(), start.coeffs()[1].value(), start.coeffs()[2].value(),
                                  start.coeffs()[3].value()};

    Acn4 acc = Acn4::from_ints(start_raw, 0);
    RefValue ref_acc = RefValue::from_ints(4, start_raw, 0);

    std::uniform_int_distribution<int> op_dist(0, 4);
    for (int step = 0; step < 40; ++step) {
        int op = op_dist(rng);
        switch (op) {
            case 0: {  // add a small random term (keeps magnitude linear, not squared)
                auto term = random_acn(rng, 3);
                std::array<i64, 4> term_raw{term.coeffs()[0].value(), term.coeffs()[1].value(),
                                             term.coeffs()[2].value(), term.coeffs()[3].value()};
                acc = acc + Acn4::from_ints(term_raw, 0);
                ref_acc = ref_add(ref_acc, RefValue::from_ints(4, term_raw, 0));
                break;
            }
            case 1: {
                auto term = random_acn(rng, 3);
                std::array<i64, 4> term_raw{term.coeffs()[0].value(), term.coeffs()[1].value(),
                                             term.coeffs()[2].value(), term.coeffs()[3].value()};
                acc = acc - Acn4::from_ints(term_raw, 0);
                ref_acc = ref_sub(ref_acc, RefValue::from_ints(4, term_raw, 0));
                break;
            }
            case 2: {
                acc = -acc;
                ref_acc = ref_neg(ref_acc);
                break;
            }
            case 3: {
                acc = acc.conj();
                ref_acc = ref_conj(ref_acc);
                break;
            }
            case 4:
            default: {
                // Small fixed unit-ish multiplier to bound growth across
                // the 40-step chain (this is the only magnitude-squaring
                // op in the mix).
                std::array<i64, 4> unit_raw{1, 1, 0, 0};
                auto unit = Acn4::from_ints(unit_raw, 0);
                acc = acc * unit;
                ref_acc = ref_mul(ref_acc, RefValue::from_ints(4, unit_raw, 0));
                break;
            }
        }
        expect_matches(ref_acc, acc);
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

TEST_CASE("reference oracle catches rescaling correctly (DESIGN.md's sqrt2 worked example)", "[reference]") {
    // sqrt(2) = omega^(n/4) - omega^(3n/4), built here the same raw,
    // uncanonicalized way Acn4::sqrt2() does internally (c[1]=1, c[3]=-1,
    // k=0) -- exactly the computation whose sign convention the prototype
    // got wrong (DESIGN.md §2.2/§4.2). Canonicalizing the oracle's version
    // independently must land on the same (c=(1,0,0,0), k=-1) the real
    // type produces.
    RefValue ref_sqrt2 = ref_sub(RefValue::monomial(4, 1), RefValue::monomial(4, 3));
    expect_matches(ref_sqrt2, Acn4::sqrt2());

    RefValue ref_two = ref_add(RefValue::monomial(4, 0), RefValue::monomial(4, 0));  // omega^0 + omega^0 = 2
    expect_matches(ref_two, Acn4::one() + Acn4::one());
}

namespace {

// Random raw (c, k): small coefficients, k in [-5, 5], some zero values.
struct RawInput {
    std::vector<i64> c;
    acn::ScaleExp k;
};

RawInput random_raw(std::mt19937_64& rng, std::size_t n) {
    std::uniform_int_distribution<i64> dist(-6, 6);
    std::uniform_int_distribution<int> k_dist(-5, 5);
    RawInput raw{std::vector<i64>(n), static_cast<acn::ScaleExp>(k_dist(rng))};
    if (rng() % 8 != 0)
        for (auto& v : raw.c)
            v = dist(rng);
    return raw;
}

// The oracle's sqrt(2)^s * a, for any s, built from ref_mul_by_sqrt2 only:
// multiply by sqrt(2)^s with s >= 0, or keep the numerator and raise k.
RefValue ref_scale(const RefValue& a, int s) {
    RefValue result = a;
    if (s < 0) {
        result.k = static_cast<acn::ScaleExp>(result.k - s);
        return result;
    }
    for (int i = 0; i < s; ++i)
        result = ref_mul_by_sqrt2(result);
    return result;
}

template <class Value, class Make>
void check_operations(std::uint64_t seed, std::size_t n, Make make) {
    std::mt19937_64 rng(seed);
    for (int trial = 0; trial < 300; ++trial) {
        const RawInput ra = random_raw(rng, n), rb = random_raw(rng, n), rd = random_raw(rng, n);
        const RefValue ref_a = RefValue::from_ints(n, ra.c, ra.k);
        const RefValue ref_b = RefValue::from_ints(n, rb.c, rb.k);
        const RefValue ref_d = RefValue::from_ints(n, rd.c, rd.k);
        const Value a = make(ra), b = make(rb), d = make(rd);
        INFO("trial " << trial << ": a = " << a << ", b = " << b);

        expect_matches(ref_a, a);  // the library's own canonicalize, via from_ints
        expect_matches(ref_add(ref_a, ref_b), a + b);
        expect_matches(ref_sub(ref_a, ref_b), a - b);
        expect_matches(ref_mul(ref_a, ref_b), a * b);
        expect_matches(ref_neg(ref_a), -a);
        expect_matches(ref_conj(ref_a), a.conj());
        expect_matches(ref_mul(ref_a, ref_conj(ref_a)), a.norm2());
        const long long j = static_cast<long long>(rng() % (4 * n));
        expect_matches(ref_mul(ref_a, RefValue::monomial(n, j)), a.mul_omega(j));
        const int s = static_cast<int>(rng() % 9) - 4;
        expect_matches(ref_scale(ref_a, s), a.scale(static_cast<acn::ScaleExp>(s)));
        Value acc = d;
        fma_into(acc, a, b);
        expect_matches(ref_add(ref_d, ref_mul(ref_a, ref_b)), acc);
    }
}

}  // namespace

// M12 (#25): the oracle used to canonicalize with the library's own
// canonicalize and only ever saw k = 0, so the scale alignment was never
// compared and a canonicalize that divided by i*sqrt(2) instead of sqrt(2)
// still passed two of the three tests above. These cover alignment (k in
// [-5, 5]) and compare both by value and by canonical form.
TEST_CASE("reference oracle agrees with Acn<4|8> on operations whose operands need scale alignment",
          "[reference]") {
    check_operations<Acn4>(511, 4, [](const RawInput& raw) {
        return Acn4::from_ints(std::array<i64, 4>{raw.c[0], raw.c[1], raw.c[2], raw.c[3]}, raw.k);
    });
    using Acn8 = Acn<8, BigInt>;
    check_operations<Acn8>(512, 8, [](const RawInput& raw) {
        std::array<i64, 8> c{};
        std::copy(raw.c.begin(), raw.c.end(), c.begin());
        return Acn8::from_ints(c, raw.k);
    });
}

TEST_CASE("reference oracle agrees with AcnDyn at n = 16 on operations whose operands need scale alignment",
          "[reference][dynamic]") {
    using Dyn = acn::AcnDyn<CheckedI64>;
    check_operations<Dyn>(513, 16, [](const RawInput& raw) { return Dyn::from_ints(16, raw.c, raw.k); });
}

TEST_CASE("reference oracle's value comparison and canonical form", "[reference]") {
    // 2 == (1 + i)^2 * (-i): equal values with different raw forms.
    const RefValue two = RefValue::from_ints(4, std::array<i64, 4>{2, 0, 0, 0}, 0);
    const RefValue one_plus_i = RefValue::from_ints(4, std::array<i64, 4>{1, 0, 1, 0}, 0);
    const RefValue minus_i = RefValue::monomial(4, 2, BigInt(-1));
    REQUIRE(acn::reference::ref_same_value(two, ref_mul(ref_mul(one_plus_i, one_plus_i), minus_i)));
    REQUIRE(acn::reference::ref_same_value(two, RefValue::from_ints(4, std::array<i64, 4>{1, 0, 0, 0}, -2)));
    REQUIRE_FALSE(acn::reference::ref_same_value(two, RefValue::from_ints(4, std::array<i64, 4>{1, 0, 0, 0}, -1)));
    auto [c, k] = canonicalize_ref(two);
    REQUIRE(k == -2);
    REQUIRE(c == std::vector<BigInt>{BigInt(1), BigInt(0), BigInt(0), BigInt(0)});
    // n = 2: 1 + i is not divisible by 2, and an odd gap is equal only for zero.
    const RefValue z = RefValue::from_ints(2, std::array<i64, 2>{1, 1}, 0);
    REQUIRE(canonicalize_ref(z).second == 0);
    REQUIRE_FALSE(acn::reference::ref_same_value(z, RefValue::from_ints(2, std::array<i64, 2>{1, 1}, 1)));
    REQUIRE(acn::reference::ref_same_value(RefValue::zero(2), RefValue::from_ints(2, std::array<i64, 2>{0, 0}, 1)));
}

namespace {

// A coefficient that may lie far outside i64 (up to about 190 bits), or be
// small, or zero, so that BigInt's in-place kernels see results that grow
// and shrink across limb boundaries.
BigInt random_big(std::mt19937_64& rng) {
    switch (rng() % 4) {
        case 0:
            return BigInt(0);
        case 1:
            return BigInt(static_cast<i64>(rng() % 13) - 6);
        case 2:
            return BigInt(static_cast<i64>(rng())) * BigInt(static_cast<i64>(rng()));
        default:
            return BigInt(static_cast<i64>(rng())) * BigInt(static_cast<i64>(rng())) * BigInt(static_cast<i64>(rng())) +
                   BigInt(static_cast<i64>(rng()));
    }
}

RefValue random_big_ref(std::mt19937_64& rng, std::size_t n) {
    RefValue ref = RefValue::zero(n);
    if (rng() % 8 != 0)
        for (auto& c : ref.coeffs)
            c = random_big(rng);
    ref.k = static_cast<acn::ScaleExp>(static_cast<int>(rng() % 11) - 5);
    return ref;
}

// The in-place and aliased forms of every BigInt kernel user (ring::mul's
// mpz_addmul/mpz_submul, the scale alignment's in-place shifts, the
// in-place butterfly of canonicalize, fma_into's in-place alignment of
// its accumulator, +=, -=, *=), against the oracle.
template <class Value, class Make>
void check_big_operations(std::uint64_t seed, std::size_t n, Make make) {
    std::mt19937_64 rng(seed);
    for (int trial = 0; trial < 150; ++trial) {
        const RefValue ra = random_big_ref(rng, n), rb = random_big_ref(rng, n), rd = random_big_ref(rng, n);
        const Value a = make(ra), b = make(rb), d = make(rd);
        INFO("trial " << trial << ": a = " << a << ", b = " << b << ", d = " << d);
        expect_matches(ra, a);
        expect_matches(ref_add(ra, rb), a + b);
        expect_matches(ref_sub(ra, rb), a - b);
        expect_matches(ref_mul(ra, rb), a * b);
        expect_matches(ref_mul(ra, ref_conj(ra)), a.norm2());
        Value acc = d;
        fma_into(acc, a, b);
        expect_matches(ref_add(rd, ref_mul(ra, rb)), acc);

        Value x = a;
        x += b;
        expect_matches(ref_add(ra, rb), x);
        x = a;
        x -= b;
        expect_matches(ref_sub(ra, rb), x);
        x = a;
        x *= b;
        expect_matches(ref_mul(ra, rb), x);
        x = a;
        x += x;
        expect_matches(ref_add(ra, ra), x);
        x = a;
        x -= x;
        REQUIRE(x.is_zero());
        x = a;
        mul_into(x, x, x);
        expect_matches(ref_mul(ra, ra), x);
        x = a;
        mul_into(x, b, x);
        expect_matches(ref_mul(rb, ra), x);
        x = a;
        fma_into(x, x, x);
        expect_matches(ref_add(ra, ref_mul(ra, ra)), x);
        x = d;
        fma_into(x, a, x);
        expect_matches(ref_add(rd, ref_mul(ra, rd)), x);
        x = b;
        add_into(x, a, x);
        expect_matches(ref_add(ra, rb), x);
        x = b;
        sub_into(x, x, a);
        expect_matches(ref_sub(rb, ra), x);
    }
}

template <std::size_t N>
Acn<N, BigInt> big_static(const RefValue& ref) {
    return Acn<N, BigInt>::from_coeffs(std::span<const BigInt>(ref.coeffs), ref.k);
}

}  // namespace

TEST_CASE("reference oracle agrees with Acn<N,BigInt> beyond i64, in place and aliased", "[reference][bigint]") {
    check_big_operations<Acn<4, BigInt>>(521, 4, big_static<4>);
    check_big_operations<Acn<8, BigInt>>(522, 8, big_static<8>);
    check_big_operations<Acn<16, BigInt>>(523, 16, big_static<16>);
}

TEST_CASE("reference oracle agrees with AcnDyn<BigInt> beyond i64, in place and aliased",
          "[reference][bigint][dynamic]") {
    using Dyn = acn::AcnDyn<BigInt>;
    for (const acn::u32 n : {4u, 16u})
        check_big_operations<Dyn>(530 + n, n, [n](const RefValue& ref) {
            return Dyn::from_coeffs(n, std::span<const BigInt>(ref.coeffs), ref.k);
        });
}
