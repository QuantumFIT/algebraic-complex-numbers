#include <array>
#include <bit>
#include <charconv>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI64;
using acn::i64;
using acn::IntBackend;
using acn::u32;

namespace {

// A coefficient type with exactly what IntBackend requires, and nothing
// else (BasicMinimalInt<true>; BasicMinimalInt<false> lacks only
// shift_right): an unchecked 64-bit word (the tests keep its values small). Its
// constructor from i64 is explicit (IntBackend asks for
// constructible_from, not convertible_to), so acn must not convert an
// integer to Int implicitly. The tests also count its default constructions
// (a static member, which the library does not use).
template <bool WithShiftRight>
class BasicMinimalInt {
    i64 v_ = 0;

public:
    inline static std::size_t default_constructions = 0;

    BasicMinimalInt() noexcept { ++default_constructions; }
    explicit BasicMinimalInt(i64 v) : v_(v) {}

    i64 value() const { return v_; }

    friend BasicMinimalInt operator+(BasicMinimalInt a, BasicMinimalInt b) { return BasicMinimalInt(a.v_ + b.v_); }
    friend BasicMinimalInt operator-(BasicMinimalInt a, BasicMinimalInt b) { return BasicMinimalInt(a.v_ - b.v_); }
    friend BasicMinimalInt operator*(BasicMinimalInt a, BasicMinimalInt b) { return BasicMinimalInt(a.v_ * b.v_); }
    BasicMinimalInt operator-() const { return BasicMinimalInt(-v_); }
    friend bool operator==(BasicMinimalInt, BasicMinimalInt) = default;
    friend std::strong_ordering operator<=>(BasicMinimalInt, BasicMinimalInt) = default;

    bool is_zero() const { return v_ == 0; }
    bool is_even() const { return v_ % 2 == 0; }
    int ctz() const { return std::countr_zero(static_cast<acn::u64>(v_)); }
    BasicMinimalInt halve_exact() const { return BasicMinimalInt(v_ / 2); }
    BasicMinimalInt shift_left(int amount) const { return BasicMinimalInt(v_ * (i64{1} << amount)); }
    BasicMinimalInt shift_right(int amount) const
        requires WithShiftRight
    {
        return BasicMinimalInt(v_ >> amount);
    }
    static BasicMinimalInt half_sum(BasicMinimalInt a, BasicMinimalInt b) { return BasicMinimalInt((a.v_ + b.v_) / 2); }
    static BasicMinimalInt half_difference(BasicMinimalInt a, BasicMinimalInt b) { return BasicMinimalInt((a.v_ - b.v_) / 2); }
    std::optional<BasicMinimalInt> divide_exact(BasicMinimalInt divisor) const {
        if (v_ % divisor.v_ != 0)
            return std::nullopt;
        return BasicMinimalInt(v_ / divisor.v_);
    }

    double to_double() const { return static_cast<double>(v_); }
    acn::u64 hash_component() const { return acn::mix64(static_cast<acn::u64>(v_)); }
    std::string to_string() const { return std::to_string(v_); }
    static std::optional<BasicMinimalInt> parse(std::string_view text) {
        i64 v = 0;
        auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
        if (ec != std::errc() || end != text.data() + text.size())
            return std::nullopt;
        return BasicMinimalInt(v);
    }

    static bool overflow_seen() { return false; }
    static void clear_overflow() {}
};

using MinimalInt = BasicMinimalInt<true>;
using MinimalIntWithoutShiftRight = BasicMinimalInt<false>;

}  // namespace

// Not in the anonymous namespace: only concept checks use its members,
// which clang would flag as unneeded internal declarations.
namespace concepts_test {

// The type from the #39 MWE: it satisfied the old IntBackend but lacked
// shift_right, half_sum, to_double, hash_component, <=>, divide_exact,
// to_string and parse, so Acn<4, OldInt> failed to compile deep inside.
struct OldInt {
    using word_type = long long;
    long long v = 0;
    OldInt() = default;
    OldInt(long long x) : v(x) {}
    friend OldInt operator+(OldInt a, OldInt b) { return a.v + b.v; }
    friend OldInt operator-(OldInt a, OldInt b) { return a.v - b.v; }
    friend OldInt operator*(OldInt a, OldInt b) { return a.v * b.v; }
    OldInt operator-() const { return -v; }
    friend bool operator==(OldInt, OldInt) = default;
    bool is_zero() const { return v == 0; }
    bool is_even() const { return (v & 1) == 0; }
    OldInt halve_exact() const { return v / 2; }
    OldInt shift_left(int a) const { return v << a; }
    int ctz() const { return std::countr_zero(static_cast<unsigned long long>(v)); }
    static bool overflow_seen() { return false; }
    static void clear_overflow() {}
};

}  // namespace concepts_test

namespace {

using concepts_test::OldInt;

template <class Int>
concept StaticAcnOf = requires { typename Acn<4, Int>; };
template <class Int>
concept DynamicAcnOf = requires { typename AcnDyn<Int>; };

template <class T>
bool real_and_small(const T& x) {
    return x.is_real() && x.precision() <= 8;
}

}  // namespace

// L13 (#39): IntBackend was used nowhere and omitted most of what Acn and
// AcnDyn call on Int. It now lists all of it, and Acn and AcnDyn are
// constrained by it.
TEST_CASE("IntBackend holds for the library's backends and constrains Acn and AcnDyn", "[concepts]") {
    STATIC_REQUIRE(IntBackend<CheckedI64>);
    STATIC_REQUIRE(IntBackend<acn::CheckedI128>);  // also in strict ISO mode (#22)
#if defined(ACN_WITH_GMP)
    STATIC_REQUIRE(IntBackend<acn::BigInt>);
#endif
    STATIC_REQUIRE(IntBackend<MinimalInt>);
    STATIC_REQUIRE(StaticAcnOf<MinimalInt>);
    STATIC_REQUIRE(DynamicAcnOf<MinimalInt>);

    STATIC_REQUIRE_FALSE(IntBackend<OldInt>);
    STATIC_REQUIRE_FALSE(StaticAcnOf<OldInt>);
    STATIC_REQUIRE_FALSE(DynamicAcnOf<OldInt>);
    STATIC_REQUIRE_FALSE(StaticAcnOf<long long>);

    // One missing member is enough: dropping shift_right from IntBackend
    // would make these fail.
    STATIC_REQUIRE_FALSE(IntBackend<MinimalIntWithoutShiftRight>);
    STATIC_REQUIRE_FALSE(StaticAcnOf<MinimalIntWithoutShiftRight>);
    STATIC_REQUIRE_FALSE(DynamicAcnOf<MinimalIntWithoutShiftRight>);
}

TEST_CASE("A type with exactly IntBackend's members works with the whole library", "[concepts]") {
    using A = Acn<4, MinimalInt>;
    using D = AcnDyn<MinimalInt>;
    using Reference = Acn<4, CheckedI64>;
    const std::array<i64, 4> xs{3, -1, 4, 2}, ys{1, 5, -9, 2};
    const A x = A::from_ints(xs, 1), y = A::from_ints(ys, -2);
    const Reference rx = Reference::from_ints(xs, 1), ry = Reference::from_ints(ys, -2);
    auto same = [](const A& a, const Reference& r) {
        if (a.scale_exp() != r.scale_exp())
            return false;
        for (std::size_t j = 0; j < 4; ++j)
            if (a.coeffs()[j].value() != r.coeffs()[j].value())
                return false;
        return true;
    };

    REQUIRE(A::sqrt2() * A::inv_sqrt2() == A::one());
    REQUIRE(same(x + y, rx + ry));
    REQUIRE(same(x - y, rx - ry));
    REQUIRE(same(x * y, rx * ry));
    REQUIRE(same((x + A::sqrt2()).norm2(), (rx + Reference::sqrt2()).norm2()));
    A acc = x;
    fma_into(acc, y, A::inv_sqrt2());
    Reference racc = rx;
    fma_into(racc, ry, Reference::inv_sqrt2());
    REQUIRE(same(acc, racc));
    REQUIRE((x * y).narrow<4>() == x * y);
    REQUIRE(x.widen<8>().narrow<4>() == x);
    REQUIRE(acn::hash_value(x * y) == acn::hash_value(y * x));
    REQUIRE(acn::divide_exact(x * y, y) == x);
    REQUIRE(acn::divide_by_unit(x * A::omega(3), A::omega(3)) == x);
    const auto box = acn::to_interval(x);
    REQUIRE(box.re.lo <= x.to_complex().real());
    REQUIRE(x.to_complex().real() <= box.re.hi);

    std::ostringstream text;
    text << x;
    REQUIRE(acn::parse<4, MinimalInt>(text.str()) == x);
    REQUIRE(acn::deserialize<4, MinimalInt>(acn::serialize(x)) == x);

    const D dx = D::from_ints(4, xs, 1), dy = D::from_ints(4, ys, -2);
    const A product = x * y;
    const D dproduct = dx * dy;
    REQUIRE(dproduct.scale_exp() == product.scale_exp());
    for (std::size_t j = 0; j < 4; ++j)
        REQUIRE(dproduct.coeffs()[j] == product.coeffs()[j]);
    REQUIRE((dx + D::one(16)).precision() == 16);
    REQUIRE(dx.narrow(2) == std::nullopt);
    REQUIRE(acn::deserialize_dyn<MinimalInt>(acn::serialize_dyn(dx)) == dx);

    acn::Matrix<A> m(2, 2);
    m.at(0, 0) = x;
    m.at(1, 1) = y;
    REQUIRE((m * m).at(1, 1) == y * y);
    acn::Matrix<D> dm(1, 1);
    dm.at(0, 0) = dx;
    REQUIRE((dm * dm).at(0, 0) == dx * dx);
}

// deserialize<N> constructed its N coefficients before it read the header,
// so a one-byte input cost N constructions (and destructions); now nothing
// is constructed until the framing is known to be well-formed, in either
// binary form, as deserialize_dyn already did.
TEST_CASE("deserialize constructs no coefficients for malformed framing", "[concepts][format]") {
    using Bytes = std::vector<std::uint8_t>;
    const Bytes malformed[] = {
        {0},                    // the versioned marker alone
        {0, 1, 0x80, 0x08, 0},  // versioned, n = 1024, k = 0, no coefficients
        {0x80, 0x08},           // unversioned, n = 1024, no k
        {0x80, 0x08, 0, 1},     // unversioned, n = 1024, k = 0, a truncated text
    };
    for (const Bytes& bytes : malformed) {
        INFO(bytes.size() << " bytes");
        MinimalInt::default_constructions = 0;
        REQUIRE_FALSE(acn::deserialize<1024, MinimalInt>(bytes).has_value());
        REQUIRE(MinimalInt::default_constructions == 0);
    }
    // Well-formed input does construct them.
    MinimalInt::default_constructions = 0;
    const auto one = acn::deserialize<4, MinimalInt>(acn::serialize(Acn<4, MinimalInt>::one()));
    REQUIRE(one == Acn<4, MinimalInt>::one());
    REQUIRE(MinimalInt::default_constructions >= 4);
}

// L13 (#39): AcnDyn had no is_real(), and Acn's precision was a static data
// member while AcnDyn's is a function, so generic code could use neither.
TEST_CASE("Acn and AcnDyn share is_real() and precision()", "[concepts][static][dynamic]") {
    using A = Acn<8, CheckedI64>;
    using D = AcnDyn<CheckedI64>;
    STATIC_REQUIRE(A::precision() == 8);
    STATIC_REQUIRE(Acn<2, CheckedI64>::precision() == 2);
    REQUIRE(D::sqrt2(8).precision() == 8);
    REQUIRE(real_and_small(A::sqrt2()));
    REQUIRE(real_and_small(D::sqrt2(8)));
    REQUIRE_FALSE(real_and_small(D::sqrt2(16)));
    REQUIRE_FALSE(real_and_small(A::imag()));
    REQUIRE_FALSE(real_and_small(D::imag(8)));

    // is_real agrees between the two, and with x == conj(x), at every
    // precision up to 16 (n = 1 is always real).
    std::mt19937_64 rng(39);
    std::uniform_int_distribution<int> pick(0, 3);
    std::uniform_int_distribution<i64> small(-3, 3);
    for (int trial = 0; trial < 2000; ++trial) {
        std::array<i64, 8> c{};
        for (auto& v : c)
            v = small(rng);
        // Make most samples real, or real but for one coefficient.
        if (pick(rng) != 0) {
            c[4] = 0;
            for (std::size_t j = 1; j < 4; ++j)
                c[8 - j] = pick(rng) == 0 ? small(rng) : -c[j];
        }
        const A a = A::from_ints(c, static_cast<acn::ScaleExp>(trial % 5));
        const D d = D::from_ints(8, c, static_cast<acn::ScaleExp>(trial % 5));
        CAPTURE(trial);
        REQUIRE(d.is_real() == a.is_real());
        REQUIRE(a.is_real() == (a == a.conj()));
        REQUIRE(d.is_real() == (d == d.conj()));
        REQUIRE(d.widen(16).is_real() == d.is_real());
    }
    for (u32 n : {1u, 2u, 4u}) {
        REQUIRE(D::one(n).is_real());
        REQUIRE(D::zero(n).is_real());
        if (n >= 2)
            REQUIRE_FALSE(D::imag(n).is_real());
    }
    REQUIRE_FALSE(CheckedI64::overflow_seen());
}

// Acn::from_coeffs read past the span for a wrong coefficient count in
// Release (ACN_ASSERT only); AcnDyn::from_coeffs already threw.
TEST_CASE("Acn::from_coeffs rejects a wrong number of coefficients like AcnDyn's", "[concepts][static]") {
    // Two coefficients, in a larger buffer so the compiler does not warn
    // about the (unreachable) read of four from the span.
    const std::array<CheckedI64, 8> storage{1, 2};
    volatile std::size_t opaque_size = 2;
    const std::span<const CheckedI64> c(storage.data(), opaque_size);
    REQUIRE_THROWS_AS((Acn<4, CheckedI64>::from_coeffs(c, 0)), std::invalid_argument);
    REQUIRE_THROWS_AS(AcnDyn<CheckedI64>::from_coeffs(4, c, 0), std::invalid_argument);
    REQUIRE(Acn<2, CheckedI64>::from_coeffs(c, 0) == Acn<2, CheckedI64>::from_ints({1, 2}, 0));
}
