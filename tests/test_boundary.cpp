// M12 (#25): the overflow contract, checked against BigInt on inputs built
// from boundary values (the i64 limits and their neighbours, powers of
// two, values near sqrt(2^63)). For every operation:
//   - if the exact (BigInt) result has a coefficient outside i64, the
//     CheckedI64 overflow flag is set;
//   - if the flag is clear, the CheckedI64 result equals the BigInt one;
//   - for the operations whose result is the only arithmetic (negation,
//     conj, rotation, scale, widen, narrow), the flag is set iff the
//     result does not fit.
// Predicates, comparisons, hashing and the formatters never touch the
// flag and agree with BigInt. The old overflow fuzz used coefficients in
// [-1000, 1000] at k = 0 and only +, - and *.

#include <array>
#include <compare>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::BigInt;
using acn::CheckedI64;
using acn::i64;
using acn::Matrix;
using acn::ScaleExp;
using acn::u32;

namespace {

constexpr i64 kMin = std::numeric_limits<i64>::min();
constexpr i64 kMax = std::numeric_limits<i64>::max();
constexpr i64 kP62 = i64(1) << 62;

const std::array<i64, 24> kBoundary{0,           1,           -1,          2,           -2,           3,
                                    kMin,        kMin + 1,    kMax,        kMax - 1,    kP62,         -kP62,
                                    kP62 - 1,    kP62 + 1,    -kP62 - 1,   -kP62 + 1,   i64(1) << 31, -(i64(1) << 31),
                                    3037000499,  -3037000499, 3037000500,  -3037000500, i64(1) << 32, (i64(1) << 32) + 1};

i64 boundary_int(std::mt19937_64& rng) {
    switch (rng() % 4) {
        case 0:
            return kBoundary[rng() % kBoundary.size()];
        case 1: {  // +-2^e, maybe +-1
            const i64 power = i64(1) << (rng() % 63);
            const i64 value = (rng() % 2) ? -power : power;
            const int nudge = static_cast<int>(rng() % 3) - 1;
            return (value == kMin && nudge < 0) ? value : value + nudge;
        }
        case 2:
            return static_cast<i64>(rng() % 17) - 8;
        default:
            return static_cast<i64>(rng());
    }
}

template <std::size_t N>
struct Pair {
    Acn<N, CheckedI64> checked;
    Acn<N, BigInt> exact;
};

// An even k at N < 4, where an odd gap between two terms is not
// representable (both backends raise domain_error; tested elsewhere).
template <std::size_t N>
Pair<N> random_pair(std::mt19937_64& rng) {
    std::array<i64, N> c{};
    if (rng() % 10 != 0)
        for (auto& v : c)
            v = (rng() % 3 == 0) ? 0 : boundary_int(rng);
    ScaleExp k = static_cast<ScaleExp>(static_cast<int>(rng() % 13) - 6);
    if (N < 4)
        k = static_cast<ScaleExp>(k & ~ScaleExp(1));
    CheckedI64::clear_overflow();
    Pair<N> p{Acn<N, CheckedI64>::from_ints(c, k), Acn<N, BigInt>::from_ints(c, k)};
    REQUIRE_FALSE(CheckedI64::overflow_seen());  // canonicalize never flags
    REQUIRE(acn::promote<N>(p.checked) == p.exact);
    return p;
}

// The contract for one result. The flag was cleared before the operation.
template <std::size_t N>
void check_result(const char* op, const Acn<N, CheckedI64>& got, const Acn<N, BigInt>& exact,
                  bool flag_iff_unfit = false) {
    const bool flagged = CheckedI64::overflow_seen();
    const bool fits = acn::try_narrow<N>(exact).has_value();
    INFO(op << ": exact " << exact << ", flagged " << flagged);
    if (!fits)
        REQUIRE(flagged);
    if (!flagged)
        REQUIRE(acn::promote<N>(got) == exact);
    if (flag_iff_unfit)
        REQUIRE(flagged == !fits);
    CheckedI64::clear_overflow();
}

// The flag is as it was before the operation op (which must not touch it).
// Checked after every operation: an operation that sets the flag followed
// by one that clears it would leave the final flag as it was.
void require_flag_unchanged(const char* op, bool initially) {
    INFO(op << " changed the flag, which was " << (initially ? "set" : "clear"));
    REQUIRE(CheckedI64::overflow_seen() == initially);
}

// Predicates, comparisons, hashing and formatting of a value: never touch
// the flag (set or clear) and give BigInt's answers.
template <std::size_t N>
void check_flag_hygiene(const Pair<N>& a, const Pair<N>& b) {
    INFO("a = " << a.exact << ", b = " << b.exact);
    for (bool initially : {false, true}) {
        CheckedI64::clear_overflow();
        if (initially)
            CheckedI64::mark_overflow();
        const auto& x = a.checked;
        const auto& y = b.checked;
        REQUIRE(x.is_zero() == a.exact.is_zero());
        require_flag_unchanged("is_zero", initially);
        REQUIRE(x.is_one() == a.exact.is_one());
        require_flag_unchanged("is_one", initially);
        REQUIRE(x.is_real() == a.exact.is_real());
        require_flag_unchanged("is_real", initially);
        REQUIRE(x.is_integer() == a.exact.is_integer());
        require_flag_unchanged("is_integer", initially);
        REQUIRE(x.is_rational() == a.exact.is_rational());
        require_flag_unchanged("is_rational", initially);
        REQUIRE(x.is_monomial_unit() == a.exact.is_monomial_unit());
        require_flag_unchanged("is_monomial_unit", initially);
        REQUIRE((x == y) == (a.exact == b.exact));
        require_flag_unchanged("==", initially);
        REQUIRE(((x <=> y) == 0) == (a.exact == b.exact));
        require_flag_unchanged("<=>", initially);
        (void)acn::hash_value(x);
        require_flag_unchanged("hash_value", initially);
        (void)x.to_complex();
        require_flag_unchanged("to_complex", initially);
        (void)acn::to_interval(x);
        require_flag_unchanged("to_interval", initially);
        std::ostringstream text;
        text << x;
        require_flag_unchanged("operator<<", initially);
        std::ostringstream exact_text;
        exact_text << a.exact;
        require_flag_unchanged("operator<< (BigInt)", initially);
        REQUIRE(text.str().substr(0, text.str().find("  #")) ==
                exact_text.str().substr(0, exact_text.str().find("  #")));
        const auto bytes = acn::serialize(x);
        require_flag_unchanged("serialize", initially);
        const auto back = acn::deserialize<N, CheckedI64>(bytes);
        require_flag_unchanged("deserialize", initially);
        REQUIRE(back == std::optional(x));
        require_flag_unchanged("== (optional)", initially);
        REQUIRE(acn::try_narrow<N>(a.exact).has_value());
        require_flag_unchanged("try_narrow", initially);
    }
    CheckedI64::clear_overflow();
}

template <std::size_t N>
void run_static(std::uint64_t seed, int rounds) {
    std::mt19937_64 rng(seed);
    for (int round = 0; round < rounds; ++round) {
        const Pair<N> a = random_pair<N>(rng), b = random_pair<N>(rng), d = random_pair<N>(rng);
        check_flag_hygiene(a, b);

        CheckedI64::clear_overflow();
        check_result("a + b", a.checked + b.checked, a.exact + b.exact);
        check_result("a - b", a.checked - b.checked, a.exact - b.exact);
        check_result("a * b", a.checked * b.checked, a.exact * b.exact);
        check_result("-a", -a.checked, -a.exact, true);
        check_result("conj(a)", a.checked.conj(), a.exact.conj(), true);
        const long long j = static_cast<long long>(rng() % (4 * N)) - static_cast<long long>(2 * N);
        check_result("a * omega^j", a.checked.mul_omega(j), a.exact.mul_omega(j), true);
        const ScaleExp s = static_cast<ScaleExp>(static_cast<int>(rng() % 9) - 4);
        check_result("a * sqrt2^s", a.checked.scale(s), a.exact.scale(s), true);
        check_result("norm2(a)", a.checked.norm2(), a.exact.norm2());
        {
            // A monomial unit +-omega^j * sqrt2^m: exact, so flagged iff the
            // quotient does not fit (a sign of -1 used to negate all of a).
            const long long uj = static_cast<long long>(rng() % (2 * N));
            const ScaleExp um = static_cast<ScaleExp>(static_cast<int>(rng() % 5) - 2) * (N < 4 ? 2 : 1);
            auto u_checked = Acn<N, CheckedI64>::omega(uj).scale(um);
            auto u_exact = Acn<N, BigInt>::omega(uj).scale(um);
            if (rng() % 2 == 0) {
                u_checked = -u_checked;
                u_exact = -u_exact;
            }
            REQUIRE_FALSE(CheckedI64::overflow_seen());
            check_result("a / unit", acn::divide_by_unit(a.checked, u_checked), acn::divide_by_unit(a.exact, u_exact),
                         true);
        }

        auto fma_checked = d.checked;
        auto fma_exact = d.exact;
        fma_into(fma_checked, a.checked, b.checked);
        fma_into(fma_exact, a.exact, b.exact);
        check_result("d += a * b", fma_checked, fma_exact);
        auto alias_checked = a.checked;
        auto alias_exact = a.exact;
        fma_into(alias_checked, alias_checked, b.checked);  // d aliases a
        fma_into(alias_exact, alias_exact, b.exact);
        check_result("a += a * b", alias_checked, alias_exact);

        {
            const auto wide_checked = a.checked.template widen<2 * N>();
            const auto wide_exact = a.exact.template widen<2 * N>();
            check_result("widen(a)", wide_checked, wide_exact, true);
        }
        if constexpr (N >= 2) {
            const auto narrow_checked = a.checked.template narrow<N / 2>();
            const auto narrow_exact = a.exact.template narrow<N / 2>();
            REQUIRE(narrow_checked.has_value() == narrow_exact.has_value());
            if (narrow_exact)
                check_result("narrow(a)", *narrow_checked, *narrow_exact, true);
            else
                REQUIRE_FALSE(CheckedI64::overflow_seen());
            CheckedI64::clear_overflow();
        }
        if constexpr (N == 4) {
            const auto quotient_checked = acn::divide_exact(a.checked, b.checked);
            const auto quotient_exact = acn::divide_exact(a.exact, b.exact);
            const bool flagged = CheckedI64::overflow_seen();
            if (quotient_exact && !acn::try_narrow<N>(*quotient_exact))
                REQUIRE(flagged);
            if (!flagged) {
                REQUIRE(quotient_checked.has_value() == quotient_exact.has_value());
                if (quotient_exact)
                    REQUIRE(acn::promote<N>(*quotient_checked) == *quotient_exact);
            }
            CheckedI64::clear_overflow();
        }
    }
}

// Matrix products and Kronecker products of boundary entries: the flag
// covers the whole matrix.
void run_matrix(std::uint64_t seed, int rounds) {
    using MC = Matrix<Acn<4, CheckedI64>>;
    using MB = Matrix<Acn<4, BigInt>>;
    std::mt19937_64 rng(seed);
    auto check_matrix = [](const char* op, const MC& got, const MB& exact) {
        const bool flagged = CheckedI64::overflow_seen();
        bool fits = true;
        for (std::size_t r = 0; r < exact.rows(); ++r)
            for (std::size_t c = 0; c < exact.cols(); ++c)
                fits = fits && acn::try_narrow<4>(exact.at(r, c)).has_value();
        INFO(op << ": flagged " << flagged);
        // Overflow may make the cells meaningless, but not change the shape.
        REQUIRE(got.rows() == exact.rows());
        REQUIRE(got.cols() == exact.cols());
        if (!fits)
            REQUIRE(flagged);
        if (!flagged)
            for (std::size_t r = 0; r < exact.rows(); ++r)
                for (std::size_t c = 0; c < exact.cols(); ++c)
                    REQUIRE(acn::promote<4>(got.at(r, c)) == exact.at(r, c));
        CheckedI64::clear_overflow();
    };
    for (int round = 0; round < rounds; ++round) {
        MC ac(2, 2), bc(2, 2);
        MB ab(2, 2), bb(2, 2);
        for (std::size_t r = 0; r < 2; ++r)
            for (std::size_t c = 0; c < 2; ++c) {
                const Pair<4> x = random_pair<4>(rng), y = random_pair<4>(rng);
                ac.at(r, c) = x.checked;
                ab.at(r, c) = x.exact;
                bc.at(r, c) = y.checked;
                bb.at(r, c) = y.exact;
            }
        CheckedI64::clear_overflow();
        check_matrix("A * B", ac * bc, ab * bb);
        check_matrix("A + B", ac + bc, ab + bb);
        check_matrix("A kron B", ac.kron(bc), ab.kron(bb));
    }
}

// AcnDyn, including operands of different precisions (n = 2, 4, 8).
void run_dynamic(std::uint64_t seed, int rounds) {
    using DC = AcnDyn<CheckedI64>;
    using DB = AcnDyn<BigInt>;
    std::mt19937_64 rng(seed);
    auto random_dyn = [&](u32 n) {
        std::vector<i64> c(n, 0);
        if (rng() % 10 != 0)
            for (auto& v : c)
                v = (rng() % 3 == 0) ? 0 : boundary_int(rng);
        const ScaleExp k = static_cast<ScaleExp>(static_cast<int>(rng() % 13) - 6);
        CheckedI64::clear_overflow();
        std::pair<DC, DB> p{DC::from_ints(n, c, k), DB::from_ints(n, c, k)};
        REQUIRE_FALSE(CheckedI64::overflow_seen());
        return p;
    };
    auto check_dyn = [](const char* op, const DC& got, const DB& exact, bool flag_iff_unfit = false) {
        const bool flagged = CheckedI64::overflow_seen();
        const bool fits = acn::try_narrow(exact).has_value();
        INFO(op << ": exact " << exact << ", flagged " << flagged);
        if (!fits)
            REQUIRE(flagged);
        if (!flagged)
            REQUIRE(acn::promote(got) == exact);
        if (flag_iff_unfit)
            REQUIRE(flagged == !fits);
        CheckedI64::clear_overflow();
    };
    const std::array<u32, 3> precisions{2, 4, 8};
    for (int round = 0; round < rounds; ++round) {
        const auto [ac, ab] = random_dyn(precisions[rng() % 3]);
        const auto [bc, bb] = random_dyn(precisions[rng() % 3]);
        const auto [dc, db] = random_dyn(precisions[rng() % 3]);
        INFO("a = " << ab << ", b = " << bb);

        // Comparisons and hashing across precisions never flag.
        for (bool initially : {false, true}) {
            CheckedI64::clear_overflow();
            if (initially)
                CheckedI64::mark_overflow();
            REQUIRE((ac == bc) == (ab == bb));
            require_flag_unchanged("==", initially);
            REQUIRE(((ac <=> bc) == 0) == (ab == bb));
            require_flag_unchanged("<=>", initially);
            REQUIRE(ac.is_real() == ab.is_real());
            require_flag_unchanged("is_real", initially);
            REQUIRE(ac.is_integer() == ab.is_integer());
            require_flag_unchanged("is_integer", initially);
            REQUIRE(ac.is_monomial_unit() == ab.is_monomial_unit());
            require_flag_unchanged("is_monomial_unit", initially);
            (void)acn::hash_value(ac);
            require_flag_unchanged("hash_value", initially);
        }
        CheckedI64::clear_overflow();

        check_dyn("a + b", ac + bc, ab + bb);
        check_dyn("a - b", ac - bc, ab - bb);
        check_dyn("a * b", ac * bc, ab * bb);
        check_dyn("-a", -ac, -ab, true);
        check_dyn("conj(a)", ac.conj(), ab.conj(), true);
        auto fma_checked = dc;
        auto fma_exact = db;
        fma_into(fma_checked, ac, bc);
        fma_into(fma_exact, ab, bb);
        check_dyn("d += a * b", fma_checked, fma_exact);
        check_dyn("widen(a, 16)", ac.widen(16), ab.widen(16), true);
    }
}

}  // namespace

TEST_CASE("boundary values: Acn<N, CheckedI64> flags every result that does not fit, and unflagged ones match BigInt",
          "[overflow][differential]") {
    run_static<2>(0xB0A2, 1500);
    run_static<4>(0xB0A4, 3000);
    run_static<8>(0xB0A8, 1500);
}

TEST_CASE("boundary values: Matrix products flag every result with a cell that does not fit, and unflagged ones "
          "match BigInt",
          "[overflow][differential][matrix]") {
    run_matrix(0xB0AA, 600);
}

TEST_CASE("boundary values: AcnDyn of mixed precisions flags every result that does not fit, and unflagged ones "
          "match BigInt",
          "[overflow][differential][dynamic]") {
    run_dynamic(0xB0AD, 2000);
}

// The M12 (#25) MWE: the exact product coefficient -2^63 scaled up by the
// alignment to 1/2 does not fit, and the flag must say so in Release too.
TEST_CASE("fma_into flags an exact -2^63 product coefficient that the alignment scales up", "[overflow]") {
    using A = Acn<4, CheckedI64>;
    volatile i64 p = kP62;  // opaque, so the check runs at run time
    const A a = A::from_ints({1, 1, 0, 0}, 0);                // 1 + w
    const A b = A::from_ints({-p - 1, p, -p + 1, p - 1}, 0);  // (1 + w) * b = (-2^63, -1, 1, 0)
    A d = A::from_ints({1, 0, 0, 0}, 2);                      // 1/2
    CheckedI64::clear_overflow();
    fma_into(d, a, b);  // exact c0 = 1 - 2^64
    REQUIRE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}
