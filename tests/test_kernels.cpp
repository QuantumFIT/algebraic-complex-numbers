// Differential tests of the performance kernels (#43 ff.) against simple
// reference implementations: the straightforward algorithm each kernel
// replaced, run on random and boundary values (the i64/i128 limits and
// their neighbours, powers of two). For a Checked backend the result and
// the overflow flag must both match the reference; for BigInt the result.

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::AcnDyn;
using acn::CheckedI128;
using acn::CheckedI64;
using acn::i128;
using acn::i64;
using acn::ScaleExp;
using acn::u32;

namespace {

constexpr i64 kMin = std::numeric_limits<i64>::min();
constexpr i64 kMax = std::numeric_limits<i64>::max();

// Boundary values and their neighbours, powers of two (+-1), small values
// and random words.
i64 boundary_int(std::mt19937_64& rng) {
    static const std::array<i64, 14> fixed{0,        1,        -1,           2,           -2,         kMin, kMin + 1,
                                           kMax,     kMax - 1, i64(1) << 62, -(i64(1) << 62), 3037000499, -3037000500,
                                           i64(1) << 32};
    switch (rng() % 4) {
        case 0:
            return fixed[rng() % fixed.size()];
        case 1: {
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

// Runs op() with a clear overflow flag and returns whether it set it.
template <class Int, class Op>
bool flags(Op&& op) {
    Int::clear_overflow();
    op();
    const bool flagged = Int::overflow_seen();
    Int::clear_overflow();
    return flagged;
}

// The scale alignment before #43: amount shifts by one bit. A Checked
// value is zero after bit_width of them, and stays zero, so the reference
// stops there (it could not run 2^31 iterations).
template <class Int>
Int shift_left_bitwise(Int value, long long amount) {
    const long long steps = amount < 200 ? amount : 200;
    for (long long i = 0; i < steps; ++i)
        value = value.shift_left(1);
    return value;
}

template <class Int>
void check_shift_left_against_bitwise(std::mt19937_64& rng, Int value) {
    const long long int_max = std::numeric_limits<int>::max();
    const std::array<long long, 8> large{int_max - 1, int_max, int_max + 1, 2 * int_max, 2 * int_max + 2,
                                         i64(1) << 40, std::numeric_limits<long long>::max() / 2,
                                         std::numeric_limits<long long>::max()};
    std::vector<long long> amounts;
    for (long long a = 0; a <= 130; ++a)
        amounts.push_back(a);
    amounts.push_back(large[rng() % large.size()]);
    for (long long amount : amounts) {
        Int expected{};
        const bool expected_flag = flags<Int>([&] { expected = shift_left_bitwise(value, amount); });
        std::array<Int, 1> got{value};
        const bool got_flag = flags<Int>([&] { acn::ring::shift_left<Int>(std::span<Int>(got), amount); });
        INFO("value " << value.to_string() << " << " << amount);
        REQUIRE(got[0] == expected);
        REQUIRE(got_flag == expected_flag);
    }
}

}  // namespace

// #43: the scale alignment shifts each coefficient once by delta/2 bits.
TEST_CASE("ring::shift_left matches single-bit shifts in value and overflow flag", "[kernels][overflow]") {
    std::mt19937_64 rng(43);
    for (int round = 0; round < 300; ++round) {
        const i64 low = boundary_int(rng);
        check_shift_left_against_bitwise(rng, CheckedI64(low));
        const auto high = static_cast<acn::u128>(static_cast<i128>(boundary_int(rng)));
        const auto wide = static_cast<i128>((high << (rng() % 65)) + static_cast<acn::u128>(static_cast<i128>(low)));
        check_shift_left_against_bitwise(rng, CheckedI128(wide));
    }
}

TEST_CASE("scale alignment across a large k gap is exact and fast", "[kernels][overflow]") {
    constexpr ScaleExp k = 4000000;
#if defined(ACN_WITH_GMP)
    // 1 + 1/sqrt(2)^k for even k is (2^(k/2) + 1) / sqrt(2)^k. Aligning one
    // took k/2 single-bit shifts of a growing BigInt (minutes for k = 10^7).
    using Big4 = Acn<4, acn::BigInt>;
    const Big4 sum = Big4::one() + Big4::one().scale(-k);
    REQUIRE(sum.scale_exp() == k);
    REQUIRE(sum.coeffs()[0] == acn::BigInt(1).shift_left(k / 2) + acn::BigInt(1));
    for (std::size_t j = 1; j < 4; ++j)
        REQUIRE(sum.coeffs()[j].is_zero());
    const auto dyn = AcnDyn<acn::BigInt>::one(8) - AcnDyn<acn::BigInt>::one(8).scale(-(k + 1));
    REQUIRE(dyn.scale_exp() == k + 1);
    REQUIRE(acn::try_narrow(dyn) == std::nullopt);
#endif

    // CheckedI64: the lifted 1 does not fit, flagged, and k is kept.
    using Checked4 = Acn<4, CheckedI64>;
    for (ScaleExp gap : {ScaleExp(126), ScaleExp(127), ScaleExp(128), ScaleExp(1000), k,
                         std::numeric_limits<ScaleExp>::max()}) {
        INFO("gap " << gap);
        Checked4 result;
        REQUIRE(flags<CheckedI64>([&] { result = Checked4::one().scale(-gap) + Checked4::one(); }));
        REQUIRE(result.scale_exp() <= gap);
    }
    Checked4 fits;
    REQUIRE_FALSE(flags<CheckedI64>([&] { fits = Checked4::one().scale(-124) + Checked4::one(); }));
    REQUIRE(fits.coeffs()[0] == CheckedI64((i64(1) << 62) + 1));
    REQUIRE(fits.scale_exp() == 124);
}

namespace {

// A coefficient vector with hidden factors: the low bits are cleared to
// a shared power of two, and often c[j] and c[j + n/2] get equal parity
// (sqrt(2) divides the numerator then).
template <class Int>
std::vector<Int> reducible_words(std::mt19937_64& rng, std::size_t n) {
    std::vector<Int> c(n);
    for (auto& value : c)
        value = Int(rng() % 4 == 0 ? 0 : boundary_int(rng));
    if (rng() % 2 == 0) {
        const unsigned shift = static_cast<unsigned>(rng() % 70);
        for (auto& value : c) {
            const auto word = static_cast<acn::u64>(value.value());
            value = Int(static_cast<i64>(shift >= 64 ? 0 : (word >> shift) << shift));
        }
    }
    if constexpr (sizeof(typename Int::word_type) > sizeof(i64)) {
        // Shared factors of two beyond the low 64 bits.
        if (rng() % 3 == 0) {
            const unsigned shift = 1 + static_cast<unsigned>(rng() % 100);
            for (auto& value : c)
                value = Int(static_cast<i128>(static_cast<acn::u128>(value.value()) << shift));
        }
    }
    if (n >= 4 && rng() % 2 == 0)
        for (std::size_t j = 0; j < n / 2; ++j)
            if (c[j].is_even() != c[j + n / 2].is_even())
                c[j + n / 2] = Int(c[j + n / 2].value() ^ 1);
    return c;
}

ScaleExp random_k(std::mt19937_64& rng) {
    constexpr ScaleExp lo = std::numeric_limits<ScaleExp>::min();
    constexpr ScaleExp hi = std::numeric_limits<ScaleExp>::max();
    switch (rng() % 3) {
        case 0:
            return static_cast<ScaleExp>(lo + static_cast<ScaleExp>(rng() % 140));
        case 1:
            return static_cast<ScaleExp>(hi - static_cast<ScaleExp>(rng() % 4));
        default:
            return static_cast<ScaleExp>(static_cast<int>(rng() % 21) - 10);
    }
}

// canonicalize(c, k) as (c, k, threw); never flags.
template <class Int, class Canonicalize>
std::pair<std::vector<Int>, std::pair<ScaleExp, bool>> run_canonicalize(std::vector<Int> c, ScaleExp k,
                                                                        Canonicalize&& canonicalize) {
    bool threw = false;
    const bool flagged = flags<Int>([&] {
        try {
            canonicalize(std::span<Int>(c), k);
        } catch (const std::overflow_error&) {
            threw = true;
        }
    });
    REQUIRE_FALSE(flagged);
    return {c, {k, threw}};
}

template <class Int>
void check_canonicalize_words(std::mt19937_64& rng, std::size_t n) {
    const std::vector<Int> c = reducible_words<Int>(rng, n);
    const ScaleExp k = random_k(rng);
    const auto words = run_canonicalize(c, k, [](std::span<Int> x, ScaleExp& y) { acn::canonicalize<Int>(x, y); });
    const auto generic =
        run_canonicalize(c, k, [](std::span<Int> x, ScaleExp& y) { acn::detail::canonicalize_generic<Int>(x, y); });
    REQUIRE(words == generic);
    // A throw leaves (c, k) as given (#18), the sqrt(2) step's included.
    if (words.second.second)
        REQUIRE((words.first == c && words.second.first == k));
    if (!words.second.second)
        REQUIRE(acn::is_canonical<Int>(std::span<const Int>(words.first), words.second.first, std::span<Int>()));
#if defined(ACN_WITH_GMP)
    std::vector<acn::BigInt> big(n);
    // BigInt(i64) only: the i128 words are compared through to_string.
    for (std::size_t j = 0; j < n; ++j) {
        const auto parsed = acn::BigInt::parse(c[j].to_string());
        REQUIRE(parsed.has_value());
        big[j] = *parsed;
    }
    const auto exact = run_canonicalize(
        big, k, [](std::span<acn::BigInt> x, ScaleExp& y) { acn::canonicalize<acn::BigInt>(x, y); });
    REQUIRE(exact.second == words.second);
    for (std::size_t j = 0; j < n; ++j)
        REQUIRE(exact.first[j].to_string() == words.first[j].to_string());
#endif
}

// #18 on the word path: c is even reduced by 2^t down to k = min, and
// sqrt(2) still divides it, so the sqrt(2) step's k would leave ScaleExp.
// Both paths raise and leave (c, k) as given.
template <class Int>
void check_canonicalize_sqrt2_step_at_min(std::mt19937_64& rng) {
    const std::size_t n = std::size_t{4} << (rng() % 4);
    const unsigned t = static_cast<unsigned>(rng() % 8);
    std::vector<Int> c(n);
    for (std::size_t j = 0; j < n / 2; ++j) {
        i64 low = boundary_int(rng) / 256;
        i64 high = boundary_int(rng) / 256;
        if (j == 0)
            low |= 1;  // some coefficient is odd before the shift
        if (((low ^ high) & 1) != 0)
            high ^= 1;  // equal parity: sqrt(2) divides u
        c[j] = Int(low * (i64(1) << t));
        c[j + n / 2] = Int(high * (i64(1) << t));
    }
    const ScaleExp k = static_cast<ScaleExp>(std::numeric_limits<ScaleExp>::min() + static_cast<ScaleExp>(2 * t));
    const auto words = run_canonicalize(c, k, [](std::span<Int> x, ScaleExp& y) { acn::canonicalize<Int>(x, y); });
    const auto generic =
        run_canonicalize(c, k, [](std::span<Int> x, ScaleExp& y) { acn::detail::canonicalize_generic<Int>(x, y); });
    REQUIRE(words.second.second);
    REQUIRE((words.first == c && words.second.first == k));
    REQUIRE(generic == words);
}

}  // namespace

// #45: canonicalize works on the machine words of a Checked backend.
TEST_CASE("canonicalize on Checked words matches the generic path and BigInt", "[kernels][canonical]") {
    std::mt19937_64 rng(45);
    for (int round = 0; round < 4000; ++round) {
        const std::size_t n = std::size_t{1} << (rng() % 6);
        check_canonicalize_words<CheckedI64>(rng, n);
        check_canonicalize_words<CheckedI128>(rng, n);
    }
}

TEST_CASE("canonicalize on Checked words is strong at the sqrt(2) step's minimum k", "[kernels][canonical]") {
    std::mt19937_64 rng(4518);
    for (int round = 0; round < 1000; ++round) {
        check_canonicalize_sqrt2_step_at_min<CheckedI64>(rng);
        check_canonicalize_sqrt2_step_at_min<CheckedI128>(rng);
    }
}

TEST_CASE("Checked ctz is the trailing zero count of the two's complement word", "[kernels]") {
    std::mt19937_64 rng(4545);
    for (int round = 0; round < 2000; ++round) {
        const i64 low = boundary_int(rng);
        if (low == 0)
            continue;
        int expected = 0;
        while (((static_cast<acn::u64>(low) >> expected) & 1u) == 0)
            ++expected;
        REQUIRE(CheckedI64(low).ctz() == expected);
        REQUIRE(CheckedI128(low).ctz() == expected);
        const i128 high = static_cast<i128>(static_cast<acn::u128>(static_cast<acn::u64>(low)) << 64);
        REQUIRE(CheckedI128(high).ctz() == expected + 64);
    }
}

namespace {

// norm2 before #52: mul(a, conj(a)).
template <class Int>
std::vector<Int> norm2_by_mul(const std::vector<Int>& a) {
    std::vector<Int> conjugate(a.size()), out(a.size());
    acn::ring::conj<Int>(std::span<Int>(conjugate), std::span<const Int>(a));
    acn::ring::mul<Int>(std::span<Int>(out), std::span<const Int>(a), std::span<const Int>(conjugate));
    return out;
}

template <class Int>
void check_norm2(std::mt19937_64& rng, std::size_t n) {
    std::vector<Int> a(n);
    const int bits = static_cast<int>(rng() % 4);  // mostly small, or near the word limits
    for (auto& value : a) {
        if (rng() % 3 == 0)
            continue;
        const i64 raw = boundary_int(rng);
        value = bits == 0 ? Int(raw) : Int(raw >> (rng() % 64));
        if constexpr (sizeof(typename Int::word_type) > sizeof(i64))
            if (bits == 1)
                value = Int(static_cast<i128>(static_cast<acn::u128>(value.value()) << (rng() % 64)));
    }
    std::vector<Int> expected, got(n);
    const bool expected_flag = flags<Int>([&] { expected = norm2_by_mul(a); });
    const bool got_flag = flags<Int>([&] { acn::ring::norm2<Int>(std::span<Int>(got), std::span<const Int>(a)); });
    INFO("n = " << n);
    REQUIRE(got == expected);  // equal words, even after an overflow (both exact modulo 2^bits)
    REQUIRE(got_flag == expected_flag);
#if defined(ACN_WITH_GMP)
    // The flag is set iff out[0] = sum a[t]^2 does not fit.
    acn::BigInt sum_of_squares;
    for (const auto& value : a) {
        const auto big = acn::BigInt::parse(value.to_string());
        REQUIRE(big.has_value());
        sum_of_squares = sum_of_squares + *big * *big;
    }
    REQUIRE(got_flag == !Int::parse(sum_of_squares.to_string()).has_value());
    Int::clear_overflow();
#endif
}

}  // namespace

// #52: norm2 computes out[l] for l < n/2 only.
TEST_CASE("ring::norm2 matches mul(a, conj(a)) in value and overflow flag", "[kernels][overflow]") {
    std::mt19937_64 rng(52);
    for (int round = 0; round < 3000; ++round) {
        const std::size_t n = std::size_t{1} << (rng() % 6);
        check_norm2<CheckedI64>(rng, n);
        check_norm2<CheckedI128>(rng, n);
    }
#if defined(ACN_WITH_GMP)
    for (int round = 0; round < 300; ++round) {
        const std::size_t n = std::size_t{1} << (rng() % 6);
        std::vector<acn::BigInt> a(n);
        for (auto& value : a)
            value = acn::BigInt(boundary_int(rng)) * acn::BigInt(boundary_int(rng));
        std::vector<acn::BigInt> got(n);
        acn::ring::norm2<acn::BigInt>(std::span<acn::BigInt>(got), std::span<const acn::BigInt>(a));
        REQUIRE(got == norm2_by_mul(a));
    }
#endif
}

namespace {

// Matrix product, Kronecker product and scalar multiple before #44: every
// term, zero or not.
template <class T>
acn::Matrix<T> product_all_terms(const acn::Matrix<T>& a, const acn::Matrix<T>& b) {
    acn::Matrix<T> result(a.rows(), b.cols());
    for (std::size_t r = 0; r < a.rows(); ++r)
        for (std::size_t c = 0; c < b.cols(); ++c) {
            T acc = T::zero();
            for (std::size_t k = 0; k < a.cols(); ++k)
                fma_into(acc, a.at(r, k), b.at(k, c));
            result.at(r, c) = acc;
        }
    return result;
}

template <class T>
acn::Matrix<T> kron_all_terms(const acn::Matrix<T>& a, const acn::Matrix<T>& b) {
    acn::Matrix<T> result(a.rows() * b.rows(), a.cols() * b.cols());
    for (std::size_t i = 0; i < a.rows(); ++i)
        for (std::size_t j = 0; j < a.cols(); ++j)
            for (std::size_t k = 0; k < b.rows(); ++k)
                for (std::size_t l = 0; l < b.cols(); ++l)
                    result.at(i * b.rows() + k, j * b.cols() + l) = a.at(i, j) * b.at(k, l);
    return result;
}

template <class T>
acn::Matrix<T> scaled_all_terms(const acn::Matrix<T>& a, const T& scalar) {
    acn::Matrix<T> result(a.rows(), a.cols());
    for (std::size_t r = 0; r < a.rows(); ++r)
        for (std::size_t c = 0; c < a.cols(); ++c)
            result.at(r, c) = a.at(r, c) * scalar;
    return result;
}

// A sparse matrix with boundary coefficients; k sometimes at the limits.
template <std::size_t N>
acn::Matrix<Acn<N, CheckedI64>> sparse_matrix(std::mt19937_64& rng, std::size_t rows, std::size_t cols) {
    using A = Acn<N, CheckedI64>;
    acn::Matrix<A> m(rows, cols);
    const unsigned density = 1 + static_cast<unsigned>(rng() % 4);  // in quarters
    const bool extreme_k = rng() % 8 == 0;
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            if (rng() % 4 >= density)
                continue;
            std::array<i64, N> coeffs{};
            for (auto& value : coeffs)
                value = rng() % 2 ? boundary_int(rng) : static_cast<i64>(rng() % 7) - 3;
            ScaleExp k = static_cast<ScaleExp>(static_cast<int>(rng() % 9) - 4);
            if (extreme_k)
                k = rng() % 2 ? std::numeric_limits<ScaleExp>::max() - 2 : std::numeric_limits<ScaleExp>::min() + 200;
            if constexpr (N < 4)
                k = static_cast<ScaleExp>(k & ~ScaleExp(1)) + static_cast<ScaleExp>(rng() % 8 == 0);
            m.at(r, c) = A::from_ints(coeffs, k);
        }
    CheckedI64::clear_overflow();
    return m;
}

// Same result and flag, or the same exception type.
template <class T, class F, class G>
void check_same_outcome(F&& got_fn, G&& expected_fn) {
    auto run = [](auto&& fn) {
        std::optional<acn::Matrix<T>> value;
        int thrown = 0;
        const bool flagged = flags<CheckedI64>([&] {
            try {
                value = fn();
            } catch (const std::overflow_error&) {
                thrown = 1;
            } catch (const std::domain_error&) {
                thrown = 2;
            }
        });
        return std::make_tuple(value, thrown, flagged);
    };
    const auto got = run(got_fn);
    const auto expected = run(expected_fn);
    REQUIRE(std::get<1>(got) == std::get<1>(expected));
    REQUIRE(std::get<2>(got) == std::get<2>(expected));
    REQUIRE(std::get<0>(got) == std::get<0>(expected));
}

template <std::size_t N>
void check_sparse_matrices(std::mt19937_64& rng) {
    using M = acn::Matrix<Acn<N, CheckedI64>>;
    const std::size_t rows = 1 + rng() % 5, inner = 1 + rng() % 5, cols = 1 + rng() % 5;
    const M a = sparse_matrix<N>(rng, rows, inner);
    const M b = sparse_matrix<N>(rng, inner, cols);
    check_same_outcome<Acn<N, CheckedI64>>([&] { return a * b; }, [&] { return product_all_terms(a, b); });
    const M c = sparse_matrix<N>(rng, 1 + rng() % 3, 1 + rng() % 3);
    check_same_outcome<Acn<N, CheckedI64>>([&] { return a.kron(c); }, [&] { return kron_all_terms(a, c); });
    const Acn<N, CheckedI64> scalar = sparse_matrix<N>(rng, 1, 1).at(0, 0);
    check_same_outcome<Acn<N, CheckedI64>>([&] { return a * scalar; }, [&] { return scaled_all_terms(a, scalar); });
}

}  // namespace

// #44: Matrix::operator*, kron and the scalar multiple skip zero terms.
TEST_CASE("sparse Matrix products match the all-terms loops in value, flag and exception", "[kernels][matrix]") {
    std::mt19937_64 rng(44);
    for (int round = 0; round < 1500; ++round) {
        check_sparse_matrices<4>(rng);
        check_sparse_matrices<2>(rng);
    }
}
