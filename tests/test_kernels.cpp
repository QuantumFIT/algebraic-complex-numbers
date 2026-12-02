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
#include <type_traits>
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
    // AcnDyn's == compares values across precisions: the cells must also
    // have the same precision (and so serialize to the same bytes).
    if constexpr (acn::detail::RuntimePrecision<T>) {
        if (std::get<0>(got)) {
            const acn::Matrix<T>& x = *std::get<0>(got);
            const acn::Matrix<T>& y = *std::get<0>(expected);
            for (std::size_t r = 0; r < x.rows(); ++r)
                for (std::size_t c = 0; c < x.cols(); ++c) {
                    INFO("cell (" << r << ", " << c << ")");
                    REQUIRE(x.at(r, c).precision() == y.at(r, c).precision());
                }
        }
    }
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
    // A matrix-vector product, with a sparse, dense or zero vector.
    const M v = sparse_matrix<N>(rng, inner, 1);
    check_same_outcome<Acn<N, CheckedI64>>([&] { return a * v; }, [&] { return product_all_terms(a, v); });
}

// An AcnDyn matrix whose entries, zero or not, have precision n, or random
// precisions 1..8 for n = 0. Nonzero entries have small or boundary coefficients, among them the
// n = 2 values a + a*i with a odd near 2^31, which widen(4) turns into
// (a, 0)/sqrt2^(k-1): there the precision a cell's terms are summed at
// decides whether the overflow flag fires.
template <class Int>
acn::Matrix<AcnDyn<Int>> mixed_precision_matrix(std::mt19937_64& rng, std::size_t rows, std::size_t cols, u32 n_all) {
    using D = AcnDyn<Int>;
    acn::Matrix<D> m(rows, cols);
    const unsigned density = 1 + static_cast<unsigned>(rng() % 4);  // in quarters
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            const u32 n = n_all != 0 ? n_all : u32{1} << (rng() % 4);
            if (rng() % 4 >= density) {
                m.at(r, c) = D::zero(n);
                continue;
            }
            std::vector<i64> coeffs(n);
            ScaleExp k = static_cast<ScaleExp>(static_cast<int>(rng() % 9) - 4);
            if (n == 2 && rng() % 2 == 0) {
                const i64 a = ((i64(1) << 31) + static_cast<i64>(rng() % 5) * 2 + 1) * (rng() % 2 ? 1 : -1);
                coeffs = {a, rng() % 2 ? a : -a};
            } else {
                for (auto& value : coeffs)
                    value = rng() % 4 == 0 ? boundary_int(rng) : static_cast<i64>(rng() % 7) - 3;
            }
            if (n < 4)
                k = static_cast<ScaleExp>(k & ~ScaleExp(1)) + static_cast<ScaleExp>(rng() % 4 == 0);
            m.at(r, c) = D::from_ints(n, coeffs, k);
        }
    CheckedI64::clear_overflow();
    return m;
}

template <class Int>
void check_mixed_precision_matrices(std::mt19937_64& rng) {
    using D = AcnDyn<Int>;
    using M = acn::Matrix<D>;
    // Matrix's products skip zero terms when all entries have one
    // precision (n_all), and otherwise run the full loop.
    const u32 n_all = rng() % 2 ? 0 : u32{1} << (rng() % 4);
    const std::size_t rows = rng() % 5, inner = rng() % 5, cols = rng() % 5;
    const M a = mixed_precision_matrix<Int>(rng, rows, inner, n_all);
    const M b = mixed_precision_matrix<Int>(rng, inner, cols, n_all);
    check_same_outcome<D>([&] { return a * b; }, [&] { return product_all_terms(a, b); });
    const M v = mixed_precision_matrix<Int>(rng, inner, 1, n_all);
    check_same_outcome<D>([&] { return a * v; }, [&] { return product_all_terms(a, v); });
    const M c = mixed_precision_matrix<Int>(rng, 1 + rng() % 3, 1 + rng() % 3, n_all);
    check_same_outcome<D>([&] { return a.kron(c); }, [&] { return kron_all_terms(a, c); });
    const D scalar = mixed_precision_matrix<Int>(rng, 1, 1, n_all).at(0, 0);
    check_same_outcome<D>([&] { return a * scalar; }, [&] { return scaled_all_terms(a, scalar); });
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

// AcnDyn sums every term, a zero's included: x * 0 and d += x*0 come out
// at the larger operand precision, and a cell's later terms are summed at
// that precision.
TEST_CASE("AcnDyn Matrix products keep every term's precision", "[kernels][matrix]") {
    using D = AcnDyn<CheckedI64>;
    SECTION("a zero(4) term widens the accumulator before an n = 2 sum") {
        // a^2*i/sqrt2^-2 fits. Summed at n = 2, 2*a^2*i at k = 0 does not;
        // widened to n = 4 first, the terms are a^2 and the sum fits.
        const i64 a = (i64(1) << 31) + 1;
        const std::array<i64, 2> coeffs{a, a};
        const D x = D::from_ints(2, coeffs, 0);
        acn::Matrix<D> left(1, 2), right(2, 2);
        left.at(0, 0) = D::zero(4);
        left.at(0, 1) = x;
        right.at(1, 0) = x;
        right.at(1, 1) = x;
        acn::Matrix<D> product;
        REQUIRE_FALSE(flags<CheckedI64>([&] { product = left * right; }));
        REQUIRE(product.at(0, 0).precision() == 4);
        REQUIRE(product == product_all_terms(left, right));
    }
    SECTION("zero cells take the precision of their zero terms") {
        acn::Matrix<D> m(2, 2);
        m.at(0, 0) = D::zero(8);
        m.at(1, 1) = D::one(1);
        REQUIRE((m * m).at(0, 0).precision() == 8);
        REQUIRE((m * m).at(0, 0).narrow(4).has_value());
        REQUIRE((m * D::one(1)).at(0, 0).precision() == 8);
        REQUIRE(m.kron(m).at(0, 0).precision() == 8);
        REQUIRE(m.kron(m).at(3, 3).precision() == 1);
        acn::Matrix<D> v(2, 1);
        v.at(1, 0) = D::zero(8);
        REQUIRE((m * v).at(1, 0).precision() == 8);
        // All entries at one precision: the zero row and the zero vector
        // are skipped, and their cells come out at that precision.
        acn::Matrix<D> u(2, 2), w(2, 1);
        for (std::size_t r = 0; r < 2; ++r) {
            u.at(r, 0) = u.at(r, 1) = w.at(r, 0) = D::zero(8);
        }
        u.at(1, 1) = D::one(8);
        REQUIRE((u * u).at(0, 0).precision() == 8);
        REQUIRE((u * u).at(0, 1).precision() == 8);
        REQUIRE((u * w).at(1, 0).precision() == 8);
        REQUIRE((u * u) == u);
    }
    std::mt19937_64 rng(4444);
    for (int round = 0; round < 1500; ++round) {
        check_mixed_precision_matrices<CheckedI64>(rng);
#if defined(ACN_WITH_GMP)
        if (round % 4 == 0)
            check_mixed_precision_matrices<acn::BigInt>(rng);
#endif
    }
}

namespace {

// scale before #48: k -= d (not for zero), then canonicalize.
template <class A>
A scale_and_canonicalize(const A& a, ScaleExp d) {
    std::vector<typename A::int_type> c(a.coeffs().begin(), a.coeffs().end());
    ScaleExp k = a.scale_exp();
    if (!a.is_zero())
        k = acn::detail::scale_exp_sub(k, d);
    acn::canonicalize<typename A::int_type>(std::span<typename A::int_type>(c), k);
    return A::from_coeffs(std::span<const typename A::int_type>(c), k);
}

ScaleExp random_shift(std::mt19937_64& rng) {
    constexpr ScaleExp lo = std::numeric_limits<ScaleExp>::min();
    constexpr ScaleExp hi = std::numeric_limits<ScaleExp>::max();
    switch (rng() % 4) {
        case 0:
            return rng() % 2 ? lo : hi;
        case 1:
            return static_cast<ScaleExp>(rng());
        default:
            return static_cast<ScaleExp>(static_cast<int>(rng() % 41) - 20);
    }
}

// scale(d) and divide_by_unit by a monomial unit against the old path:
// the same value, or the same overflow_error; no flag, canonical result.
template <class A>
void check_scale(std::mt19937_64& rng, const A& a) {
    const ScaleExp d = random_shift(rng);
    std::optional<A> got, expected;
    bool got_threw = false, expected_threw = false;
    REQUIRE_FALSE(flags<CheckedI64>([&] {
        try {
            got = a.scale(d);
        } catch (const std::overflow_error&) {
            got_threw = true;
        }
        try {
            expected = scale_and_canonicalize(a, d);
        } catch (const std::overflow_error&) {
            expected_threw = true;
        }
    }));
    INFO("a = " << a << ", d = " << d);
    REQUIRE(got_threw == expected_threw);
    REQUIRE(got == expected);
    if (got)
        REQUIRE(acn::is_canonical<CheckedI64>(got->coeffs(), got->scale_exp(), std::span<CheckedI64>()));

    // a / (+-omega^j * sqrt(2)^m) = a * omega^-j / sqrt(2)^m, with m small.
    const std::size_t n = a.coeffs().size();
    const long long j = static_cast<long long>(rng() % (2 * n));
    const ScaleExp m = static_cast<ScaleExp>(static_cast<int>(rng() % 7) - 3) * (n < 4 ? 2 : 1);
    A unit = A::one();
    if constexpr (acn::detail::RuntimePrecision<A>)
        unit = A::omega(static_cast<u32>(n), j);
    else
        unit = A::omega(j);
    unit = scale_and_canonicalize(unit, m);
    if (rng() % 2)
        unit = -unit;
    got.reset();
    expected.reset();
    got_threw = expected_threw = false;
    const bool flagged_got = flags<CheckedI64>([&] {
        try {
            got = acn::divide_by_unit(a, unit);
        } catch (const std::overflow_error&) {
            got_threw = true;
        }
    });
    const bool flagged_expected = flags<CheckedI64>([&] {
        try {
            // The unit's numerator is +-omega^index; -1 == omega^n.
            const long long index = j % static_cast<long long>(n);
            const long long sign =
                unit.coeffs()[static_cast<std::size_t>(index)] == CheckedI64(-1) ? static_cast<long long>(n) : 0;
            expected = scale_and_canonicalize(a.mul_omega(sign - index), unit.scale_exp());
        } catch (const std::overflow_error&) {
            expected_threw = true;
        }
    });
    REQUIRE(got_threw == expected_threw);
    REQUIRE(flagged_got == flagged_expected);
    REQUIRE(got == expected);
}

}  // namespace

namespace {

// scale() canonicalizes a value that a throwing operation left
// non-canonical (DESIGN.md §3.5), so the result compares and hashes like
// the equal canonical value.
template <class A>
void check_canonical_scale(const A& scaled, const A& expected) {
    REQUIRE(scaled == expected);
    REQUIRE(hash_value(scaled) == hash_value(expected));
    REQUIRE(acn::is_canonical<typename A::int_type>(scaled.coeffs(), scaled.scale_exp(),
                                                    std::span<typename A::int_type>()));
}

// x + x at the minimum k: the sum 2 * x reduces to x at k - 2, which does
// not fit, so canonicalize throws after the destination was written and
// leaves (2 * x) at the minimum k there. x += x works in place through
// add_into and leaves the same value.
template <class A>
void check_scale_after_throw(const A& x) {
    A d = x;
    REQUIRE_THROWS_AS(add_into(d, x, x), std::overflow_error);
    check_canonical_scale(d.scale(-2), x);
    A sum = x;
    REQUIRE_THROWS_AS(sum += x, std::overflow_error);
    check_canonical_scale(sum.scale(-2), x);
}

// (1 - omega) * (1 + omega) = 1 - omega^2 = sqrt(2) * -omega^3 at n = 4:
// mul_into's k check passes, its canonicalize throws, and the destination
// keeps (1, 0, -1, 0) at the minimum k.
template <class A>
void check_scale_after_mul_throw(const A& a, const A& b, const A& expected) {
    A d = expected;
    REQUIRE_THROWS_AS(mul_into(d, a, b), std::overflow_error);
    check_canonical_scale(d.scale(-1), expected);
}

}  // namespace

TEST_CASE("scale canonicalizes a value that a throwing operation left non-canonical", "[kernels]") {
    constexpr ScaleExp kmin = std::numeric_limits<ScaleExp>::min();
    check_scale_after_throw(Acn<4, CheckedI64>::from_ints({1, 0, 0, 0}, kmin));
    check_scale_after_throw(Acn<4, CheckedI64>::from_ints({3, -1, 0, 2}, kmin));
    check_scale_after_throw(Acn<2, CheckedI64>::from_ints({1, 2}, kmin));
    check_scale_after_throw(AcnDyn<CheckedI64>::from_ints(8, std::vector<i64>{1, 0, 0, 5, 0, 0, 0, 0}, kmin));
    check_scale_after_mul_throw(Acn<4, CheckedI64>::from_ints({1, -1, 0, 0}, kmin),
                                Acn<4, CheckedI64>::from_ints({1, 1, 0, 0}, 0),
                                Acn<4, CheckedI64>::from_ints({0, 0, 0, -1}, kmin));
    check_scale_after_mul_throw(AcnDyn<CheckedI64>::from_ints(4, std::vector<i64>{1, -1, 0, 0}, kmin),
                                AcnDyn<CheckedI64>::from_ints(4, std::vector<i64>{1, 1, 0, 0}, 0),
                                AcnDyn<CheckedI64>::from_ints(4, std::vector<i64>{0, 0, 0, -1}, kmin));
#if defined(ACN_WITH_GMP)
    check_scale_after_throw(Acn<4, acn::BigInt>::from_ints({1, 0, 0, 0}, kmin));
    check_scale_after_throw(AcnDyn<acn::BigInt>::from_ints(4, std::vector<i64>{1, 1, 0, 0}, kmin));
    check_scale_after_mul_throw(Acn<4, acn::BigInt>::from_ints({1, -1, 0, 0}, kmin),
                                Acn<4, acn::BigInt>::from_ints({1, 1, 0, 0}, 0),
                                Acn<4, acn::BigInt>::from_ints({0, 0, 0, -1}, kmin));
#endif
}

// #48: scale() of a canonical value only changes k.
TEST_CASE("scale and divide_by_unit by a monomial unit match the canonicalizing path", "[kernels]") {
    std::mt19937_64 rng(48);
    auto random_static = [&]<std::size_t N>() {
        std::array<i64, N> c{};
        for (auto& value : c)
            value = rng() % 3 == 0 ? 0 : boundary_int(rng);
        return Acn<N, CheckedI64>::from_ints(c, random_k(rng) / 2);
    };
    for (int round = 0; round < 3000; ++round) {
        check_scale(rng, random_static.template operator()<1>());
        check_scale(rng, random_static.template operator()<2>());
        check_scale(rng, random_static.template operator()<4>());
        check_scale(rng, random_static.template operator()<8>());
        const u32 n = u32{1} << (rng() % 5);
        std::vector<i64> c(n);
        for (auto& value : c)
            value = rng() % 3 == 0 ? 0 : boundary_int(rng);
        check_scale(rng, AcnDyn<CheckedI64>::from_ints(n, c, random_k(rng) / 2));
    }
}

namespace {

template <std::size_t N, class Int>
void check_mul_fixed(std::mt19937_64& rng) {
    std::array<Int, N> a{}, b{};
    const int shift = static_cast<int>(rng() % 64);
    for (auto* v : {&a, &b})
        for (auto& value : *v)
            value = rng() % 3 == 0 ? Int(0) : Int(boundary_int(rng) >> shift);
    std::array<Int, N> expected{}, got{};
    const bool expected_flag = flags<Int>([&] {
        acn::ring::mul<Int>(std::span<Int>(expected), std::span<const Int>(a), std::span<const Int>(b));
    });
    const bool got_flag = flags<Int>([&] {
        acn::ring::mul_fixed<N, Int>(std::span<Int>(got), std::span<const Int>(a), std::span<const Int>(b));
    });
    REQUIRE(got == expected);  // the same terms in the same order: equal words even after an overflow
    REQUIRE(got_flag == expected_flag);
}

}  // namespace

// #53: Acn<N, Checked> for N >= 8 multiplies with ring::mul_fixed.
TEST_CASE("ring::mul_fixed matches ring::mul in value and overflow flag", "[kernels][overflow]") {
    std::mt19937_64 rng(53);
    for (int round = 0; round < 2000; ++round) {
        check_mul_fixed<4, CheckedI64>(rng);
        check_mul_fixed<8, CheckedI64>(rng);
        check_mul_fixed<16, CheckedI64>(rng);
        check_mul_fixed<32, CheckedI64>(rng);
        check_mul_fixed<8, CheckedI128>(rng);
        check_mul_fixed<16, CheckedI128>(rng);
    }
}

namespace {

// A boundary value for Int, also near the i128 limits for CheckedI128.
template <class Int>
Int boundary_value(std::mt19937_64& rng) {
    const i64 v = boundary_int(rng);
    if constexpr (std::is_same_v<Int, CheckedI128>) {
        if (rng() % 2)
            return Int(static_cast<i128>(v) * (i128(1) << 64) + static_cast<i128>(rng() % 3));  // no -1: v = INT64_MIN would overflow
    }
    return Int(v);
}

template <std::size_t N, class Int>
void check_mul_by_sqrt2_fixed(std::mt19937_64& rng) {
    std::array<Int, N> a{};
    for (auto& value : a)
        value = rng() % 4 == 0 ? Int(0) : boundary_value<Int>(rng);
    std::array<Int, N> expected{}, scratch{}, got{};
    const bool expected_flag = flags<Int>([&] {
        acn::ring::mul_by_sqrt2<Int>(std::span<Int>(expected), std::span<const Int>(a), std::span<Int>(scratch));
    });
    const bool got_flag = flags<Int>([&] {
        acn::ring::mul_by_sqrt2_fixed<N, Int>(std::span<Int>(got), std::span<const Int>(a));
    });
    REQUIRE(got == expected);  // the same operations: equal words even after an overflow
    REQUIRE(got_flag == expected_flag);
}

#if defined(ACN_WITH_GMP)
// a + b and d += a*b for Acn<N, CheckedI64> whose k differ by an odd
// amount, against Acn<N, BigInt>: the same value whenever the flag is
// clear.
template <std::size_t N>
void check_odd_gap_sums(std::mt19937_64& rng) {
    using A = Acn<N, CheckedI64>;
    using B = Acn<N, acn::BigInt>;
    auto random = [&](ScaleExp k) {
        std::array<i64, N> c{};
        for (auto& value : c)
            value = rng() % 3 == 0 ? 0 : (rng() % 2 ? boundary_int(rng) : static_cast<i64>(rng() % 9) - 4);
        return A::from_ints(c, k);
    };
    const ScaleExp gap = static_cast<ScaleExp>(1 + 2 * (rng() % 4));
    const A a = random(0), b = random(gap), d = random(gap);
    A sum, acc = d;
    const bool flagged = flags<CheckedI64>([&] {
        add_into(sum, a, b);
        fma_into(acc, a, a);
    });
    if (!flagged) {
        REQUIRE(acn::promote(sum) == acn::promote(a) + acn::promote(b));
        B expected = acn::promote(d);
        fma_into(expected, acn::promote(a), acn::promote(a));
        REQUIRE(acn::promote(acc) == expected);
    }
}

#endif

}  // namespace

// Review of #43: Acn<N, Checked> for N >= 8 multiplies by sqrt(2) in the
// scale alignment with ring::mul_by_sqrt2_fixed.
TEST_CASE("ring::mul_by_sqrt2_fixed matches ring::mul_by_sqrt2 in value and overflow flag", "[kernels][overflow]") {
    std::mt19937_64 rng(4343);
    for (int round = 0; round < 3000; ++round) {
        check_mul_by_sqrt2_fixed<4, CheckedI64>(rng);
        check_mul_by_sqrt2_fixed<8, CheckedI64>(rng);
        check_mul_by_sqrt2_fixed<16, CheckedI64>(rng);
        check_mul_by_sqrt2_fixed<32, CheckedI64>(rng);
        check_mul_by_sqrt2_fixed<8, CheckedI128>(rng);
        check_mul_by_sqrt2_fixed<16, CheckedI128>(rng);
#if defined(ACN_WITH_GMP)
        check_odd_gap_sums<8>(rng);
        check_odd_gap_sums<16>(rng);
#endif
    }
}
