#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

using acn::Acn;
using acn::CheckedI64;
using acn::i64;
using acn::Matrix;

using Acn4 = Acn<4, CheckedI64>;
using Mat = Matrix<Acn4>;

namespace {

// factors[0] kron factors[1] kron ...: factors[0] acts on qubit 0.
Mat kron_all(const std::vector<Mat>& factors) {
    Mat result = factors.front();
    for (std::size_t i = 1; i < factors.size(); ++i)
        result = result.kron(factors[i]);
    return result;
}

// The operator P with P|x_0 ... x_{q-1}> = |x_perm[0] ... x_perm[q-1]>
// (qubit 0 first, as kron), built from adjacent SWAP gates, independently
// of apply_qubit_permutation.
Mat permutation_operator(const std::vector<std::size_t>& perm) {
    const std::size_t q = perm.size();
    std::vector<std::size_t> slots(q);  // slots[i]: the original qubit now at position i
    std::iota(slots.begin(), slots.end(), std::size_t{0});
    Mat p = Mat::identity(std::size_t{1} << q);
    for (std::size_t i = 0; i < q; ++i) {
        auto j = static_cast<std::size_t>(std::find(slots.begin(), slots.end(), perm[i]) - slots.begin());
        for (; j > i; --j) {  // swap positions j-1 and j
            Mat swap = Mat::identity(std::size_t{1} << (j - 1))
                           .kron(acn::gates::SWAP<4>())
                           .kron(Mat::identity(std::size_t{1} << (q - j - 1)));
            p = swap * p;
            std::swap(slots[j - 1], slots[j]);
        }
    }
    return p;
}

Acn4 random_acn(std::mt19937_64& rng, i64 bound = 4) {
    std::uniform_int_distribution<i64> dist(-bound, bound);
    std::array<i64, 4> coeffs{dist(rng), dist(rng), dist(rng), dist(rng)};
    return Acn4::from_ints(coeffs, 0);
}

Mat random_matrix(std::mt19937_64& rng, std::size_t rows, std::size_t cols, i64 bound = 3) {
    Mat m(rows, cols);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c)
            m.at(r, c) = random_acn(rng, bound);
    return m;
}

// Naive matrix multiply via plain +/*, independent of Matrix::operator*'s
// fma_into-based implementation.
Mat naive_multiply(const Mat& a, const Mat& b) {
    REQUIRE(a.cols() == b.rows());
    Mat result(a.rows(), b.cols());
    for (std::size_t r = 0; r < a.rows(); ++r) {
        for (std::size_t c = 0; c < b.cols(); ++c) {
            Acn4 acc = Acn4::zero();
            for (std::size_t k = 0; k < a.cols(); ++k)
                acc = acc + a.at(r, k) * b.at(k, c);
            result.at(r, c) = acc;
        }
    }
    return result;
}

}  // namespace

TEST_CASE("Matrix construction, at(), identity", "[matrix]") {
    Mat m(2, 3);
    REQUIRE(m.rows() == 2);
    REQUIRE(m.cols() == 3);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            REQUIRE(m.at(r, c).is_zero());

    auto id = Mat::identity(3);
    for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            REQUIRE(id.at(r, c) == (r == c ? Acn4::one() : Acn4::zero()));
}

TEST_CASE("Matrix copy and move semantics are correct by construction", "[matrix]") {
    std::mt19937_64 rng(1);
    Mat original = random_matrix(rng, 3, 3);

    Mat copy = original;
    copy.at(0, 0) = copy.at(0, 0) + Acn4::one();
    REQUIRE_FALSE(copy.at(0, 0) == original.at(0, 0));  // deep copy, not aliased

    Mat moved = std::move(copy);
    REQUIRE(moved.rows() == 3);
    REQUIRE(moved.cols() == 3);

    Mat assigned;
    assigned = original;
    REQUIRE(assigned == original);
    assigned.at(1, 1) = assigned.at(1, 1) + Acn4::one();
    REQUIRE_FALSE(assigned == original);
}

TEST_CASE("operator* matches a naive +/* implementation", "[matrix]") {
    std::mt19937_64 rng(2);
    for (int trial = 0; trial < 30; ++trial) {
        auto a = random_matrix(rng, 3, 4);
        auto b = random_matrix(rng, 4, 2);
        REQUIRE(a * b == naive_multiply(a, b));
    }
}

// M1 (#14): operator* accumulates from a zero cell with fma_into, which used
// to align the first product to the zero accumulator's k = 0, and every
// later zero term to the accumulator's k.
TEST_CASE("operator* does not align products to zero cells or zero terms", "[matrix][overflow]") {
    volatile acn::ScaleExp k_mid = -64, k_tiny = 124;
    Mat d(1, 1);
    d.at(0, 0) = Acn4::from_ints({1, 0, 0, 0}, k_mid);  // 2^32
    Mat row(1, 2), col(2, 1);
    row.at(0, 0) = Acn4::from_ints({3, 0, 0, 0}, 0);
    col.at(0, 0) = Acn4::one();
    col.at(1, 0) = Acn4::from_ints({1, 0, 0, 0}, k_tiny);  // 2^-62; row's 0 multiplies it
    CheckedI64::clear_overflow();
    REQUIRE((d * d).at(0, 0) == Acn4::from_ints({1, 0, 0, 0}, -128));  // 2^64
    REQUIRE((row * col).at(0, 0) == Acn4::from_ints({3, 0, 0, 0}, 0));
    REQUIRE_FALSE(CheckedI64::overflow_seen());
    CheckedI64::clear_overflow();
}

TEST_CASE("identity is a multiplicative identity", "[matrix]") {
    std::mt19937_64 rng(3);
    auto a = random_matrix(rng, 4, 4);
    auto id = Mat::identity(4);
    REQUIRE(a * id == a);
    REQUIRE(id * a == a);
}

TEST_CASE("matrix multiplication is associative", "[matrix]") {
    std::mt19937_64 rng(4);
    auto a = random_matrix(rng, 2, 3);
    auto b = random_matrix(rng, 3, 3);
    auto c = random_matrix(rng, 3, 2);
    REQUIRE((a * b) * c == a * (b * c));
}

TEST_CASE("transpose is an involution and matches the definition", "[matrix]") {
    std::mt19937_64 rng(5);
    auto a = random_matrix(rng, 2, 3);
    auto t = a.transpose();
    REQUIRE(t.rows() == 3);
    REQUIRE(t.cols() == 2);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            REQUIRE(t.at(c, r) == a.at(r, c));
    REQUIRE(t.transpose() == a);
}

TEST_CASE("adjoint is conjugate-transpose and (A B)^dagger == B^dagger A^dagger", "[matrix]") {
    std::mt19937_64 rng(6);
    auto a = random_matrix(rng, 2, 3);
    for (std::size_t r = 0; r < 2; ++r)
        for (std::size_t c = 0; c < 3; ++c)
            REQUIRE(a.adjoint().at(c, r) == a.at(r, c).conj());

    auto b = random_matrix(rng, 3, 2);
    REQUIRE((a * b).adjoint() == b.adjoint() * a.adjoint());
}

TEST_CASE("a simple unitary built by hand satisfies U U^dagger == I", "[matrix]") {
    // The Hadamard-like matrix (1/sqrt2)[[1,1],[1,-1]] over Acn<4>, built
    // directly here rather than with gates::H, so this tests Matrix alone.
    auto s = Acn4::inv_sqrt2();
    Mat h(2, 2);
    h.at(0, 0) = s;
    h.at(0, 1) = s;
    h.at(1, 0) = s;
    h.at(1, 1) = -s;

    REQUIRE(h * h.adjoint() == Mat::identity(2));
    REQUIRE(h.adjoint() * h == Mat::identity(2));
}

TEST_CASE("kron has the right shape and matches the definition", "[matrix]") {
    std::mt19937_64 rng(7);
    auto a = random_matrix(rng, 2, 2);
    auto b = random_matrix(rng, 2, 3);
    auto k = a.kron(b);
    REQUIRE(k.rows() == 4);
    REQUIRE(k.cols() == 6);
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j)
            for (std::size_t kk = 0; kk < 2; ++kk)
                for (std::size_t l = 0; l < 3; ++l)
                    REQUIRE(k.at(i * 2 + kk, j * 3 + l) == a.at(i, j) * b.at(kk, l));
}

TEST_CASE("kron satisfies the mixed-product property (A kron B)(C kron D) == (AC) kron (BD)", "[matrix]") {
    std::mt19937_64 rng(70);
    auto a = random_matrix(rng, 2, 2);
    auto b = random_matrix(rng, 2, 2);
    auto c = random_matrix(rng, 2, 2);
    auto d = random_matrix(rng, 2, 2);
    REQUIRE(a.kron(b) * c.kron(d) == (a * c).kron(b * d));
}

TEST_CASE("identity kron identity is the larger identity", "[matrix]") {
    auto id2 = Mat::identity(2);
    REQUIRE(id2.kron(id2) == Mat::identity(4));
}

TEST_CASE("apply_qubit_permutation on a square 2-qubit operator: identity permutation is a no-op",
          "[matrix]") {
    std::mt19937_64 rng(8);
    auto a = random_matrix(rng, 4, 4);
    std::array<std::size_t, 2> perm{0, 1};
    REQUIRE(a.apply_qubit_permutation(perm) == a);
}

TEST_CASE("apply_qubit_permutation never swaps width/height (state-vector case)", "[matrix]") {
    // A 2-qubit state vector is 4x1, not square -- exactly the shape where
    // PLAN.md's flagged prototype bug (constructing the result with
    // width/height swapped) would be observable rather than silently
    // invisible.
    Mat state(4, 1);
    state.at(0, 0) = Acn4::from_ints({1, 0, 0, 0}, 0);
    state.at(1, 0) = Acn4::from_ints({2, 0, 0, 0}, 0);
    state.at(2, 0) = Acn4::from_ints({3, 0, 0, 0}, 0);
    state.at(3, 0) = Acn4::from_ints({4, 0, 0, 0}, 0);

    std::array<std::size_t, 2> swap_perm{1, 0};  // swap qubit 0 and qubit 1
    auto permuted = state.apply_qubit_permutation(swap_perm);

    REQUIRE(permuted.rows() == 4);  // NOT 1 -- the exact bug this guards against
    REQUIRE(permuted.cols() == 1);

    // Swapping two qubits on a state vector swaps basis states |01> and
    // |10> (indices 1 and 2) and fixes |00>, |11> (indices 0, 3) -- the
    // standard 2-qubit SWAP permutation.
    REQUIRE(permuted.at(0, 0) == state.at(0, 0));
    REQUIRE(permuted.at(1, 0) == state.at(2, 0));
    REQUIRE(permuted.at(2, 0) == state.at(1, 0));
    REQUIRE(permuted.at(3, 0) == state.at(3, 0));
}

TEST_CASE("apply_qubit_permutation on a square operator matches conjugation by the same permutation",
          "[matrix]") {
    std::mt19937_64 rng(9);
    auto a = random_matrix(rng, 4, 4);
    std::array<std::size_t, 2> swap_perm{1, 0};
    auto permuted = a.apply_qubit_permutation(swap_perm);

    REQUIRE(permuted.rows() == 4);
    REQUIRE(permuted.cols() == 4);
    // Cross-check against the same index map used for the state-vector
    // test: (0,1,2,3) -> (0,2,1,3) on both row and column.
    std::array<std::size_t, 4> mapped{0, 2, 1, 3};
    for (std::size_t r = 0; r < 4; ++r)
        for (std::size_t c = 0; c < 4; ++c)
            REQUIRE(permuted.at(mapped[r], mapped[c]) == a.at(r, c));
}

// M3 (#16): apply_qubit_permutation numbered qubits LSB-first, while
// gates.hpp and kron number them MSB-first (qubit 0 is the most significant
// bit of an index). The two readings agree only for 2 qubits, so with 3 or
// more it relabeled the wrong qubits.
TEST_CASE("apply_qubit_permutation turns the kron product of factors A_i into that of the A_perm(i)",
          "[matrix][permutation]") {
    std::mt19937_64 rng(16);
    for (std::size_t q : {std::size_t{3}, std::size_t{4}}) {
        std::vector<std::size_t> perm(q);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        do {
            std::vector<Mat> ops, states, permuted_ops, permuted_states;
            for (std::size_t i = 0; i < q; ++i) {
                ops.push_back(random_matrix(rng, 2, 2));
                states.push_back(random_matrix(rng, 2, 1));
            }
            for (std::size_t i = 0; i < q; ++i) {
                permuted_ops.push_back(ops[perm[i]]);
                permuted_states.push_back(states[perm[i]]);
            }
            INFO("q = " << q << ", perm = " << ::Catch::Detail::stringify(perm));
            REQUIRE(kron_all(ops).apply_qubit_permutation(perm) == kron_all(permuted_ops));
            REQUIRE(kron_all(states).apply_qubit_permutation(perm) == kron_all(permuted_states));
        } while (std::next_permutation(perm.begin(), perm.end()));
    }
}

TEST_CASE("apply_qubit_permutation equals conjugation by the SWAP network of perm", "[matrix][permutation]") {
    std::mt19937_64 rng(160);
    for (std::size_t q : {std::size_t{3}, std::size_t{4}}) {
        const std::size_t dim = std::size_t{1} << q;
        std::vector<std::size_t> perm(q);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        do {
            const Mat p = permutation_operator(perm);
            const Mat u = random_matrix(rng, dim, dim);  // entangling, not a kron product
            const Mat v = random_matrix(rng, dim, 1);
            INFO("q = " << q << ", perm = " << ::Catch::Detail::stringify(perm));
            REQUIRE(u.apply_qubit_permutation(perm) == p * u * p.adjoint());
            REQUIRE(v.apply_qubit_permutation(perm) == p * v);
        } while (std::next_permutation(perm.begin(), perm.end()));
    }
}

TEST_CASE("apply_qubit_permutation on random permutations of 6 qubits", "[matrix][permutation]") {
    std::mt19937_64 rng(1600);
    const std::size_t q = 6;
    for (int trial = 0; trial < 10; ++trial) {
        std::vector<std::size_t> perm(q);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<Mat> ops, states, permuted_ops, permuted_states;
        for (std::size_t i = 0; i < q; ++i) {
            ops.push_back(random_matrix(rng, 2, 2, 1));
            states.push_back(random_matrix(rng, 2, 1, 1));
        }
        for (std::size_t i = 0; i < q; ++i) {
            permuted_ops.push_back(ops[perm[i]]);
            permuted_states.push_back(states[perm[i]]);
        }
        INFO("perm = " << ::Catch::Detail::stringify(perm));
        REQUIRE(kron_all(ops).apply_qubit_permutation(perm) == kron_all(permuted_ops));
        REQUIRE(kron_all(states).apply_qubit_permutation(perm) == kron_all(permuted_states));
        // Relabeling a dense operator by perm and then by its inverse is the identity.
        std::vector<std::size_t> inverse(q);
        for (std::size_t i = 0; i < q; ++i)
            inverse[perm[i]] = i;
        const Mat u = random_matrix(rng, std::size_t{1} << q, std::size_t{1} << q);
        REQUIRE(u.apply_qubit_permutation(perm).apply_qubit_permutation(inverse) == u);
    }
}

namespace {

// apply_qubit_permutation by its definition, cell by cell: bit q-1-i of a
// permuted index is bit q-1-perm[i] of the original one (qubit 0 is the
// most significant bit), built one bit at a time with no shared index map.
template <class T>
Matrix<T> reference_permutation(const Matrix<T>& m, const std::vector<std::size_t>& perm) {
    const std::size_t q = perm.size();
    auto permuted = [&](std::size_t x) {
        std::size_t result = 0;
        for (std::size_t i = 0; i < q; ++i)
            if ((x >> (q - 1 - perm[i])) & 1)
                result |= std::size_t{1} << (q - 1 - i);
        return result;
    };
    Matrix<T> result(m.rows(), m.cols());
    for (std::size_t r = 0; r < m.rows(); ++r)
        for (std::size_t c = 0; c < m.cols(); ++c)
            result.at(permuted(r), m.cols() == 1 ? 0 : permuted(c)) = m.at(r, c);
    return result;
}

// A matrix whose cells all differ, so a cell written to the wrong place shows.
template <class T>
Matrix<T> distinct_cells(std::size_t rows, std::size_t cols, acn::u32 n) {
    Matrix<T> m(rows, cols);
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t c = 0; c < cols; ++c) {
            std::vector<i64> coeffs(n, 0);
            coeffs[0] = static_cast<i64>(r * cols + c) + 1;
            coeffs[n - 1] = static_cast<i64>(r) - static_cast<i64>(c);
            if constexpr (std::is_same_v<T, Acn4>)
                m.at(r, c) = Acn4::from_ints({coeffs[0], coeffs[1], coeffs[2], coeffs[3]}, 0);
            else
                m.at(r, c) = T::from_ints(n, coeffs, 1);
        }
    return m;
}

template <class T>
void require_permutation_matches_reference(acn::u32 n) {
    std::mt19937_64 rng(55);
    for (std::size_t q = 0; q <= 6; ++q) {
        const std::size_t dim = std::size_t{1} << q;
        const Matrix<T> state = distinct_cells<T>(dim, 1, n);
        const Matrix<T> op = distinct_cells<T>(dim, dim, n);
        std::vector<std::size_t> perm(q);
        std::iota(perm.begin(), perm.end(), std::size_t{0});
        for (int trial = 0; trial < (q <= 4 ? 24 : 6); ++trial) {
            INFO("q = " << q << ", perm = " << ::Catch::Detail::stringify(perm));
            REQUIRE(state.apply_qubit_permutation(perm) == reference_permutation(state, perm));
            if (q > 0)
                REQUIRE(op.apply_qubit_permutation(perm) == reference_permutation(op, perm));
            std::shuffle(perm.begin(), perm.end(), rng);
        }
    }
}

}  // namespace

// #55: the index map is computed once per call rather than per cell.
TEST_CASE("apply_qubit_permutation matches a cell-by-cell reference", "[matrix][permutation]") {
    require_permutation_matches_reference<Acn4>(4);
    require_permutation_matches_reference<acn::AcnDyn<CheckedI64>>(16);
}

TEST_CASE("apply_qubit_permutation relabels CNOT, Toffoli and a basis state on 3 qubits",
          "[matrix][permutation]") {
    namespace gates = acn::gates;
    const Mat id2 = Mat::identity(2);

    // CNOT(q0 -> q1) kron I relabeled by {0,2,1} is CNOT(q0 -> q2).
    const Mat cnot01 = gates::CNOT<4>().kron(id2);
    const Mat swap12 = id2.kron(gates::SWAP<4>());
    REQUIRE(cnot01.apply_qubit_permutation(std::array<std::size_t, 3>{0, 2, 1}) == swap12 * cnot01 * swap12);

    // Toffoli (controls q0, q1; target q2) relabeled by {1,2,0}: controls q0
    // and q2 (old q1 and q0), target q1 (old q2), i.e. it swaps |101> and |111>.
    Mat expected = Mat::identity(8);
    expected.at(5, 5) = Acn4::zero();
    expected.at(7, 7) = Acn4::zero();
    expected.at(5, 7) = Acn4::one();
    expected.at(7, 5) = Acn4::one();
    REQUIRE(gates::Toffoli<4>().apply_qubit_permutation(std::array<std::size_t, 3>{1, 2, 0}) == expected);

    // |110> with qubits 1 and 2 exchanged is |101>.
    Mat state(8, 1);
    state.at(6, 0) = Acn4::one();
    Mat moved(8, 1);
    moved.at(5, 0) = Acn4::one();
    REQUIRE(state.apply_qubit_permutation(std::array<std::size_t, 3>{0, 2, 1}) == moved);
}

TEST_CASE("apply_qubit_permutation rejects anything but a permutation of the qubits",
          "[matrix][permutation]") {
    Mat state(4, 1);
    for (std::size_t r = 0; r < 4; ++r)
        state.at(r, 0) = Acn4::from_ints({static_cast<i64>(r) + 1, 0, 0, 0}, 0);

    // Repeated or out-of-range entries: {0,0} used to drop amplitudes, {0,64}
    // shifted by 64.
    for (auto perm : {std::array<std::size_t, 2>{0, 0}, std::array<std::size_t, 2>{1, 1},
                      std::array<std::size_t, 2>{0, 2}, std::array<std::size_t, 2>{0, 5},
                      std::array<std::size_t, 2>{0, 64}, std::array<std::size_t, 2>{2, 0},
                      std::array<std::size_t, 2>{0, ~std::size_t{0}}}) {
        INFO("perm = {" << perm[0] << ", " << perm[1] << "}");
        REQUIRE_THROWS_AS(state.apply_qubit_permutation(perm), std::invalid_argument);
    }

    // perm.size() is not the number of qubits.
    REQUIRE_THROWS_AS(state.apply_qubit_permutation(std::array<std::size_t, 1>{0}), std::invalid_argument);
    REQUIRE_THROWS_AS(state.apply_qubit_permutation(std::array<std::size_t, 3>{0, 1, 2}), std::invalid_argument);
    std::vector<std::size_t> wide(64);  // 2^64 rows: the size check must not shift by 64
    std::iota(wide.begin(), wide.end(), std::size_t{0});
    REQUIRE_THROWS_AS(state.apply_qubit_permutation(wide), std::invalid_argument);

    // Neither a 2^q x 1 state vector nor a 2^q x 2^q operator.
    const std::array<std::size_t, 2> swap{1, 0};
    REQUIRE_THROWS_AS(Mat(4, 2).apply_qubit_permutation(swap), std::invalid_argument);
    REQUIRE_THROWS_AS(Mat(3, 1).apply_qubit_permutation(swap), std::invalid_argument);
    REQUIRE_THROWS_AS(Mat(2, 4).apply_qubit_permutation(std::array<std::size_t, 1>{0}), std::invalid_argument);
    REQUIRE_THROWS_WITH(state.apply_qubit_permutation(std::array<std::size_t, 2>{0, 0}),
                        Catch::Contains("acn: apply_qubit_permutation"));

    // A valid permutation still works, and zero qubits is a 1 x 1 matrix.
    REQUIRE(state.apply_qubit_permutation(swap).at(1, 0) == state.at(2, 0));
    Mat scalar(1, 1);
    scalar.at(0, 0) = Acn4::imag();
    REQUIRE(scalar.apply_qubit_permutation(std::span<const std::size_t>()) == scalar);
}

// Review of #36: the shape checks of + and * were asserts only, so in
// Release a product with mismatched inner dimensions read out of bounds.
TEST_CASE("Matrix + and * of mismatched shapes throw std::invalid_argument", "[matrix]") {
    volatile std::size_t two = 2;
    const Mat a(two, 3), b(two, two);
    REQUIRE_THROWS_AS(a * b, std::invalid_argument);
    REQUIRE_THROWS_AS(a + b, std::invalid_argument);
    REQUIRE_THROWS_AS(b + Mat(3, two), std::invalid_argument);
    REQUIRE_THROWS_WITH(a * b, Catch::Contains("acn: matrix product"));
    REQUIRE((b * a).rows() == 2);
    REQUIRE((b * a).cols() == 3);
    REQUIRE((a + a) == a);  // zero matrices
}

// L10 (#36): rows * cols wrapped around, so Matrix(2^32, 2^32) held no
// elements at all and at(5, 7) wrote out of bounds.
TEST_CASE("Matrix shapes whose element count overflows size_t throw std::length_error", "[matrix]") {
    // 2^32 on a 64-bit size_t; volatile keeps the shapes runtime values.
    volatile std::size_t half = std::size_t{1} << (std::numeric_limits<std::size_t>::digits / 2);
    const std::size_t max = std::numeric_limits<std::size_t>::max();
    REQUIRE_THROWS_AS(Mat(half, half), std::length_error);
    REQUIRE_THROWS_AS(Mat(half * 2, half / 2), std::length_error);  // exactly 2^64
    REQUIRE_THROWS_AS(Mat(max, 2), std::length_error);
    REQUIRE_THROWS_WITH(Mat(half, half), Catch::Contains("acn: matrix size overflows"));

    // kron multiplies the dimensions; empty operands allocate nothing.
    const std::size_t top_bit = std::size_t{1} << (std::numeric_limits<std::size_t>::digits - 1);
    REQUIRE_THROWS_AS(Mat(2, 0).kron(Mat(top_bit, 0)), std::length_error);
    REQUIRE_THROWS_AS(Mat(0, 2).kron(Mat(0, top_bit)), std::length_error);
    // So does a product of a tall and a wide empty matrix.
    REQUIRE_THROWS_AS(Mat(half, 0) * Mat(0, half), std::length_error);

    // Shapes that fit are unchanged, empty ones included (kron's loops run
    // over the left operand's rows, so that one stays short).
    REQUIRE(Mat(half, 0).rows() == half);
    REQUIRE(Mat(1, 0).kron(Mat(top_bit, 0)).rows() == top_bit);
    REQUIRE(Mat(2, 3).kron(Mat(5, 7)).cols() == 21);
}
