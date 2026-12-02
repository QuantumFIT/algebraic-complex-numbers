#pragma once

// Matrix<T>: dense, row-major, generic over AlgebraicComplex T (DESIGN.md
// §9). Owns its storage in a plain std::vector<T> -- there is no external
// "zero" pointer of the kind the prototype used (DESIGN.md §2.2 flags
// ComplexMatrix::zero as fragile and not copy-safe), so copy/move/
// assignment are all the compiler-generated defaults and are correct by
// construction, not by careful hand-written bookkeeping.
//
// operator* accumulates each output cell with repeated fma_into calls (one
// canonicalize per term), not the single-canonicalize-per-cell
// "fma_defer + one flush" PLAN.md §4.1/§9.1 describes -- that API is not
// implemented. Documented here as the concrete performance gap versus the
// design; correctness is unaffected.

#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "acn/concepts.hpp"
#include "acn/config.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

/// Dense row-major matrix over an AlgebraicComplex T; owns its storage.
template <AlgebraicComplex T>
class Matrix {
    std::vector<T> data_;
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;

public:
    Matrix() = default;

    /// rows x cols zero matrix; std::length_error if rows * cols overflows.
    Matrix(std::size_t rows, std::size_t cols)
        : data_(checked_product(rows, cols), T::zero()), rows_(rows), cols_(cols) {}

    /// n x n identity.
    static Matrix identity(std::size_t n) {
        Matrix result(n, n);
        for (std::size_t i = 0; i < n; ++i)
            result.at(i, i) = T::one();
        return result;
    }

    std::size_t rows() const { return rows_; }
    std::size_t cols() const { return cols_; }

    T& at(std::size_t r, std::size_t c) {
        ACN_ASSERT(r < rows_ && c < cols_);
        return data_[r * cols_ + c];
    }
    const T& at(std::size_t r, std::size_t c) const {
        ACN_ASSERT(r < rows_ && c < cols_);
        return data_[r * cols_ + c];
    }

    std::span<T> row(std::size_t r) {
        ACN_ASSERT(r < rows_);
        return std::span<T>(data_.data() + r * cols_, cols_);
    }
    std::span<const T> row(std::size_t r) const {
        ACN_ASSERT(r < rows_);
        return std::span<const T>(data_.data() + r * cols_, cols_);
    }

    friend bool operator==(const Matrix& a, const Matrix& b) {
        if (a.rows_ != b.rows_ || a.cols_ != b.cols_)
            return false;
        for (std::size_t i = 0; i < a.data_.size(); ++i)
            if (!(a.data_[i] == b.data_[i]))
                return false;
        return true;
    }

    /// Elementwise sum; std::invalid_argument unless the shapes are equal.
    Matrix operator+(const Matrix& other) const {
        ACN_REQUIRE(rows_ == other.rows_ && cols_ == other.cols_, std::invalid_argument,
                    "acn: matrix sum needs equal shapes");
        Matrix result(rows_, cols_);
        for (std::size_t i = 0; i < data_.size(); ++i)
            result.data_[i] = data_[i] + other.data_[i];
        return result;
    }

    /// Elementwise scalar multiply.
    // A zero entry (or scalar) leaves the result's zero: x * 0 == 0.
    Matrix operator*(const T& scalar) const {
        Matrix result(rows_, cols_);
        if (scalar.is_zero())
            return result;
        for (std::size_t i = 0; i < data_.size(); ++i)
            if (!data_[i].is_zero())
                result.data_[i] = data_[i] * scalar;
        return result;
    }

    /// Matrix product; std::invalid_argument unless cols() == other.rows().
    // Clifford+T matrices are sparse: when the product has more than one
    // column, each row's nonzero entries are listed once, and a row with
    // zeros visits only those (fma_into itself skips a zero entry of
    // other). A zero term changes nothing and cannot throw, so the cells
    // and their remaining terms are computed in the same order as by the
    // full loop, with the same results, overflow flag and exceptions.
    Matrix operator*(const Matrix& other) const {
        ACN_REQUIRE(cols_ == other.rows_, std::invalid_argument, "acn: matrix product needs matching inner dimensions");
        Matrix result(rows_, other.cols_);
        std::vector<std::size_t> nonzero;
        for (std::size_t r = 0; r < rows_; ++r) {
            bool sparse_row = false;
            if (other.cols_ > 1) {
                nonzero.clear();
                for (std::size_t k = 0; k < cols_; ++k)
                    if (!at(r, k).is_zero())
                        nonzero.push_back(k);
                if (nonzero.empty())
                    continue;
                sparse_row = nonzero.size() < cols_;
            }
            for (std::size_t c = 0; c < other.cols_; ++c) {
                T acc = T::zero();
                if (sparse_row) {
                    for (std::size_t k : nonzero)
                        fma_into(acc, at(r, k), other.at(k, c));
                } else {
                    for (std::size_t k = 0; k < cols_; ++k)
                        fma_into(acc, at(r, k), other.at(k, c));
                }
                result.at(r, c) = acc;
            }
        }
        return result;
    }

    /// Transpose.
    Matrix transpose() const {
        Matrix result(cols_, rows_);
        for (std::size_t r = 0; r < rows_; ++r)
            for (std::size_t c = 0; c < cols_; ++c)
                result.at(c, r) = at(r, c);
        return result;
    }

    /// Conjugate transpose.
    Matrix adjoint() const {
        Matrix result(cols_, rows_);
        for (std::size_t r = 0; r < rows_; ++r)
            for (std::size_t c = 0; c < cols_; ++c)
                result.at(c, r) = at(r, c).conj();
        return result;
    }

    /// Kronecker (tensor) product; std::length_error if its shape overflows.
    // A block of a zero entry, and a product with a zero entry of other,
    // stay zero without a multiplication (a product with zero cannot
    // overflow or throw).
    Matrix kron(const Matrix& other) const {
        Matrix result(checked_product(rows_, other.rows_), checked_product(cols_, other.cols_));
        for (std::size_t i = 0; i < rows_; ++i)
            for (std::size_t j = 0; j < cols_; ++j) {
                if (at(i, j).is_zero())
                    continue;
                for (std::size_t k = 0; k < other.rows_; ++k)
                    for (std::size_t l = 0; l < other.cols_; ++l)
                        if (!other.at(k, l).is_zero())
                            mul_into(result.at(i * other.rows_ + k, j * other.cols_ + l), at(i, j), other.at(k, l));
            }
        return result;
    }

    /// Relabels qubits: qubit i of the result is qubit perm[i] of this.
    /// Qubits are numbered as in gates.hpp and kron(): qubit 0 is the most
    /// significant bit of a basis-state index, so (A_0 kron ... kron A_{q-1})
    /// becomes (A_perm[0] kron ... kron A_perm[q-1]). this must be a 2^q x 1
    /// state vector or a 2^q x 2^q operator with q == perm.size(), and perm
    /// a permutation of 0..q-1 (std::invalid_argument otherwise). The result
    /// has the shape of this.
    // Relabels qubit indices: perm.size() == q, rows_ == 2^q, and cols_ is
    // either 1 (a state vector -- only the row/qubit index is permuted) or
    // rows_ (a square operator -- both row and column indices are, since
    // an operator's bra and ket both live in the same permuted qubit
    // space). perm[i] names which *original* qubit becomes qubit i in the
    // result. Qubit i is bit q-1-i of an index (MSB-first, the convention
    // of gates.hpp and kron), so bit q-1-i of a permuted index is bit
    // q-1-perm[i] of the original.
    //
    // result is always constructed as (rows_, cols_) -- the exact same
    // shape as `this` -- never (cols_, rows_). PLAN.md §9.1 flags a
    // prototype bug where the result was constructed with width/height
    // swapped; for a square operator that bug is invisible (both are
    // equal), so test_matrix.cpp specifically exercises the cols_==1
    // (state vector, generally non-square as a 2^q x 1 matrix) case,
    // which is exactly where a width/height swap would corrupt the shape
    // rather than just silently transposing a square result.
    Matrix apply_qubit_permutation(std::span<const std::size_t> perm) const {
        check_qubit_permutation(perm);
        Matrix result(rows_, cols_);
        for (std::size_t a = 0; a < rows_; ++a) {
            std::size_t pa = permute_bits(a, perm);
            if (cols_ == 1) {
                result.at(pa, 0) = at(a, 0);
            } else {
                for (std::size_t b = 0; b < cols_; ++b) {
                    std::size_t pb = permute_bits(b, perm);
                    result.at(pa, pb) = at(a, b);
                }
            }
        }
        return result;
    }

private:
    // a * b for a shape: a product that wrapped would allocate too few
    // elements, which at() then indexes out of bounds.
    static std::size_t checked_product(std::size_t a, std::size_t b) {
        std::size_t product;
        ACN_REQUIRE(!__builtin_mul_overflow(a, b, &product), std::length_error,
                    "acn: matrix size overflows std::size_t");
        return product;
    }

    // apply_qubit_permutation's preconditions, checked in every build:
    // otherwise a repeated entry silently drops amplitudes, an entry >= q
    // reads a bit that is no qubit (a UB shift from 64 on), and a wrong
    // shape writes out of bounds.
    void check_qubit_permutation(std::span<const std::size_t> perm) const {
        const std::size_t q = perm.size();
        ACN_REQUIRE(q < static_cast<std::size_t>(std::numeric_limits<std::size_t>::digits) &&
                        (std::size_t{1} << q) == rows_ && (cols_ == 1 || cols_ == rows_),
                    std::invalid_argument,
                    "acn: apply_qubit_permutation needs a 2^q x 1 or 2^q x 2^q matrix, q = perm.size()");
        std::size_t seen = 0;  // bit p: p occurred in perm (q < digits, so p fits)
        for (std::size_t p : perm) {
            ACN_REQUIRE(p < q && ((seen >> p) & std::size_t{1}) == 0, std::invalid_argument,
                        "acn: apply_qubit_permutation needs a permutation of 0..q-1");
            seen |= std::size_t{1} << p;
        }
    }

    // Qubit i is bit q-1-i (MSB-first): bit q-1-i of the result is bit
    // q-1-perm[i] of x. perm has been checked, so every shift is < q.
    static std::size_t permute_bits(std::size_t x, std::span<const std::size_t> perm) {
        const std::size_t top = perm.size() - 1;
        std::size_t result = 0;
        for (std::size_t i = 0; i < perm.size(); ++i)
            result |= ((x >> (top - perm[i])) & std::size_t{1}) << (top - i);
        return result;
    }
};

}  // namespace acn
