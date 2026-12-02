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
#include <utility>
#include <vector>

#include "acn/concepts.hpp"
#include "acn/config.hpp"
#include "acn/types.hpp"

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
    // A zero entry (or scalar) gives a zero cell without a multiplication
    // (see shared_precision).
    Matrix operator*(const T& scalar) const {
        const u32 n = shared_precision(data_, std::span<const T>(&scalar, 1));
        Matrix result(rows_, cols_, zero_at(n));
        for (std::size_t i = 0; i < data_.size(); ++i) {
            if (data_[i].is_zero() || scalar.is_zero()) {
                if (n == 0)
                    set_zero_product(result.data_[i], data_[i], scalar);
            } else {
                result.data_[i] = data_[i] * scalar;
            }
        }
        return result;
    }

    /// Matrix product; std::invalid_argument unless cols() == other.rows().
    // Clifford+T matrices and states are sparse, so zero terms are skipped
    // (for AcnDyn only when every entry of both factors has one precision,
    // see shared_precision). A zero term changes nothing and cannot
    // throw, so the cells and their remaining terms are computed in the
    // same order as by the full loop, with the same results, overflow flag
    // and exceptions.
    Matrix operator*(const Matrix& other) const {
        ACN_REQUIRE(cols_ == other.rows_, std::invalid_argument, "acn: matrix product needs matching inner dimensions");
        // With no terms (cols_ == 0), both are empty: every cell is zero at
        // precision 1.
        const u32 n = shared_precision(data_, other.data_);
        const T zero = zero_at(n);
        Matrix result(rows_, other.cols_, zero);
        product_into(result, other, zero, /*skip_zeros=*/n != 0);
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
    // A product with a zero entry is a zero cell without a multiplication,
    // and a zero entry of this leaves its whole block zero (see
    // shared_precision).
    Matrix kron(const Matrix& other) const {
        const u32 n = shared_precision(data_, other.data_);
        Matrix result(checked_product(rows_, other.rows_), checked_product(cols_, other.cols_), zero_at(n));
        for (std::size_t i = 0; i < rows_; ++i)
            for (std::size_t j = 0; j < cols_; ++j) {
                const T& x = at(i, j);
                const bool x_zero = x.is_zero();
                if (x_zero && n != 0)
                    continue;
                for (std::size_t k = 0; k < other.rows_; ++k)
                    for (std::size_t l = 0; l < other.cols_; ++l) {
                        T& cell = result.at(i * other.rows_ + k, j * other.cols_ + l);
                        const T& y = other.at(k, l);
                        if (x_zero || y.is_zero()) {
                            if (n == 0)
                                set_zero_product(cell, x, y);
                        } else {
                            mul_into(cell, x, y);
                        }
                    }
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
    //
    // A square operator permutes its rows and its columns by the same
    // index map, computed once (O(rows * q)) rather than once per cell
    // (O(rows * cols * q)). A state vector needs each index once.
    Matrix apply_qubit_permutation(std::span<const std::size_t> perm) const {
        check_qubit_permutation(perm);
        Matrix result(rows_, cols_);
        if (cols_ == 1) {
            for (std::size_t a = 0; a < rows_; ++a)
                result.at(permute_bits(a, perm), 0) = at(a, 0);
            return result;
        }
        std::vector<std::size_t> index_map(rows_);
        for (std::size_t a = 0; a < rows_; ++a)
            index_map[a] = permute_bits(a, perm);
        for (std::size_t a = 0; a < rows_; ++a) {
            const std::size_t pa = index_map[a];
            for (std::size_t b = 0; b < cols_; ++b)
                result.at(pa, index_map[b]) = at(a, b);
        }
        return result;
    }

private:
    // rows x cols, every cell a copy of fill.
    Matrix(std::size_t rows, std::size_t cols, const T& fill)
        : data_(checked_product(rows, cols), fill), rows_(rows), cols_(cols) {}

    // Zero terms. For Acn<N> zero is neutral: x * 0 is the result's zero,
    // and d += x*0 leaves d. AcnDyn computes x * y and d += x*y at the
    // largest operand precision, a zero's included, so x * 0 is the zero at
    // the larger precision, and d += x*0 widens d. That shows in
    // precision() and the serialized form, and fma_into's later terms are
    // summed at the higher precision, where (from n = 2 to 4) the
    // intermediate values, and so the overflow flag, can differ. Nothing
    // is computed for a zero term, nothing that can overflow or throw (a
    // zero's k is 0).
    //
    // shared_precision(a, b) is 1 for Acn<N>. For AcnDyn it is the
    // precision n of every entry of a and b, or 0 if they differ or both
    // are empty. When it is not 0, zero terms are skipped and every zero
    // cell is zero_at(n), as the full loops give it. When it is 0, the
    // products compute the zero cells one by one (set_zero_product), and
    // operator* runs its full loop.
    static u32 shared_precision(std::span<const T> a, std::span<const T> b) {
        if constexpr (detail::RuntimePrecision<T>) {
            if (a.empty() && b.empty())
                return 0;
            const u32 n = a.empty() ? b.front().precision() : a.front().precision();
            for (const T& x : a)
                if (x.precision() != n)
                    return 0;
            for (const T& x : b)
                if (x.precision() != n)
                    return 0;
            return n;
        } else {
            return 1;
        }
    }

    // The zero at precision n (AcnDyn, n != 0), or T::zero().
    static T zero_at(u32 n) {
        if constexpr (detail::RuntimePrecision<T>) {
            if (n != 0)
                return T::zero(n);
        }
        return T::zero();
    }

    // cell = x * y for a zero x or y, where cell is a zero of the result.
    static void set_zero_product(T& cell, const T& x, const T& y) {
        if constexpr (detail::RuntimePrecision<T>)
            cell = T::zero(x.precision() > y.precision() ? x.precision() : y.precision());
    }

    // this * other into result, whose cells are all zero; each cell's sum
    // starts from zero. Every cell sums the terms k of one list, in order:
    // all k, or with skip_zeros only the nonzero ones (see
    // shared_precision). A matrix-vector product lists the vector's nonzero
    // entries once, for every row. A product with more columns lists each
    // row's nonzero entries once, and a row of zeros is left out (fma_into
    // itself returns at once for a zero entry of other). A list of all k
    // runs as a plain loop, over a pointer into the row and an offset into
    // the column: indexed by k, GCC 13 and 15 recompute r * cols_ + k and
    // reload the row's base from the stack for every term, which a sparse
    // matrix times a dense vector pays once per zero entry (#44). A column
    // pointer would step past the end of other after the last term. These
    // two are the only fma_into call sites: with a third, GCC stops
    // inlining it (dense products 0.8x).
    // For AcnDyn with every entry at precision n, zero is zero_at(n), where
    // the full loop's accumulator is after its first term, and a zero term
    // changes neither its value nor its precision, so the cells and their
    // remaining terms are computed as by the full loop.
    void product_into(Matrix& result, const Matrix& other, const T& zero, bool skip_zeros) const {
        if (other.cols_ == 0)
            return;
        std::vector<std::size_t> terms;
        const bool row_lists = skip_zeros && other.cols_ > 1;
        if (!row_lists) {
            for (std::size_t k = 0; k < cols_; ++k)
                if (!skip_zeros || !other.at(k, 0).is_zero())
                    terms.push_back(k);
            if (terms.empty())
                return;
        }
        for (std::size_t r = 0; r < rows_; ++r) {
            if (row_lists) {
                terms.clear();
                for (std::size_t k = 0; k < cols_; ++k)
                    if (!at(r, k).is_zero())
                        terms.push_back(k);
                if (terms.empty())
                    continue;
            }
            const bool all_terms = terms.size() == cols_;
            for (std::size_t c = 0; c < other.cols_; ++c) {
                T acc = zero;
                if (!all_terms) {
                    for (std::size_t k : terms)
                        fma_into(acc, at(r, k), other.at(k, c));
                } else {
                    const T* x = &at(r, 0);
                    const T* const end = x + cols_;
                    const T* const col = &other.at(0, c);
                    const std::size_t stride = other.cols_;
                    for (std::size_t offset = 0; x != end; ++x, offset += stride)
                        fma_into(acc, *x, col[offset]);
                }
                result.at(r, c) = std::move(acc);
            }
        }
    }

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
