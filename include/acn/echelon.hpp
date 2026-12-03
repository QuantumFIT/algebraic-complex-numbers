#pragma once

// EchelonBasis<T>: an incremental row-echelon basis over R_N[1/sqrt2]
// (PLAN.md §9.2), useful for equivalence checking by maintaining a basis
// of reachable amplitude vectors. insert() gives a real return contract
// -- optional<size_t> (the new row's index if independent, nullopt if it
// reduced to zero) -- instead of the prototype's assert(false) on the
// full-rank path, and there is no -1 sentinel anywhere in this API.
//
// Fraction-free (Bareiss) elimination: eliminating row `r`'s component in
// an existing pivot column p (pivot value m) against basis row `basis_i`
// computes, for every column j,
//     next[j] = (r[j]*m - basis_i[j]*r[p]) / prev_pivot
// where prev_pivot is the pivot value used by the *previous* elimination
// step (the previous basis row's pivot, or 1 for the very first step).
// This is the standard two-step Bareiss recurrence: the numerator is
// always exactly divisible by prev_pivot (a classical fact about
// fraction-free Gaussian elimination -- the intermediate entries are
// literally minors of the augmented matrix), which is why this only ever
// multiplies and does one *exact* division per step, never a general
// (possibly inexact) division, matching DESIGN.md §5.3's "never divide"
// rule for anything that isn't provably exact. Skipping the
// divide-by-previous-pivot step entirely (i.e. plain multiply-only
// elimination) would instead multiply in every prior pivot's magnitude at
// every row, which is the actual source of the "integer blowup" PLAN.md
// flags as the real cost driver here -- Bareiss's division is what keeps
// growth bounded to roughly subdeterminant size instead of a product of
// all prior pivots.
//
// Content reduction (PLAN.md's other growth-control lever: dividing a row
// by the GCD of its coefficients) is **not implemented** -- it needs a
// general GCD algorithm over Z[sqrt2], which this library doesn't have
// (divide_exact requires already knowing the candidate divisor; a true
// content-GCD needs an independent Euclidean-style routine). Deliberately
// scoped out rather than attempted incorrectly; Bareiss's own bound is the
// growth control this class relies on, verified by
// test_echelon.cpp's regression test.

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "acn/concepts.hpp"
#include "acn/config.hpp"
#include "acn/divide.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

/// Incremental row-echelon basis via fraction-free (Bareiss) elimination;
/// tracks linear independence without introducing fractions.
template <AlgebraicComplex T>
class EchelonBasis {
    using Int = typename T::int_type;

    struct Row {
        std::vector<T> coeffs;
        std::size_t pivot_col;
        // The field norm of the pivot, which divide_exact would compute
        // again for every division by it (every column of every later
        // insert that passes this row). Built on first use, so a norm the
        // uncached code never computes is never computed (nor flags an
        // overflow), and kept only when it was computed with Int's
        // overflow flag clear, so that a cached norm is exact.
        std::optional<detail::NormDivisor<Int>> pivot_norm;
    };

    // In insertion order, not sorted by pivot_col: each row is zero in the
    // pivot columns of the rows inserted before it (insert eliminates
    // them), so the pivot columns are distinct.
    std::vector<Row> rows_;
    std::size_t width_;

public:
    explicit EchelonBasis(std::size_t width) : width_(width) {}

    std::size_t rank() const { return rows_.size(); }
    std::size_t width() const { return width_; }

    const std::vector<T>& basis_row(std::size_t i) const {
        ACN_ASSERT(i < rows_.size());
        return rows_[i].coeffs;
    }

    /// Inserts row; returns its index if independent, nullopt if dependent.
    /// With a fixed-width Int (Checked), check Int::overflow_seen()
    /// afterwards, as after any other operation: once it is set the
    /// result means nothing (and may be nullopt).
    // Inserts `row` into the basis. Returns the new row's index
    // (rank() - 1 after the call) if it was linearly independent of the
    // existing rows; returns nullopt (and leaves the basis unchanged) if
    // it reduced to the zero vector, i.e. was in the span of the existing
    // rows. Also returns nullopt, with the basis unchanged, if a Checked
    // overflow made a Bareiss division inexact (see below).
    std::optional<std::size_t> insert(std::vector<T> row) {
        ACN_ASSERT(row.size() == width_);

        Row* prev_row = nullptr;  // whose pivot divides this step's numerators
        std::vector<T> next(width_);
        // Reused across columns: with BigInt, their limbs are.
        T numerator = T::zero();
        T subtrahend = T::zero();
        for (Row& basis_row_i : rows_) {
            std::size_t p = basis_row_i.pivot_col;
            const T& pivot_value = basis_row_i.coeffs[p];
            T eliminated_component = row[p];
            // The first step divides by 1, and so does one after a pivot of 1.
            const bool divides = prev_row != nullptr && !(prev_row->coeffs[prev_row->pivot_col] == T::one());

            for (std::size_t j = 0; j < width_; ++j) {
                // row[j] * pivot_value - basis_row_i.coeffs[j] * eliminated_component
                mul_into(numerator, row[j], pivot_value);
                mul_into(subtrahend, basis_row_i.coeffs[j], eliminated_component);
                sub_into(numerator, numerator, subtrahend);
                if (!divides || numerator.is_zero()) {  // 0 / prev_pivot == 0
                    using std::swap;
                    swap(next[j], numerator);
                } else {
                    auto divided = divide_by_pivot(numerator, *prev_row);
                    if (!divided) {
                        // Bareiss guarantees exactness in exact arithmetic,
                        // so this means a fixed-width Int overflowed and the
                        // minors wrapped (its sticky flag is set). Give up on
                        // this row; the caller restarts with BigInt.
                        ACN_ASSERT(T::int_type::overflow_seen());
                        return std::nullopt;
                    }
                    next[j] = std::move(*divided);
                }
            }
            row.swap(next);
            prev_row = &basis_row_i;
        }

        std::optional<std::size_t> pivot_col;
        for (std::size_t j = 0; j < width_; ++j) {
            if (!row[j].is_zero()) {
                pivot_col = j;
                break;
            }
        }
        if (!pivot_col)
            return std::nullopt;

        rows_.push_back(Row{std::move(row), *pivot_col, std::nullopt});
        return rows_.size() - 1;
    }

private:
    // divide_exact(numerator, pivot) for a nonzero numerator and row's
    // pivot, with the same result, overflow flag and exceptions.
    static std::optional<T> divide_by_pivot(const T& numerator, Row& row) {
        const T& pivot = row.coeffs[row.pivot_col];
        if constexpr (detail::RuntimePrecision<T>) {
            // divide_exact widens to the larger precision, and so would
            // need the pivot's norm at that one.
            if (numerator.precision() != pivot.precision()) [[unlikely]]
                return divide_exact(numerator, pivot);
        }
        ACN_ASSERT(!numerator.is_zero() && !pivot.is_zero());
        if (!row.pivot_norm) {
            detail::NormDivisor<Int> norm(pivot.coeffs());
            if (Int::overflow_seen()) [[unlikely]]
                return divide_with(numerator, pivot, norm);  // possibly wrong: not kept
            row.pivot_norm.emplace(std::move(norm));
        }
        return divide_with(numerator, pivot, *row.pivot_norm);
    }

    // The rest of divide_exact, given the divisor's norm.
    static std::optional<T> divide_with(const T& numerator, const T& pivot, const detail::NormDivisor<Int>& norm) {
        if (norm.odd_part.is_zero())
            return std::nullopt;  // impossible for a nonzero pivot, short of an overflow
        return norm.divide(numerator, pivot.scale_exp());
    }
};

}  // namespace acn
