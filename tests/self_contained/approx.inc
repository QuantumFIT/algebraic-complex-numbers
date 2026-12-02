#include <complex>
#include <span>

#include "acn/int_backend.hpp"

std::complex<double> self_contained_approx(std::span<const acn::CheckedI64> c, acn::ScaleExp k) {
    const acn::detail::RootEntry* roots = acn::detail::root_table(c.size());
    return acn::detail::approximate(c, k) + roots[0].cos.estimate;
}
