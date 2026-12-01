#include "acn/acn_static.hpp"

template class acn::Interval<double>;

bool self_contained_interval(const acn::Acn<4>& a) {
    const acn::ComplexInterval z = acn::to_interval(a);
    return z.re.contains_zero() && z.im.contains(1.0);
}
