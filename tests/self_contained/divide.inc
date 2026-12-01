#include <optional>

#include "acn/acn_dynamic.hpp"
#include "acn/acn_static.hpp"

std::optional<acn::Acn<4>> self_contained_divide(const acn::Acn<4>& a, const acn::Acn<4>& b) {
    if (b.is_unit())
        return acn::divide_by_unit(a, b);
    return acn::divide_exact(a, b);
}

std::optional<acn::AcnDyn<>> self_contained_divide_dyn(const acn::AcnDyn<>& a, const acn::AcnDyn<>& b) {
    return acn::divide_exact(a, b);
}
