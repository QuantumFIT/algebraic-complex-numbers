#include <array>

#include "acn/int_backend.hpp"

bool self_contained_canonical() {
    std::array<acn::CheckedI64, 4> c{2, 0, 2, 0};
    std::array<acn::CheckedI64, 8> scratch{};
    acn::ScaleExp k = 0;
    acn::canonicalize<acn::CheckedI64>(c, k, scratch);
    return acn::is_canonical<acn::CheckedI64>(c, k, scratch);
}
