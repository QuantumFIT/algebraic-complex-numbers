#include <cstddef>
#include <functional>
#include <unordered_set>

std::size_t self_contained_hash() {
    const std::unordered_set<acn::Acn<4>> values{acn::Acn<4>::one(), acn::Acn<4>::sqrt2()};
    const std::unordered_set<acn::AcnDyn<>> dyn_values{acn::AcnDyn<>::one(4)};
    return values.size() + dyn_values.size() + std::hash<acn::Acn<4>>{}(acn::Acn<4>::imag());
}
