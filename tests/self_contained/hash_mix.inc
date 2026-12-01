#include <array>

namespace {

struct Coefficient {
    acn::u64 hash_component() const { return 7; }
    bool is_zero() const { return false; }
};

}  // namespace

acn::u64 self_contained_hash_mix() {
    const std::array<Coefficient, 2> coeffs{};
    return acn::mix64(42) ^ acn::detail::hash_term(coeffs[0], 1) ^ acn::detail::hash_spread(3, coeffs, coeffs.size());
}
