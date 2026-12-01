#include <span>

#include "acn/int_backend.hpp"

void self_contained_ring(std::span<acn::CheckedI64> out, std::span<const acn::CheckedI64> a,
                         std::span<acn::CheckedI64> scratch) {
    using I = acn::CheckedI64;
    acn::ring::add<I>(out, a, a);
    acn::ring::sub<I>(out, a, a);
    acn::ring::neg<I>(out, a);
    acn::ring::conj<I>(out, a);
    acn::ring::rotate<I>(out, a, 3);
    acn::ring::apply_automorphism<I>(out, a, 3);
    acn::ring::mul<I>(out, a, a);
    acn::ring::mul_small<I>(out, a, I(3));
    acn::ring::mul_by_sqrt2<I>(out, a, scratch);
    acn::ring::norm2<I>(out, a, scratch);
}
