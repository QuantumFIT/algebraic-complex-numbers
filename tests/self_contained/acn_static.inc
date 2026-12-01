// Every member of Acn, its default Int, the _into hidden friends and
// hash_value: what AlgebraicComplex needs, from acn_static.hpp alone.
#include <type_traits>

template class acn::Acn<4>;
static_assert(std::is_same_v<acn::Acn<4>, acn::Acn<4, acn::CheckedI64>>);

acn::u64 self_contained_acn_static() {
    using A = acn::Acn<4>;
    A d = A::one(), product;
    const A a = A::sqrt2(), b = A::omega(3);
    add_into(d, a, b);
    sub_into(d, a, b);
    mul_into(product, a, b);
    fma_into(d, a, b);
    const bool narrows = d.narrow<2>().has_value() && !d.widen<8>().is_zero();
    return hash_value(d) + acn::hash_value(product) + (narrows ? 1u : 0u);
}
