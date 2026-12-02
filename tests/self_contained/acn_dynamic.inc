// Every member of AcnDyn and NumberContext, the default Int, the _into
// hidden friends and hash_value, from acn_dynamic.hpp alone.
#include <type_traits>

template class acn::AcnDyn<acn::CheckedI64>;
template class acn::NumberContext<acn::CheckedI64>;
static_assert(std::is_same_v<acn::AcnDyn<>, acn::AcnDyn<acn::CheckedI64>>);

acn::u64 self_contained_acn_dynamic() {
    const acn::NumberContext<> context(4);
    acn::AcnDyn<> d = context.one(), product(4);
    const acn::AcnDyn<> a = context.sqrt2(), b = context.imag();
    add_into(d, a, b);
    sub_into(d, a, b);
    mul_into(product, a, b);
    fma_into(d, a, b);
    return hash_value(d) + acn::hash_value(product);
}
