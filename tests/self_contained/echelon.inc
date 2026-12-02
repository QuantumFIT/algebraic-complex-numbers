// EchelonBasis requires AlgebraicComplex, so hash_value, without hash.hpp.
#include <cstddef>
#include <vector>

#include "acn/acn_static.hpp"
#include "acn/int_backend.hpp"

template class acn::EchelonBasis<acn::Acn<4, acn::CheckedI64>>;

std::size_t self_contained_echelon() {
    using A = acn::Acn<4, acn::CheckedI64>;
    acn::EchelonBasis<A> basis(2);
    basis.insert({A::one(), A::zero()});
    return basis.rank();
}
