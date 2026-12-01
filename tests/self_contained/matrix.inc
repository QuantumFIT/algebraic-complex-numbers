// Matrix requires AlgebraicComplex, so hash_value, without hash.hpp.
#include <array>
#include <cstddef>

#include "acn/acn_static.hpp"
#include "acn/int_backend.hpp"

template class acn::Matrix<acn::Acn<4, acn::CheckedI64>>;

bool self_contained_matrix() {
    using A = acn::Acn<4, acn::CheckedI64>;
    using M = acn::Matrix<A>;
    const M id = M::identity(4);
    const std::array<std::size_t, 2> perm{1, 0};
    return id.apply_qubit_permutation(perm) * id == id.kron(M::identity(1)).transpose().adjoint() * A::one();
}
