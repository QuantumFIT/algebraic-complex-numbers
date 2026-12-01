// The MWE of #24: every gate from gates.hpp alone. Matrix<Acn<4>> requires
// AlgebraicComplex, so hash_value, without hash.hpp.
#include <cstddef>

std::size_t self_contained_gates() {
    namespace gates = acn::gates;
    const auto one_qubit = gates::H<4>() * gates::X<4>() * gates::Y<4>() * gates::Z<4>() * gates::S<4>() *
                           gates::S_dag<4>() * gates::T<4>() * gates::T_dag<4>() * gates::phase<4, 2>() *
                           gates::Rz<4, 2>();
    const auto two_qubit = gates::CNOT<4>() * gates::CZ<4>() * gates::SWAP<4>();
    return one_qubit.rows() + two_qubit.rows() + gates::Toffoli<4>().rows();
}
