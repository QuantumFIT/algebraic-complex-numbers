// AlgebraicComplex<Acn> holds whether or not hash.hpp is included, and
// does not change once it is (GCC rejects a satisfaction result that
// changes within a TU).
#include "acn/acn_static.hpp"
#include "acn/int_backend.hpp"

static_assert(acn::IntBackend<acn::CheckedI64>);
static_assert(acn::IntBackend<acn::CheckedI128>);
static_assert(acn::AlgebraicComplex<acn::Acn<4, acn::CheckedI64>>);
static_assert(acn::AlgebraicComplex<acn::Acn<8, acn::CheckedI128>>);
static_assert(!acn::AlgebraicComplex<int>);

#include "acn/hash.hpp"

static_assert(acn::AlgebraicComplex<acn::Acn<4, acn::CheckedI64>>);
