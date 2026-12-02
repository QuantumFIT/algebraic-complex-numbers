// A consumer of the acn::acn target (see CMakeLists.txt): exits with 0 iff
// acn's headers, compile options and (with ACN_WITH_GMP) GMP all arrived.
#include "acn/acn.hpp"

int main() {
    using A = acn::Acn<4, acn::CheckedI64>;
    bool ok = A::inv_sqrt2() * A::sqrt2() == A::one();
#if defined(ACN_WITH_GMP)
    using B = acn::Acn<4, acn::BigInt>;
    ok = ok && B::inv_sqrt2() * B::sqrt2() == B::one();
#endif
    return ok ? 0 : 1;
}
