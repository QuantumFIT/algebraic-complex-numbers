// L12 (#38): one half of a two-TU program; odr_other.cpp is the other. The
// targets in tests/CMakeLists.txt compile the two with equal or different
// ACN_STATS / ACN_SCALE_EXP_64 settings. Equal settings must link and run;
// different settings used to link silently (one definition of Acn's
// operators won, so the counters below depended on the link order) and
// must now fail to link, because add_elsewhere's acn::Acn parameters name
// different configuration namespaces in the two TUs.
#include <cstdio>

#include "acn/acn.hpp"

using A = acn::Acn<4, acn::CheckedI64>;

A add_elsewhere(const A& a, const A& b);

int main() {
    const A a = A::one(), b = A::imag();
    acn::stats::counters().reset();
    const A c = a + b;
    const A d = a * b;
    const auto adds = static_cast<unsigned long long>(acn::stats::counters().add_count);
    const auto muls = static_cast<unsigned long long>(acn::stats::counters().mul_count);
    std::printf("odr: ACN_STATS=%d add_count=%llu mul_count=%llu\n", ACN_STATS ? 1 : 0, adds, muls);
    const bool counts_ok = ACN_STATS ? (adds == 1 && muls == 1) : (adds == 0 && muls == 0);
    const bool values_ok = c == add_elsewhere(a, b) && d == A::imag();
    return counts_ok && values_ok ? 0 : 1;
}
