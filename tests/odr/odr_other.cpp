// L12 (#38): the other half of the program in odr_main.cpp.
#include "acn/acn.hpp"

using A = acn::Acn<4, acn::CheckedI64>;

A add_elsewhere(const A& a, const A& b) { return a + b * A::one(); }
