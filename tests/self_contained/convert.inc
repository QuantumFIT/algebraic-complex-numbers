acn::Acn<4, acn::BigInt> self_contained_convert(const acn::Acn<4>& a) {
    const acn::Acn<4, acn::BigInt> big = acn::promote(a);
    const bool narrows = acn::try_narrow(big).has_value() && acn::try_narrow(acn::promote(acn::AcnDyn<>::one(4)));
    return narrows ? big : acn::Acn<4, acn::BigInt>::zero();
}
