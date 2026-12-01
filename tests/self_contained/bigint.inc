acn::u64 self_contained_bigint() {
    const acn::BigInt a(3);
    return (a * a - a).shift_left(70).hash_component() + static_cast<acn::u64>(acn::BigInt::parse("12")->ctz());
}
