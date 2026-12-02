static_assert(sizeof(acn::i128) == 16 && sizeof(acn::u128) == 16);
static_assert(acn::i128(-1) < 0);

acn::ScaleExp self_contained_types() { return acn::ScaleExp(-1); }
