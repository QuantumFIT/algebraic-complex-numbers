static_assert(sizeof(acn::i128) == 16 && sizeof(acn::u128) == 16);
static_assert(acn::i128(-1) < 0);

acn::Status self_contained_types() { return acn::Status::ok; }
