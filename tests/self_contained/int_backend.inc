// Every member of both tiers; Checked<i128> in strict ISO mode is #22.
template class acn::Checked<acn::i64>;
template class acn::Checked<acn::i128>;

acn::CheckedI128 self_contained_int_backend(acn::CheckedI128 a, acn::CheckedI128 b) {
    return a == b || a < b ? (a + b) * (a - b) : -a;
}
