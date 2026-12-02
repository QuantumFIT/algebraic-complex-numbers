acn::ScaleExp self_contained_scale_exp(acn::ScaleExp a, long long b) {
    const long long distance = acn::detail::scale_exp_distance(a, a);
    return acn::detail::scale_exp_add(a, b) - acn::detail::scale_exp_sub(a, distance);
}
