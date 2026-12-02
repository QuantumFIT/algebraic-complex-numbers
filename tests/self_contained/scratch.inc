#include <cstddef>

std::size_t self_contained_scratch() {
    using acn::detail::ScratchTag;
    return acn::detail::scratch_span<long, ScratchTag::Canonicalize>(8).size() +
           acn::detail::scratch_capacity<long, ScratchTag::Canonicalize>();
}
