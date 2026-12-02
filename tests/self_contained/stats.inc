#include <ostream>

std::ostream& self_contained_stats(std::ostream& os) {
    ACN_STAT_INC(add_count);
    ACN_STAT_ADD(scale_alignment_total_distance, 3);
    return os << acn::stats::counters();
}
