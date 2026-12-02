#include <sstream>
#include <string>

std::string self_contained_format(const acn::Acn<4>& a, const acn::AcnDyn<>& b) {
    std::ostringstream text;
    text << a << ' ' << b;
    const bool round_trips = acn::parse<4, acn::CheckedI64>(text.str()) &&
                             acn::parse_dyn<acn::CheckedI64>(text.str()) &&
                             acn::deserialize<4, acn::CheckedI64>(acn::serialize(a)) &&
                             acn::deserialize_dyn<acn::CheckedI64>(acn::serialize_dyn(b));
    return round_trips ? text.str() : std::string();
}
