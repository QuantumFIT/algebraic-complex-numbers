#include <stdexcept>

int self_contained_config(int x) {
    ACN_REQUIRE(x >= 0, std::invalid_argument, "acn: x must not be negative");
    ACN_ASSERT(x < 1000);
    return x;
}
