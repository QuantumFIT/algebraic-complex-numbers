#include <stdexcept>

#include <catch2/catch.hpp>

#include "acn/config.hpp"

namespace {

int evaluations = 0;

bool count_evaluation(bool value) {
    ++evaluations;
    return value;
}

template <class Exception>
void require_positive(int x) {
    ACN_REQUIRE(x > 0, Exception, "acn: x must be positive");
}

}  // namespace

TEST_CASE("ACN_REQUIRE does nothing when the condition holds", "[config]") {
    evaluations = 0;
    ACN_REQUIRE(count_evaluation(true), std::invalid_argument, "acn: not thrown");
    REQUIRE(evaluations == 1);  // the condition is evaluated exactly once
    REQUIRE_NOTHROW(require_positive<std::overflow_error>(1));
}

TEST_CASE("ACN_REQUIRE throws the requested exception with the message", "[config]") {
    evaluations = 0;
    REQUIRE_THROWS_AS([] { ACN_REQUIRE(count_evaluation(false), std::domain_error, "acn: thrown"); }(),
                      std::domain_error);
    REQUIRE(evaluations == 1);

    volatile int opaque_zero = 0;
    REQUIRE_THROWS_AS(require_positive<std::invalid_argument>(opaque_zero), std::invalid_argument);
    REQUIRE_THROWS_AS(require_positive<std::domain_error>(opaque_zero), std::domain_error);
    REQUIRE_THROWS_AS(require_positive<std::overflow_error>(opaque_zero), std::overflow_error);
    REQUIRE_THROWS_AS(require_positive<std::length_error>(opaque_zero), std::length_error);
    REQUIRE_THROWS_WITH(require_positive<std::invalid_argument>(opaque_zero), "acn: x must be positive");
}

// ACN_DEBUG defaults to !NDEBUG, and ACN_ASSERT follows ACN_DEBUG alone
// (assert_abort.cpp checks -DNDEBUG -DACN_DEBUG=1).
TEST_CASE("ACN_ASSERT evaluates its condition iff ACN_DEBUG is set", "[config]") {
#if defined(NDEBUG)
    STATIC_REQUIRE(ACN_DEBUG == 0);
#else
    STATIC_REQUIRE(ACN_DEBUG == 1);
#endif
    evaluations = 0;
    ACN_ASSERT(count_evaluation(true));
    REQUIRE(evaluations == (ACN_DEBUG ? 1 : 0));
}
