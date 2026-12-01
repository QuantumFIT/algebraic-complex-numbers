// ACN_REQUIRE in a build without exceptions: a failed check prints its
// message to stderr and calls std::abort(). The SIGABRT handler reports the
// signal and exits; ctest (tests/CMakeLists.txt) requires the message
// followed by that report, and no "ACN_REQUIRE returned".

#include <csignal>
#include <cstdio>
#include <cstdlib>

#include <unistd.h>

#include "acn/config.hpp"

#if defined(__cpp_exceptions)
#error "require_abort.cpp must be built with -fno-exceptions"
#endif

namespace {

void report_abort(int) {
    static const char report[] = "caught SIGABRT\n";
    if (write(STDERR_FILENO, report, sizeof report - 1) < 0)
        std::_Exit(2);
    std::_Exit(0);
}

}  // namespace

int main() {
    std::signal(SIGABRT, report_abort);
    volatile bool holds = false;
    ACN_REQUIRE(holds, std::overflow_error, "acn: ACN_REQUIRE abort path");
    std::puts("ACN_REQUIRE returned");
    return 1;
}
