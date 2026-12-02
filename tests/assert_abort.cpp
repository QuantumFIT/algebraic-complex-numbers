// ACN_ASSERT in an optimized build with -DNDEBUG -DACN_DEBUG=1: ACN_DEBUG,
// not NDEBUG, decides whether the internal checks run. A failed check
// prints file:line, the function and the condition to stderr and calls
// std::abort(). The SIGABRT handler reports the signal and exits; ctest
// (tests/CMakeLists.txt) requires the message followed by that report, and
// no "ACN_ASSERT returned".

#include <csignal>
#include <cstdio>
#include <cstdlib>

#include <unistd.h>

#include "acn/config.hpp"

#if !defined(NDEBUG) || !ACN_DEBUG
#error "assert_abort.cpp must be built with -DNDEBUG -DACN_DEBUG=1"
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
    ACN_ASSERT(holds && "ACN_ASSERT abort path");
    std::puts("ACN_ASSERT returned");
    return 1;
}
