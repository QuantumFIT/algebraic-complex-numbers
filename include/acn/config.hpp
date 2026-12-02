#pragma once

#include <cassert>
#include <stdexcept>

#if !defined(__cpp_exceptions)
#include <cstdio>
#include <cstdlib>
#endif

#if !defined(ACN_DEBUG)
#if defined(NDEBUG)
#define ACN_DEBUG 0
#else
#define ACN_DEBUG 1
#endif
#endif

#if ACN_DEBUG
#define ACN_ASSERT(condition) assert(condition)
#else
#define ACN_ASSERT(condition) ((void)0)
#endif

#if !defined(ACN_STATS)
#define ACN_STATS 0
#endif

#if defined(__GNUC__) || defined(__clang__)
#define ACN_INLINE inline __attribute__((always_inline))
#define ACN_COLD __attribute__((cold, noinline))
#define ACN_ASSUME(condition) \
    do {                      \
        if (!(condition))     \
            __builtin_unreachable(); \
    } while (0)
#else
#define ACN_INLINE inline
#define ACN_COLD
#define ACN_ASSUME(condition) ((void)0)
#endif

// ACN_ASSERT checks internal invariants and is compiled out in release
// (NDEBUG) builds. ACN_REQUIRE(condition, Exception, message) checks a
// caller's precondition, or that a result is representable, in every
// build: if condition is false it throws Exception(message), or, without
// exception support, prints message to stderr and calls std::abort().
// Exception is std::invalid_argument for a bad argument, std::domain_error
// for a result not representable at the static precision,
// std::overflow_error for a scale exponent (k) out of range, and
// std::length_error for a size overflow. The failure path is a cold
// out-of-line call, so a passing check costs a single predictable branch.
#define ACN_REQUIRE(condition, Exception, message)                   \
    do {                                                              \
        if (!(condition)) [[unlikely]]                                \
            ::acn::detail::require_failed<Exception>(message);        \
    } while (0)

namespace acn::detail {

template <class Exception>
[[noreturn]] ACN_COLD void require_failed(const char* message) {
#if defined(__cpp_exceptions)
    throw Exception(message);
#else
    std::fprintf(stderr, "%s\n", message);
    std::abort();
#endif
}

}  // namespace acn::detail
