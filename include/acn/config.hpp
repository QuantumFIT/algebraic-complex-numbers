#pragma once

#include <cstdio>
#include <cstdlib>
#include <stdexcept>

#if !defined(ACN_DEBUG)
#if defined(NDEBUG)
#define ACN_DEBUG 0
#else
#define ACN_DEBUG 1
#endif
#endif

// ACN_ASSERT(condition) checks an internal invariant iff ACN_DEBUG is
// nonzero, whatever NDEBUG says: ACN_DEBUG defaults to !NDEBUG, and
// -DNDEBUG -DACN_DEBUG=1 keeps the checks in an optimized build. Like
// assert(), a failed check prints file:line, the function and the
// condition to stderr and calls std::abort().
#if ACN_DEBUG
#define ACN_ASSERT(condition) \
    ((condition) ? static_cast<void>(0) : ::acn::detail::assert_failed(#condition, __FILE__, __LINE__, __func__))
#else
#define ACN_ASSERT(condition) ((void)0)
#endif

#if !defined(ACN_STATS)
#define ACN_STATS 0
#endif

// ACN_STATS and ACN_SCALE_EXP_64 are program-wide settings: they change the
// bodies of the inline functions (the ACN_STAT_* counters) and the layout
// of every type (ScaleExp), so every translation unit of a program must be
// compiled with the same values. Set them once for the whole build (the
// CMake options of the same names do that for acn::acn), never with a
// #define in one source file. Everything in namespace acn is declared in
// the inline namespace ACN_ABI_NAMESPACE, which names the configuration:
// code is written against acn::Acn as usual, but the mangled names differ,
// so a function that passes acn types between translation units compiled
// with different settings fails to link instead of silently breaking the
// one-definition rule.
#if ACN_STATS && defined(ACN_SCALE_EXP_64)
#define ACN_ABI_NAMESPACE cfg_k64_stats
#elif ACN_STATS
#define ACN_ABI_NAMESPACE cfg_k32_stats
#elif defined(ACN_SCALE_EXP_64)
#define ACN_ABI_NAMESPACE cfg_k64
#else
#define ACN_ABI_NAMESPACE cfg_k32
#endif

// ACN_INLINE forces inlining of a hot helper; ACN_COLD keeps an error or
// slow path out of line. ACN_OPAQUE keeps a function out of line and, for
// GCC, also out of interprocedural analysis (no clone specialized for
// constant arguments, noipa), so that its callers' constants do not reach
// its body.
#if defined(__GNUC__) || defined(__clang__)
#define ACN_INLINE inline __attribute__((always_inline))
#define ACN_COLD __attribute__((cold, noinline))
#else
#define ACN_INLINE inline
#define ACN_COLD
#endif
#if defined(__clang__)
#define ACN_OPAQUE __attribute__((noinline))
#elif defined(__GNUC__)
#define ACN_OPAQUE __attribute__((noipa))
#else
#define ACN_OPAQUE
#endif

// ACN_ASSERT checks internal invariants and is compiled out unless
// ACN_DEBUG is set. ACN_REQUIRE(condition, Exception, message) checks a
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

namespace acn::inline ACN_ABI_NAMESPACE::detail {

template <class Exception>
[[noreturn]] ACN_COLD void require_failed(const char* message) {
#if defined(__cpp_exceptions)
    throw Exception(message);
#else
    std::fprintf(stderr, "%s\n", message);
    std::abort();
#endif
}

[[noreturn]] ACN_COLD inline void assert_failed(const char* condition, const char* file, int line,
                                                const char* function) {
    std::fprintf(stderr, "%s:%d: %s: Assertion `%s' failed.\n", file, line, function, condition);
    std::abort();
}

}  // namespace acn::detail
