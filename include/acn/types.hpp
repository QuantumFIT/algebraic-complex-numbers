#pragma once

#include <cstdint>

#include "acn/config.hpp"

namespace acn::inline ACN_ABI_NAMESPACE {

using i32 = std::int32_t;
using i64 = std::int64_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
// __int128 is a GNU extension; __extension__ keeps -Wpedantic quiet about it.
__extension__ using i128 = __int128;
__extension__ using u128 = unsigned __int128;

// The scale exponent k: i32, or i64 with ACN_SCALE_EXP_64, a program-wide
// setting (see config.hpp).
#if defined(ACN_SCALE_EXP_64)
using ScaleExp = i64;
#else
using ScaleExp = i32;
#endif

enum class Status {
    ok,
    overflow,
    not_divisible,
    precision_mismatch,
};

}  // namespace acn
