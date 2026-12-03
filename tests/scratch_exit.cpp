// AcnDyn arithmetic late in a thread's exit (#31). AcnDyn's scratch
// buffers are thread_local (acn/scratch.hpp), and C++ destroys a thread's
// thread_local objects before any static object, and in reverse order of
// construction. The destructor of a static object, or of a thread_local
// object created before its thread's first AcnDyn operation, ran after the
// scratch buffers were freed, and AcnDyn arithmetic there wrote into them.
// Since #46 Acn<N, BigInt> borrows the same buffers, so it is checked too.
//
// A plain executable without Catch2: the checks run while a thread exits
// and after main returns. Each prints a line that ctest matches (see
// tests/CMakeLists.txt). AddressSanitizer reports a use after free by
// itself; the other builds replace operator new and delete so that a freed
// block is filled with a pattern and never handed out again, and check
// after the arithmetic that every pattern is intact and that the exiting
// thread freed all it allocated.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <thread>
#include <vector>

#include "acn/acn.hpp"

#if defined(__SANITIZE_ADDRESS__)
#define ACN_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define ACN_TEST_ASAN 1
#endif
#endif
#if !defined(ACN_TEST_ASAN)
#define ACN_TEST_ASAN 0
#endif

#if !ACN_TEST_ASAN

namespace {

constexpr unsigned char kFreedByte = 0xA5;
constexpr std::size_t kHeader = alignof(std::max_align_t);  // holds the block's size
static_assert(sizeof(std::size_t) <= kHeader);
constexpr std::size_t kMaxFreed = std::size_t{1} << 16;

struct FreedBlock {
    unsigned char* data;
    std::size_t size;
};

// No constructors or destructors: usable before main and during exit.
FreedBlock g_freed[kMaxFreed];
std::size_t g_freed_count = 0;
std::atomic_flag g_freed_lock;
std::atomic<long> g_live_blocks{0};

void lock_freed() {
    while (g_freed_lock.test_and_set(std::memory_order_acquire)) {
    }
}

void unlock_freed() { g_freed_lock.clear(std::memory_order_release); }

}  // namespace

void* operator new(std::size_t size) {
    auto* raw = static_cast<unsigned char*>(std::malloc(kHeader + size));
    if (raw == nullptr)
        throw std::bad_alloc();
    ::new (static_cast<void*>(raw)) std::size_t(size);
    g_live_blocks.fetch_add(1, std::memory_order_relaxed);
    return raw + kHeader;
}

void operator delete(void* pointer) noexcept {
    if (pointer == nullptr)
        return;
    auto* data = static_cast<unsigned char*>(pointer);
    const std::size_t size = *std::launder(reinterpret_cast<std::size_t*>(data - kHeader));
    std::memset(data, kFreedByte, size);
    g_live_blocks.fetch_sub(1, std::memory_order_relaxed);
    lock_freed();
    if (g_freed_count < kMaxFreed)
        g_freed[g_freed_count++] = FreedBlock{data, size};  // kept: never reused
    else
        std::free(data - kHeader);
    unlock_freed();
}

void operator delete(void* pointer, std::size_t) noexcept { operator delete(pointer); }

#endif  // !ACN_TEST_ASAN

namespace {

#if ACN_TEST_ASAN
bool freed_blocks_intact() { return true; }  // AddressSanitizer checks this itself
long live_blocks() { return 0; }             // and LeakSanitizer this
#else
// True iff no block was written to after it was freed.
bool freed_blocks_intact() {
    lock_freed();
    bool intact = true;
    for (std::size_t i = 0; i < g_freed_count && intact; ++i)
        for (std::size_t j = 0; j < g_freed[i].size; ++j)
            if (g_freed[i].data[j] != kFreedByte) {
                intact = false;
                break;
            }
    unlock_freed();
    return intact;
}

long live_blocks() { return g_live_blocks.load(); }
#endif

// n = 16 > kInlineN, an odd k difference in the sum, and an aliased
// product, so this uses every scratch slot: AlignCa/Cb, Sqrt2Rotated/
// Scratch, FmaProduct/Accumulator and MulProduct.
template <class Dyn>
Dyn workload() {
    constexpr acn::u32 n = 16;
    std::vector<acn::i64> coeffs(n);
    for (acn::u32 j = 0; j < n; ++j)
        coeffs[j] = static_cast<acn::i64>(j % 5) - 2;
    const Dyn x = Dyn::from_ints(n, coeffs, 0);
    const Dyn y = Dyn::sqrt2(n) + Dyn::one(n);
    Dyn product = x * y;
    fma_into(product, x, y);
    product *= y;
    return (product - y).norm2() + Dyn::inv_sqrt2(n);
}

#if defined(ACN_WITH_GMP)
// The same for Acn<N, BigInt> (no FmaAccumulator: it aligns d in place):
// fma_into raising the accumulator by an odd amount, a sum whose k differ
// by an odd amount, and an aliased product.
template <std::size_t N>
acn::Acn<N, acn::BigInt> static_workload() {
    using A = acn::Acn<N, acn::BigInt>;
    std::array<acn::i64, N> coeffs{};
    for (std::size_t j = 0; j < N; ++j)
        coeffs[j] = static_cast<acn::i64>(j % 5) - 2;
    const A x = A::from_ints(coeffs, 0);
    const A y = A::sqrt2() + A::one();
    A product = x;
    fma_into(product, x, A::inv_sqrt2());
    add_into(product, product, y.scale(-1));
    product *= y;
    mul_into(product, product, product);
    return product + A::inv_sqrt2();
}
#endif

using DynI64 = acn::AcnDyn<acn::CheckedI64>;
#if defined(ACN_WITH_GMP)
using DynBig = acn::AcnDyn<acn::BigInt>;
using Big4 = acn::Acn<4, acn::BigInt>;
using Big16 = acn::Acn<16, acn::BigInt>;
#endif

// Checks the workload's results against the ones main computed, and that
// nothing wrote to freed memory.
struct Expected {
    DynI64 i64_result = DynI64::zero(16);
#if defined(ACN_WITH_GMP)
    DynBig big_result = DynBig::zero(16);
    Big4 big4_result;
    Big16 big16_result;
#endif

    bool matches_late_workload() const {
        bool ok = workload<DynI64>() == i64_result;
#if defined(ACN_WITH_GMP)
        ok = workload<DynBig>() == big_result && ok;
        ok = static_workload<4>() == big4_result && ok;
        ok = static_workload<16>() == big16_result && ok;
#endif
        return ok && freed_blocks_intact();
    }
};

Expected g_expected;  // set by main before the thread starts
std::atomic<int> g_thread_verdict{-1};

// Created before its thread's first AcnDyn or Acn<N, BigInt> operation,
// so destroyed after that thread's scratch buffers.
struct LateThreadWork {
    ~LateThreadWork() { g_thread_verdict.store(g_expected.matches_late_workload() ? 1 : 0); }
};

void thread_body() {
    thread_local LateThreadWork late_work;
    (void)late_work;
    (void)workload<DynI64>();
#if defined(ACN_WITH_GMP)
    (void)workload<DynBig>();
    (void)static_workload<4>();
    (void)static_workload<16>();
#endif
}

// A static object: destroyed after the main thread's thread_local objects.
struct LateStaticWork {
    ~LateStaticWork() {
        const bool ok = g_expected.matches_late_workload();
        std::printf("scratch_exit: static destruction %s\n", ok ? "ok" : "FAILED");
        std::fflush(stdout);
        if (!ok)
            std::_Exit(1);
    }
};

LateStaticWork g_late_static_work;

}  // namespace

int main() {
    g_expected.i64_result = workload<DynI64>();
#if defined(ACN_WITH_GMP)
    g_expected.big_result = workload<DynBig>();
    g_expected.big4_result = static_workload<4>();
    g_expected.big16_result = static_workload<16>();
#endif

    const long live_before = live_blocks();
    std::thread worker(thread_body);
    worker.join();
    const long leaked = live_blocks() - live_before;
    const bool ok = g_thread_verdict.load() == 1 && leaked == 0 && freed_blocks_intact();
    std::printf("scratch_exit: thread exit %s (verdict %d, blocks leaked %ld)\n", ok ? "ok" : "FAILED",
                g_thread_verdict.load(), leaked);
    std::fflush(stdout);
    return ok ? 0 : 1;
}
