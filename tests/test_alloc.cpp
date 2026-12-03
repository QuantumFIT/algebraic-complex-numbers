// AcnDyn under a counting, fault-injecting global operator new. A separate
// executable: the replacement operator new and delete below apply to the
// whole program.

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <catch2/catch.hpp>

#include "acn/acn.hpp"

namespace {

// When fail_countdown is k >= 0, the (k+1)-th allocation from now throws
// std::bad_alloc and the countdown switches off (-1). Catch2 allocates as
// well, so tests arm it only around the operation under test.
long fail_countdown = -1;
std::size_t allocation_count = 0;
// When nonzero, every allocation of more than this many bytes throws
// std::bad_alloc.
std::size_t fail_above = 0;

void* counted_allocate(std::size_t size) {
    if (fail_above != 0 && size > fail_above)
        throw std::bad_alloc();
    if (fail_countdown == 0) {
        fail_countdown = -1;
        throw std::bad_alloc();
    }
    if (fail_countdown > 0)
        --fail_countdown;
    ++allocation_count;
    if (void* p = std::malloc(size != 0 ? size : 1))
        return p;
    throw std::bad_alloc();
}

}  // namespace

// Every replaceable form that allocates with malloc, so that the sanitizer
// build sees matching malloc/free pairs.
void* operator new(std::size_t size) { return counted_allocate(size); }
void* operator new[](std::size_t size) { return counted_allocate(size); }
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return counted_allocate(size);
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept { return operator new(size, tag); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }

namespace {

using acn::i64;
using acn::u32;
using Dyn = acn::AcnDyn<acn::CheckedI64>;

// A value at precision n (an opaque one, so nothing folds) with every
// coefficient nonzero.
Dyn sample(u32 n, i64 offset) {
    volatile i64 opaque = offset;
    std::vector<i64> c(n);
    for (u32 j = 0; j < n; ++j)
        c[j] = opaque + static_cast<i64>(j) + 1;
    return Dyn::from_ints(n, c, 1);
}

// Runs op(d) on a copy d of `before`, with its first, second, ...
// allocation failing in turn, until op completes. After every failure d
// must still equal `before` at its precision (strong guarantee). Returns
// the number of failures injected; the caller checks that op allocates at
// all, so the test means something.
template <class Op>
int require_strong_guarantee(const Dyn& before, Op op) {
    for (int k = 0;; ++k) {
        Dyn d = before;
        bool threw = false;
        fail_countdown = k;
        try {
            op(d);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        fail_countdown = -1;
        if (!threw)
            return k;
        CAPTURE(k);
        REQUIRE(d.precision() == before.precision());
        REQUIRE(d.scale_exp() == before.scale_exp());
        REQUIRE(d == before);
        REQUIRE(d + Dyn::one() == before + Dyn::one());  // still usable
    }
}

}  // namespace

// L4 (#30): copy-assignment and the resizes of a destination released the
// old storage and set the new precision before the allocation, so a
// std::bad_alloc left c_ == nullptr with n == 32, and the next use
// crashed. The new storage is now allocated before anything is released.
TEST_CASE("AcnDyn copy-assignment has the strong exception guarantee", "[dynamic][alloc]") {
    const Dyn heap32 = sample(32, 3);
    for (const Dyn& before : {sample(4, 1), sample(16, 2)}) {  // inline, heap
        CAPTURE(before.precision());
        const int failures = require_strong_guarantee(before, [&](Dyn& d) { d = heap32; });
        REQUIRE(failures >= 1);
        Dyn d = before;
        d = heap32;
        REQUIRE(d == heap32);
    }
}

TEST_CASE("AcnDyn operations that resize their destination have the strong exception guarantee",
          "[dynamic][alloc]") {
    const Dyn a16 = sample(16, 5);
    const Dyn b16 = sample(16, -9);
    const Dyn x4 = sample(4, 7);
    const Dyn zero16 = Dyn::zero(16);
    for (const Dyn& before : {sample(4, 1), sample(32, 2)}) {  // inline, heap
        CAPTURE(before.precision());
        REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { add_into(d, a16, b16); }) >= 1);
        REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { sub_into(d, a16, b16); }) >= 1);
        REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { add_into(d, a16, zero16); }) >= 1);
        REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { sub_into(d, zero16, b16); }) >= 1);
        REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { mul_into(d, a16, b16); }) >= 1);
        REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { mul_into(d, x4, b16); }) >= 1);
    }
    // d aliasing an operand of lower precision, and fma_into's accumulator,
    // which widens in place.
    const Dyn before = sample(4, 1);
    REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { add_into(d, d, a16); }) >= 1);
    REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { mul_into(d, d, a16); }) >= 1);
    REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { fma_into(d, a16, b16); }) >= 1);
    REQUIRE(require_strong_guarantee(before, [&](Dyn& d) { d += a16; }) >= 1);

    Dyn d = before;
    add_into(d, a16, b16);
    REQUIRE(d == a16 + b16);
    d = before;
    mul_into(d, x4, b16);
    REQUIRE(d == x4.widen(16) * b16);
}

// #47: x += y assigned a temporary x + y, which allocates at n > kInlineN.
// The compound forms now work in place through the _into forms, and moves
// of inline values allocate nothing either.
TEST_CASE("AcnDyn compound assignment and moves allocate nothing at a fixed precision", "[dynamic][alloc]") {
    for (u32 n : {u32{4}, u32{16}}) {
        CAPTURE(n);
        const Dyn y = sample(n, 2);
        Dyn x = sample(n, 1);
        for (int warmup = 0; warmup < 2; ++warmup) {  // grows the scratch buffers
            x += y;
            x -= y;
            x *= y;
        }
        const Dyn expected = ((x + y) - y) * y;
        const std::size_t before = allocation_count;
        x += y;
        x -= y;
        x *= y;
        Dyn moved(std::move(x));
        x = std::move(moved);
        const std::size_t allocations = allocation_count - before;
        REQUIRE(x == expected);
        REQUIRE(allocations == 0);
    }
}

TEST_CASE("AcnDyn copy construction under allocation failure leaves the source intact", "[dynamic][alloc]") {
    // The sanitizer build's leak check covers the storage of the copy.
    const Dyn source = sample(32, 4);
    bool threw = false;
    fail_countdown = 0;
    try {
        Dyn copy(source);
        (void)copy;
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    fail_countdown = -1;
    REQUIRE(threw);
    REQUIRE(source == sample(32, 4));
}

// L13 (#39): narrow() built its result through a std::vector, and
// is_integer() through a widened copy (fixed by #15). These queries and
// conversions to a precision <= kInlineN now allocate nothing.
TEST_CASE("AcnDyn narrow, widen, is_integer and is_real allocate nothing for an inline result",
          "[dynamic][alloc]") {
    volatile i64 opaque = 3;
    std::vector<i64> c(16, 0);
    c[0] = opaque;
    c[8] = 1;  // i at n = 16, on the sublattice of n = 2 and n = 4
    const Dyn heap16 = Dyn::from_ints(16, c, 2);
    const Dyn inline4 = sample(4, 1);
    bool integer = true, real = true;
    std::optional<Dyn> narrowed4, narrowed2;
    std::optional<Dyn> widened8;

    const std::size_t before = allocation_count;
    narrowed4 = heap16.narrow(4);
    narrowed2 = heap16.narrow(2);
    widened8 = inline4.widen(8);
    integer = heap16.is_integer();
    real = heap16.is_real();
    const std::size_t allocations = allocation_count - before;

    REQUIRE(allocations == 0);
    REQUIRE(narrowed4.has_value());
    REQUIRE(narrowed4->widen(16) == heap16);
    REQUIRE(narrowed2.has_value());
    REQUIRE(*narrowed2 == heap16);
    REQUIRE(*widened8 == inline4);
    REQUIRE_FALSE(integer);
    REQUIRE_FALSE(real);
}

// M12 (#25): test_static's "no allocation" test ran a chain of Acn<4>
// operations and ended in SUCCEED(), so it could not fail. Here the
// allocations are counted. The inputs are opaque, so the chain runs at run
// time in Release too. divide_exact is not included: its norm uses
// std::vector scratch (it is O(N^3) and not meant for inner loops).
TEST_CASE("Acn<N, CheckedI64> arithmetic allocates nothing", "[static][alloc]") {
    using A4 = acn::Acn<4, acn::CheckedI64>;
    using A8 = acn::Acn<8, acn::CheckedI64>;
    volatile i64 opaque = 3;
    const A4 a = A4::from_ints({opaque, 1, -2, 0}, 1), b = A4::from_ints({1, opaque, 0, -1}, -2);
    const A8 c = A8::from_ints({opaque, 0, 1, 0, 0, -1, 0, 2}, 3);

    const std::size_t before = allocation_count;
    A4 acc = A4::zero();
    for (int i = 0; i < 100; ++i) {
        acc = acc + a * b - b.scale(1);
        fma_into(acc, a, b.mul_omega(i));
        acc = acc.conj().norm2() == acc ? acc : -acc;
    }
    A8 acc8 = c.widen<8>() * c + A8::inv_sqrt2();
    fma_into(acc8, c, c);
    const A4 quotient = acn::divide_by_unit(a * b, A4::inv_sqrt2().mul_omega(3));
    const auto narrowed = acc8.narrow<4>();
    const bool predicates = a.is_real() || a.is_integer() || a.is_unit() || a.is_monomial_unit();
    const std::size_t allocations = allocation_count - before;

    REQUIRE(allocations == 0);
    REQUIRE(quotient == a * b * A4::sqrt2().mul_omega(-3));
    REQUIRE_FALSE(predicates);
    REQUIRE_FALSE(acc.is_zero());
    REQUIRE_FALSE(narrowed.has_value());
}

#if defined(ACN_WITH_GMP)

namespace {

// op(d) for Acn<N, BigInt> on a fresh thread, whose scratch buffers are
// still unallocated (since #46, Acn<N, BigInt> borrows them), with the
// first, second, ... allocation failing in turn, until op completes. After
// every failure d must be unchanged or hold the exact result, possibly not
// canonical (DESIGN.md §3.5; scale(0) canonicalizes it). Returns the number
// of failures injected, or -1 for a wrong value.
template <class A, class Op>
int require_basic_guarantee_cold(const A& before, const A& expected, Op op) {
    for (int k = 0;; ++k) {
        bool threw = false, correct = false;
        std::thread([&] {
            A d = before;
            fail_countdown = k;
            try {
                op(d);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            fail_countdown = -1;
            const A value = d.scale(0);
            correct = value == expected || (threw && value == before);
        }).join();
        CAPTURE(k);
        REQUIRE(correct);
        if (!threw)
            return k;
    }
}

template <std::size_t N>
void check_cold_scratch() {
    using A = acn::Acn<N, acn::BigInt>;
    std::array<i64, N> unit{}, other{};
    unit[0] = 1;
    other[0] = 3;
    other[1] = -1;
    const A one = A::from_ints(unit, 0);
    const A x = A::from_ints(other, 1);    // canonical, k = 1: an odd distance to one
    const A half = A::from_ints(unit, 2);  // 1/2
    REQUIRE(x.scale_exp() == 1);
    // d += a*b with the accumulator raised by an odd amount (k 0 -> 3),
    // and with the product raised.
    REQUIRE(require_basic_guarantee_cold(one, one + x * half, [&](A& d) { fma_into(d, x, half); }) >= 1);
    REQUIRE(require_basic_guarantee_cold(x * half, x * half + x, [&](A& d) { fma_into(d, x, one); }) >= 1);
    REQUIRE(require_basic_guarantee_cold(one, one + x, [&](A& d) { add_into(d, d, x); }) >= 1);
    REQUIRE(require_basic_guarantee_cold(one, one - x, [&](A& d) { sub_into(d, d, x); }) >= 1);
    REQUIRE(require_basic_guarantee_cold(x, x + one, [&](A& d) { d += one; }) >= 1);
    REQUIRE(require_basic_guarantee_cold(x, x * x, [&](A& d) { mul_into(d, d, d); }) >= 1);
    REQUIRE(require_basic_guarantee_cold(x, x * half, [&](A& d) { d *= half; }) >= 1);
}

}  // namespace

// Review of #46: fma_into aligned d in place by shifting it and only then
// borrowing the temporaries of the odd sqrt(2) step, so a std::bad_alloc
// from a thread's first borrow left d shifted with its old k: a wrong
// value. The temporaries are now borrowed before d is written.
TEST_CASE("Acn<N, BigInt> operations on cold scratch leave d unchanged or exact under allocation failure",
          "[static][alloc][bigint]") {
    check_cold_scratch<4>();
    check_cold_scratch<16>();
}

#endif

// Review of #7: the root table of a precision is kept for the lifetime of
// the process, 48 bytes per root, so one to_complex() at n = 2^24 kept
// 768 MiB allocated. Above detail::kMaxRootTable the roots of the nonzero
// coefficients are computed instead, and nothing is allocated.
TEST_CASE("to_complex and to_interval cache no roots above kMaxRootTable", "[dynamic][alloc][interval]") {
    static_assert(acn::detail::kMaxRootTable < (u32{1} << 18));
    for (const u32 n : {u32{1} << 18, u32{1} << 20}) {
        INFO(n);
        volatile i64 opaque = 3;
        std::vector<i64> c(n);
        c[0] = opaque;
        c[n / 4] = -1;           // omega^(n/4) = e^(i*pi/4)
        c[n / 2 + 1] = opaque;   // a root computed from the first octant
        const Dyn x = Dyn::from_ints(n, c, 2);
        const std::size_t before = allocation_count;
        const std::complex<double> z = x.to_complex();
        const acn::ComplexInterval iv = acn::to_interval(x);
        REQUIRE(allocation_count == before);
        REQUIRE(iv.contains(z));
        // pi*(n/2 + 1)/n = pi/2 + pi/n.
        const double angle = std::numbers::pi / n;
        const std::complex<double> expected =
            (3.0 - std::complex<double>(std::numbers::sqrt2 / 2, std::numbers::sqrt2 / 2) +
             3.0 * std::complex<double>(-std::sin(angle), std::cos(angle))) / 2.0;
        REQUIRE(std::abs(z - expected) < 1e-15);
    }
}

// Review of #19 (CodeRabbit on PR #56): from_ints and from_coeffs
// allocated the n coefficients before they checked that there are n, so a
// mismatch at a large n raised std::bad_alloc if that allocation failed,
// instead of std::invalid_argument.
TEST_CASE("AcnDyn from_ints and from_coeffs check the coefficient count before allocating", "[dynamic][alloc]") {
    const std::array<i64, 1> one_int{1};
    const std::array<acn::CheckedI64, 1> one_coeff{acn::CheckedI64(1)};
    const std::vector<i64> ints_1024(1024, 1);
    enum Outcome { kNothing, kInvalidArgument, kBadAlloc };
    // What make() raises while every allocation above 1 KiB fails. n = 1024
    // coefficients take 8 KiB.
    auto outcome = [](auto make) {
        Outcome result = kNothing;
        fail_above = 1024;
        try {
            (void)make();
        } catch (const std::invalid_argument&) {
            result = kInvalidArgument;
        } catch (const std::bad_alloc&) {
            result = kBadAlloc;
        }
        fail_above = 0;
        return result;
    };
    REQUIRE(outcome([&] { return Dyn::from_ints(1024, one_int, 0); }) == kInvalidArgument);
    REQUIRE(outcome([&] { return Dyn::from_coeffs(1024, one_coeff, 0); }) == kInvalidArgument);
    REQUIRE(outcome([&] { return Dyn::from_ints(1024, ints_1024, 0); }) == kBadAlloc);  // the count matches
    REQUIRE(outcome([&] { return Dyn::from_ints(3, one_int, 0); }) == kInvalidArgument);
}

// Review of #30 (CodeRabbit on PR #56): an operation that resizes d
// allocated d's new storage, wrote the result into it, and only then
// borrowed canonicalize's scratch buffer. On a thread that had not used
// that buffer at this size yet the borrow allocates, and if that failed,
// d was left resized and holding the result before canonicalization.
// (The test above warms the buffer through sample(), so it did not see
// this.) canonicalize uses no scratch any more, and AcnDyn passes none.
TEST_CASE("AcnDyn operations that resize their destination stay strong on a thread with cold scratch",
          "[dynamic][alloc]") {
    // On a fresh thread, so that every scratch buffer is empty: op(d)
    // with its first, second, ... allocation failing, as in
    // require_strong_guarantee. Returns the number of failures that
    // changed d, or -1 if op allocated nothing. The assertions are made on
    // this thread, as Catch2's are not thread-safe.
    auto changes = [](auto op) {
        int changed = -1;
        std::thread([&] {
            for (int k = 0;; ++k) {
                Dyn d = Dyn::zero(4);
                bool threw = false;
                fail_countdown = k;
                try {
                    op(d);
                } catch (const std::bad_alloc&) {
                    threw = true;
                }
                fail_countdown = -1;
                if (!threw) {
                    if (k == 0)
                        changed = -1;
                    return;
                }
                if (changed < 0)
                    changed = 0;
                if (d.precision() != 4 || !d.is_zero() || d.scale_exp() != 0)
                    ++changed;
            }
        }).join();
        return changed;
    };
    // one(16) is built without canonicalizing, so it borrows no scratch.
    REQUIRE(changes([](Dyn& d) { mul_into(d, Dyn::one(16), Dyn::one(16)); }) == 0);
    REQUIRE(changes([](Dyn& d) { add_into(d, Dyn::one(16), Dyn::one(16)); }) == 0);
    REQUIRE(changes([](Dyn& d) { sub_into(d, Dyn::one(16), Dyn::imag(16)); }) == 0);
    REQUIRE(changes([](Dyn& d) { fma_into(d, Dyn::one(16), Dyn::imag(16)); }) == 0);
}
