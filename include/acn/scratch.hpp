#pragma once

// Thread-local reusable scratch buffers for AcnDyn's internal temporaries
// (PLAN.md §5.1/§5.3's "context-owned ScratchBuffer" motivation), and for
// Acn<N, Int>'s when Int is not trivially copyable (BigInt: a fresh array
// would allocate limbs for every coefficient written into it, where a
// reused one keeps them).
// AcnDyn's operations for n > kInlineN previously allocated a fresh
// std::vector<Int> on every call for canonicalize's 2n scratch (which
// canonicalize no longer needs), the scale-aligned copies in align_and_combine, and fma_into's product/
// accumulator copies -- exactly the per-term allocation cost DESIGN.md
// §5.4/§8 says the _into forms exist to avoid.
//
// This is a lighter-weight stand-in for PLAN.md's full per-NumberContext
// ScratchBuffer: a plain thread_local growable buffer per named role
// rather than something owned by (and scoped to the lifetime of) a
// NumberContext. It gets the actual performance property PLAN.md is after
// (no repeated heap allocation once a thread's largest-seen n has been
// reached for a role) without threading a context through every
// operation. A buffer never shrinks: it keeps the largest size a thread
// asked for (BigInt limbs included) until the thread exits.
//
// A distinct Tag is required per role that can be *concurrently* live
// within one call (e.g. align_and_combine needs its `ca` and `cb` copies
// at the same time) -- this is deliberately not one shared buffer, since
// that would let two live borrows alias. Every call site here was
// checked by inspection to use its buffer only for the duration of one
// function call, with no reentrant call back into the same Tag while that
// borrow is still live, so one buffer per thread and Tag is sufficient.
//
// A buffer is only reallocated (at least doubling) when a call asks for
// more than its capacity, so this is amortized zero-allocation: after a
// thread has processed its largest-seen n for a given Tag, later calls at
// that size or smaller allocate nothing. scratch_capacity() exposes that
// backing capacity so tests can verify "no growth after warmup" directly,
// without a global operator new/delete interposer (which risks
// interacting badly with the sanitizer builds' own allocator hooks).
//
// Thread exit (#31): a thread's buffers are freed when it exits, by a
// thread_local releaser created along with its first buffer. Destructors
// that run later in that exit may still do AcnDyn arithmetic: those of
// thread_local objects created before the first buffer and, in the main
// thread, those of all static objects (C++ destroys a thread's
// thread_local objects first, in reverse order of construction). The
// slot's own state is a trivially destructible thread_local that is never
// destroyed, so it stays valid: once the releaser has run, every borrow
// allocates a buffer of its own, which the returned ScratchSpan frees when
// it goes out of scope.

#include <algorithm>
#include <cstddef>
#include <span>

#include "acn/config.hpp"

namespace acn::inline ACN_ABI_NAMESPACE::detail {

enum class ScratchTag {
    Sqrt2Rotated,
    Sqrt2Scratch,
    AlignCa,
    AlignCb,
    FmaProduct,
    FmaAccumulator,
    MulProduct,
};

/// A borrowed scratch buffer of n Ints, used through std::span<Int>. It is
/// a view of the thread's buffer for its slot or, late in thread exit, a
/// buffer of its own that it frees when it goes out of scope.
// Not copyable, and a temporary does not convert to a span, so
// `std::span<Int> s = scratch_span<Int, Tag>(n);` does not compile: the
// borrow would end with that statement. Call sites keep the ScratchSpan
// itself (`auto s = scratch_span<Int, Tag>(n);`).
template <class Int>
class ScratchSpan {
public:
    ScratchSpan(std::span<Int> view, Int* owned) : view_(view), owned_(owned) {}
    ScratchSpan(const ScratchSpan&) = delete;
    ScratchSpan& operator=(const ScratchSpan&) = delete;
    ~ScratchSpan() {
        if (owned_ != nullptr) [[unlikely]]
            release(owned_);
    }

    Int& operator[](std::size_t i) const { return view_[i]; }
    std::size_t size() const { return view_.size(); }

    operator std::span<Int>() const& { return view_; }
    operator std::span<const Int>() const& { return view_; }
    operator std::span<Int>() const&& = delete;
    operator std::span<const Int>() const&& = delete;

private:
    ACN_COLD static void release(Int* owned) { delete[] owned; }

    std::span<Int> view_;
    Int* owned_;
};

template <class Int, ScratchTag Tag>
class ScratchSlot {
public:
    static ScratchSpan<Int> borrow(std::size_t n) {
        const State& state = this_thread();
        if (n <= state.capacity) [[likely]]
            return ScratchSpan<Int>(std::span<Int>(state.data, n), nullptr);
        return borrow_slow(n);
    }

    static std::size_t capacity() { return this_thread().capacity; }

private:
    // Constant-initialized and trivially destructible: accessed without an
    // initialization guard, and never destroyed, so it can be read at any
    // point of the thread's exit.
    struct State {
        Int* data;
        std::size_t capacity;
        bool released;  // the thread's Releaser has run
    };

    static State& this_thread() {
        thread_local constinit State state{nullptr, 0, false};
        return state;
    }

    // Frees the thread's buffer when the thread exits.
    struct Releaser {
        Releaser() = default;
        Releaser(const Releaser&) = delete;
        Releaser& operator=(const Releaser&) = delete;
        ~Releaser() {
            State& state = this_thread();
            delete[] state.data;
            state = State{nullptr, 0, true};
        }
    };

    ACN_COLD static ScratchSpan<Int> borrow_slow(std::size_t n) {
        State& state = this_thread();
        if (state.released) {
            Int* owned = new Int[n]();
            return ScratchSpan<Int>(std::span<Int>(owned, n), owned);
        }
        // Constructed by the thread's first allocation, so destroyed before
        // every thread_local object constructed earlier. Never reached once
        // destroyed (released is set then).
        thread_local Releaser releaser;
        (void)releaser;
        const std::size_t grown_capacity = std::max(n, 2 * state.capacity);
        Int* grown = new Int[grown_capacity]();
        delete[] state.data;
        state.data = grown;
        state.capacity = grown_capacity;
        return ScratchSpan<Int>(std::span<Int>(grown, n), nullptr);
    }
};

template <class Int, ScratchTag Tag>
ScratchSpan<Int> scratch_span(std::size_t n) {
    // The buffer holds stale values from earlier borrows at this Tag;
    // every call site here fully overwrites [0, n) before reading it back,
    // so that's never observed.
    return ScratchSlot<Int, Tag>::borrow(n);
}

template <class Int, ScratchTag Tag>
std::size_t scratch_capacity() {
    return ScratchSlot<Int, Tag>::capacity();
}

}  // namespace acn::detail
