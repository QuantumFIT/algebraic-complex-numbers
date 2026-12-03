// PLAN.md §8.1 bullet 1: add, mul, fma, canonicalize, ==, hash for
// Acn<4|8|16|32, Checked<i64>>, Acn<4, BigInt>, AcnDyn at matching n.
//
// Each benchmarked operation is run against a fixed pair of pre-generated
// random operands (never mutated across iterations, except fma_into's
// accumulator, which is reset to a fixed start value on every iteration
// rather than left to accumulate -- see the comment at bench_fma) so that
// per-iteration cost stays representative instead of drifting as
// coefficient magnitude grows.
//
// canonicalize is measured twice, on a copy of the coefficients: on an
// input that is already canonical (only canonicalize's checks run; scale()
// no longer canonicalizes, #48) and on a numerator 2*sqrt(2)*u that takes
// one even step and one 1/sqrt(2) step.
// operator== is measured on an equal pair (a copy, the unique-table hit,
// which compares every coefficient) and on an unequal pair (which returns
// at the first difference). Operands that a benchmark loop would otherwise
// treat as invariant are laundered.
//
// With --smoke every benchmark runs once, and the program fails if one of
// them does not compute what it claims (ctest runs it that way).

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <span>
#include <string_view>
#include <vector>

#include "acn/acn.hpp"
#include "bench/support/micro_bench.hpp"

using namespace acn::bench;

namespace {

bool g_failed = false;

void check(bool ok, const char* name) {
    if (!ok) {
        std::printf("FAILED: %s does not compute what it claims\n", name);
        g_failed = true;
    }
}

// The raw numerator 2*sqrt(2)*u of the canonical numerator u (at k + 3),
// which canonicalize reduces back to u with one even and one 1/sqrt(2) step.
template <class Int>
std::vector<Int> reducible_numerator(std::span<const Int> u) {
    std::vector<Int> out(u.size()), scratch(u.size());
    acn::ring::mul_by_sqrt2<Int>(std::span<Int>(out), u, std::span<Int>(scratch));
    for (auto& value : out)
        value = value.shift_left(1);
    return out;
}

// Benchmarks canonicalize of start at k start_k (copied into a work
// buffer on every iteration); checks that it gives (u, k).
template <class Int>
void bench_canonicalize_of(const char* name, const std::vector<Int>& start, acn::ScaleExp start_k,
                           std::span<const Int> u, acn::ScaleExp k) {
    std::vector<Int> work = start;
    acn::ScaleExp work_k = 0;
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            std::copy(start.begin(), start.end(), work.begin());
            work_k = start_k;
            launder(work_k);
            acn::canonicalize<Int>(std::span<Int>(work), work_k);
            do_not_optimize(work[0]);
        }
    }));
    check(work_k == k && std::equal(work.begin(), work.end(), u.begin()), name);
}

// canonicalize of the canonical (u, k) itself, and of the numerator above.
template <class Int>
void bench_canonicalize(const char* canonical_name, const char* reducing_name, std::span<const Int> u,
                        acn::ScaleExp k) {
    bench_canonicalize_of<Int>(canonical_name, std::vector<Int>(u.begin(), u.end()), k, u, k);
    bench_canonicalize_of<Int>(reducing_name, reducible_numerator<Int>(u), static_cast<acn::ScaleExp>(k + 3), u, k);
}

template <std::size_t N, class Int>
acn::Acn<N, Int> random_value(std::mt19937_64& rng, acn::i64 bound) {
    std::uniform_int_distribution<acn::i64> dist(-bound, bound);
    std::array<acn::i64, N> coeffs{};
    for (auto& v : coeffs)
        v = dist(rng);
    return acn::Acn<N, Int>::from_ints(coeffs, 0);
}

template <std::size_t N, class Int>
void bench_precision(const char* backend_name) {
    std::mt19937_64 rng(1000 + N);
    auto a = random_value<N, Int>(rng, 5);
    auto b = random_value<N, Int>(rng, 5);
    auto start_acc = acn::Acn<N, Int>::zero();

    char name[128];

    std::snprintf(name, sizeof(name), "add<%zu,%s>", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            auto r = a + b;
            do_not_optimize(r);
        }
    }));

    // Terms whose k differ by an odd amount (common after H gates): the
    // scale alignment multiplies one side by sqrt(2).
    const auto b_odd = b.scale(-1);
    auto sum_odd = a;
    std::snprintf(name, sizeof(name), "add<%zu,%s> (k gap 1)", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            sum_odd = a + b_odd;
            do_not_optimize(sum_odd);
        }
    }));
    check(b_odd.is_zero() || sum_odd - b_odd == a, name);

    std::snprintf(name, sizeof(name), "mul<%zu,%s>", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            auto r = a * b;
            do_not_optimize(r);
        }
    }));

    std::snprintf(name, sizeof(name), "fma<%zu,%s>", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            auto acc = start_acc;
            fma_into(acc, a, b);
            do_not_optimize(acc);
        }
    }));

    std::snprintf(name, sizeof(name), "canonicalize<%zu,%s> (canonical input)", N, backend_name);
    char reducing_name[128];
    std::snprintf(reducing_name, sizeof(reducing_name), "canonicalize<%zu,%s> (one even and one sqrt2 step)", N,
                  backend_name);
    bench_canonicalize<Int>(name, reducing_name, a.coeffs(), a.scale_exp());

    auto a_copy = a;
    bool equal = false;
    std::snprintf(name, sizeof(name), "operator==<%zu,%s> (equal)", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            launder(a);
            launder(a_copy);
            equal = (a == a_copy);
            do_not_optimize(equal);
        }
    }));
    check(equal, name);

    std::snprintf(name, sizeof(name), "operator==<%zu,%s> (unequal)", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            launder(a);
            launder(b);
            equal = (a == b);
            do_not_optimize(equal);
        }
    }));
    check(!equal, name);

    std::snprintf(name, sizeof(name), "hash_value<%zu,%s>", N, backend_name);
    print_result(run(name, [&](std::uint64_t iters) {
        acn::u64 acc_hash = 0;
        for (std::uint64_t i = 0; i < iters; ++i) {
            acc_hash = acn::hash_value(a);
            do_not_optimize(acc_hash);
        }
    }));
}

void bench_dyn(acn::u32 n) {
    using Int = acn::CheckedI64;
    using AcnDyn = acn::AcnDyn<Int>;
    std::mt19937_64 rng(2000 + n);
    std::uniform_int_distribution<acn::i64> dist(-5, 5);
    std::vector<acn::i64> coeffs_a(n), coeffs_b(n);
    for (auto& v : coeffs_a)
        v = dist(rng);
    for (auto& v : coeffs_b)
        v = dist(rng);
    auto a = AcnDyn::from_ints(n, coeffs_a, 0);
    auto b = AcnDyn::from_ints(n, coeffs_b, 0);
    auto start_acc = AcnDyn::zero(n);

    char name[128];

    std::snprintf(name, sizeof(name), "add<AcnDyn,n=%u>", n);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            auto r = a + b;
            do_not_optimize(r);
        }
    }));

    std::snprintf(name, sizeof(name), "mul<AcnDyn,n=%u>", n);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            auto r = a * b;
            do_not_optimize(r);
        }
    }));

    std::snprintf(name, sizeof(name), "fma<AcnDyn,n=%u>", n);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            auto acc = start_acc;
            fma_into(acc, a, b);
            do_not_optimize(acc);
        }
    }));

    std::snprintf(name, sizeof(name), "canonicalize<AcnDyn,n=%u> (canonical input)", n);
    char reducing_name[128];
    std::snprintf(reducing_name, sizeof(reducing_name), "canonicalize<AcnDyn,n=%u> (one even and one sqrt2 step)", n);
    bench_canonicalize<Int>(name, reducing_name, a.coeffs(), a.scale_exp());

    auto a_copy = a;
    bool equal = false;
    std::snprintf(name, sizeof(name), "operator==<AcnDyn,n=%u> (equal)", n);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            launder(a);
            launder(a_copy);
            equal = (a == a_copy);
            do_not_optimize(equal);
        }
    }));
    check(equal, name);

    std::snprintf(name, sizeof(name), "operator==<AcnDyn,n=%u> (unequal)", n);
    print_result(run(name, [&](std::uint64_t iters) {
        for (std::uint64_t i = 0; i < iters; ++i) {
            launder(a);
            launder(b);
            equal = (a == b);
            do_not_optimize(equal);
        }
    }));
    check(!equal, name);

    std::snprintf(name, sizeof(name), "hash_value<AcnDyn,n=%u>", n);
    print_result(run(name, [&](std::uint64_t iters) {
        acn::u64 acc_hash = 0;
        for (std::uint64_t i = 0; i < iters; ++i) {
            acc_hash = acn::hash_value(a);
            do_not_optimize(acc_hash);
        }
    }));
}

}  // namespace

int main(int argc, char** argv) {
    smoke_mode() = argc > 1 && std::string_view(argv[1]) == "--smoke";
    std::printf("=== Acn<N, CheckedI64> ===\n");
    bench_precision<4, acn::CheckedI64>("i64");
    bench_precision<8, acn::CheckedI64>("i64");
    bench_precision<16, acn::CheckedI64>("i64");
    bench_precision<32, acn::CheckedI64>("i64");

#if defined(ACN_WITH_GMP)
    std::printf("\n=== Acn<4, BigInt> ===\n");
    bench_precision<4, acn::BigInt>("BigInt");
#endif

    std::printf("\n=== AcnDyn<CheckedI64> ===\n");
    bench_dyn(4);
    bench_dyn(8);
    bench_dyn(16);
    bench_dyn(32);

    return g_failed ? 1 : 0;
}
