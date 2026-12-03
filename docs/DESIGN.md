# Algebraic Complex Numbers — Design Document

Status: the design the header-only library in `include/acn/` implements. It was
written before the code, as a from-scratch rewrite of an earlier prototype (not part of
this repository) whose bugs it mentions as lessons. Where the implementation differs,
the text says so.

---

## 1. Purpose

The library provides **exact** (error-free) arithmetic over the complex numbers that
occur as amplitudes in quantum circuits built from a finite, dyadic gate set. It is a
low-level building block for **formal-methods tools for quantum computing**:
equivalence checkers, symbolic simulators, decision-diagram (DD) packages,
model checkers and SMT-adjacent decision procedures.

Floating point is unusable in that setting for two reasons:

1. **Soundness.** A verifier that answers "these two circuits are equivalent" must not
   do so because two amplitudes agreed to 15 digits. Conversely, near-cancellation
   must not be reported as inequivalence.
2. **Canonicity.** DD-based tools identify nodes by the *bit pattern* of their edge
   weights. With floats, `1/sqrt(2) * sqrt(2) != 1`, so structurally identical states
   get distinct nodes, the unique table blows up, and the whole point of the data
   structure is lost. Exact arithmetic with a **canonical representation** restores
   the property that equal amplitudes have equal representations.

The library is therefore not a general-purpose computer-algebra number type. It is a
narrow, fast, allocation-conscious value type for one specific ring, designed to be
embedded in hot loops (matrix products, DD `apply` recursions, unique-table lookups).

### 1.1 Non-goals

- No general algebraic numbers, no field extensions outside the 2-power cyclotomic
  tower, no minimal-polynomial machinery, no Groebner/resultant computation.
- No transcendental functions, no rotation by angles that are not dyadic multiples of
  `2*pi`. Arbitrary-angle gates must be handled by the caller (approximate synthesis,
  or a different number type).
- No arbitrary-precision *floating* arithmetic (MPFR-style). Approximation to
  `double`/`complex<double>` exists only as an output/heuristic facility (§7).
- Not a linear-algebra library. A thin matrix layer is provided (§9) because the
  prototype has one and tools need it, but BLAS-grade performance is out of scope.

---

## 2. Mathematical model

Fix `n`, a power of two, and let

```
omega = e^(i*pi/n),        so omega^n = -1  and  omega is a primitive 2n-th root of unity.
```

The ring of interest is

```
R_n = Z[omega] = Z[x] / (x^n + 1)
```

which is the ring of integers of the cyclotomic field `Q(zeta_{2n})` (for `2n` a power
of two, the `2n`-th cyclotomic polynomial *is* `x^n + 1`, so `R_n` is free of rank `n`
over `Z` with basis `1, omega, ..., omega^(n-1)`).

A library value is a pair `(u, k)` with `u in R_n` and `k in Z`, denoting

```
     u                                    n-1
z = ------- ,        where   u  =   sum   sum  c_j * omega^j ,   c_j in Z.
    sqrt(2)^k                             j=0
```

Equivalently `z = (1/sqrt(2))^k * (c_0 + c_1*omega + ... + c_{n-1}*omega^(n-1))`.
`k` is called the **scale exponent**; it may be **negative** (§4.3 explains why this
matters). The stored data is thus the coefficient vector `c` plus `k`.

### 2.1 Why this ring

- `n = 1`: the Gaussian-like integers `Z` — trivial.
- `n = 2`: `Z[i]` plus `sqrt(2)` powers — exactly the amplitudes of **Clifford**
  circuits.
- `n = 4`: `Z[e^(i*pi/4)][1/sqrt(2)]` — exactly the amplitudes reachable by
  **Clifford+T** circuits. Every amplitude of every Clifford+T circuit is
  representable, and this is the case the prototype hard-codes as
  `AlgebraicComplexNumber4`. This is the single most important configuration.
- `n = 2^(m-1)`: amplitudes of circuits containing `Rz(2*pi/2^m)` / controlled-phase
  gates of order `2^m`, i.e. QFT-style circuits.

For `n < 4`, `R_n` has no `sqrt(2)`, and canonical form only divides out factors of 2,
so a nonzero value's `k` keeps its parity. A sum of two nonzero values whose `k` differ
by an odd amount (`1 + 1/sqrt(2)`) is therefore not representable at `n < 4`:
`Acn<N>` with `N < 4` raises `std::domain_error` for it, and `AcnDyn` computes it at
`n = 4` (§6). Likewise `sqrt2()`/`inv_sqrt2()` need `n >= 4` and `imag()` needs `n >= 2`
(a compile error for `Acn<N>`, `std::invalid_argument` for `AcnDyn`).

So `n` **is** the "precision" knob referred to throughout: it selects which dyadic
angles are representable exactly. Larger `n` costs memory (`n` coefficients) and
multiplication time; the coefficients themselves are exact at every `n`.

### 2.2 Key identities the implementation relies on

Let `w = omega`. All of these are exact and cheap.

| Identity | Consequence for the implementation |
| --- | --- |
| `w^n = -1` | Multiplication is a **negacyclic convolution**: index overflow flips sign. |
| `w^j * u` for `0 <= j < 2n` | Multiplying by a root of unity is a **rotation of the coefficient array with sign flips** — no arithmetic on coefficients at all. |
| `sqrt(2) = w^(n/4) - w^(3n/4)` (valid for `n >= 4`) | Scale changes by an odd amount are two shifted adds/subs, not a general multiply. |
| `i = w^(n/2)` | Multiplication by `i` is a rotation. |
| `conj(w^j) = w^(-j) = -w^(n-j)` (for `0 < j < n`) | Conjugation is an index reversal with sign flips. |
| `2 = -i * (1 + i)^2`, and `(1 - w)^n ~ 2` up to a unit | `sqrt(2)` is invertible once `k` is allowed to be negative; the prime above 2 is `lambda = 1 - w`, and `sqrt(2)` is a unit times `lambda^(n/2)`. Underlies the canonicalization test in §4.2. |
| `R_n` embeds in `R_m` whenever `n \| m`, via `w_n -> w_m^(m/n)` | Values of different precision can be combined by **index stretching** (§6), no re-derivation. |

> **Prototype discrepancy to fix.** The two prototype implementations disagree on what
> "increase `k` by one" means. `AlgebraicComplexNumber4::rescale` multiplies the
> numerator by `sqrt(2) = w - w^3`, while the generic `AlgebraicComplexNumber::rescale`
> multiplies by `w^(n/4) + w^(3n/4) = i*sqrt(2)`, and the current tests encode the
> latter. The generic `operator*` also *multiplies* the two scale exponents
> (`mpz_mul(result.scaling_factor, ...)`) where it must *add* them. The rewrite must
> fix `sqrt(2) = w^(n/4) - w^(3n/4)` as the one definition, in one place, and test the
> two backends against each other (§10).

---

## 3. The two implementations

Both implement the same concept (§3.3) and the same semantics; they differ only in
where `n` comes from and what that permits.

### 3.1 `Acn<N, Int>` — compile-time precision

```cpp
template <std::size_t N, IntBackend Int = CheckedI64>
class Acn {
    std::array<Int, N> c;   // coefficients, index j == omega^j
    ScaleExp           k;    // i32, or i64 with ACN_SCALE_EXP_64; see 4.4
};
```

Properties that follow from `N` being a template parameter, all of which matter for
verification workloads:

- **No heap allocation, no indirection.** The value is `sizeof(Int)*N + sizeof(k)`
  bytes (plus padding), stored inline. `Acn<4, CheckedI64>` is 40 bytes and fits in a
  cache line — it can live directly inside a DD edge, a matrix cell, or a hash-table
  slot. (`divide_exact` is the exception: its norm computation uses `std::vector`
  scratch.) With `BigInt` the coefficients own GMP limbs, and the internal temporaries
  of the operations are the thread's reused scratch buffers (as for `AcnDyn`, §3.2),
  which a thread's first use allocates: that can throw `std::bad_alloc` (§3.5).
- **Trivially copyable** when `Int` is (`CheckedI64`, `CheckedI128`), so containers can
  `memcpy`, and `operator==` is a componentwise compare on canonical values.
- **Fully unrolled kernels.** The `N*N` negacyclic convolution for `N = 4` unrolls to
  16 multiply-accumulates with compile-time-known signs. The wrap-around test
  `j1 + j2 >= N` and the sign flip are resolved at compile time, and `N/4`, `3N/4`,
  `N/2` are constants. This is the difference between a handful of nanoseconds and a
  function call with loop overhead and bignum bookkeeping. For a `Checked` backend and
  `N >= 8` the product uses a fixed-`N` kernel that keeps the accumulators in
  registers (`ring::mul_fixed`): with GCC 15 at `-O3` about a third fewer instructions
  at `N = 8` and half at `N = 16`, less with GCC 13 (`N = 8`: 0.8x) and Clang 20
  (`N = 8`: 0.9x, `N = 16`: 0.7x). At `N = 4`
  GCC's `-O3` code for the generic loop is faster, so `N = 4` keeps it.
- **Static checks.** `static_assert(std::has_single_bit(N))`; conversions
  `Acn<N> -> Acn<M>` only compile when `N` divides `M`.
- **Constexpr constants.** `zero()`, `one()`, `imag()`, `sqrt2()` and `inv_sqrt2()` are
  `constexpr` (with a `Checked` backend), and so are `is_zero()`, `is_one()`,
  `coeffs()`, `scale_exp()`, `==` and `<=>`; an overflow during constant evaluation is
  a compile error. Gate matrices are not: `Matrix<T>` is `std::vector`-backed, and
  memory allocated during constant evaluation cannot outlive it.

This is the type tools should use by default, with `N` fixed by the gate set
(`N = 4` for Clifford+T).

### 3.2 `AcnDyn<Int>` — runtime precision

```cpp
template <IntBackend Int = CheckedI64>
class AcnDyn {
    Int*      c;      // n coefficients: inline for n <= 8, else new[]
    u32       n;      // power of two in [1, 2^30], chosen at construction
    ScaleExp  k;
};
```

Needed when the gate set is only known after parsing the input circuit, when a tool
wants to *raise* precision adaptively (a QFT over `q` qubits needs `n = 2^(q-1)`), or
when different subproblems use different `n`.

Design consequences:

- `n` is carried per value and checked wherever a precision is chosen: it must be a
  power of two in `[1, AcnDyn::kMaxPrecision]` (`2^30`, which keeps index arithmetic in
  `u32`; `AcnDyn::is_valid_precision(n)`), else `std::invalid_argument`. Every binary
  operation on mismatched `n` widens (§6), in every build.
- `zero(n = 1)` and `one(n = 1)` default to precision 1. Since operations widen, a
  precision-1 identity is the identity at every precision, which is what lets
  `AcnDyn` model `AlgebraicComplex` (whose `T::zero()` takes no argument), so
  `Matrix<AcnDyn>` and `EchelonBasis<AcnDyn>` work.
- A moved-from `AcnDyn` is `zero()` (precision 1, `k = 0`), for inline and heap
  storage alike. Copy assignment and every operation that resizes its destination
  give the strong exception guarantee for that resize; an operation as a whole gives
  the basic guarantee (§3.5).
- Allocation is the dominant cost, so: (a) a **small-buffer optimization** keeping
  `n <= 8` coefficients inline covers the Clifford+T case with no allocation at all;
  (b) every operation has an `_into(dst, a, b)` form that writes into an existing value,
  and internal temporaries come from thread-local scratch buffers that are reused
  (they never shrink, and stay usable while thread-local destructors run), so an
  `_into` operation at a fixed `n` stops allocating once the buffers have grown. An
  **injected allocator/arena** that bump-allocates a whole DD level is not
  implemented: a value with `n > 8` owns a `new[]` array.
- A `NumberContext` object fixes `n` for the values it creates (`ctx.one()`,
  `ctx.from_ints(...)`). This replaces the prototype's habit of passing a pointer to an
  external `zero` element around (`ComplexMatrix::zero`), which is fragile and does not
  survive copies. It does not own an allocator or interned constants.

### 3.3 Shared concept

Generic code (matrices, DD packages, tests) is written against a concept, so the two
implementations — and any future backend — are interchangeable:

```cpp
template <class T>
concept AlgebraicComplex = requires (T a, T b, T& d, long long j, ScaleExp s) {
    { T::zero() } -> std::same_as<T>;   { T::one() } -> std::same_as<T>;
    { a + b } -> std::same_as<T>;       { a * b } -> std::same_as<T>;
    { a - b } -> std::same_as<T>;       { -a }    -> std::same_as<T>;
    { a.is_zero() } -> std::same_as<bool>;
    { a == b }      -> std::same_as<bool>;
    { a.conj() }    -> std::same_as<T>;
    { a.mul_omega(j) } -> std::same_as<T>;      // rotation
    { a.scale(s) }     -> std::same_as<T>;      // multiply by sqrt(2)^s
    { hash_value(a) } -> std::same_as<u64>;
    { a.to_complex() };
    add_into(d, a, b); mul_into(d, a, b); fma_into(d, a, b);
};
```

Both `Acn<N, Int>` and `AcnDyn<Int>` model it. The integer backend has a concept of its
own, `IntBackend` (`concepts.hpp`), listing everything the library uses of `Int`:
nothrow default construction and move, construction from `i64`, `+ - *`, unary `-`,
`==`, `<=>` (`std::strong_ordering`), `is_zero`, `is_even`, `ctz`, `halve_exact`,
`shift_left`, `shift_right`, the static `half_sum`/`half_difference`, `divide_exact`,
`to_double`, `hash_component`, `to_string`, the static `parse` (which must accept
exactly `-?[0-9]+`), and the static `overflow_seen`/`clear_overflow`. `Acn` and `AcnDyn`
are constrained on it, so a backend that lacks something fails at the template
boundary rather than deep inside an instantiation.

The prototype's approach — templating on a *storage* policy
(`AlgebraicComplexNumber<DenseNumberStore>`) — solved the wrong axis. The interesting
variation is `(precision binding) x (integer backend)`, not the coefficient container.

### 3.4 Integer backend `Int`

Coefficient growth, not `n`, is what actually decides performance.

| Backend | Use |
| --- | --- |
| `CheckedI64` = `Checked<i64>` (default) | Covers the overwhelming majority of verification runs. Every operation is **checked** for overflow (`__builtin_*_overflow`), and overflow is a *reported condition*, never silent UB: it sets a sticky, thread-local flag (`CheckedI64::overflow_seen()`), and the result is meaningless from then on. |
| `CheckedI128` = `Checked<__int128>` | Middle tier; still register-resident and trivially copyable, with its own flag. Builds in strict ISO C++20 as well as with GNU extensions. |
| `mpz` wrapper (`BigInt`) | Fallback for pathological growth. RAII, move-aware, and **never** exposed in the public API as a raw `mpz_t` (the prototype leaks `mpz_t&` out of `at()`, which makes const-correctness and canonicity impossible to enforce). |

**Two-tier execution is an explicit design goal:** a tool runs the whole computation
with `Acn<N, CheckedI64>`; if any operation reports overflow, the driver restarts the whole
computation, or the affected subtree, with `Acn<N, BigInt>` from its *inputs*
(`promote()` them). Values computed after the overflow hold wrapped coefficients and
must not be promoted. Paying bignum costs on every amplitude
because a few might overflow is the single biggest performance mistake available here,
and it is the one the prototype makes — it uses `mpz_t` for *everything*, including the
scale exponent `k`, which never needs more than 32 bits in practice.

The flag is per thread and per word type. Every arithmetic result that does not fit the
word sets it; the predicates (except `is_unit`, which computes a norm), comparisons,
hashing, `to_complex`/`to_interval`, the formatters, `try_narrow` and canonicalization
never do (canonicalization tests
`sqrt(2)`-divisibility by parity and halves sums without forming them).
`acn/convert.hpp`'s `promote` converts a `CheckedI64` value to `BigInt` and is only
meaningful for values computed while the flag was clear.

### 3.5 Errors

Three kinds of failure, kept apart:

- **The value does not fit the machine word** (`Checked` backends): the sticky
  overflow flag above. No exception; the driver polls the flag and retries with
  `BigInt`.
- **A precondition or representability violation** that would otherwise give a silent
  wrong result raises an exception in every build, through
  `ACN_REQUIRE(condition, Exception, message)` (`config.hpp`; messages start with
  `"acn: "`):
  - `std::invalid_argument` for a bad argument: an `AcnDyn` precision that is not a
    power of two in `[1, 2^30]` (also `NumberContext`, `widen(m)`, `narrow(m)`), a
    constant that needs a larger `n` (`imag(n < 2)`, `sqrt2`/`inv_sqrt2(n < 4)`), a
    coefficient count other than `n` in `from_ints`/`from_coeffs`, a non-unit passed to
    `divide_by_unit` (unless the overflow flag is set, see §5.3), an invalid argument to
    `apply_qubit_permutation`, `Matrix` operands of mismatched shapes (`+`, `*`), and
    `to_complex`/`to_interval` at a precision that is not a power of two;
  - `std::domain_error` for a result not representable at the static precision: an
    `Acn<N>` sum with `N < 4` whose terms' `k` differ by an odd amount (§2.1);
  - `std::overflow_error` for a scale exponent `k` that leaves `ScaleExp` (§4.4);
  - `std::length_error` for a `Matrix` shape whose element count overflows `size_t`.

  Without exception support (no `__cpp_exceptions`) the check prints the message to
  stderr and calls `std::abort()`. The failure path is a cold, out-of-line function, so
  a passing check costs one predictable branch.
- **An internal invariant**: `ACN_ASSERT`, checked iff `ACN_DEBUG` is nonzero.
  `ACN_DEBUG` defaults to `!NDEBUG`, and `-DNDEBUG -DACN_DEBUG=1` keeps the checks in an
  optimized build. A failed check prints file, line, function and condition and calls
  `std::abort()`.

The untrusted-input decoders (`parse`, `deserialize` and their `_dyn` forms) never
throw on malformed input; see §7.

Exception guarantees: an operation that throws leaves its destination either unchanged
or holding a correct value that may not be canonical (basic guarantee). The new `k` is
computed and checked before anything is written, so `mul_into`, `fma_into` and the
alignment of `add_into`/`sub_into` throw `std::overflow_error` with the destination
unchanged, and so do the `N < 4` `domain_error` checks. A `canonicalize` step whose
`k` would leave the range throws after the destination was written. A `std::bad_alloc`
from a thread's first borrow of a scratch buffer (`AcnDyn`, and `Acn<N, BigInt>`) is
thrown before the destination is written. The compound assignments of `Acn` and
`AcnDyn` (`+=`, `-=`, `*=`) work in place through the `_into` forms, so the same holds
for them: `x += y` that throws may leave `x` written and not canonical (before #46/#47
it left `x` unchanged). Such a value is a valid operand for the operations that
canonicalize their result: `a * b`, `mul_into` and `scale` return the canonical form,
or throw again if its `k` does not fit, and so do `a + b`, `a - b`, `add_into`,
`sub_into` and `fma_into` except in their shortcuts for zero. A zero operand of a sum
or difference, or a zero factor of `fma_into`, gives the other operand (for
`fma_into`, `d`) as it is, so the result may stay non-canonical. Other operations may
assume canonical form, among them `==`, `<=>`, `hash_value`, `is_one()`,
`is_integer()`, `is_rational()`, `serialize` and the text output; `-x`, `conj()` and
`mul_omega()` keep a non-canonical value as it is. So reassign the destination before
using it in any of those or in such a shortcut. `AcnDyn`'s copy assignment, and every
resize of a destination, give the strong guarantee.

---

## 4. Canonical form — the central design decision

### 4.1 Why it is central

Verification tools spend their time on **equality tests and hashing**, not on
arithmetic:

- DD unique tables hash edge weights on every node creation.
- Symbolic/stabilizer-style methods keep sets of amplitude vectors and dedupe them.
- Gaussian elimination over amplitudes (as in the prototype's
  `add_row_to_row_echelon_matrix`) tests "is this exactly zero?" in its inner loop.

If a value has multiple representations, then `==` must normalize before comparing
(slow, allocating) and hashing is *impossible* to do correctly. So:

> **Invariant.** Every value returned by a public operation is in canonical form.
> Consequently `operator==` is a componentwise integer comparison (a `memcmp` for
> fixed-width `Int`), and `hash_value` may hash the raw representation.

### 4.2 The canonical form

A value `(c, k)` is canonical iff:

1. **Zero is unique:** if all `c_j == 0` then `k == 0`.
2. **`k` is minimal:** `sqrt(2)` does not divide the numerator `u`, i.e. one cannot
   write `z = u' / sqrt(2)^(k-1)` with `u' in R_n`.

Condition 2 needs an effective divisibility test. Using
`sqrt(2) * u = (w^(n/4) - w^(3n/4)) * u` (two sign-flipped rotations and an add):

```
canonicalize(c, k):
    if c == 0: k = 0; return
    loop:
        t = mul_by_sqrt2(c)                # exact, in R_n, no division
        if any coefficient of t is odd: break
        c = t / 2                          # exact integer halving
        k = k - 1
```

Because `z = u/sqrt(2)^k = (u*sqrt(2)/2)/sqrt(2)^(k-1)`, each iteration preserves the
value and strictly decreases `k`; the loop terminates because the 2-adic valuation of
the coefficient vector is finite.

The implementation (`canonical.hpp`) computes the same result without forming
`sqrt(2) * u`, so a fixed-width backend can never overflow while canonicalizing:

- Bulk even reduction: divide every coefficient by `2^t`, `t = min_j ctz(c_j)`, and
  `k -= 2t` (the prototype's `normalize()`, generalized). For a `Checked` backend this
  works on the machine words: `t` is one `countr_zero` of the OR of all coefficients
  (which is also the zero test), and the scan stops at the first odd coefficient.
- Now some coefficient is odd, so `2 = sqrt(2)^2` does not divide `u`, and at most one
  `1/sqrt(2)` step remains. In blocks `B0..B3` of `n/4` coefficients,
  `sqrt(2) * u = (B1 - B3, B0 + B2, B1 + B3, B2 - B0)`, so `sqrt(2) | u` iff `c_j` and
  `c_{j+n/2}` have equal parity for every `j` — a parity test
  (`sqrt2_divides`). If it holds, `u / sqrt(2)` is the butterfly
  `((B1 - B3)/2, (B0 + B2)/2, (B1 + B3)/2, (B2 - B0)/2)` (`divide_by_sqrt2`), whose
  halves `Int::half_sum`/`half_difference` compute without forming the full sum, and
  `k -= 1`.

For `n < 4` there is no `sqrt(2)`, and the even reduction is all there is.

If the canonical `k` would leave `ScaleExp`, `canonicalize` raises `std::overflow_error`
and leaves `(c, k)` as it was given: the even reduction checks its `k` before it
shifts. A `1/sqrt(2)` step that does not fit is found before anything shifts on the
machine-word path (`Checked`), and undoes the even reduction before it throws on the
generic path (`BigInt`).

Note that canonicalization **must not** clamp `k` at zero. `z = 1/sqrt(2)` has `k = 1`;
`z = sqrt(2)` has `k = -1`. The prototype's `normalize()` refuses to reduce when it
would drive `k` negative (`if (available_k < 0) return;`), which breaks the invariant
and hence breaks hashing. Allowing negative `k` also makes `sqrt(2)` and every
`+-w^j * sqrt(2)^m` a **unit** of the represented ring `Z[w][1/sqrt(2)]`, which is what
makes DD edge-weight normalization by division feasible (§5.3).

### 4.3 What canonical form does *not* include

We deliberately do **not** canonicalize by dividing out a "leading unit" (e.g. forcing
the first nonzero coefficient positive). It would buy nothing for equality — values are
already unique — and would cost a rotation on every operation.

### 4.4 `k` representation

`k` is `ScaleExp`: `i32`, or `i64` when `ACN_SCALE_EXP_64` is defined (CMake option of
the same name). Each `H` gate adds one to `k`, each multiply adds the operands' `k`; a
circuit deep enough to overflow `i32` (2 billion) is far beyond anything tractable.
Keeping `k` a machine word — rather than the prototype's `mpz_t` — removes an
allocation and a function call from *every* arithmetic operation and from `operator==`.

Every operation that computes a new `k` goes through `scale_exp.hpp`, which computes it
exactly and raises `std::overflow_error` if it leaves `ScaleExp`, in every build. The
check is conservative in three places: a product whose raw `k` exceeds the maximum throws
even if canonicalization would have brought it back into range; `fma_into` throws for a
product whose raw `k` is below the minimum (the product itself is not representable)
before it adds the accumulator, even where `d + a*b` would be; and so does an `AcnDyn`
operation that widens an `n = 2` operand whose coefficients are both odd at the minimum
`k` (its `n >= 4` form has `k - 1`, §6), even if the result would fit. (The other factor
of a zero product is not widened: the product is zero.) Zero never overflows
`k` (its `k` is always 0), and a zero operand takes no part in a scale alignment.

`ACN_SCALE_EXP_64`, like `ACN_STATS`, is a program-wide setting: it changes the layout
of every type and the inline code, so every translation unit of a program must use the
same value. The library's names live in an inline namespace named after the
configuration (`acn::cfg_k32`, `acn::cfg_k64_stats`, ...), so passing acn types between
translation units compiled with different settings is a link error.

---

## 5. Operations and their cost

Let `n` be the precision and `M` the coefficient multiply cost.

| Operation | Algorithm | Cost |
| --- | --- | --- |
| `a + b`, `a - b` | align scales (§5.1), then `n` integer adds | `O(n)` |
| `a * b` | negacyclic convolution, `c_l = sum_{j+j'=l} a_j b_j' - sum_{j+j'=l+n} a_j b_j'`; `k` adds | `O(n^2 * M)`, unrolled for small `n` |
| `-a`, `conj(a)` | sign flips / index reversal | `O(n)`, no multiplies |
| `a * w^j` | rotate by `j mod 2n` with sign flip on wrap | `O(n)`, no multiplies |
| `a * sqrt(2)^(+-m)` | `k -= m`; a canonical value stays canonical, so no canonicalize (a parity test finds a value that a throw left non-canonical, §3.5, and canonicalizes it) | `O(n)` copy and parity test, no arithmetic |
| `a * z` for integer `z` | `n` integer multiplies | `O(n*M)` |
| `norm2(a) = a * conj(a)` | specialized (result is real: `n/2 + 1` distinct products) | ~half of a multiply |
| `a == b` | componentwise compare on canonical values | `O(n)`, branch-predictable |
| `hash_value(a)` | sum of per-coefficient hashes seeded by position, plus a hash of `k` | `O(n)` |
| `a.to_complex()` | §7 | `O(n)` |
| total order `a < b` | lexicographic on `(k, c)` | `O(n)` |
| `a.is_real()`, `is_integer()`, `is_rational()`, `is_monomial_unit()` | index/parity tests on the canonical form, no arithmetic | `O(n)` |
| `a.is_unit()` | `O(n)` for at most one nonzero coefficient, else the field norm | `O(n^2)` |

### 5.1 Scale alignment

`a + b` requires equal `k`. A zero operand is neutral and takes no part (its `k` is 0,
and aligning to it could overflow a fixed-width backend for no reason). Otherwise align
**upward** to `max(k_a, k_b)` — that only ever
multiplies a numerator by `sqrt(2)^d`, staying inside `R_n`; aligning downward would
require division. `d/2` of the factors are a plain `<< (d/2)` on all coefficients, and
an odd `d` costs one `mul_by_sqrt2`. The result is canonicalized, so repeated
addition does not let `k` drift upward.

The prototype gets this wrong twice: `AlgebraicComplexNumber4::operator+` picks the
*smaller* `k` and calls `rescale`, whose own assertion demands the larger; and the
generic `operator+` returns a value that was never canonicalized. Both are the kind of
bug that a single well-specified `align_scales` helper plus the canonicity invariant
make unrepresentable.

### 5.2 Multiplication for larger `n`

Naive `O(n^2)` is the right choice for `n <= 16` (the Clifford+T and small-QFT cases)
because it unrolls and has no setup cost. For larger `n` the library should provide,
behind the same interface:

- **Karatsuba** on the coefficient polynomial with negacyclic reduction — a clear win
  from roughly `n >= 32`.
- **Negacyclic FFT / Nussbaumer transform** for large `n`. Because `x^n + 1` is exactly
  the negacyclic modulus, this is the standard NTT setting; an exact integer NTT (or
  multi-modular CRT with machine-word primes) keeps the result exact. Only worth it for
  `n >= 256`, which is unusual for circuit verification but arises in QFT-heavy inputs.

The crossovers must be measured, not guessed, and selected at compile time for
`Acn<N>` (a `if constexpr` ladder) and at construction for `AcnDyn`.

### 5.3 Division

Division is **not** total in `R_n[1/sqrt(2)]`, and pretending otherwise is a common
source of unsoundness. The API is explicit about it:

- `divide_exact(a, b) -> optional<Acn>`: succeeds iff `b` divides `a` in the ring.
  Implemented as a multiply by `conj`-products / a norm-based reduction, then a check
  that the result has integer coefficients. The field norm `N(b)` and the cofactor
  `N(b) / b` are computed down the tower of quadratic subfields (`log2 n` steps
  `x -> x * tau(x)`, `tau: w -> -w`), `O(n^2)` in all; if that overflows a `Checked`
  backend, they are recomputed as the product of all `n` conjugates (`O(n^3)`), so the
  overflow flag is set only where that product sets it.
- `divide_by_unit(a, unit)`: exact for every unit, i.e. every value whose numerator has
  field norm `+-2^e` (`is_unit()`), such as `1 + sqrt(2)`. Units of the form
  `+-w^j * sqrt(2)^m` (`is_monomial_unit()`) cost `O(n)` and cover the normalizations
  DD packages actually need (dividing a node's edge weights by the first one, when that
  first one happens to be a unit — which for Clifford+T circuits it very often is);
  other units go through the norm, `O(n^2)`. A divisor that is not a unit raises
  `std::invalid_argument`, except when the `Checked` overflow flag is set (the divisor
  or its norm may then be wrong): it returns `a` as a placeholder, and the `BigInt`
  retry raises. `is_unit()` itself is `O(n^2)` and can set the overflow flag for a
  value with two or more nonzero coefficients; DD code that wants a cheap filter uses
  `is_monomial_unit()`.
- No general field arithmetic. A tool needing `Q(zeta_{2n})` should build a rational
  wrapper `Frac<Acn>` on top; that is a separate, non-hot type and is out of scope for
  the core.

### 5.4 In-place and fused forms

Every operation has a destination form:

```cpp
void add_into(Acn& d, const Acn& a, const Acn& b);
void mul_into(Acn& d, const Acn& a, const Acn& b);   // d may alias a or b
void fma_into(Acn& d, const Acn& a, const Acn& b);   // d += a*b, one canonicalize; d may alias
```

`fma_into` matters: a matrix dot product or a DD `apply` accumulates `sum a_i*b_i`, and
doing it with `operator*` + `operator+=` costs a temporary and a canonicalization per
term. The prototype's `ComplexMatrix::operator*` allocates a fresh `mpz`-backed number
per multiply-add — for a 2^q x 2^q product that is the entire runtime. With
`fma_into`, the inner loop performs one canonicalization per term instead of two, and
(for `Acn<N, CheckedI64>`) zero allocations for the whole product. (A deferred form
with a single canonicalization per output cell is not implemented.)

The rule: **operators are convenience; the `_into` forms are the performance API**, and
the library's own internals use only the latter.

---

## 6. Mixing precisions

`R_n` embeds into `R_m` when `n | m` via `w_n -> w_m^(m/n)`, i.e. coefficient `c_j`
moves to index `j*(m/n)` and the rest are zero. Scale exponents are unaffected, except
that the embedded numerator is canonicalized again: from `n = 2` to `m >= 4`,
`1 + i = sqrt(2) * w_8` becomes divisible by `sqrt(2)`, so `1 + i` widens to
`(w_8, k = -1)`.

- `Acn<N>`: `template <size_t M> Acn<M> widen() const` with
  `static_assert(M % N == 0)` — an explicit, checked, compile-time-safe conversion.
- `AcnDyn`: binary operations on mismatched `n` (`+ - *`, the compound assignments,
  `add_into`, `sub_into`, `mul_into`, `fma_into`, `divide_exact`, `divide_by_unit`)
  **automatically widen** the narrower operand to the larger `n` (the `lcm`, since both
  are powers of two). The result has that precision; for `fma_into` the accumulator's
  precision counts too. A sum whose target precision is below 4 and whose nonzero terms'
  `k` differ by an odd amount is computed at `n = 4` (§2.1). This is the main ergonomic
  reason the dynamic variant exists. It is also a silent performance cliff, so widening
  is counted in the statistics hook (`widen_calls`). The strict mode that would make it
  an error is not implemented. Each operand is widened on its own, so at the minimum `k`
  an `n = 2` operand whose coefficients are both odd cannot be widened (its `k` would
  drop by one) and the operation raises `std::overflow_error`, although computing at
  `n = 2` and widening the result may succeed (§4.4). `mul_into` and `fma_into` with a
  zero factor widen neither factor: the product is zero at the larger precision.
- `AcnDyn`'s `==`, `<=>` and `hash_value` work on values, across precisions, without
  throwing, and without allocating for a `Checked` backend: `x == x.widen(m)`, the two hash equally, and an
  unordered container that mixes precisions deduplicates. `<=>` is the lexicographic
  `(k, c)` order at a common precision `>= 4`, which is the same at every such
  precision, so it is a total order consistent with `==`. (An `n = 2` value whose two
  coefficients are both odd compares by its `n = 4` form, whose `k` is one less.) `<=>`
  returns `std::strong_ordering` although equal values may differ in `precision()`.
  `hash_value` of an `Acn<N>` and of the equal `AcnDyn` need not agree.
- Narrowing is `optional<Acn<M>>`, the exact inverse of `widen`: `narrow(widen(x)) == x`,
  and `narrow(y)` is empty iff `y` is not in `widen`'s image. That means all coefficients
  outside the sublattice are zero, except from `n >= 4` to `m = 2`, where the values
  `(a w^(n/4) + b w^(3n/4)) / sqrt(2)^k` (the widened `1 + i` multiples) narrow to
  `(a - b, a + b)` at `k + 1`.

---

## 7. Approximation and interoperation

`to_complex()` returns `complex<double>`. Two hazards, both present in the prototype,
and how the implementation (`approx.hpp`) avoids them:

- Computing `pow(1/sqrt(2), k)` overflows/underflows for realistic `k`. Instead the
  coefficient sum is evaluated in `double`, and the scale is applied last: one `ldexp`
  for the even part of `k` and one multiply by the correctly rounded `1/sqrt(2)` for the
  odd part. `k` is never negated. A result beyond the `double` range saturates to
  `+-inf` or `0`, never NaN. (Reporting under/overflow as a status is not implemented.)
- Converting each coefficient with `mpz_get_si` (a lossy `long` cast) silently
  corrupts large values. `BigInt::to_double()` rounds to nearest (ties to even), and
  coefficients beyond the `double` range are pre-scaled by a power of two.

The roots `w^j` come from a per-precision table, built once per process and shared by
all threads, for `n <= 2^16` (48 bytes per root, kept until exit); above that, the root
of each nonzero coefficient is computed when it is needed. `1` and `i` (and their
reflections) are exact, and every other root is reduced exactly to the first octant
before libm's `cos`/`sin` are called, so `to_complex(i)` is exactly `(0, 1)`. `to_complex`, `to_interval` and `operator<<`
raise `std::invalid_argument` for an `AcnDyn` whose precision is not a power of two
(which `AcnDyn`'s own validation already rules out).

Because verifiers use approximations for *pruning*, an approximate value is only sound
if it comes with an error bound. The library therefore also offers
`to_interval() -> ComplexInterval` (a `{re, im}` pair of `Interval<double>`, not
`complex<Interval<double>>`, which the standard does not specify), with outward
rounding, so a caller can conclude "definitely nonzero" (`!may_be_zero()`) or "cannot
decide, fall back to exact". The enclosure of each root is the libm value widened by 4
ulps, which is sound as long as libm's `cos`/`sin` are within 1 ulp on `[0, pi/4]`
(glibc, musl and Apple's libm are; `-ffast-math` vector libm is not). Tiny or huge
values give intervals such as `[0, 4.9e-324]` or `[DBL_MAX, inf]`, never NaN bounds.
Plain `to_complex()` is documented as heuristic/diagnostic only.

Also provided: `is_real`, `is_integer`, `is_rational`, `is_unit`, `is_monomial_unit`,
and a round-trippable text format plus a compact binary serialization (for caching
verification results across runs). (The prototype's exact `Z[i, sqrt(2)]` view,
`into_sqrt2_repr`, is not provided.)

The binary form is a `0` byte, the format version `1`, `varint(n)`, `zigzag(k)`, and
a zigzag varint of unbounded length per coefficient (`z = 2|c| - (c < 0)` in 7-bit
groups, least significant first). Every varint must be minimal, so each integer field
has exactly one encoding; `serialize` writes the canonical `(c, k)`, so equal values give
equal bytes. The decoders also accept a `(c, k)` that is not canonical and canonicalize
it, so different inputs can decode to the same value (`(2, 0, 0, 0)/sqrt2^2` and
`(1, 0, 0, 0)/sqrt2^0` are both `1`). The bytes are the same for every backend:
`Checked<i64>` reads what `BigInt` wrote whenever it fits, and flags overflow otherwise.
`BigInt` writes and reads the groups with `mpz_export`/`mpz_import`. The decoders
still read the older unversioned form (`varint(n)`, `zigzag(k)`, then length-prefixed
decimal coefficient text); its first byte, that of `n >= 1`, is never `0`.

The decoders (`parse`, `parse_dyn`, `deserialize`, `deserialize_dyn` in `format.hpp`)
take untrusted input and never throw on it:

- Malformed input is `std::nullopt` and does not touch the overflow flag. That includes
  a `k` outside `ScaleExp`, as written or after canonicalizing (with one exception in
  the text and unversioned binary forms, see the next item); an `n` or `k` varint
  longer than 10 bytes or beyond 64 bits; in the versioned binary form, an unknown
  version and a varint that is not minimal; an `AcnDyn` precision that
  `is_valid_precision` rejects;
  bytes after the last coefficient; and, in the text form, anything after `k` other than
  ASCII whitespace and a `#` comment. Coefficients are `-?[0-9]+` (no `+`, no
  whitespace), for every backend.
- A well-formed coefficient that a `Checked` backend cannot hold is `std::nullopt` *and*
  sets that backend's overflow flag, so a driver can retry with `BigInt`. In the
  versioned binary form, a value whose canonical `k` is out of range is malformed even
  then, and does not set the flag (the decoders work out the canonical `k` from the
  bytes). The text form and the unversioned binary form check the canonical `k` only
  after parsing every coefficient, so for them such a value sets the flag and the
  `BigInt` retry returns `std::nullopt`.
- The binary decoders allocate only in proportion to the input, whatever sizes it
  claims.
- The text form writes `k` with `std::to_chars`, so it does not depend on the stream's
  locale or flags (the `# ~a+bi` comment, for humans, does). `operator<<` resets the
  field width, so `std::setw` pads neither the value nor its parentheses.

---

## 8. Performance summary — what the design buys

Ranked by expected impact on a verification workload:

1. **Machine-word coefficients and `k` by default**, bignum only on demand. Removes
   nearly all allocation and pointer chasing from the hot path.
2. **Canonical form maintained as an invariant**, making `==` a comparison and hashing
   sound — this is what keeps DD unique tables small and lookups `O(1)`.
3. **Inline, fixed-size, trivially copyable values** (`Acn<N, CheckedI64>`), so amplitudes can
   be stored *by value* inside DD edges and matrices with good locality.
4. **Compile-time `n`**, giving unrolled convolutions and constant-folded index/sign
   arithmetic; the `N = 4` Clifford+T kernel is straight-line code.
5. **`_into` / `fma_into` forms** with no temporaries, plus reused thread-local scratch
   for `AcnDyn`'s internal temporaries (and `Acn<N, BigInt>`'s), so composite operations
   do not allocate per term. `BigInt` works in place (`mpz_addmul`/`mpz_submul` in the
   convolution, in-place sums, shifts and halvings), so an operation on values whose
   limbs are already allocated allocates nothing. (The arena for `AcnDyn`'s own storage
   is not implemented, §3.2.)
6. **Rotation, conjugation and negation as pure index/sign work** — the common gates
   (`S`, `T`, `Z`, phase) cost no coefficient multiplies at all.
7. **Cheap-path canonicalization** (parity mask, `ctz`-based bulk reduction) so the
   invariant is affordable.
8. **Value semantics with no shared mutable state**; only thread-local scratch buffers
   for the dynamic and `BigInt` backends, so tools can parallelize over subcircuits. (The root tables
   of `to_complex`/`to_interval` are shared, but immutable once published.)
9. **Algorithm selection by `n`** (naive / Karatsuba / NTT) rather than one fixed
   convolution. (Not implemented yet: the convolution is the naive one for every `n`.)
10. **A statistics/instrumentation hook** (counts of canonicalization loops, widenings,
    bignum promotions, overflow retries) — performance regressions in this library are
    otherwise invisible from inside a verifier.

Micro-optimizations explicitly considered and deferred: SIMD over the coefficient array
(worthwhile for `n >= 8` with `i32` coefficients), Montgomery-style delayed
canonicalization, and interning of frequently occurring amplitudes.

---

## 9. Layers above the number type

- **`Matrix<T>`** — dense, row-major, generic over `AlgebraicComplex T`, owning its
  storage (no external `zero` pointer). Multiplication uses `fma_into` into
  preallocated cells. The products (`*` of two matrices, the Kronecker product, the
  scalar multiple) skip zero terms, which gate matrices and basis states are full of:
  a matrix-vector product visits only the vector's nonzero entries, and a matrix
  product only each row's. The results, the overflow flag and the exceptions are those
  of the full loops. For `Matrix<AcnDyn>` that needs care, because a zero is not
  neutral for the precision (`x * 0` and `d += x*0` are computed at the larger
  precision, §6), so a zero term is skipped only when every entry of both factors has
  the same precision, and a zero cell gets the precision the full loop gives it. Kronecker product, adjoint, and the qubit-permutation operation
  from the prototype belong here. Qubits are numbered most-significant-bit first
  everywhere (`gates.hpp`, `kron`, `apply_qubit_permutation`): qubit 0 is the most
  significant bit of a basis-state index, so `A_0 kron ... kron A_{q-1}` acts on qubits
  `0..q-1` in that order, and `apply_qubit_permutation(perm)` turns it into
  `A_perm[0] kron ... kron A_perm[q-1]`. Its arguments (a `2^q x 1` or `2^q x 2^q`
  matrix, a permutation of `0..q-1`) are checked in every build. A shape whose element
  count overflows `size_t` raises `std::length_error` before anything is allocated.
- **Row-echelon / rank machinery** — the prototype's incremental
  `add_row_to_row_echelon_matrix` is genuinely useful for equivalence checking
  (maintaining a basis of reachable amplitude vectors). Rewritten it needs: a
  correct return contract instead of `assert(false)` on the full-rank path, pivot
  handling that only ever multiplies (never divides, per §5.3), and coefficient-growth
  control, since fraction-free elimination is where integer blowup actually happens.
  `EchelonBasis::insert` returns the new row's index or `nullopt` for a dependent
  row; with a `Checked` backend it also returns `nullopt` (leaving the basis unchanged)
  when an overflow made a Bareiss division inexact, so callers check `overflow_seen()`
  afterwards, as after any operation. Each basis row keeps its pivot's field norm,
  computed the first time a later row is divided by that pivot (and kept only if it was
  computed without an overflow), so a division costs one ring multiplication.
- **Gate library** — `H`, `S`, `T`, `X/Y/Z`, `CNOT`, `CZ`, controlled phases,
  `Rz(2*pi/2^m)`, as matrices over `Acn<N>` with a `static_assert` that `N` is large
  enough for the requested angle. They are ordinary functions, not `constexpr` objects:
  `Matrix<T>` is `std::vector`-backed (§3.1).

These are separate headers/targets; the number type must be usable without them.

---

## 10. Correctness strategy

Exact arithmetic is worth nothing if it is exactly wrong, and §2.2/§5.1 show the
prototype has silent sign and scale errors. The rewrite treats testing as part of the
design:

- **Invariant checks.** In debug builds (`ACN_DEBUG`, on unless `NDEBUG`),
  `canonicalize` checks its own result with `is_canonical`. Every operation that forms
  a new numerator ends in `canonicalize`; negation, conjugation, rotation by
  `omega^j` and `scale` (which only changes `k`) preserve canonical form.
- **Differential testing.** `Acn<4, CheckedI64>` vs `Acn<4, BigInt>` vs `AcnDyn` vs a
  deliberately slow, obviously-correct reference (`tests/reference`: dense polynomial
  arithmetic modulo `x^n + 1` over `BigInt`, with the `sqrt(2)` power kept
  symbolically, compared by value and with its own canonical-form computation).
- **The overflow contract against `BigInt`** on boundary values (the `i64` limits,
  powers of two) for every operation, `Matrix` and mixed-precision `AcnDyn`: the flag is
  set if the exact result does not fit, and the results agree when it is clear;
  the O(n) predicates, comparisons, hashing and formatting never touch the flag.
- **Numeric cross-check.** Exact results are compared against
  `complex<long double>` evaluation within a derived bound, and `to_interval` against
  an MPFR reference when MPFR is installed. This catches sign and index errors — the
  `sqrt(2)` vs `i*sqrt(2)` bug in the prototype would have failed on the first random
  test.
- **Property/randomized tests.** Ring axioms; `canonicalize` idempotence;
  `a == b <=> repr(a) == repr(b)`; `widen` is a ring homomorphism; `x * conj(x)` real
  and nonnegative; `divide_exact(a*b, b) == a`.
- **Circuit-level tests.** Known amplitudes for `H^n`, QFT, Toffoli decompositions,
  and equivalence of gate identities (`T^8 = I`, `H*Z*H = X`, ...).
- **Overflow tests** driving the `i64` backend past its range and checking that the
  promotion path reproduces the bignum result.
- **Decoder fuzzing** against an independent reading of the formats, with allocations
  bounded by the input size.
- **CI** (`.github/workflows/ci.yml`): g++ and clang++ in Debug and Release, with and
  without GMP, all with `-Werror` (`-Wall -Wextra -Wpedantic -Wshadow -Wconversion`);
  ASan+UBSan at `-O1` and in Release; `_GLIBCXX_ASSERTIONS`; RelWithDebInfo;
  `ACN_STATS` with the benchmarks; a 64-bit `ScaleExp`; every public header compiled on
  its own; README's examples compiled; acn consumed as a CMake subproject and as an
  installed package; and the whole suite under the Ninja Multi-Config generator.

---

## 11. Open questions

1. Should `AcnDyn` also carry `n` as *runtime-selected but per-context* (all values in
   a `NumberContext` share `n`), which would shrink the value and remove per-operation
   mismatch checks? This is likely the better trade for verifier use, with fully
   independent per-value `n` as the fallback.
2. Sparse coefficient storage: circuit amplitudes at large `n` are often supported on
   few indices. Is a sparse backend worth the branchy inner loop, or does small-`n` plus
   widening-on-demand cover it?
3. Whether to expose a delayed-canonicalization mode ("dirty" values) for long
   accumulation chains, and how to keep it from leaking into hashed contexts.
4. Exact division: is a norm-based `divide_exact` fast enough for DD normalization, or
   should DD callers be restricted to `divide_by_unit`?
5. Interning/hash-consing of amplitudes — belongs here, or in the client DD package?

---

## 12. Known limitations

Recorded from the code review of the first implementation (#42); none of these shows up
in the supported configurations.

- `BigInt` converts from and to `i64` through GMP's `long` functions, so it needs a
  64-bit `long` (LP64). A `static_assert` rejects LLP64 platforms (64-bit Windows),
  where it would silently truncate; an `mpz_import`-based fallback would lift this.
- `AcnDyn` keeps up to `kInlineN` coefficients in an `unsigned char` buffer and reads
  them through `reinterpret_cast<Int*>` without `std::launder`. This is the usual
  small-buffer idiom and works with every supported compiler, but it is not strictly
  conforming.
- `Checked::ctz()` requires a nonzero value (`ACN_ASSERT`); on 0 it would loop forever
  in a release build. The library never calls it with 0.
- GCC 15 at `-O2` once reported a `-Wstringop-overflow` false positive in `divide.hpp`
  for `Acn<8>`. It is not reproduced by the current code (the tests build with
  `-Werror`), but a new one of its kind may need a targeted suppression.
- The thread-local scratch buffers of `AcnDyn` and `Acn<N, BigInt>` never shrink: each
  keeps the largest size a thread asked for (with any `BigInt` limbs) until the thread
  exits.
- The `Checked` overflow flag is per thread and per word type: `CheckedI64` and
  `CheckedI128` have separate flags. A parallel driver (§8) must poll the flag in
  every worker.
- `deserialize` used to accept trailing bytes after the last coefficient; it now
  rejects them, like the text parser rejects anything but whitespace and a `#`
  comment after `k`.

