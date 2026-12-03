# acn — Algebraic Complex Numbers

Header-only C++20 library for **exact, canonical** arithmetic over the
complex numbers that occur as amplitudes in quantum circuits built from a
finite, dyadic gate set (Clifford+T, QFT-style circuits, ...). It is meant
as a low-level building block for formal-methods tools for quantum
computing: equivalence checkers, symbolic simulators, decision-diagram
packages, and model checkers — anywhere floating point's rounding error and
lack of canonical form (`1/sqrt(2)*sqrt(2) != 1`) are disqualifying.

See [`docs/DESIGN.md`](docs/DESIGN.md) for the full design rationale and
[`docs/PLAN.md`](docs/PLAN.md) for the implementation plan it was built
from.

## What it provides

A value is a pair `(u, k)` with `u` in the ring `Z[omega] = Z[x]/(x^N + 1)`
(`omega = e^{i*pi/N}`) and `k` a (possibly negative) integer scale exponent,
denoting

```
z = u / sqrt(2)^k
```

`N` fixes which dyadic angles are representable exactly (`N = 4` covers
every amplitude of every Clifford+T circuit). Every public operation
returns a value in **canonical form**, so `operator==` is a componentwise
integer comparison and hashing is sound — the property decision-diagram
unique tables and echelon-basis dedup depend on.

Two implementations share one concept (`AlgebraicComplex`):

- `Acn<N, Int>` — compile-time precision `N`, no heap allocation (with a
  `Checked` backend), trivially copyable, fits in a cache line for small `N`
  (`Acn<4, CheckedI64>` is 40 bytes). The default choice when the gate set is known ahead of time.
- `AcnDyn<Int>` — runtime precision, for when `N` is only known after
  parsing the input circuit or must vary across subproblems.

`Int` is itself a choice: `Checked<i64>` / `CheckedI64` (the default for
`Acn`, `AcnDyn` and `NumberContext`; overflow is a checked, reported
condition rather than silent UB), `Checked<i128>` / `CheckedI128` (the same
with 128-bit words, also in strict ISO C++20), or `BigInt` (a GMP `mpz_t`
wrapper, opt-in via `ACN_WITH_GMP`). Any type that models the `IntBackend`
concept in `acn/concepts.hpp` works.

On top of the number type: `Matrix<T>` (dense, `fma_into`-based products,
Kronecker product, qubit permutation), `include/acn/gates.hpp` (H, X, Y, Z,
S, T, CNOT, CZ, SWAP, Toffoli, parametrized phase/`Rz` gates), and
`include/acn/echelon.hpp` (an incremental row-echelon basis using
fraction-free/Bareiss elimination, for equivalence checking).

## Requirements

- A C++20 compiler (developed against GCC 15 / Clang 18+).
- [CMake](https://cmake.org/) >= 3.20.
- [GMP](https://gmplib.org/) (`libgmp-dev` / `gmp-devel`), for the `BigInt`
  backend — on by default, can be turned off (see below).
- [Catch2 v2](https://github.com/catchorg/Catch2) (`libcatch2-dev`), only to
  build the test suite. Note: this must be **Catch2 v2**, not v3 — the
  single-header `<catch2/catch.hpp>` include and
  `find_package(Catch2 2 REQUIRED)` are v2-specific. If your distro only
  packages v3 (e.g. Ubuntu 24.04's `libcatch2-dev`), build v2 from source:

  ```sh
  git clone --branch v2.13.10 --depth 1 https://github.com/catchorg/Catch2.git
  cmake -S Catch2 -B Catch2/build -DBUILD_TESTING=OFF -DCMAKE_INSTALL_PREFIX=/some/prefix
  cmake --build Catch2/build --target install
  # then point this project's configure step at it:
  #   -DCMAKE_PREFIX_PATH=/some/prefix
  ```

## Using the library

`acn` is header-only. The simplest way to consume it is to add
`include/` to your include path and `#include "acn/acn.hpp"` (or a
specific header, e.g. `"acn/acn_static.hpp"`, to reduce compile-time
dependencies; every header compiles on its own). `BigInt` also needs
`-DACN_WITH_GMP` and `-lgmp`.

From CMake, link the `acn::acn` target: it carries the include directory,
C++20 and, with `ACN_WITH_GMP` (the default), GMP. Either add this repo as
a subdirectory (or fetch it with `FetchContent`):

```cmake
add_subdirectory(path/to/acn)
target_link_libraries(your_target PRIVATE acn::acn)
```

As a subproject, acn builds no tests and installs nothing unless you turn
on `ACN_BUILD_TESTS` or `ACN_INSTALL`, so it does not need Catch2. Or
install acn and use it as a CMake package:

```sh
cmake -S path/to/acn -B build-acn -DACN_BUILD_TESTS=OFF
cmake --install build-acn --prefix /some/prefix
```

```cmake
find_package(acn 0.1 REQUIRED)  # configure with -DCMAKE_PREFIX_PATH=/some/prefix
target_link_libraries(your_target PRIVATE acn::acn)
```

If acn was configured with `ACN_WITH_GMP` (the default) when it was
installed, `find_package(acn)` also finds GMP.

## Semantics worth knowing

**Errors.** Three kinds, kept apart (details in
[`docs/DESIGN.md`](docs/DESIGN.md) §3.5):

- A `Checked` result that does not fit the machine word sets the overflow
  flag (see the example below); nothing throws.
- A precondition or representability violation throws, in every build:
  `std::invalid_argument` for a bad argument (an `AcnDyn` precision that is
  not a power of two in `[1, 2^30]`, `AcnDyn::sqrt2(n)` for `n < 4`, a
  non-unit passed to `divide_by_unit`, a bad qubit permutation, ...),
  `std::domain_error` for an `Acn<N>` sum that `N < 4` cannot represent
  (such as `1 + 1/sqrt(2)` at `N = 2`), `std::overflow_error` when the
  scale exponent `k` leaves `acn::ScaleExp`, and `std::length_error` for a
  `Matrix` shape too large for `size_t`. Built without exceptions, the
  library prints the message and calls `std::abort()` instead.
- Internal invariants are `ACN_ASSERT`s, checked iff `ACN_DEBUG` is set
  (by default when `NDEBUG` is not; `-DACN_DEBUG=1` keeps them in an
  optimized build).

**`AcnDyn` precisions.** An operation on values of different precisions
widens the lower one: the result has the larger precision (for `fma_into`,
the accumulator's counts too). A sum at a precision below 4 that needs
`sqrt(2)` is computed at precision 4. `==`, `<=>` and `hash_value` compare
and hash *values*, across precisions, so `x == x.widen(16)` and both hash
alike. `zero()` and `one()` default to precision 1, which acts as the
identity at every precision. A moved-from `AcnDyn` is `zero()`.

**Decoders.** `parse`, `deserialize` and their `_dyn` forms
(`acn/format.hpp`) accept untrusted input and never throw on it: malformed
input (including a `k` outside `ScaleExp`, an invalid `AcnDyn` precision,
trailing bytes or text, a `+` sign) is `std::nullopt`. A well-formed
coefficient that `CheckedI64` cannot hold is `std::nullopt` *and* sets the
overflow flag, so you can retry with `BigInt`. The text form of `k` does
not depend on the stream's locale. `serialize` writes a versioned binary
form with zigzag-varint coefficients, the same bytes for every backend;
the decoders also read the decimal binary form of earlier versions.

**Qubit order.** `gates.hpp`, `Matrix::kron` and
`Matrix::apply_qubit_permutation` number qubits most-significant-bit
first: qubit 0 is the most significant bit of a basis-state index.
`apply_qubit_permutation(perm)` turns `A_0 ⊗ ... ⊗ A_{q-1}` into
`A_perm[0] ⊗ ... ⊗ A_perm[q-1]`.

**Approximations.** `to_complex()` is a heuristic; `to_interval()` returns
a sound enclosure (`ComplexInterval`), and `!to_interval(x).may_be_zero()`
proves `x != 0`.

## Building the tests / benchmarks

```sh
cmake -S . -B build
cmake --build build -j
ctest --test-dir build
```

Useful CMake options (pass as `-D<OPTION>=<ON|OFF>`):

| Option | Default | Effect |
| --- | --- | --- |
| `ACN_WITH_GMP` | `ON` | Build the `BigInt` backend against GMP; gates `test_bigint`, `test_overflow`, `test_boundary`, and the `BigInt`-based reference oracle/benchmarks. |
| `ACN_BUILD_TESTS` | `ON` as the top-level project, else `OFF` | Build the Catch2 test suite (`tests/`). |
| `ACN_BUILD_BENCH` | `OFF` | Build the benchmark programs (`bench/`), at the build type's optimization level. With the tests on, `ctest` also runs `bench_arith --smoke`. |
| `ACN_STATS` | `OFF` | Enable instrumentation counters (canonicalize calls/iterations, overflow/promotion counts, ...); see `include/acn/stats.hpp`. Zero-cost when off. Program-wide (see below). |
| `ACN_SCALE_EXP_64` | `OFF` | Make the scale exponent `k` (`acn::ScaleExp`) 64-bit instead of 32-bit. Program-wide (see below). |
| `ACN_WERROR` | `OFF` | Compile the tests with `-Werror` (CI turns it on). |
| `ACN_INSTALL` | `ON` as the top-level project, else `OFF` | Generate the install rules: the headers and the CMake package (`find_package(acn)`, target `acn::acn`). |

`ACN_STATS` and `ACN_SCALE_EXP_64` set the preprocessor macros of the same
names on `acn::acn`. They change the library's inline code and types, so
they apply to a whole program: every translation unit that uses acn must
see the same values. Set them for the whole build (with these options, or
your build system's equivalent), never with a `#define` in one source file.
The library's names live in an inline namespace named after the
configuration (for example `acn::cfg_k32` or `acn::cfg_k64_stats`), so a
program that passes acn types between translation units with different
settings fails to link instead of misbehaving.

Example: a GMP-free debug build with benchmarks enabled:

```sh
cmake -S . -B build -DACN_WITH_GMP=OFF -DACN_BUILD_BENCH=ON
cmake --build build -j
ctest --test-dir build
./build/bench/bench_arith
```

## API documentation

A [Doxygen](https://www.doxygen.nl/) config is provided at the repo root
(`Doxyfile`; input is `include/acn` plus `docs/DESIGN.md` as the main
page). Generate HTML docs into `docs/api/` (gitignored) with:

```sh
doxygen Doxyfile
```

## Examples

### Basic arithmetic (compile-time precision)

```cpp
#include <complex>

#include "acn/acn.hpp"

using acn::Acn;
using acn::CheckedI64;

using A = Acn<4, CheckedI64>;  // N = 4: exact for Clifford+T amplitudes

int main() {
    A half_root2 = A::inv_sqrt2();          // 1/sqrt(2)
    A one        = half_root2 * A::sqrt2(); // == A::one(), exactly

    A a = A::from_ints({1, 2, 0, -1}, /*k=*/0);
    A b = A::imag();                        // i = omega^(N/2)

    A sum  = a + b;
    A prod = a * b;

    bool equal = (one == A::one()) && (sum - b == a);  // exact, componentwise compare
    std::complex<double> approx = prod.to_complex();   // heuristic only

    return equal && std::abs(approx) > 1.0 ? 0 : 1;
}
```

### Runtime precision with `AcnDyn`

```cpp
#include "acn/acn.hpp"

using acn::AcnDyn;
using acn::CheckedI64;

// n: a power of two from 2 to 2^30, chosen at run time.
AcnDyn<CheckedI64> example(acn::u32 n) {
    auto a = AcnDyn<CheckedI64>::one(n);
    auto b = AcnDyn<CheckedI64>::imag(n);
    auto t = AcnDyn<CheckedI64>::omega(16, 1);  // e^(i*pi/16), at precision 16
    return a + b * t;  // precision max(n, 16): the other operands widen
}
```

### Building and applying a gate

```cpp
#include "acn/acn.hpp"

using acn::Acn;
using acn::CheckedI64;
using acn::Matrix;

int main() {
    using A = Acn<4, CheckedI64>;

    Matrix<A> h = acn::gates::H<4, CheckedI64>();      // Hadamard
    Matrix<A> state(2, 1);
    state.at(0, 0) = A::one();                          // |0>

    Matrix<A> after_h = h * state;                       // (H|0> = |+>)
    bool is_uniform = (after_h.at(0, 0) == A::inv_sqrt2()) &&
                       (after_h.at(1, 0) == A::inv_sqrt2());
    return is_uniform ? 0 : 1;
}
```

### Checking a circuit identity exactly

```cpp
#include "acn/acn.hpp"

using acn::Acn;
using acn::CheckedI64;
using acn::Matrix;
namespace gates = acn::gates;

int main() {
    using A = Acn<4, CheckedI64>;

    // H * Z * H == X, checked as exact matrix equality (no epsilon).
    Matrix<A> lhs = gates::H<4, CheckedI64>() * gates::Z<4, CheckedI64>() *
                    gates::H<4, CheckedI64>();
    Matrix<A> rhs = gates::X<4, CheckedI64>();
    return (lhs == rhs) ? 0 : 1;
}
```

### Overflow: retrying with `BigInt`

`CheckedI64` arithmetic never wraps silently: an operation whose exact
result does not fit 64 bits sets a sticky, thread-local flag
(`CheckedI64::overflow_seen()`), and every value computed from then on is
meaningless. Poll the flag at a checkpoint; if it is set, run the
computation again from its *inputs* with `BigInt` coefficients.
`acn::promote` (in `acn/convert.hpp`) converts a `CheckedI64` value to
`BigInt`, but only a value computed while the flag was clear: promoting a
result computed after an overflow gives a wrong `BigInt` value.

```cpp
#include "acn/acn.hpp"  // with ACN_WITH_GMP

using A = acn::Acn<4, acn::CheckedI64>;
using B = acn::Acn<4, acn::BigInt>;

template <class T>
T power_of_two_power(T x, int squarings) {
    for (int i = 0; i < squarings; ++i)
        x = x * x;
    return x;
}

B exact_power(const A& input, int squarings) {
    acn::CheckedI64::clear_overflow();
    A fast = power_of_two_power(input, squarings);
    if (!acn::CheckedI64::overflow_seen())
        return acn::promote<4>(fast);                            // exact
    acn::CheckedI64::clear_overflow();
    return power_of_two_power(acn::promote<4>(input), squarings);  // retry from the input
}
```

The flag is per thread and per word type (`CheckedI64` and `CheckedI128`
have separate flags), so a parallel driver polls it in every worker.
`acn::try_narrow` converts back from `BigInt` when the coefficients fit.

More worked examples — `H^{(x)q}` state preparation, a hand-derived 2-qubit
QFT circuit, `CNOT == (I⊗H) CZ (I⊗H)`, echelon-basis rank tracking — live in
`tests/test_circuits.cpp`, `tests/test_echelon.cpp`, and `tests/test_gates.cpp`.

## Project layout

```
include/acn/      Public headers (header-only library)
cmake/            FindGMP.cmake and the package config template
tests/            Catch2 test suite, plus tests/reference/ (independent symbolic oracle)
bench/            Benchmark programs (bench_arith, bench_hash, bench_matmul, bench_circuit)
docs/DESIGN.md    Design document (math model, canonical form, performance rationale)
docs/PLAN.md      Implementation plan / phases
```

## Status

Under active development; there is no stability guarantee on the API yet
(the CMake package is version 0.1). Known limitations are listed in
[`docs/DESIGN.md`](docs/DESIGN.md) §12.

## License

MIT — see [LICENSE](LICENSE).
