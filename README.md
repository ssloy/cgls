# cgls

A small, but fast, while still readable zero-dependency C++20 solver for
- sparse **symmetric positive definite** systems `A x = b` with the preconditioned **conjugate gradient** method,
- sparse **least-squares** problems `min ||A x - b||`, through the normal equations `A^T A x = A^T b`.

It comes with a Jacobi and an incomplete Cholesky (IC(0)) preconditioner, as well as with the reverse Cuthill-McKee ordering that makes IC(0) efficient in parallel.

## Choosing a preconditioner

| Preconditioner | Call | When |
|---|---|---|
| Jacobi | `cg_jacobi(A, b, x)` | small systems, or when the setup must be minimal: nearly free to build, multithreaded |
| IC(0) | `cg_ic0(A, b, x, {.blocks = 1, .reorder = false})` | far fewer iterations than Jacobi, but its triangular solves are sequential |
| IC(0) by blocks, RCM ordering | `cg_ic0(A, b, x)` (the defaults: 8 blocks, RCM) | large systems: IC(0) quality, multithreaded |
| your own `M` | `cg(A, b, x, M)` | anything else, or to reuse a preconditioner over many solves |

`cg_jacobi()` and `cg_ic0()` build their preconditioner from `A`; `cg()` takes one you built. If you fancy that, you can write your own: any type with a `void apply(const std::vector<double> &r, std::vector<double> &z) const` computing `z = M^{-1} r` for a symmetric positive definite `M` can be passed to `cg()` (the `Preconditioner` concept).

## Typical workflows

### 1. Solve a symmetric positive definite system

Build the matrix from `(row, column, value)` triplets, in any order (duplicates are summed), then call `cg_jacobi()`.

```cpp
#include "cgls/cg.h"
#include <cstdio>
#include <vector>

int main() {
    const int n = 1000;
    std::vector<cgls::Triplet> T;
    for (int i = 0; i < n; ++i) { // 1D Laplacian: 2 on the diagonal, -1 next to it
        T.push_back({i, i, 2.});
        if (i     > 0) T.push_back({i, i - 1, -1.});
        if (i + 1 < n) T.push_back({i, i + 1, -1.});
    }
    const cgls::CRSMatrix A(n, n, T);
    const std::vector<double> b(n, 1.);

    std::vector<double> x;        // empty: start from zero; or pass an initial guess of size n
    const cgls::CGResult res = cgls::cg_jacobi(A, b, x, {.tol = 1e-8});
    std::printf("%s after %d iterations, ||b - A x|| / ||b|| = %.1e\n",
                res.converged() ? "converged" : "not converged", res.iterations, res.residual);
}
```

### 2. Least squares

Each row of `A` is an observation, each column an unknown. Example: fitting a line `y = c0 + c1 t` through points.

```cpp
#include "cgls/least_squares.h"
#include <cstdio>
#include <vector>

int main() {
    const std::vector<double> t = {0, 1, 2, 3, 4}, y = {1.1, 2.9, 5.2, 7.1, 8.8};
    std::vector<cgls::Triplet> T;
    for (int i = 0; i < static_cast<int>(t.size()); ++i) {
        T.push_back({i, 0, 1.});   // c0
        T.push_back({i, 1, t[i]}); // c1 * t
    }
    const cgls::CRSMatrix A(static_cast<int>(t.size()), 2, T);

    std::vector<double> c;
    const cgls::CGResult res = cgls::least_squares(A, y, c);
    std::printf("y = %.3f + %.3f t (%d iterations)\n", c[0], c[1], res.iterations);
}
```

`least_squares()` solves the normal equations `A^T A x = A^T b`, so both the tolerance and `res.residual` refer to them:
`||A^T b - A^T A x|| / ||A^T b||`, not `||b - A x|| / ||b||`.

### 3. Large systems: reorder, then IC(0) by blocks

For large systems (say from 10 000 unknowns on), the fastest setup is to renumber the unknowns with reverse Cuthill-McKee,
then precondition with IC(0) split into a few blocks, which are factored and applied in parallel. `cg_ic0()` does all of it,
and that is its default (`blocks = 8`, `reorder = true`); the options below only spell it out:

```cpp
#include "cgls/cg.h"
#include <vector>

// Solves A x = b in the RCM ordering, with IC(0) on 8 blocks; x comes back in the original ordering.
cgls::CGResult solve_large(const cgls::CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x) {
    return cgls::cg_ic0(A, b, x, { .cg = { .tol = 1e-8 }, .blocks = 8, .reorder = true });
}
```

Each function takes only the options it uses: `CGOptions` (`tol`, `max_iter`) for `cg()` and `cg_jacobi()`, `IC0Options`
(`.cg`, `blocks = 8`, `reorder = true`) for `cg_ic0()`. So there is no `blocks` for Jacobi, and an `IC0Options` cannot come with a
preconditioner of your own. `LeastSquares` has the same pair, `solve_jacobi()` and `solve_ic0()`,
plus a plain `solve()` (Jacobi with the default options) for when the preconditioner does not matter.

What `cg_ic0()` does, step by step (write it out yourself to reuse the ordering or the preconditioner over many solves, see 4.):

```cpp
const std::vector<int> perm = cgls::rcm_ordering(A);            // perm[new] = old
const cgls::CRSMatrix B = cgls::permute(A, perm);               // B = P A P^T
const cgls::IC0 M(B, 8);                                        // 8 blocks: up to 8 threads
std::vector<double> y = x.empty() ? x : cgls::permute(x, perm); // keep the initial guess, if any
const cgls::CGResult res = cgls::cg(B, cgls::permute(b, perm), y, M);
x = cgls::unpermute(y, perm);
```

Why this works: since `P^T P = I`, `A x = b` is equivalent to `(P A P^T)(P x) = P b`.
- **The ordering matters.** IC(0) by blocks drops the couplings between blocks. After RCM, contiguous rows are close
  in the mesh, so few couplings are dropped; with a poor ordering, block IC(0) can need twice as many iterations.
  RCM also makes the matrix-vector products faster (better memory locality).
- **The number of blocks** sets both the parallelism and the quality: each block boundary drops couplings, so more
  blocks mean more CG iterations. 4 to 8 worked best in my tests. `IC0(B)` (one block) is plain, sequential IC(0).
  The preconditioner depends on the number of blocks only, never on the number of threads.

### 4. Many solves on one sparsity pattern

Time-stepping or nonlinear solvers assemble many matrices with the same pattern. Build the pattern once with
`PatternBuilder` (it drops repeated positions as they come, so each element can simply add all its pairs), compute the
ordering once, then refill the values for each solve.

### 5. Checking the result

`cg()`, `cg_jacobi()`, `cg_ic0()` and `least_squares()` return a `CGResult`:
- `iterations`: the number of CG iterations;
- `residual`: the true relative residual `||b - A x|| / ||b||` of the returned `x`, recomputed at the end;
- `status` (and `converged()`):

| `status` | Meaning |
|---|---|
| `converged` | `residual <= tol` |
| `max_iterations` | `max_iter` reached first (default: `2 n`); `x` is the last iterate |
| `stagnated` | the iterations reached `tol`, but the true residual did not: `tol` is below the attainable accuracy |
| `breakdown` | `A` or the preconditioner is not positive definite: e.g. a zero or negative diagonal entry, an indefinite `A`, NaN or inf in `A` (in debug builds, a NaN is caught earlier, by the assert on the symmetry of `A`) |

