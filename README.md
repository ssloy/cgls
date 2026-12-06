# cgls

A small, fast and readable C++20 solver for
- sparse **symmetric positive definite** systems `A x = b` with the preconditioned **conjugate gradient** method,
- sparse **least-squares** problems `min ||A x - b||`, through the normal equations `A^T A x = A^T b`.

It comes with a Jacobi and an incomplete Cholesky (IC(0)) preconditioner, as well as with the reverse Cuthill-McKee ordering that makes IC(0) efficient in parallel.


## Typical workflows

### 1. Solve a symmetric positive definite system

Build the matrix from `(row, column, value)` triplets, in any order (duplicates are summed), then call `cg()`.
Without a preconditioner argument, `cg()` uses Jacobi.

```cpp
#include "cgls_cg.h"
#include <cstdio>
#include <vector>

int main() {
    const int n = 1000; // 1D Laplacian: 2 on the diagonal, -1 next to it
    std::vector<cgls::Triplet> T;
    for (int i = 0; i < n; ++i) {
        T.push_back({i, i, 2.});
        if (i > 0) T.push_back({i, i - 1, -1.});
        if (i + 1 < n) T.push_back({i, i + 1, -1.});
    }
    const cgls::CRSMatrix A(n, n, T);
    const std::vector<double> b(n, 1.);

    std::vector<double> x;                         // empty: start from zero; or pass an initial guess of size n
    const cgls::CGResult res = cgls::cg(A, b, x, {.tol = 1e-8});
    std::printf("%s after %d iterations, ||b - A x|| / ||b|| = %.1e\n",
                res.converged() ? "converged" : "not converged", res.iterations, res.residual);
}
```

### 2. Least squares

Each row of `A` is an observation, each column an unknown. Example: fitting a line `y = c0 + c1 t` through points.

```cpp
#include "cgls_lsq.h"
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
then precondition with IC(0) split into a few blocks, which are factored and applied in parallel:

```cpp
#include "cgls_cg.h"
#include "cgls_ordering.h"
#include "cgls_precond.h"
#include <vector>

// Solves A x = b in the RCM ordering, with IC(0) on 4 blocks, and returns x in the original ordering.
cgls::CGResult solve_large(const cgls::CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x) {
    const std::vector<int> perm = cgls::rcm_ordering(A); // perm[new] = old
    const cgls::CRSMatrix B = cgls::permute(A, perm);    // B = P A P^T
    const cgls::IC0 M(B, 4);                              // 4 blocks: up to 4 threads

    std::vector<double> y = x.empty() ? std::vector<double>{} : cgls::permute(x, perm); // keep the initial guess, if any
    const cgls::CGResult res = cgls::cg(B, cgls::permute(b, perm), y, M);
    x = cgls::unpermute(y, perm);
    return res;
}
```

Why this works: since `P^T P = I`, `A x = b` is equivalent to `(P A P^T)(P x) = P b`.
- **The ordering matters.** IC(0) by blocks drops the couplings between blocks. After RCM, contiguous rows are close
  in the mesh, so few couplings are dropped; with a poor ordering, block IC(0) can need twice as many iterations.
  RCM also makes the matrix-vector products faster (better memory locality).
- **The number of blocks** sets both the parallelism and the quality: each block boundary drops couplings, so more
  blocks mean more CG iterations. 4 to 8 worked best in our tests. `IC0(B)` (one block) is plain, sequential IC(0).
  The preconditioner depends on the number of blocks only, never on the number of threads.
- In our tests, on systems of 9 000 to 145 000 unknowns (finite elements and least squares), this needed 2.4 to 7.6
  times fewer iterations than Jacobi, and was 1.2 to 3.3 times faster overall, setup included.

### 4. Many solves on one sparsity pattern

Time-stepping or nonlinear solvers assemble many matrices with the same pattern. Build the pattern once with
`PatternBuilder` (it drops repeated positions as they come, so each element can simply add all its pairs), compute the
ordering once, then refill the values for each solve:

```cpp
#include "cgls_cg.h"
#include "cgls_ordering.h"
#include "cgls_precond.h"
#include <array>
#include <vector>

// cells: the 4 nodes of every element; element(step, c, K, f) fills the (symmetric) 4x4 matrix K and the 4 loads f
// of cell c at the given step. Returns the solution of the last step.
std::vector<double> solve_steps(int n, const std::vector<std::array<int, 4>> &cells, int steps, auto element) {
    cgls::PatternBuilder pattern(n, n);
    for (const auto &v : cells)
        for (int a : v)
            for (int c : v) pattern.add(a, c);
    cgls::CRSMatrix A(pattern);                          // the pattern, all values zero
    const std::vector<int> perm = cgls::rcm_ordering(A); // depends on the pattern only: once

    std::vector<double> x;
    for (int step = 0; step < steps; ++step) {
        A.set_zero();
        std::vector<double> b(n, 0.);
        for (int e = 0; e < static_cast<int>(cells.size()); ++e) {
            double K[4][4], f[4];
            element(step, e, K, f);
            const auto &v = cells[e];
            for (int a = 0; a < 4; ++a) {
                b[v[a]] += f[a];
                for (int c = 0; c < 4; ++c) A.add(v[a], v[c], K[a][c]); // both triangles: A must be symmetric
            }
        }
        const cgls::CRSMatrix B = cgls::permute(A, perm);
        std::vector<double> y = x.empty() ? std::vector<double>{} : cgls::permute(x, perm); // warm start
        cgls::cg(B, cgls::permute(b, perm), y, cgls::IC0(B, 4)); // in real code, check the returned CGResult
        x = cgls::unpermute(y, perm);
    }
    return x;
}
```

`A.add(i, j, v)` requires `(i, j)` to be in the pattern (checked by an assert in debug builds).

### 5. Checking the result

`cg()` and `least_squares()` return a `CGResult`:
- `iterations`: the number of CG iterations;
- `residual`: the **true** relative residual `||b - A x|| / ||b||` of the returned `x`, recomputed at the end;
- `status` (and `converged()`):

| `status` | Meaning |
|---|---|
| `converged` | `residual <= tol` |
| `max_iterations` | `max_iter` reached first (default: `2 n`); `x` is the last iterate |
| `stagnated` | the iterations reached `tol`, but the true residual did not: `tol` is below the attainable accuracy |
| `breakdown` | `A` or the preconditioner is not positive definite: e.g. a zero or negative diagonal entry, an indefinite `A`, NaN or inf in `A` (in debug builds, a NaN is caught earlier, by the assert on the symmetry of `A`) |

`IC0` handles one case itself: for an SPD matrix that is not an M-matrix (e.g. strongly anisotropic diffusion not
aligned with the mesh), dropping the fill-in can make a pivot negative. Such pivots are replaced by the diagonal
entry, so that the preconditioner stays SPD; `IC0::pivot_repair_cnt` tells how many were repaired.

## Choosing a preconditioner

| Preconditioner | When |
|---|---|
| `Jacobi(A)` (the default) | small systems, or when the setup must be minimal: nearly free to build, multithreaded |
| `IC0(A)` | far fewer iterations than Jacobi, but its triangular solves are sequential |
| `IC0(B, 4)` on the RCM-ordered `B` | large systems: IC(0) quality, multithreaded (workflow 3) |

Any type with a `void apply(const std::vector<double> &r, std::vector<double> &z) const` computing `z = M^{-1} r` for a symmetric positive definite `M` can be passed to `cg()` (the `Preconditioner` concept).

