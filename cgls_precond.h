#pragma once

#include "cgls_matrix.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace cgls {

    // The idea: you want to solve A x = b with CG, where A is symmetric positive definite.
    // CG's iteration count depends on how "spread out" A's eigenvalues are.
    // A preconditioner M \approx A changes the problem CG effectively sees to M^-1 A.
    // If M is close to A, then M^-1 A is close to the identity, and CG converges in few iterations.
    // A good M must satisfy two things at once:
    //   * it's close to A;
    //   * applying M^-1 (computing z = M^-1 r) is cheap. CG does that once per iteration.

    struct Jacobi { // Jacobi takes M = diag(A): very cheap, but it only knows A's diagonal.
        std::vector<double> inv_diag;

        explicit Jacobi(const CRSMatrix &A) : inv_diag(A.nrows) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < A.nrows; ++i) {
                const double d = A(i, i);
                // a non-positive or missing diagonal entry makes M indefinite: NaN poisons r^T z, so cg reports a breakdown
                // (d = +inf passes the test and gives 0: that unknown is silently left out of the preconditioner)
                inv_diag[i] = d > 0 ? 1 / d : std::numeric_limits<double>::quiet_NaN();
            }
        }

        void apply(const std::vector<double> &r, std::vector<double> &z) const {
            const int n = static_cast<int>(r.size());
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                z[i] = inv_diag[i] * r[i];
        }
    };

    // Cholesky writes A = L L^T exactly, with L being lower-triangular.
    // With M = L L^T = A, CG would converge in one iteration.
    // But it is not cheap: L is much denser than A, it costs too much memory and time.

    // IC(0) computes L with the same formulas as Cholesky,
    // but only at the positions where A's lower triangle has an entry, and drops everything else.
    // L is exactly as sparse as (lower triangle of) A, so applying it is cheap,
    // and M = L L^T is reasonably close to A.

    // Consider an example of 4 unknowns on a 2x2 grid ((0,1),(2,3)):
    // A =  4 -1 -1  0  Cholesky L =  2.00  0.00  0.00 0.00
    //     -1  4  0 -1               -0.50  1.94  0.00 0.00
    //     -1  0  4 -1               -0.50 -0.13  1.93 0.00
    //      0 -1 -1  4                0.00 -0.52 -0.55 1.85
    // In this case, L L^T - A = 0 (well obviously).

    // Incomplete Cholesky gives          Then the result,
    // L =  2.00   0.00   0.00   0.00     L L^T - A =  0 0    0    0
    //     -0.50   1.94   0.00   0.00                  0 0    0.25 0
    //     -0.50   0.00   1.94   0.00                  0 0.25 0    0
    //      0.00  -0.52  -0.52   1.86                  0 0    0    0
    // So, L L^T \approx A is a reasonable preconditioner, as it is a fair approximation for the matrix and affordable to compute.
    // Note that it differs from the Cholesky factor not only by its pattern (the fill-in L_21 is dropped) but also by its
    // values: dropping L_21 changes every entry computed from it, here L_22, L_32 and then L_33.

    // N.B. L of IC(0) has the pattern of A's lower triangle, diagonal included, so L and L^T cover exactly A's pattern.
    //      The diagonal is always in L, even if A doesn't store it. The code adds it so every row ends with its diagonal.
    //      A missing diagonal then gives a pivot <= 0 (zero, or negative if the row has entries left of the diagonal),
    //      and the factorization reports a breakdown.

    // Failures and NaN:
    //  * A pivot a_ii - sum_j L_ij^2 can be <= 0 even for an SPD A, because of the dropped fill-in:
    //    e.g. for a strongly anisotropic diffusion whose strong direction is not aligned with the mesh. Such a pivot is
    //    repaired: replaced by a_ii. L_ii = sqrt(a_ii) > 0, so M = L L^T stays SPD (it just no longer matches A at (i, i)).
    //    pivot_repair_cnt counts the repairs. It costs nothing, and gave fair preconditioners in all my tests.
    //  * The factorization stops on a breakdown when A itself is at fault: a_ii <= 0 or missing (A is not SPD), or a pivot
    //    that is NaN or -inf (A holds a NaN, or an inf off the diagonal). Every value of L is then set to NaN, the rows
    //    already factored included, and the failing row is not recorded. An indefinite A with a positive diagonal is not
    //    caught here (its bad pivots are repaired): cg detects it later, through p^T A p <= 0.
    //  * apply() then fills z with NaN, so cg's first test r^T z > 0 fails: cg returns breakdown after 0 iterations,
    //    with x unchanged. It goes unnoticed when cg never tests r^T z: for b = 0 cg returns before applying M, and when
    //    the initial guess already meets the tolerance it skips the loop. Both cases (hopefully) report "converged".
    //  * Only the sign of a pivot is tested. A tiny positive pivot is accepted and makes M^-1 huge in that direction,
    //    and a_ii = +inf passes (L_ii = inf: that unknown is silently decoupled). Jacobi behaves the same way.
    //  * Only the lower triangle of A is read, so an asymmetry at the level of rounding does no harm. Beyond rounding
    //    (is_symmetric(1e-12) fails), A is caught by an assert in debug builds; in release builds its upper triangle is
    //    simply ignored.

    // Blocks: with block_count > 1, the rows are split into block_count contiguous ranges holding about the same number of entries
    // of A, and each diagonal block of A is factored on its own: the entries of A that couple two different blocks are
    // dropped as well. M is then a cruder approximation of A (more CG iterations), but factor() and apply() run one block per thread.
    // The result depends on block_count only, not on the number of threads. block_count = 1 is plain IC(0).

    struct IC0 {
        CRSMatrix L;                  // lower triangular, every row ends with its diagonal entry, no entry crosses a block
        std::vector<int> block_start; // block b is the rows [block_start[b], block_start[b + 1])
        int pivot_repair_cnt = 0;     // pivots <= 0 repaired (see "Failures and NaN" above); 0 after a breakdown

        explicit IC0(const CRSMatrix &A, int block_count = 1) {
            split_rows(A, block_count);
            copy_lower_triangle(A); // L = the lower triangle of each diagonal block of A, diagonal always stored
            factor();               // overwrite those values with the factor, in place
        }

        int nblocks() const { return static_cast<int>(block_start.size()) - 1; }

        // z = (L L^T)^-1 r. r and z may be the same vector: r_i is read before z_i is written.
        // L L^T is block diagonal: each block is solved on its own, one block per thread.
        void apply(const std::vector<double> &r, std::vector<double> &z) const {
            assert(static_cast<int>(r.size()) == L.nrows && static_cast<int>(z.size()) == L.nrows);
#pragma omp parallel for schedule(dynamic)
            for (int b = 0; b < nblocks(); ++b)
                apply_block(b, r, z);
        }

    private:
        // Solves L_b L_b^T z_b = r_b for the block b: it only reads and writes the rows of the block.
        void apply_block(int b, const std::vector<double> &r, std::vector<double> &z) const {
            const int first = block_start[b], last = block_start[b + 1];
            for (int i = first; i < last; ++i) { // forward substitution L y = r, y stored in z: row by row
                const int d = L.offset[i + 1] - 1;
                double s = r[i];
                for (int k = L.offset[i]; k < d; ++k)
                    s -= L.val[k] * z[L.col[k]];
                z[i] = s / L.val[d];
            }
            for (int i = last - 1; i >= first; --i) { // backward substitution L^T z = y: row i of L is column i of L^T
                const int d = L.offset[i + 1] - 1;
                z[i] /= L.val[d];             // z_i is final: every later row m has already subtracted L_mi z_m from it
                for (int k = L.offset[i]; k < d; ++k)
                    z[L.col[k]] -= L.val[k] * z[i];
            }
        }

        // Splits the rows into block_count contiguous ranges holding about the same number of entries of A (some may be empty).
        void split_rows(const CRSMatrix &A, int block_count) {
            assert(block_count >= 1 && "IC0: there must be at least one block");
            block_count = std::max(block_count, 1); // release builds: fall back to plain IC(0) rather than to no block at all
            block_start.assign(block_count + 1, A.nrows);
            for (int b = 0; b < block_count; ++b) { // the first row where the b-th share of the entries starts
                const long long target = static_cast<long long>(A.nnz()) * b / block_count;
                block_start[b] = static_cast<int>(std::lower_bound(A.offset.begin(), A.offset.end() - 1, target) - A.offset.begin());
            }
        }

        // Sets L to the lower triangle of each diagonal block of A: the pattern and the values. Row i holds the entries of
        // A left of the diagonal and inside its block, then the diagonal itself, stored even if A lacks it (with the
        // value 0: its pivot is then <= 0, a breakdown).
        // factor() relies on these values: it overwrites each a_ij with L_ij, in place.
        void copy_lower_triangle(const CRSMatrix &A) {
            assert(A.is_symmetric(1e-12) && "IC0: the matrix must be symmetric (up to rounding)");

            // reserve place for the lower triangle
            const int n = A.nrows;
            L.nrows = L.ncols = n;
            L.offset.assign(n + 1, 0); // actually, we do not need to zero-out the elements 1 to n. And moreover, the constructor of L ensures L.offset = {0} in the first place
            for (int b = 0; b < nblocks(); ++b) {
                const int first = block_start[b];
                for (int i = first; i < block_start[b + 1]; ++i)
                    L.offset[i + 1] = static_cast<int>(std::ranges::count_if(A.row(i), [first, i](const CRSMatrix::Entry &e) { return first <= e.col && e.col < i; })) + 1; // + 1 always reserves a slot for a diagonal entry
            }
            std::partial_sum(L.offset.begin(), L.offset.end(), L.offset.begin());
            L.col.resize(L.offset[n]);
            L.val.resize(L.offset[n]);

            // actually copy the lower triangle
            for (int b = 0; b < nblocks(); ++b) {
                const int first = block_start[b];
                for (int i = first; i < block_start[b + 1]; ++i) {
                    // first copy the entries below the diagonal, skipping those left of the block
                    const int skip = static_cast<int>(std::ranges::count_if(A.row(i), [first](const CRSMatrix::Entry &e) { return e.col < first; }));
                    const int below = static_cast<int>(L.row(i).size()) - 1;
                    std::copy_n(A.col.begin() + A.offset[i] + skip, below, L.col.begin() + L.offset[i]);
                    std::copy_n(A.val.begin() + A.offset[i] + skip, below, L.val.begin() + L.offset[i]);
                    // then the diagonal, in the last slot
                    const int d = L.offset[i + 1] - 1;
                    L.col[d] = i;
                    L.val[d] = A(i, i); // 0 if A does not store it
                }
            }
        }

        // factor() overwrites the values of A copied into L: all the work is done in place.
        // Here is the idea:
        // First, write A = L L^T entry by entry. For k <= i, and since L is lower triangular (L_kj = 0 for j > k),
        //     we have a_ik = sum_{j<=k} L_ij L_kj = sum_{j<k} L_ij L_kj + L_ik L_kk
        // Solving for the one unknown L_ik gives two cases:
        //     k < i: L_ik = (a_ik - sum_{j<k} L_ij L_kj) / L_kk
        //     k = i: a_ii = sum_{j<i} L_ij^2 + L_ii^2, so
        //            L_ii = sqrt(a_ii - sum_{j<i} L_ij^2)
        // Therefore, computing rows top to bottom, and within a row left to right, everything needed is always already final.
        // Each block only refers to its own rows, so the blocks are factored independently, one per thread.
        void factor() {
            bool ok = true;
            int repairs = 0;
#pragma omp parallel for schedule(dynamic) reduction(&&:ok) reduction(+:repairs)
            for (int b = 0; b < nblocks(); ++b) {
                int repairs_in_block = 0;
                ok = factor_block(b, repairs_in_block) && ok; // factor_block() first: it must run for every block
                repairs += repairs_in_block;
            }
            pivot_repair_cnt = ok ? repairs : 0; // after a breakdown, the repairs made elsewhere describe nothing usable
            if (!ok) // no real square root somewhere: poison the whole factor (see "Failures and NaN" above)
                std::ranges::fill(L.val, std::numeric_limits<double>::quiet_NaN());
        }

        // Factors the rows of block b, counting the pivot repairs; false on a breakdown. It does not poison L itself:
        // other blocks may still be running.
        bool factor_block(int b, int &repairs) {
            for (int i = block_start[b]; i < block_start[b + 1]; ++i) { // rows top to bottom
                const int d = L.offset[i + 1] - 1;      // the diagonal entry of row i, always the last slot
                for (int e = L.offset[i]; e < d; ++e) { // walk the entries left of the diagonal, left to right
                    const int k = L.col[e];
                    const int kd = L.offset[k + 1] - 1; // locate L_kk
                    double s = 0; // sum_j L_ij L_kj over j < k
                    for (int p = L.offset[i], q = L.offset[k]; p < e && q < kd;) {
                        if (L.col[p] < L.col[q])
                            ++p;
                        else if (L.col[p] > L.col[q])
                            ++q;
                        else
                            s += L.val[p++] * L.val[q++];
                    }
                    L.val[e] = (L.val[e] - s) / L.val[kd]; // L_kk > 0: row k's pivot was positive, or repaired (a_kk > 0)
                }
                const double a_ii = L.val[d];
                double pivot = a_ii;
                for (int e = L.offset[i]; e < d; ++e)
                    pivot -= L.val[e] * L.val[e];
                if (!(pivot > 0)) {     // written this way to also catch NaN, which fails every comparison
                    if (!(a_ii > 0) || !std::isfinite(pivot))
                        return false;   // A is at fault: not SPD, or NaN/inf in it
                    pivot = a_ii;       // the dropped fill-in is at fault: repair the pivot, M stays SPD
                    ++repairs;
                }
                L.val[d] = std::sqrt(pivot);
            }
            return true;
        }
    };

} // namespace cgls

