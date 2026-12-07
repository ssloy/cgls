#pragma once

#include "sparse.h"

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
    // L of IC(0) has the pattern of A's lower triangle, diagonal included, so L and L^T cover exactly A's pattern.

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

    // Failures and NaN:
    //  * A pivot a_ii - sum_j L_ij^2 can be <= 0 even for an SPD A, because of the dropped fill-in:
    //    e.g. for a strongly anisotropic diffusion whose strong direction is not aligned with the mesh. The block is then
    //    factored again with its diagonal scaled by 1 + alpha, alpha = 1e-3, 2e-3, 4e-3... until every pivot is positive
    //    (Manteuffel's shifted IC). shift[b] holds the alpha block b needed: 0 when plain IC(0) worked. Only the failing blocks are refactored.
    //    Why not repair the failing pivot alone (replace it by a_ii)? Well, it keeps the row's entries L_ik, which are too large
    //    (that is why the pivot went negative); they feed the rows below, grow, and can overflow. The shift makes every L_ik smaller at once.
    //  * The doubling is capped at alpha_max, the shift that makes the block strictly diagonally dominant, with a 1% margin:
    //    (1 + alpha_max) a_ii = 1.01 rho a_ii, where rho = max_i sum_{j != i} |a_ij| / a_ii over the rows of the block (j over the block's columns).
    //  * Only the sign of a pivot is tested. A small positive pivot can be legitimate.
    //  * The shift guarantees that M is SPD, not that it is a good preconditioner: just above the smallest alpha that works,
    //    the triangular solves can amplify vectors a lot (more CG iterations), even though no pivot is small.
    //  * The factorization stops on a breakdown when A itself is at fault: a_ii <= 0 or missing (A is not SPD), or a NaN or
    //    inf in the block. No shift helps then, so none is tried. Every value of L is set to NaN, all blocks included.
    //    An indefinite A with a positive diagonal is not caught here (alpha_max makes it factorable): cg detects it later, through p^T A p <= 0.
    //  * apply() then fills z with NaN, so cg's first test r^T z > 0 fails: cg returns breakdown after 0 iterations,
    //    with x unchanged. It goes unnoticed when cg never tests r^T z: for b = 0 cg returns before applying M, and when
    //    the initial guess already meets the tolerance it skips the loop. Both cases (hopefully) report "converged".

    // Blocks: with block_count > 1, the rows are split into block_count contiguous ranges holding about the same number of entries
    // of A, and each diagonal block of A is factored on its own: the entries of A that couple two different blocks are
    // dropped as well. M is then a cruder approximation of A (more CG iterations), but factor() and apply() run one block per thread.
    // The result depends on block_count only, not on the number of threads. block_count = 1 is plain IC(0).

    struct IC0 {
        CRSMatrix L;                  // lower triangular, every row ends with its diagonal entry, no entry crosses a block
        std::vector<int> block_start; // block b is the rows [block_start[b], block_start[b + 1])
        std::vector<double> shift;    // diagonal shift alpha each block needed, 0 for plain IC(0) (see "Failures and NaN" above);
                                      // meaningless after a breakdown

        explicit IC0(const CRSMatrix &A, int block_count = 1) {
            split(A, block_count);  // split the matrix into blocks (fill block_start array)
            build_pattern(A);       // L = the pattern of the lower triangle of each diagonal block of A, diagonal always stored
            factor(A);              // fill in the values of the factor, block by block
        }

        int nblocks() const { return static_cast<int>(block_start.size()) - 1; }

        // Compute z = (L L^T)^-1 r, where r and z may be the same vector: r_i is read before z_i is written.
        // L L^T is block diagonal: each block is solved on its own, one block per thread.
        void apply(const std::vector<double> &r, std::vector<double> &z) const {
            assert(static_cast<int>(r.size()) == L.nrows && static_cast<int>(z.size()) == L.nrows);
#pragma omp parallel for schedule(dynamic)
            for (int b = 0; b < nblocks(); ++b)
                apply_block(b, r, z);
        }

    private:
        // Solve L_b L_b^T z_b = r_b for the block b.
        // L is lower triangular, so the system is solved by two triangular passes.
        //   1. forward substitution  L y = r, top to bottom
        //   2. backward substitution L^T z = y, bottom to top
        void apply_block(int b, const std::vector<double> &r, std::vector<double> &z) const {
            const int first = block_start[b], last = block_start[b + 1];
            // forward substitution L y = r
            for (int i = first; i < last; ++i) {
                const int d = L.offset[i + 1] - 1;
                double s = r[i];
                for (int k = L.offset[i]; k < d; ++k)
                    s -= L.val[k] * z[L.col[k]];
                z[i] = s / L.val[d];
            }
            // backward substitution L^T z = y
            // L is stored by rows, so the second pass reads the row i of L as the column i of L^T
            for (int i = last - 1; i >= first; --i) {
                const int d = L.offset[i + 1] - 1;
                z[i] /= L.val[d];
                for (int k = L.offset[i]; k < d; ++k)
                    z[L.col[k]] -= L.val[k] * z[i];
            }
        }

        // Splits the rows into block_count contiguous ranges holding about the same number of entries of A (some may be empty).
        void split(const CRSMatrix &A, int block_count) {
            assert(block_count >= 1 && "IC0: there must be at least one block");
            block_count = std::max(block_count, 1); // release builds: fall back to plain IC(0) rather than to no block at all
            block_start.assign(block_count + 1, A.nrows);
            for (int b = 0; b < block_count; ++b) { // the first row where the b-th share of the entries starts
                const long long target = static_cast<long long>(A.nnz()) * b / block_count;
                block_start[b] = static_cast<int>(std::lower_bound(A.offset.begin(), A.offset.end() - 1, target) - A.offset.begin());
            }
        }

        // Sets the pattern of L: the lower triangle of each diagonal block of A. Row i holds the columns of A left of the diagonal and inside its block, then the diagonal itself, stored even if A lacks it.
        // N.B. The last phrase is important: the diagonal is always in L, even if A doesn't store it. The code adds it so every row ends with its diagonal.
        //      A missing diagonal counts as 0: A is not SPD, and the factorization reports a breakdown.
        void build_pattern(const CRSMatrix &A) {
            assert(A.is_symmetric(1e-12) && "IC0: the matrix must be symmetric (up to rounding)");
            const int n = A.nrows;
            L.nrows = L.ncols = n;
            L.offset.assign(n + 1, 0);
            for (int b = 0; b < nblocks(); ++b) {
                const int first = block_start[b];
                for (int i = first; i < block_start[b + 1]; ++i)
                    L.offset[i + 1] = static_cast<int>(std::ranges::count_if(A.row(i), [first, i](const CRSMatrix::Entry &e) { return first <= e.col && e.col < i; })) + 1; // + 1 always reserves a slot for a diagonal entry
            }
            std::partial_sum(L.offset.begin(), L.offset.end(), L.offset.begin());
            L.col.resize(L.offset[n]);
            L.val.resize(L.offset[n]);
            for (int b = 0; b < nblocks(); ++b) {
                const int first = block_start[b];
                for (int i = first; i < block_start[b + 1]; ++i) {
                    int k = L.offset[i];
                    for (const auto [j, a] : A.row(i))
                        if (first <= j && j < i) L.col[k++] = j;
                    L.col[k] = i; // the diagonal, in the last slot
                }
            }
        }

        // Copies the values of block b of A into L, the diagonal scaled by 1 + alpha, and computes
        // rho = max_i sum_{j != i} |a_ij| / a_ii over the rows i of the block (j over the block's columns, both triangles).
        // false if A is at fault there: a diagonal entry <= 0 or missing, or a NaN or inf in the block.
        bool copy_block(const CRSMatrix &A, int b, double alpha, double &rho) {
            const int first = block_start[b], last = block_start[b + 1];
            rho = 0;
            for (int i = first; i < last; ++i) {
                int k = L.offset[i];
                double a_ii = 0, off = 0; // a_ii is 0 if A does not store it
                for (const auto [j, a] : A.row(i)) {
                    if (j < first || j >= last) continue; // couples two blocks: dropped
                    if (!std::isfinite(a)) return false;
                    if (j < i) L.val[k++] = a;
                    if (j == i) a_ii = a;
                    else off += std::abs(a);
                }
                if (!(a_ii > 0)) return false;
                L.val[k] = a_ii * (1 + alpha);
                rho = std::max(rho, off / a_ii);
            }
            return true;
        }

        // The factorization, in place over the values of A copied into L.
        // Here is the idea:
        // First, write A = L L^T entry by entry. For k <= i, and since L is lower triangular (L_kj = 0 for j > k),
        //     we have a_ik = sum_{j<=k} L_ij L_kj = sum_{j<k} L_ij L_kj + L_ik L_kk
        // Solving for the one unknown L_ik gives two cases:
        //     k < i: L_ik = (a_ik - sum_{j<k} L_ij L_kj) / L_kk
        //     k = i: a_ii = sum_{j<i} L_ij^2 + L_ii^2, so
        //            L_ii = sqrt(a_ii - sum_{j<i} L_ij^2)
        // Therefore, computing rows top to bottom, and within a row left to right, everything needed is always already final.
        // Each block only refers to its own rows, so the blocks are factored independently, one per thread.
        void factor(const CRSMatrix &A) {
            shift.assign(nblocks(), 0.);
            bool ok = true;
#pragma omp parallel for schedule(dynamic) reduction(&&:ok)
            for (int b = 0; b < nblocks(); ++b)
                ok = factor_block(A, b) && ok; // factor_block() first: it must run for every block
            if (!ok) // A is at fault somewhere: poison the whole factor (see "Failures and NaN" above)
                std::ranges::fill(L.val, std::numeric_limits<double>::quiet_NaN());
        }

        // Factors block b with the first shift alpha = 0, 1e-3, 2e-3, 4e-3..., capped at alpha_max, that works; false if A is at fault.
        // It does not poison L itself: other blocks may still be running.
        bool factor_block(const CRSMatrix &A, int b) {
            double alpha = 0, rho = 0;
            for (;;) {
                if (!copy_block(A, b, alpha, rho))
                    return false;
                if (try_factor_block(b)) {
                    shift[b] = alpha;
                    return true;
                }
                const double alpha_max = 1.01 * rho - 1; // makes the block strictly diagonally dominant
                if (alpha >= alpha_max)
                    return false; // only rounding gets here: a strictly diagonally dominant block always factors
                alpha = std::min(alpha == 0 ? 1e-3 : 2 * alpha, alpha_max);
            }
        }

        // IC(0) of the values copied into block b; false as soon as a pivot is not positive (NaN and -inf included).
        bool try_factor_block(int b) {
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
                    L.val[e] = (L.val[e] - s) / L.val[kd]; // L_kk > 0: row k's pivot was positive
                }
                double pivot = L.val[d]; // (1 + alpha) a_ii, the diagonal entry copied from A
                for (int e = L.offset[i]; e < d; ++e)
                    pivot -= L.val[e] * L.val[e];
                if (!(pivot > 0)) // written this way to also catch NaN, which fails every comparison
                    return false;
                L.val[d] = std::sqrt(pivot);
            }
            return true;
        }
    };

} // namespace cgls

