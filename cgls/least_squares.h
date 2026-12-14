#pragma once

#include "cg.h"
#include "linexpr.h"
#include "nullspace.h"
#include "sparse.h"

#include <algorithm>
#include <cassert>
#include <vector>

namespace cgls {

    // compute y = A^T x (single-threaded)
    inline void mult_transpose(const CRSMatrix &A, const std::vector<double> &x, std::vector<double> &y) {
        assert(static_cast<int>(x.size()) == A.nrows);
        assert(&x != &y && "mult_transpose: x and y must be different vectors");
        y.assign(A.ncols, 0.);
        for (int i = 0; i < A.nrows; ++i)
            for (const auto [j, a] : A.row(i))
                y[j] += a * x[i];
    }

    // compute A^T A
    inline CRSMatrix gram(const CRSMatrix &A) {
        // Build A^T A one row at a time. Row j of A^T A is the sum, over the entries a_ij in column j of A, of a_ij times row i of A.
        // Those entries are row j of A^T, which is why it calls transpose() first.
        // Each row is summed in a dense array, then the touched columns are sorted and copied out.
        const int ncols = A.ncols;
        const CRSMatrix At = A.transpose();
        std::vector<std::vector<CRSMatrix::Entry>> rows(ncols);
#pragma omp parallel
        {
            std::vector<double> sum(ncols, 0.);    // dense accumulator for the current row
            std::vector<bool> used(ncols, false);  // columns touched in the current row
            std::vector<int> cols;                 // the same, as a list
#pragma omp for schedule(dynamic, 64)
            for (int j = 0; j < ncols; ++j) {
                for (const auto [i, a] : At.row(j))
                    for (const auto [k, c] : A.row(i)) {
                        if (!used[k]) {
                            used[k] = true;
                            cols.push_back(k);
                        }
                        sum[k] += a * c;
                    }
                std::ranges::sort(cols);
                rows[j].reserve(cols.size());
                for (int k : cols) {
                    rows[j].push_back({k, sum[k]});
                    sum[k] = 0.;
                    used[k] = false;
                }
                cols.clear();
            }
        }

        CRSMatrix N;
        N.nrows = N.ncols = ncols;
        N.offset.assign(ncols + 1, 0);
        for (int j = 0; j < ncols; ++j)
            N.offset[j + 1] = N.offset[j] + static_cast<int>(rows[j].size());
        N.col.reserve(N.offset[ncols]);
        N.val.reserve(N.offset[ncols]);
        for (const auto &r : rows)
            for (const auto &[k, v] : r) {
                N.col.push_back(k);
                N.val.push_back(v);
            }
        return N;
    }

    // least-squares solution of min ||A x - b||, by Jacobi-preconditioned CG on the normal equations A^T A x = A^T b
    // Both opt.tol and the returned residual refer to the normal equations: ||A^T b - A^T A x|| / ||A^T b||, not ||b - A x|| / ||b||.
    inline CGResult least_squares(const CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x, const CGOptions &opt = {}) {
        assert(static_cast<int>(b.size()) == A.nrows && "least_squares: b has the wrong size");
        std::vector<double> Atb;
        mult_transpose(A, b, Atb);
        return cg_jacobi(gram(A), Atb, x, opt);
    }

    // Linear least squares with linear equality constraints: min ||A x - b||^2 subject to C x = d.
    // The rows of A x - b (the energy terms) and of C x = d (the constraints) are given one at a time,
    // as linear expressions over the variables x_0, ..., x_{n-1}:
    //
    //     using namespace cgls::variables;
    //     LeastSquares ls(3);
    //     ls.fix(0, 17.);                     // the constraint x_0 = 17
    //     ls.add_constraint(X(1) - 2 * X(2)); // the constraint x_1 = 2 x_2
    //     ls.add_to_energy(X(1) - 7.);        // the energy term x_1 - 7
    //     ls.add_to_energy(X(2) - X(0));      // the energy term x_2 - x_0
    //     ls.solve();                         // the solution is in ls.X
    //
    // The constraints come first: the NullSpaceBuilder solves them, x = K y + x0 for any values y of the free variables.
    // The problem becomes min ||A K y - (b - A x0)||^2: each energy term, rewritten over y, is added at once to its normal equations.
    // Neither A nor A K is stored, so the memory does not grow with the number of terms: fitting a few parameters to many points only takes a small normal matrix.
    //
    // How it is built:
    //  * The constraints are eliminated (x = K y + x0), neither penalized nor handled by Lagrange multipliers: they hold exactly,
    //    and the normal equations over y have a symmetric positive semidefinite matrix and are consistent, which cg can solve.
    //  * A^T A is a list of rows, each sorted by column. A term over t free variables touches t rows, and one pass along each row
    //    merges its t products in: no search per product. Its memory is set by which variables share a term, not by how many terms there are.
    //  * solve_jacobi() and solve_ic0() leave out the free variables that no term depends on (they keep their value in X), copy the
    //    other rows into a CRS and call cg_jacobi() or cg_ic0(): choosing a numbering, the threads or the preconditioner is the solver's job.
    //  * A^T A and A^T b are kept: more energy terms can follow a solve, and the next solve starts from the last solution.
    struct LeastSquares {
        std::vector<double> X;         // the variables: the initial guess before a solve, the solution after
        NullSpaceBuilder nullspace;    // the constraints
        NullSpaceBuilder::Basis basis; // x = K y + x0, built by the first energy term (or a solve): the constraints are final then

        // the normal equations (A K)^T A K y = (A K)^T (b - A x0), one row per free variable, i.e. per column of K
        std::vector<std::vector<CRSMatrix::Entry>> AtA; // row k, sorted by column
        std::vector<double> Atb;

        explicit LeastSquares(int nvars) : X(nvars, 0.), nullspace(nvars) {}

        NullSpaceBuilder::Status add_constraint(const LinExpr &c) { // c = 0
            assert(basis.x0.empty() && "LeastSquares: the constraints must come before the energy terms");
            return nullspace.add_constraint(c);
        }

        NullSpaceBuilder::Status fix(int i, double value) { // x_i = value
            return add_constraint(variables::X(i) - value);
        }

        void add_to_energy(const LinExpr &e) { // a row of A x - b
            make_basis();
            std::vector<LinExpr::Term> terms; // e = a x + c becomes e(K y + x0) = (a K) y + (a x0 + c)
            double constant = e.constant;
            for (const auto [i, a] : e.terms) {
                for (const auto [k, v] : basis.K.row(i)) terms.push_back({k, a * v});
                constant += a * basis.x0[i];
            }
            const LinExpr r(std::move(terms), constant); // the row of A K is r.terms, the entry of b - A x0 is -r.constant
            for (const auto [k, ak] : r.terms) {
                std::vector<CRSMatrix::Entry> &row = AtA[k]; // gets a_k a_l in column l for every (l, a_l) of r: both sorted by column, one pass merges them
                auto it = row.begin();
                for (const auto [l, al] : r.terms) {
                    while (it != row.end() && it->col < l) ++it;
                    if (it == row.end() || it->col != l) it = row.insert(it, {l, 0.});
                    (it++)->val += ak * al;
                }
                Atb[k] -= ak * r.constant;
            }
        }

        // Minimize ||A x - b||^2 over the free variables y, starting from their value in X, then compute x = K y + x0.
        // The free variables that no energy term depends on keep their value; the others are the unknowns of the normal equations,
        // solved by cg_jacobi() or cg_ic0() (see cg.h), e.g. solve_ic0({.blocks = 8, .reorder = true}) for large systems.
        // As in least_squares(), the tolerance and the returned residual refer to the normal equations.
        CGResult solve_jacobi(const CGOptions &opt = {}) {
            NormalEquations ne = normal_equations();
            const CGResult res = cg_jacobi(ne.N, ne.rhs, ne.sol, opt);
            set_solution(ne);
            return res;
        }

        CGResult solve_ic0(const IC0Options &opt = {}) {
            NormalEquations ne = normal_equations();
            const CGResult res = cg_ic0(ne.N, ne.rhs, ne.sol, opt);
            set_solution(ne);
            return res;
        }

        // for those who would rather not choose a preconditioner: Jacobi, with the default options
        CGResult solve() { return solve_jacobi(); }

    private:
        // N sol = rhs over the unknowns: the free variables that some energy term depends on (an empty row of AtA would make Jacobi or IC(0) break down).
        // Unknown u is column var[u] of K. y holds every free variable, in the order of the columns of K.
        struct NormalEquations {
            CRSMatrix N;
            std::vector<double> rhs, sol; // sol: the solution, starting from the values in X
            std::vector<int> var;
            std::vector<double> y;
        };

        NormalEquations normal_equations() {
            make_basis();
            NormalEquations ne;
            const int n = static_cast<int>(X.size());
            for (int i = 0; i < n; ++i)
                if (!nullspace.leading[i])
                    ne.y.push_back(X[i]);

            std::vector<int> unknown(AtA.size(), -1); // column k of K is unknown[k], -1 if no term depends on it
            for (int k = 0; k < static_cast<int>(AtA.size()); ++k)
                if (!AtA[k].empty()) {
                    unknown[k] = static_cast<int>(ne.var.size());
                    ne.var.push_back(k);
                }
            const int m = static_cast<int>(ne.var.size());

            // their rows of AtA, copied into a CRS (still sorted, as unknown[] is increasing)
            CRSMatrix &N = ne.N;
            N.nrows = N.ncols = m;
            N.offset.assign(m + 1, 0);
            for (int u = 0; u < m; ++u)
                N.offset[u + 1] = N.offset[u] + static_cast<int>(AtA[ne.var[u]].size());
            N.col.reserve(N.offset[m]);
            N.val.reserve(N.offset[m]);
            ne.rhs.resize(m);
            ne.sol.resize(m);
            for (int u = 0; u < m; ++u) {
                for (const auto [l, v] : AtA[ne.var[u]]) {
                    N.col.push_back(unknown[l]); // AtA is symmetric: a column of a nonempty row is a nonempty row too
                    N.val.push_back(v);
                }
                ne.rhs[u] = Atb[ne.var[u]];
                ne.sol[u] = ne.y[ne.var[u]];
            }
            return ne;
        }

        void set_solution(NormalEquations &ne) { // x = K y + x0, y taking the solved unknowns
            for (int u = 0; u < static_cast<int>(ne.var.size()); ++u)
                ne.y[ne.var[u]] = ne.sol[u];
            basis.K.mult(ne.y, X);
            for (int i = 0; i < static_cast<int>(X.size()); ++i)
                X[i] += basis.x0[i];
        }

        void make_basis() { // once the constraints are final: x = K y + x0, and the normal equations over y
            if (!basis.x0.empty()) return;
            basis = nullspace.basis();
            AtA.resize(basis.K.ncols);
            Atb.assign(basis.K.ncols, 0.);
        }
    };

} // namespace cgls

