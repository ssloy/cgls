#pragma once

#include "cgls_cg.h"
#include "cgls_matrix.h"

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
        return cg(gram(A), Atb, x, opt);
    }

} // namespace cgls

