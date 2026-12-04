#pragma once

#include "cgls_cg.h"
#include "cgls_matrix.h"

#include <cassert>
#include <vector>

namespace cgls {

    // least-squares solution of min ||A x - b||, by Jacobi-preconditioned CG on the normal equations A^T A x = A^T b
    // Both opt.tol and the returned residual refer to the normal equations: ||A^T b - A^T A x|| / ||A^T b||, not ||b - A x|| / ||b||.
    inline CGResult least_squares(const CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x, const CGOptions &opt = {}) {
        assert(static_cast<int>(b.size()) == A.nrows && "least_squares: b has the wrong size");
        std::vector<double> Atb;
        A.mult_transpose(b, Atb);
        return cg(A.gram(), Atb, x, opt);
    }

} // namespace cgls

