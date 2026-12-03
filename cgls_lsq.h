#pragma once

#include "cgls_cg.h"
#include "cgls_matrix.h"

#include <cassert>
#include <vector>

namespace cgls {

    // least-squares solution of min ||A x - b||, by Jacobi-preconditioned CG on the normal equations A^T A x = A^T b
    inline CGResult least_squares(const CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x, const CGOptions &opt = {}) {
        assert(static_cast<int>(b.size()) == A.nrows && "least_squares: b has the wrong size");
        return cg(A.gram(), A.mult_transpose(b), x, opt);
    }

} // namespace cgls

