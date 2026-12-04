#pragma once

#include "cgls_matrix.h"

#include <limits>
#include <vector>

namespace cgls {

    struct Jacobi { // M = diag(A)
        std::vector<double> inv_diag;

        explicit Jacobi(const CRSMatrix &A) : inv_diag(A.nrows) {
#pragma omp parallel for schedule(static)
            for (int i = 0; i < A.nrows; ++i) {
                const double d = A(i, i);
                // a non-positive or missing diagonal entry makes M indefinite: NaN poisons r^T z, so cg reports a breakdown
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

} // namespace cgls

