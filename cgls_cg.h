#pragma once

#include "cgls_matrix.h"

#include <cassert>
#include <cmath>
#include <vector>

namespace cgls {

    struct CGOptions {
        double tol = 1e-10;   // stop when ||b - A x|| <= tol * ||b||
        int max_iter = 10000; // maximum number of CG iterations
    };

    enum class CGStatus {
        converged,      // the true relative residual is at most tol
        max_iterations, // max_iter iterations done without reaching tol
        breakdown,      // the matrix is not positive definite (non-positive diagonal or p^T A p <= 0)
        stagnated       // the recursive residual reached tol but the true one did not: tol is below the attainable accuracy
    };

    struct CGResult {
        CGStatus status = CGStatus::converged;
        int iterations = 0;    // number of CG iterations performed
        double residual = 0;  // true relative residual ||b - A x|| / ||b|| of the returned x (0 if b = 0)
        bool converged() const { return status == CGStatus::converged; }
    };

    inline double dot(const std::vector<double> &u, const std::vector<double> &v) {
        assert(u.size() == v.size());
        const int n = static_cast<int>(u.size());
        double s = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:s)
#endif
        for (int i = 0; i < n; ++i)
            s += u[i] * v[i];
        return s;
    }

    // Solve A x = b for a symmetric positive definite A with the Jacobi preconditioner M = diag(A)^-1
    // On input x is the initial guess
    // On output x holds the last iterate, whatever the status.

    inline CGResult cg(const CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x, const CGOptions &opt = {}) {
        assert(A.nrows == A.ncols && "cg: the matrix must be square");
        assert(static_cast<int>(b.size()) == A.nrows && "cg: b has the wrong size");
        assert(opt.tol >= 0 && opt.max_iter >= 0);
        const int n = A.nrows;

        if (static_cast<int>(x.size()) != n) // initial guess is not reliable, start from zero
            x.assign(n, 0);

        CGResult res;
        const double bb = dot(b, b);
        if (bb == 0) { // the solution is x = 0
            x.assign(n, 0);
            return res;
        }
        const double thr = opt.tol * opt.tol * bb; // converged when ||r||^2 <= thr

        std::vector<double> r(n), p(n), Ap(n), M(n);

        auto residual = [&]() { // r = b - A x, returns ||r||^2
            A.mult(x, r);
            double rr = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rr)
#endif
            for (int i = 0; i < n; ++i) {
                r[i] = b[i] - r[i];
                rr += r[i] * r[i];
            }
            return rr;
        };

        bool positive_diagonal = true;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(&&:positive_diagonal)
#endif
        for (int i = 0; i < n; ++i) {
            const double d = A(i, i);
            positive_diagonal = positive_diagonal && d > 0; // also catches a missing diagonal entry and NaN
            M[i] = 1 / d;
        }
        if (!positive_diagonal) {
            res.status = CGStatus::breakdown;
            res.residual = std::sqrt(residual() / bb);
            return res;
        }

        double rr = residual(); // ||r||^2
        double rz = 0;         // r^T M r
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rz)
#endif
        for (int i = 0; i < n; ++i) {
            p[i] = M[i] * r[i];
            rz += r[i] * p[i];
        }

        while (rr > thr) {
            if (res.iterations == opt.max_iter) {
                res.status = CGStatus::max_iterations;
                break;
            }

            double pAp = 0; // computing pAp during the product (as opposed to calling dot(p, Ap)) is faster on small systems 
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:pAp)
#endif
            for (int i = 0; i < n; ++i) {
                double s = 0;
                for (const auto [j, a] : A.row(i))
                    s += a * p[j];
                Ap[i] = s;
                pAp += p[i] * s;
            }
            if (!(pAp > 0)) {
                res.status = CGStatus::breakdown;
                break;
            }
            const double alpha = rz / pAp;

            double rr_new = 0, rz_new = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:rr_new, rz_new)
#endif
            for (int i = 0; i < n; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                rr_new += r[i] * r[i];
                rz_new += r[i] * M[i] * r[i];
            }

            const double beta = rz_new / rz;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < n; ++i)
                p[i] = M[i] * r[i] + beta * p[i];

            rr = rr_new;
            rz = rz_new;
            ++res.iterations;
        }

        rr = residual(); // recursively updated r drifts away from b - A x
        res.residual = std::sqrt(rr / bb);
        if (res.status == CGStatus::converged && rr > thr)
            res.status = CGStatus::stagnated;
        return res;
    }

} // namespace cgls
