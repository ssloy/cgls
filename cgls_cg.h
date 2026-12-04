#pragma once

#include "cgls_matrix.h"

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace cgls {

    struct CGOptions {
        double tol = 1e-10;   // stop when ||b - A x|| <= tol * ||b||
        int max_iter = -1;    // maximum number of CG iterations; negative means 2n (n = size of the system):
                              // in floating point CG may need somewhat more than the n of exact arithmetic
    };

    enum class CGStatus {
        converged,      // the true relative residual is at most tol
        max_iterations, // max_iter iterations done without reaching tol
        breakdown,      // A or M is not positive definite (p^T A p <= 0 or r^T M^-1 r <= 0); with Jacobi, also a non-positive diagonal
        stagnated       // the recursive residual reached tol but the true one did not: tol is below the attainable accuracy
    };

    struct CGResult {
        CGStatus status = CGStatus::converged;
        int iterations = 0;    // number of CG iterations performed
        double residual = 0;  // true relative residual ||b - A x|| / ||b|| of the returned x (0 if b = 0)
        bool converged() const { return status == CGStatus::converged; }
    };

    // A preconditioner M approximates A and is symmetric positive definite; apply() computes z = M^-1 r.
    template <class P>
    concept Preconditioner = requires(const P &M, const std::vector<double> &r, std::vector<double> &z) {
        M.apply(r, z);
    };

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

    // Solve A x = b for a symmetric positive definite A, with the preconditioner M.
    // On input x is the initial guess: empty to start from zero, otherwise it must have the size of b.
    // On output x holds the last iterate, whatever the status.
    template <Preconditioner P>
    CGResult cg(const CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x, const P &M, const CGOptions &opt = {}) {
        const int n = A.nrows;
        assert(n == A.ncols && "cg: the matrix must be square");
        assert(static_cast<int>(b.size()) == n && "cg: b has the wrong size");
        assert((x.empty() || static_cast<int>(x.size()) == n) && "cg: the initial guess has the wrong size");
        assert(opt.tol >= 0);
        const int max_iter = opt.max_iter < 0 ? 2*n : opt.max_iter;

        if (x.empty()) // no initial guess, start from zero
            x.assign(n, 0);

        CGResult res;
        std::vector<double> r(n), z(n), p(n), Ap(n);

        auto dot = [n](const std::vector<double> &u, const std::vector<double> &v) {
            double s = 0;
#pragma omp parallel for schedule(static) reduction(+:s)
            for (int i = 0; i < n; ++i)
                s += u[i] * v[i];
            return s;
        };

        auto residual = [&]() { // r = b - A x, returns ||r||^2
            A.mult(x, r);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                r[i] = b[i] - r[i];
            return dot(r, r);
        };

        const double bb = dot(b, b);
        if (bb == 0) { // the solution is x = 0, whatever the matrix
            x.assign(n, 0);
            return res;
        }
        const double thr = opt.tol * opt.tol * bb; // converged when ||r||^2 <= thr

        double rr = residual(); // ||r||^2
        M.apply(r, z);
        double rz = dot(r, z);  // r^T M^-1 r
        p = z;

        while (rr > thr) {
            if (res.iterations == max_iter) {
                res.status = CGStatus::max_iterations;
                break;
            }
            if (!(rz > 0)) { // M is not positive definite (also catches NaN)
                res.status = CGStatus::breakdown;
                break;
            }

            double pAp = 0; // computing pAp during the product (rather than in a separate loop) is faster on small systems
            // dynamic: on hybrid CPUs a static split leaves the fast cores waiting for the slow ones
#pragma omp parallel for schedule(dynamic, 512) reduction(+:pAp)
            for (int i = 0; i < n; ++i) {
                double s = 0;
                for (const auto [j, a] : A.row(i))
                    s += a * p[j];
                Ap[i] = s;
                pAp += p[i] * s;
            }
            if (!(pAp > 0)) { // A is not positive definite
                res.status = CGStatus::breakdown;
                break;
            }
            const double alpha = rz / pAp;

            double rr_new = 0;
#pragma omp parallel for schedule(static) reduction(+:rr_new)
            for (int i = 0; i < n; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                rr_new += r[i] * r[i];
            }
            M.apply(r, z);
            const double rz_new = dot(r, z);

            const double beta = rz_new / rz;
#pragma omp parallel for schedule(static)
            for (int i = 0; i < n; ++i)
                p[i] = z[i] + beta * p[i];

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

    // Solve A x = b with the Jacobi preconditioner M = diag(A).
    inline CGResult cg(const CRSMatrix &A, const std::vector<double> &b, std::vector<double> &x, const CGOptions &opt = {}) {
        return cg(A, b, x, Jacobi(A), opt);
    }

} // namespace cgls

