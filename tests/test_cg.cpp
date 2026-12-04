#include "cgls_cg.h"
#include "helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <random>
#include <vector>

using namespace cgls;
using Catch::Matchers::WithinAbs;

// 1D Laplacian with Dirichlet ends: tridiag(-1, 2, -1), symmetric positive definite.
static CRSMatrix laplacian_1d(int n) {
    std::vector<Triplet> T;
    for (int i = 0; i < n; ++i) {
        T.push_back({i, i, 2.});
        if (i     > 0) T.push_back({i, i - 1, -1.});
        if (i + 1 < n) T.push_back({i, i + 1, -1.});
    }
    return CRSMatrix(n, n, T);
}

// 2D 5-point Laplacian on an m x m grid.
static CRSMatrix laplacian_2d(int m) {
    const int n = m * m;
    std::vector<Triplet> T;
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            const int k = i * m + j;
            T.push_back({k, k, 4.});
            if (i > 0)     T.push_back({k, k - m, -1.});
            if (i + 1 < m) T.push_back({k, k + m, -1.});
            if (j > 0)     T.push_back({k, k - 1, -1.});
            if (j + 1 < m) T.push_back({k, k + 1, -1.});
        }
    return CRSMatrix(n, n, T);
}

// ||b - A x|| / ||b||, computed independently of the solver.
static double rel_residual(const CRSMatrix &A, const std::vector<double> &b, const std::vector<double> &x) {
    std::vector<double> r;
    A.mult(x, r);
    for (std::size_t i = 0; i < r.size(); ++i)
        r[i] = b[i] - r[i];
    return norm(r) / norm(b);
}

TEST_CASE("CG solves a 1D Laplacian with a known solution", "[cg]") {
    const int n = 200;
    const CRSMatrix A = laplacian_1d(n);
    std::vector<double> x_exact(n);
    for (int i = 0; i < n; ++i)
        x_exact[i] = std::sin(0.1 * i) + 0.01 * i;
    std::vector<double> b;
    A.mult(x_exact, b);

    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, {.tol = 1e-12});
    CHECK(res.converged());
    CHECK(res.iterations > 0);
    CHECK(res.iterations <= 2 * n);
    CHECK(res.residual <= 1e-12);
    CHECK(rel_residual(A, b, x) <= 1e-12);
    for (int i = 0; i < n; ++i)
        CHECK_THAT(x[i], WithinAbs(x_exact[i], 1e-7));
}

TEST_CASE("CG on a large 2D Laplacian (multithreaded)", "[cg]") {
    const int m = 200; // 40000 unknowns
    const CRSMatrix A = laplacian_2d(m);
    std::vector<double> b(A.nrows, 1.);
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, {.tol = 1e-8});
    CHECK(res.converged());
    CHECK(res.residual <= 1e-8);
    CHECK(rel_residual(A, b, x) <= 1e-8);
}

TEST_CASE("Jacobi preconditioning solves a diagonal system in one iteration", "[cg]") {
    const CRSMatrix A(4, 4, {{0, 0, 1e-6}, {1, 1, 1.}, {2, 2, 1e3}, {3, 3, 1e8}});
    const std::vector<double> b{1., 2., 3., 4.};
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x);
    CHECK(res.converged());
    CHECK(res.iterations == 1);
    CHECK_THAT(x[0], WithinAbs(1e6, 1e-4));
    CHECK_THAT(x[3], WithinAbs(4e-8, 1e-18));
}

TEST_CASE("Jacobi preconditioning copes with badly scaled rows", "[cg]") {
    // S L S with a 1D Laplacian L and scales S spanning 8 orders of magnitude.
    const int n = 500;
    std::vector<double> s(n);
    for (int i = 0; i < n; ++i)
        s[i] = std::pow(10., 8. * i / (n - 1) - 4.);
    std::vector<Triplet> T;
    for (int i = 0; i < n; ++i) {
        T.push_back({i, i, 2. * s[i] * s[i]});
        if (i     > 0) T.push_back({i, i - 1, -s[i] * s[i - 1]});
        if (i + 1 < n) T.push_back({i, i + 1, -s[i] * s[i + 1]});
    }
    const CRSMatrix A(n, n, T);
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i)
        b[i] = s[i];
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, {.tol = 1e-10});
    CHECK(res.converged());
    CHECK(res.iterations <= 2 * n);
    CHECK(rel_residual(A, b, x) <= 1e-10);
}

TEST_CASE("Zero right-hand side gives x = 0 without iterating", "[cg]") {
    const CRSMatrix A = laplacian_1d(10);
    std::vector<double> x(10, 3.); // non-zero initial guess is discarded
    const auto res = cgls::cg(A, std::vector<double>(10, 0.), x);
    CHECK(res.converged());
    CHECK(res.iterations == 0);
    CHECK(res.residual == 0.);
    CHECK(x == std::vector<double>(10, 0.));
}

TEST_CASE("Starting from the exact solution takes no iteration", "[cg]") {
    const CRSMatrix A(3, 3, {{0, 0, 2.}, {1, 1, 4.}, {2, 2, 8.}, {0, 1, 1.}, {1, 0, 1.}});
    std::vector<double> x{1., -1., 0.5};
    std::vector<double> b;
    A.mult(x, b);
    const std::vector<double> x0 = x;
    const auto res = cgls::cg(A, b, x);
    CHECK(res.converged());
    CHECK(res.iterations == 0);
    CHECK(x == x0);
}

TEST_CASE("An empty initial guess starts from zero", "[cg]") {
    const CRSMatrix A = laplacian_1d(20);
    const std::vector<double> b(20, 1.);
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x);
    CHECK(res.converged());
    CHECK(x.size() == 20);
}

TEST_CASE("Iteration cap is honoured and reported", "[cg]") {
    const CRSMatrix A = laplacian_1d(200);
    const std::vector<double> b(200, 1.);
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, {.tol = 1e-12, .max_iter = 3});
    CHECK(res.status == CGStatus::max_iterations);
    CHECK_FALSE(res.converged());
    CHECK(res.iterations == 3);
    CHECK(res.residual > 1e-12);
    CHECK_THAT(res.residual, WithinAbs(rel_residual(A, b, x), 1e-14));
}

TEST_CASE("Tolerance below the attainable accuracy is reported as stagnation", "[cg]") {
    // The 1D Laplacian with n = 1000 has a condition number ~4e5: the true residual stalls around 3e-12,
    // while the recursively updated one keeps decreasing and eventually passes tol.
    const int n = 1000;
    const CRSMatrix A = laplacian_1d(n);
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i)
        b[i] = std::sin(0.37 * i * i + 1.);
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, {.tol = 1e-14});
    CHECK(res.status == CGStatus::stagnated);
    CHECK_FALSE(res.converged());
    CHECK(res.iterations < 2 * n); // stopped on the recursive residual, not on max_iter
    CHECK(res.residual > 1e-14);
    CHECK(res.residual < 1e-9);    // still an accurate solution
    CHECK_THAT(res.residual, WithinAbs(rel_residual(A, b, x), 1e-15));
}

TEST_CASE("Indefinite matrix is reported as a breakdown", "[cg]") {
    // [1 2; 2 1] has eigenvalues 3 and -1; with b = (1, -1), p^T A p = -2 at the first step.
    const CRSMatrix A(2, 2, {{0, 0, 1.}, {0, 1, 2.}, {1, 0, 2.}, {1, 1, 1.}});
    std::vector<double> x;
    const auto res = cgls::cg(A, {1., -1.}, x);
    CHECK(res.status == CGStatus::breakdown);
    CHECK(res.iterations == 0);
    CHECK(std::isfinite(res.residual));
    CHECK(std::isfinite(x[0]));
    CHECK(std::isfinite(x[1]));
}

TEST_CASE("Non-positive or missing diagonal is reported as a breakdown", "[cg]") {
    const CRSMatrix missing(2, 2, {{0, 0, 1.}, {0, 1, 0.5}, {1, 0, 0.5}});
    const CRSMatrix negative(2, 2, {{0, 0, 1.}, {1, 1, -1.}});
    std::vector<double> x;
    CHECK(cgls::cg(missing, {1., 1.}, x).status == CGStatus::breakdown);
    x.clear();
    const auto res = cgls::cg(negative, {1., 1.}, x);
    CHECK(res.status == CGStatus::breakdown);
    CHECK(res.residual == 1.); // x stayed at zero
}

TEST_CASE("Empty system is trivially solved", "[cg]") {
    const CRSMatrix A;
    std::vector<double> x;
    const auto res = cgls::cg(A, {}, x);
    CHECK(res.converged());
    CHECK(x.empty());
}

// ---------------------------------------------------------------- user-defined preconditioners

struct Identity { // M = I: plain, unpreconditioned CG
    void apply(const std::vector<double> &r, std::vector<double> &z) const { z = r; }
};

struct Negated { // M = -I: negative definite
    void apply(const std::vector<double> &r, std::vector<double> &z) const {
        for (std::size_t i = 0; i < r.size(); ++i)
            z[i] = -r[i];
    }
};

struct ExactLaplacian1D { // M = tridiag(-1, 2, -1) itself, solved exactly by the Thomas algorithm
    void apply(const std::vector<double> &r, std::vector<double> &z) const {
        const std::size_t n = r.size();
        std::vector<double> c(n); // modified super-diagonal
        double d = 2.;
        c[0] = -1. / d;
        z[0] = r[0] / d;
        for (std::size_t i = 1; i < n; ++i) {
            d = 2. + c[i - 1];
            c[i] = -1. / d;
            z[i] = (r[i] + z[i - 1]) / d;
        }
        for (std::size_t i = n - 1; i-- > 0;)
            z[i] -= c[i] * z[i + 1];
    }
};

struct NoApply {};

static_assert(cgls::Preconditioner<cgls::Jacobi>);
static_assert(cgls::Preconditioner<Identity>);
static_assert(!cgls::Preconditioner<NoApply>);

TEST_CASE("Default preconditioner is Jacobi", "[cg][precond]") {
    const CRSMatrix A = laplacian_1d(300);
    std::vector<double> b(300);
    for (int i = 0; i < 300; ++i)
        b[i] = std::cos(0.05 * i);
    std::vector<double> x1, x2;
    const auto r1 = cgls::cg(A, b, x1);
    const auto r2 = cgls::cg(A, b, x2, cgls::Jacobi(A));
    CHECK(r1.converged());
    CHECK(r1.iterations == r2.iterations);
    // not bitwise: with dynamic scheduling, the parallel reductions add their partial sums in a different order on each run
    for (int i = 0; i < 300; ++i)
        CHECK_THAT(x1[i], WithinAbs(x2[i], 1e-9));
}

TEST_CASE("Identity preconditioner gives plain CG", "[cg][precond]") {
    // On a diagonal matrix with 4 distinct eigenvalues plain CG needs 4 iterations, Jacobi only 1.
    const CRSMatrix A(4, 4, {{0, 0, 1.}, {1, 1, 2.}, {2, 2, 3.}, {3, 3, 4.}});
    const std::vector<double> b{1., 1., 1., 1.};
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, Identity{}, {.tol = 1e-12});
    CHECK(res.converged());
    CHECK(res.iterations == 4);
    for (int i = 0; i < 4; ++i)
        CHECK_THAT(x[i], WithinAbs(1. / (i + 1), 1e-12));
}

TEST_CASE("Exact preconditioner converges in one iteration", "[cg][precond]") {
    const int n = 500;
    const CRSMatrix A = laplacian_1d(n);
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i)
        b[i] = std::sin(0.37 * i * i + 1.);
    std::vector<double> x;
    const auto res = cgls::cg(A, b, x, ExactLaplacian1D{}, {.tol = 1e-10});
    CHECK(res.converged());
    CHECK(res.iterations == 1);
    CHECK(rel_residual(A, b, x) <= 1e-10);
}

TEST_CASE("Non positive definite preconditioner is reported as a breakdown", "[cg][precond]") {
    const CRSMatrix A = laplacian_1d(10);
    std::vector<double> x;
    const auto res = cgls::cg(A, std::vector<double>(10, 1.), x, Negated{});
    CHECK(res.status == CGStatus::breakdown);
    CHECK(res.iterations == 0);
    CHECK(res.residual == 1.); // x stayed at zero
}
