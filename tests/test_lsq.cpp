#include "cgls_lsq.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <random>
#include <vector>

using cgls::CGStatus;
using cgls::CRSMatrix;
using cgls::Triplet;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

static double norm(const std::vector<double> &v) {
    double s = 0.;
    for (double a : v) s += a * a;
    return std::sqrt(s);
}

// ||A^T (b - A x)|| / ||A^T b||, computed independently of the solver.
static double normal_residual(const CRSMatrix &A, const std::vector<double> &b, const std::vector<double> &x) {
    std::vector<double> r, Atr, Atb;
    A.mult(x, r);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = b[i] - r[i];
    A.mult_transpose(r, Atr);
    A.mult_transpose(b, Atb);
    return norm(Atr) / norm(Atb);
}

TEST_CASE("Line fit matches the closed-form regression", "[lsq]") {
    // Fit y = c0 + c1 t to noisy points: rows are [1 t_i], the right-hand side is y_i.
    const int m = 50;
    std::vector<Triplet> T;
    std::vector<double> t(m), y(m);
    for (int i = 0; i < m; ++i) {
        t[i] = 0.1 * i;
        y[i] = 2. - 0.5 * t[i] + 0.1 * std::sin(7. * i); // a line plus deterministic "noise"
        T.push_back({i, 0, 1.});
        T.push_back({i, 1, t[i]});
    }
    const CRSMatrix A(m, 2, T);

    double st = 0., sy = 0., stt = 0., sty = 0.;
    for (int i = 0; i < m; ++i) { st += t[i]; sy += y[i]; stt += t[i] * t[i]; sty += t[i] * y[i]; }
    const double c1 = (m * sty - st * sy) / (m * stt - st * st);
    const double c0 = (sy - c1 * st) / m;

    std::vector<double> x;
    const auto res = cgls::least_squares(A, y, x, {.tol = 1e-12});
    CHECK(res.converged());
    CHECK(res.iterations <= 3);
    CHECK_THAT(x[0], WithinRel(c0, 1e-10));
    CHECK_THAT(x[1], WithinRel(c1, 1e-10));
}

TEST_CASE("Consistent overdetermined system recovers the exact solution", "[lsq]") {
    // b = A x_exact, so the least-squares solution is x_exact with a zero residual.
    const int ncols = 300, nrows = 900;
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(0.5, 2.);
    std::vector<Triplet> T;
    for (int j = 0; j < ncols; ++j) T.push_back({j, j, pick_val(rng)}); // full column rank
    for (int i = ncols; i < nrows; ++i)
        for (int k = 0; k < 4; ++k) T.push_back({i, pick_col(rng), pick_val(rng) - 1.25});
    const CRSMatrix A(nrows, ncols, T);
    std::vector<double> x_exact(ncols);
    for (int j = 0; j < ncols; ++j) x_exact[j] = std::cos(0.3 * j);
    std::vector<double> b;
    A.mult(x_exact, b);

    std::vector<double> x;
    const auto res = cgls::least_squares(A, b, x, {.tol = 1e-12});
    CHECK(res.converged());
    for (int j = 0; j < ncols; ++j) CHECK_THAT(x[j], WithinAbs(x_exact[j], 1e-9));
}

TEST_CASE("Large inconsistent system satisfies the normal equations (multithreaded)", "[lsq]") {
    const int ncols = 5000, nrows = 15000;
    std::mt19937 rng(5);
    std::uniform_int_distribution<int> pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    for (int j = 0; j < ncols; ++j) T.push_back({j, j, 1.}); // full column rank
    for (int i = ncols; i < nrows; ++i)
        for (int k = 0; k < 6; ++k) T.push_back({i, pick_col(rng), pick_val(rng)});
    const CRSMatrix A(nrows, ncols, T);
    std::vector<double> b(nrows);
    for (double &bi : b) bi = pick_val(rng); // generic b: no x gives A x = b

    std::vector<double> x;
    const auto res = cgls::least_squares(A, b, x, {.tol = 1e-10});
    CHECK(res.converged());
    CHECK(res.residual <= 1e-10);
    CHECK_THAT(normal_residual(A, b, x), WithinAbs(res.residual, 1e-12));
}

TEST_CASE("An unused unknown is reported as a breakdown", "[lsq]") {
    // Column 1 has no entry: A^T A has a zero diagonal entry and the least-squares solution is not unique.
    const CRSMatrix A(3, 2, {{0, 0, 1.}, {1, 0, 2.}, {2, 0, 3.}});
    std::vector<double> x;
    const auto res = cgls::least_squares(A, {1., 1., 1.}, x);
    CHECK(res.status == CGStatus::breakdown);
}

