#include "cgls/least_squares.h"
#include "helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <random>
#include <vector>

using namespace cgls;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

// ||A^T (b - A x)|| / ||A^T b||, computed independently of the solver.
static double normal_residual(const CRSMatrix &A, const std::vector<double> &b, const std::vector<double> &x) {
    std::vector<double> r, Atr, Atb;
    A.mult(x, r);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = b[i] - r[i];
    mult_transpose(A, r, Atr);
    mult_transpose(A, b, Atb);
    return norm(Atr) / norm(Atb);
}

TEST_CASE("mult_transpose matches the product with the transpose", "[least_squares]") {
    const int nrows = 3000, ncols = 2000;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    for (int i = 0; i < nrows; ++i)
        for (int k = 0; k < 5; ++k) T.push_back({i, pick_col(rng), pick_val(rng)});
    const CRSMatrix A(nrows, ncols, T);
    std::vector<double> x(nrows);
    for (double &xi : x) xi = pick_val(rng);

    std::vector<double> y{1., 2., 3.}; // wrong size and stale content
    mult_transpose(A, x, y);
    std::vector<double> expected;
    A.transpose().mult(x, expected);
    std::vector<double> magnitude(ncols, 0.); // tolerance scale, as in the mult test
    for (int i = 0; i < nrows; ++i)
        for (const auto [j, a] : A.row(i)) magnitude[j] += std::abs(a * x[i]);
    REQUIRE(y.size() == expected.size());
    for (int j = 0; j < ncols; ++j) {
        INFO("column " << j);
        CHECK_THAT(y[j], WithinAbs(expected[j], 1e-14 * magnitude[j]));
    }
}

TEST_CASE("gram matches a dense A^T A", "[least_squares]") {
    const int nrows = 40, ncols = 12;
    std::mt19937 rng(3);
    std::uniform_int_distribution<int> pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    std::vector<std::vector<double>> dense(nrows, std::vector<double>(ncols, 0.));
    for (int i = 0; i < nrows; ++i)
        for (int k = 0; k < 3; ++k) {
            const Triplet t{i, pick_col(rng), pick_val(rng)};
            T.push_back(t);
            dense[t.row][t.col] += t.val;
        }
    const CRSMatrix N = gram(CRSMatrix(nrows, ncols, T));
    REQUIRE(N.nrows == ncols);
    REQUIRE(N.ncols == ncols);
    for (int j = 0; j < ncols; ++j)
        for (int k = 0; k < ncols; ++k) {
            double expected = 0.;
            for (int i = 0; i < nrows; ++i) expected += dense[i][j] * dense[i][k];
            INFO("entry (" << j << ", " << k << ")");
            CHECK_THAT(N(j, k), WithinAbs(expected, 1e-12));
            CHECK((N.find(j, k) >= 0) == (N.find(k, j) >= 0)); // symmetric pattern
        }
}

TEST_CASE("gram matches the sum of row outer products on a large matrix", "[least_squares]") {
    // Large enough to run multithreaded. Every fourth row is empty, and so are columns 1000..1099 and the last one.
    // Integer values keep every sum exact whatever the order it is added in, so the values must match bitwise.
    const int nrows = 8000, ncols = 2500;
    std::mt19937 rng(9);
    std::uniform_int_distribution<int> pick_col(0, ncols - 2);
    std::uniform_int_distribution<int> pick_val(-3, 3);
    std::vector<Triplet> T;
    for (int i = 0; i < nrows; ++i) {
        if (i % 4 == 0) continue;
        for (int k = 0; k < 6;) {
            const int j = pick_col(rng);
            if (j >= 1000 && j < 1100) continue;
            T.push_back({i, j, static_cast<double>(pick_val(rng))});
            ++k;
        }
    }
    const CRSMatrix A(nrows, ncols, T);

    // Reference: A^T A as the sum over the rows a_i of the outer products a_i^T a_i, assembled from triplets.
    std::vector<Triplet> outer;
    for (int i = 0; i < nrows; ++i)
        for (const auto [j, a] : A.row(i))
            for (const auto [k, c] : A.row(i)) outer.push_back({j, k, a * c});
    const CRSMatrix expected(ncols, ncols, outer);

    const CRSMatrix N = gram(A);
    CHECK(N.nrows == ncols);
    CHECK(N.ncols == ncols);
    CHECK(N.offset == expected.offset);
    CHECK(N.col == expected.col);
    CHECK(N.val == expected.val);
    CHECK(N.row(1050).empty()); // an empty column of A gives an empty row of A^T A
    CHECK(N.row(ncols - 1).empty());
}

TEST_CASE("gram gives an exactly symmetric matrix", "[least_squares]") {
    // (j, k) and (k, j) add the same products a_ij a_ik in the same order of i: they are bitwise equal,
    // which cg relies on (it asserts the symmetry of its matrix)
    const int nrows = 3000, ncols = 800;
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    for (int i = 0; i < nrows; ++i)
        for (int k = 0; k < 5; ++k) T.push_back({i, pick_col(rng), pick_val(rng)});
    CHECK(gram(CRSMatrix(nrows, ncols, T)).is_symmetric());
}

TEST_CASE("Line fit matches the closed-form regression", "[least_squares]") {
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

TEST_CASE("Consistent overdetermined system recovers the exact solution", "[least_squares]") {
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

TEST_CASE("Large inconsistent system satisfies the normal equations (multithreaded)", "[least_squares]") {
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

TEST_CASE("An unused unknown is reported as a breakdown", "[least_squares]") {
    // Column 1 has no entry: A^T A has a zero diagonal entry and the least-squares solution is not unique.
    const CRSMatrix A(3, 2, {{0, 0, 1.}, {1, 0, 2.}, {2, 0, 3.}});
    std::vector<double> x;
    const auto res = cgls::least_squares(A, {1., 1., 1.}, x);
    CHECK(res.status == CGStatus::breakdown);
}

