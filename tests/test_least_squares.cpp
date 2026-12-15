#include "cgls/least_squares.h"
#include "helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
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


TEST_CASE("LeastSquares: fixed variables and independent terms", "[least_squares]") {
    using namespace cgls::variables;
    LeastSquares ls(3);
    ls.fix(0, 17.);
    ls.add_to_energy(X(1) - 7.);
    ls.add_to_energy(X(2) - 3.);
    CHECK(ls.solve_jacobi().converged());
    CHECK(ls.X[0] == 17.);
    CHECK_THAT(ls.X[1], WithinAbs(7., 1e-9));
    CHECK_THAT(ls.X[2], WithinAbs(3., 1e-9));
}

TEST_CASE("LeastSquares: constraints, then energy terms", "[least_squares]") {
    using namespace cgls::variables;
    LeastSquares ls(4);
    CHECK(ls.add_constraint(X(0) + X(1) + X(2) - X(3) - 1) == NullSpaceBuilder::Status::success);
    CHECK(ls.add_constraint(X(0) - X(1) + X(2) + X(3) - 3) == NullSpaceBuilder::Status::success);
    CHECK(ls.add_constraint(X(0) + X(1) - X(2) + X(3) + 1) == NullSpaceBuilder::Status::success);
    ls.add_to_energy(X(0) + X(1) + X(2) + X(3) - 2);
    ls.add_to_energy(X(0) + 3 * X(1) + X(2) + X(3) - 1);
    ls.add_to_energy(X(0) - X(1) + 3 * X(2) + X(3) - 6);
    ls.add_to_energy(X(0) + X(1) + X(2) + 3 * X(3) - 3);
    ls.add_to_energy(X(0) + X(1) + X(2) - X(3) - 1);
    CHECK(ls.solve_jacobi().converged());
    const std::vector<double> expected{.5, -.5, 1.5, .5};
    for (int i = 0; i < 4; ++i) CHECK_THAT(ls.X[i], WithinAbs(expected[i], 1e-9));
}

TEST_CASE("LeastSquares: A^T A does not grow with the number of terms", "[least_squares]") {
    using namespace cgls::variables;
    std::mt19937 gen(1);
    std::uniform_real_distribution<double> uniform(-1., 1.);
    LeastSquares ls(3);
    for (int k = 0; k < 10000; ++k) { // the points of the quadric z = .3 x^2 - .2 x y + .5 y^2
        const double x = uniform(gen), y = uniform(gen), z = .3 * x * x - .2 * x * y + .5 * y * y;
        ls.add_to_energy(x * x * X(0) + x * y * X(1) + y * y * X(2) - z);
    }
    const auto &AtA = ls.normal_equations().AtA; // with the terms that still wait
    REQUIRE(AtA.size() == 3);
    for (const auto &row : AtA) {
        CHECK(row.size() == 3);
        CHECK(std::ranges::is_sorted(row, {}, &CRSMatrix::Entry::col));
    }
    CHECK(ls.solve_jacobi().converged());
    CHECK_THAT(ls.X[0], WithinAbs(.3, 1e-9));
    CHECK_THAT(ls.X[1], WithinAbs(-.2, 1e-9));
    CHECK_THAT(ls.X[2], WithinAbs(.5, 1e-9));
}

TEST_CASE("LeastSquares: a variable that neither the energy nor the constraints use keeps its value", "[least_squares]") {
    using namespace cgls::variables;
    LeastSquares ls(4);
    ls.X = {0., 0., 5., 0.};
    REQUIRE(ls.add_constraint(X(3) - X(1) - 1) == NullSpaceBuilder::Status::success);
    ls.add_to_energy(X(0) - 1);
    ls.add_to_energy(X(1) - X(0) - 1);
    const auto &AtA = ls.normal_equations().AtA;
    REQUIRE(AtA.size() == 3); // the free variables: x_0, x_2, and whichever of x_1 and x_3 is not leading
    CHECK(std::ranges::count_if(AtA, [](const auto &row) { return row.empty(); }) == 1); // x_2 is in no term
    CHECK(ls.solve_jacobi().converged());
    CHECK_THAT(ls.X[0], WithinAbs(1., 1e-9));
    CHECK_THAT(ls.X[1], WithinAbs(2., 1e-9));
    CHECK(ls.X[2] == 5.);
    CHECK_THAT(ls.X[3], WithinAbs(3., 1e-9));
}

TEST_CASE("LeastSquares: a variable outside the energy keeps its value even when A^T b = 0", "[least_squares]") {
    // cg returns 0 at once when its right-hand side is 0
    using namespace cgls::variables;
    LeastSquares ls(3);
    ls.X = {1., 2., 5.};
    ls.add_to_energy(X(0) - X(1));
    CHECK(ls.solve_jacobi().converged());
    CHECK(ls.X[0] == ls.X[1]);
    CHECK(ls.X[2] == 5.);
}

TEST_CASE("LeastSquares: an energy that does not determine every unknown", "[least_squares]") {
    // The terms x_{i+1} - x_i - 1 determine the differences only: the normal matrix is singular, but the system is consistent,
    // and CG stays in the range of the matrix: no breakdown.
    using namespace cgls::variables;
    const int n = 50;
    LeastSquares ls(n);
    for (int i = 0; i < n; ++i) ls.X[i] = std::sin(i);
    for (int i = 0; i + 1 < n; ++i) ls.add_to_energy(X(i + 1) - X(i) - 1);
    const CGResult res = ls.solve_jacobi();
    CHECK(res.converged());
    for (int i = 0; i + 1 < n; ++i) CHECK_THAT(ls.X[i + 1] - ls.X[i], WithinAbs(1., 1e-8));
}

TEST_CASE("LeastSquares: terms added after a solve count in the next solve", "[least_squares]") {
    // A^T A and A^T b are kept: fitting a line in two batches gives the fit of all the points at once
    using namespace cgls::variables;
    auto term = [](int k) {
        const double t = 0.1 * k;
        return X(0) + t * X(1) - (2. - 0.5 * t + 0.1 * std::sin(7. * k));
    };
    LeastSquares once(2), twice(2);
    for (int k = 0; k < 50; ++k) once.add_to_energy(term(k));
    for (int k = 0; k < 25; ++k) twice.add_to_energy(term(k));
    CHECK(twice.solve_jacobi().converged());
    for (int k = 25; k < 50; ++k) twice.add_to_energy(term(k));
    CHECK(once.solve_jacobi().converged());
    CHECK(twice.solve_jacobi().converged());
    CHECK_THAT(twice.X[0], WithinAbs(once.X[0], 1e-9));
    CHECK_THAT(twice.X[1], WithinAbs(once.X[1], 1e-9));
}

TEST_CASE("LeastSquares: the constraints hold and the energy is minimal", "[least_squares]") {
    // At the minimum, the gradient of the energy is orthogonal to the solutions x = K y + x0 of the constraints:
    // K^T g = 0, where g = sum_k e_k(x) grad e_k. Relative to its value at x0, K^T g is the residual that solve_jacobi() reports.
    std::mt19937 gen(1);
    const int n = 200;
    std::uniform_int_distribution<int> var(0, n - 1), len(1, 4), coef(-2, 2);
    std::uniform_real_distribution<double> uniform(-1., 1.);
    auto random_expr = [&](bool integer) {
        std::vector<LinExpr::Term> terms(len(gen));
        for (LinExpr::Term &t : terms) t = {var(gen), integer ? coef(gen) : uniform(gen)};
        return LinExpr(terms, uniform(gen));
    };
    auto value = [](const LinExpr &e, const std::vector<double> &x) {
        double s = e.constant;
        for (const auto [i, a] : e.terms) s += a * x[i];
        return s;
    };

    LeastSquares ls(n);
    std::vector<LinExpr> constraints, energy; // the constraints that are not impossible, and the energy terms
    for (int k = 0; k < n / 2; ++k) {
        const LinExpr c = random_expr(true);
        if (ls.add_constraint(c) != NullSpaceBuilder::Status::impossible) constraints.push_back(c);
    }
    for (int k = 0; k < 5 * n / 2; ++k) {
        energy.push_back(random_expr(false));
        ls.add_to_energy(energy.back());
    }
    const CGResult res = ls.solve_jacobi();
    CHECK(res.converged());

    for (const LinExpr &c : constraints) {
        double scale = std::abs(c.constant); // rounding is relative to the size of the terms
        for (const auto [i, a] : c.terms) scale += std::abs(a * ls.X[i]);
        CHECK(std::abs(value(c, ls.X)) <= 1e-9 * scale);
    }

    const NullSpaceBuilder::Basis &basis = ls.basis;
    auto projected_gradient = [&](const std::vector<double> &x) {
        std::vector<double> g(n, 0.), Ktg;
        for (const LinExpr &e : energy)
            for (const auto [i, a] : e.terms) g[i] += value(e, x) * a;
        mult_transpose(basis.K, g, Ktg);
        return norm(Ktg);
    };
    CHECK_THAT(projected_gradient(ls.X) / projected_gradient(basis.x0), WithinAbs(res.residual, 1e-12));
}

TEST_CASE("LeastSquares: rows of A^T A built from many terms, in batches, equal the dense A^T A", "[least_squares]") {
    // long rows, each touched by many terms, assembled by gram() in batches: the result must not depend on it
    using namespace cgls::variables;
    std::mt19937 gen(3);
    const int n = 60;
    std::uniform_int_distribution<int> var(0, n - 1), len(1, 6);
    std::uniform_real_distribution<double> uniform(-1., 1.);
    LeastSquares ls(n);
    ls.batch = GENERATE(std::size_t(0), std::size_t(1), std::size_t(100), LeastSquares(0).batch); // a few hundred additions, ..., one
    std::vector<std::vector<double>> dense(n, std::vector<double>(n, 0.));
    for (int t = 0; t < 3000; ++t) {
        std::vector<LinExpr::Term> terms(len(gen));
        for (LinExpr::Term &term : terms) term = {var(gen), uniform(gen)};
        const LinExpr e(terms, uniform(gen)); // repeated variables summed
        for (const auto [i, a] : e.terms)
            for (const auto [j, b] : e.terms) dense[i][j] += a * b;
        ls.add_to_energy(e);
    }
    const auto &AtA = ls.normal_equations().AtA; // no constraint: K is the identity, the columns of A^T A are the variables
    REQUIRE(static_cast<int>(AtA.size()) == n);
    for (int i = 0; i < n; ++i) {
        CHECK(std::ranges::is_sorted(AtA[i], {}, &CRSMatrix::Entry::col));
        CHECK(std::ranges::adjacent_find(AtA[i], {}, &CRSMatrix::Entry::col) == AtA[i].end()); // each column once
        std::vector<double> row(n, 0.);
        for (const auto [j, v] : AtA[i]) row[j] = v;
        for (int j = 0; j < n; ++j) CHECK_THAT(row[j], WithinAbs(dense[i][j], 1e-9));
    }
}
