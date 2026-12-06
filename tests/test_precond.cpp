#include "cgls_cg.h"
#include "cgls_precond.h"
#include "helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

using namespace cgls;
using Catch::Matchers::WithinAbs;

static_assert(Preconditioner<IC0>);

static CRSMatrix laplacian_1d(int n) { // tridiagonal: 2 on the diagonal, -1 next to it
    std::vector<Triplet> T;
    for (int i = 0; i < n; ++i) {
        T.push_back({i, i, 2.});
        if (i > 0) T.push_back({i, i - 1, -1.});
        if (i + 1 < n) T.push_back({i, i + 1, -1.});
    }
    return CRSMatrix(n, n, T);
}

static CRSMatrix laplacian_2d(int m) { // 5-point stencil on an m x m grid, unknowns numbered row by row
    std::vector<Triplet> T;
    auto id = [m](int x, int y) { return x + m * y; };
    for (int y = 0; y < m; ++y)
        for (int x = 0; x < m; ++x) {
            T.push_back({id(x, y), id(x, y), 4.});
            if (x > 0) T.push_back({id(x, y), id(x - 1, y), -1.});
            if (x + 1 < m) T.push_back({id(x, y), id(x + 1, y), -1.});
            if (y > 0) T.push_back({id(x, y), id(x, y - 1), -1.});
            if (y + 1 < m) T.push_back({id(x, y), id(x, y + 1), -1.});
        }
    return CRSMatrix(m * m, m * m, T);
}

static std::vector<std::vector<double>> dense_LLt(const CRSMatrix &L) { // L L^T as a dense matrix
    const int n = L.nrows;
    std::vector<std::vector<double>> D(n, std::vector<double>(n, 0.)), M(n, std::vector<double>(n, 0.));
    for (int i = 0; i < n; ++i)
        for (const auto [j, l] : L.row(i)) D[i][j] = l;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k <= std::min(i, j); ++k) M[i][j] += D[i][k] * D[j][k];
    return M;
}

TEST_CASE("IC0 has the pattern of the lower triangle of A and a positive diagonal", "[precond][ic0]") {
    const CRSMatrix A = laplacian_2d(8);
    const IC0 M(A);
    REQUIRE(M.L.nrows == A.nrows);
    for (int i = 0; i < A.nrows; ++i) {
        std::vector<int> lower;
        for (const auto [j, a] : A.row(i))
            if (j <= i) lower.push_back(j);
        std::vector<int> cols;
        for (const auto [j, l] : M.L.row(i)) cols.push_back(j);
        CHECK(cols == lower);
        CHECK(M.L(i, i) > 0.);
    }
}

TEST_CASE("IC0 of a tridiagonal matrix is its exact Cholesky factor", "[precond][ic0]") {
    // A tridiagonal matrix has no fill-in: nothing is dropped, so L L^T = A everywhere and CG converges in one iteration.
    const int n = 50;
    const CRSMatrix A = laplacian_1d(n);
    const IC0 M(A);
    const auto LLt = dense_LLt(M.L);
    double max_diff = 0.;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) max_diff = std::max(max_diff, std::abs(LLt[i][j] - A(i, j)));
    CHECK(max_diff < 1e-13);

    const std::vector<double> b(n, 1.);
    std::vector<double> x;
    const CGResult res = cg(A, b, x, M);
    CHECK(res.converged());
    CHECK(res.iterations == 1);
}

TEST_CASE("IC0 matches A on its pattern and drops the fill-in elsewhere", "[precond][ic0]") {
    const int m = 12, n = m * m;
    const CRSMatrix A = laplacian_2d(m);
    const IC0 M(A);
    const auto LLt = dense_LLt(M.L);
    double on_pattern = 0., off_pattern = 0.; // largest |(L L^T)_ij - a_ij| where A stores (i, j), and where it does not
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double &worst = A.find(i, j) >= 0 ? on_pattern : off_pattern;
            worst = std::max(worst, std::abs(LLt[i][j] - A(i, j)));
        }
    CHECK(on_pattern < 1e-13);
    CHECK(off_pattern > 1e-2); // the 2D Laplacian does have fill-in, which IC(0) dropped: M is not A
}

TEST_CASE("IC0 apply solves L L^T z = r", "[precond][ic0]") {
    const CRSMatrix A = laplacian_2d(30);
    const IC0 M(A);
    const int n = A.nrows;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> pick(-1., 1.);
    std::vector<double> r(n), z(n), Ltz, LLtz;
    for (double &v : r) v = pick(rng);
    M.apply(r, z);
    M.L.transpose().mult(z, Ltz);
    M.L.mult(Ltz, LLtz);
    double diff = 0.;
    for (int i = 0; i < n; ++i) diff = std::max(diff, std::abs(LLtz[i] - r[i]));
    CHECK(diff < 1e-12);
}

TEST_CASE("IC0 needs far fewer CG iterations than Jacobi on a 2D Laplacian", "[precond][ic0]") {
    const CRSMatrix A = laplacian_2d(60);
    const std::vector<double> b(A.nrows, 1.);
    std::vector<double> xj, xi;
    const CGResult rj = cg(A, b, xj, Jacobi(A));
    const CGResult ri = cg(A, b, xi, IC0(A));
    REQUIRE(rj.converged());
    REQUIRE(ri.converged());
    CHECK(2 * ri.iterations < rj.iterations);
    double diff = 0.;
    for (int i = 0; i < A.nrows; ++i) diff = std::max(diff, std::abs(xi[i] - xj[i]));
    CHECK(diff < 1e-6 * norm(xj)); // same solution
}

TEST_CASE("IC0 breakdowns are reported by cg", "[precond][ic0]") {
    // missing diagonal entry: zero pivot
    const CRSMatrix missing(2, 2, {{0, 1, 1.}, {1, 0, 1.}, {1, 1, 1.}});
    const IC0 Mm(missing);
    CHECK(std::isnan(Mm.L(0, 0)));
    std::vector<double> x;
    CHECK(cg(missing, {1., 1.}, x, Mm).status == CGStatus::breakdown);

    // negative pivot: a_11 - L_10^2 = 1 - 4 < 0
    const CRSMatrix indefinite(2, 2, {{0, 0, 1.}, {0, 1, 2.}, {1, 0, 2.}, {1, 1, 1.}});
    const IC0 Mi(indefinite);
    CHECK(std::isnan(Mi.L(1, 1)));
    x.clear();
    CHECK(cg(indefinite, {1., 1.}, x, Mi).status == CGStatus::breakdown);
}

TEST_CASE("IC0 of an empty matrix", "[precond][ic0]") {
    const CRSMatrix A(0, 0, {});
    const IC0 M(A);
    CHECK(M.L.nnz() == 0);
    std::vector<double> z;
    M.apply({}, z);
    CHECK(z.empty());
}

