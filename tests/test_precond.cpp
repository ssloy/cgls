#include "cgls/cg.h"
#include "cgls/precond.h"
#include "helpers.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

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

TEST_CASE("IC0 failures on matrices that are not SPD are reported by cg", "[precond][ic0]") {
    // missing diagonal entry: pivot <= 0 with a_ii = 0, a breakdown (A is not SPD)
    const CRSMatrix missing(2, 2, {{0, 1, 1.}, {1, 0, 1.}, {1, 1, 1.}});
    const IC0 Mm(missing);
    CHECK(std::isnan(Mm.L(0, 0)));
    std::vector<double> x;
    CHECK(cg(missing, {1., 1.}, x, Mm).status == CGStatus::breakdown);

    // negative diagonal entry: a breakdown too
    const CRSMatrix negative(2, 2, {{0, 0, -1.}, {1, 1, 1.}});
    CHECK(std::isnan(IC0(negative).L(1, 1)));

    // an inf off the diagonal: A is at fault, a breakdown without any shift tried
    const double inf = std::numeric_limits<double>::infinity();
    const CRSMatrix infinite(2, 2, {{0, 0, 2.}, {0, 1, inf}, {1, 0, inf}, {1, 1, 2.}});
    const IC0 Minf(infinite);
    CHECK(std::isnan(Minf.L(1, 1)));
    CHECK(Minf.shift == std::vector<double>{0.});

    // indefinite A with a positive diagonal: the pivot (1 + alpha) - 4 / (1 + alpha) is positive once alpha > 1.
    // The doubling would jump from 0.512 to 1.024, past alpha_max = 1.01 * 2 - 1 = 1.02 (rho = 2), so the shift is capped
    // there, and the factor of the shifted matrix exists: M is SPD,
    // and cg detects the indefinite A itself, through p^T A p < 0. Not with b = (1, 1): it is an eigenvector of A
    // (eigenvalue 3), and so of M, so cg converges without ever meeting the eigenvalue -1.
    const CRSMatrix indefinite(2, 2, {{0, 0, 1.}, {0, 1, 2.}, {1, 0, 2.}, {1, 1, 1.}});
    const IC0 Mi(indefinite);
    CHECK(Mi.shift == std::vector<double>{1.01 * 2. - 1});
    CHECK(Mi.L(1, 1) > 0.);
    x.clear();
    CHECK(cg(indefinite, {1., 0.}, x, Mi).status == CGStatus::breakdown);
}

TEST_CASE("IC0 of an empty matrix", "[precond][ic0]") {
    const CRSMatrix A(0, 0, {});
    const IC0 M(A);
    CHECK(M.L.nnz() == 0);
    std::vector<double> z;
    M.apply({}, z);
    CHECK(z.empty());
}

// ---- IC0 with blocks

// the rows of block b of an IC0 as their own matrix: the diagonal block A_bb
static CRSMatrix diagonal_block(const CRSMatrix &A, int first, int last) {
    std::vector<Triplet> T;
    for (int i = first; i < last; ++i)
        for (const auto [j, a] : A.row(i))
            if (first <= j && j < last) T.push_back({i - first, j - first, a});
    return CRSMatrix(last - first, last - first, T);
}

TEST_CASE("IC0 blocks cover the rows and no entry of L crosses a block", "[precond][ic0][blocks]") {
    const CRSMatrix A = laplacian_2d(20);
    const IC0 M(A, 4);
    REQUIRE(M.nblocks() == 4);
    REQUIRE(M.block_start.front() == 0);
    REQUIRE(M.block_start.back() == A.nrows);
    CHECK(std::ranges::is_sorted(M.block_start));
    for (int b = 0; b < M.nblocks(); ++b) {
        CHECK(M.block_start[b] < M.block_start[b + 1]); // 400 rows, 4 blocks: none is empty here
        for (int i = M.block_start[b]; i < M.block_start[b + 1]; ++i)
            for (const auto [j, l] : M.L.row(i)) {
                CHECK(j >= M.block_start[b]);
                CHECK(j <= i);
            }
    }
}

TEST_CASE("Each block of a block IC0 is the IC0 of the diagonal block of A", "[precond][ic0][blocks]") {
    const CRSMatrix A = laplacian_2d(20);
    const IC0 M(A, 3);
    for (int b = 0; b < M.nblocks(); ++b) {
        const int first = M.block_start[b], last = M.block_start[b + 1];
        const IC0 Mb(diagonal_block(A, first, last));
        bool same = true;
        for (int i = first; i < last; ++i) {
            std::vector<CRSMatrix::Entry> big, small;
            for (const auto [j, l] : M.L.row(i)) big.push_back({j - first, l});
            for (const auto [j, l] : Mb.L.row(i - first)) small.push_back({j, l});
            same = same && big == small; // bitwise: same arithmetic in the same order
        }
        CHECK(same);
    }
}

TEST_CASE("Block IC0 apply solves the block diagonal system L L^T z = r", "[precond][ic0][blocks]") {
    const CRSMatrix A = laplacian_2d(30);
    const IC0 M(A, 5);
    const int n = A.nrows;
    std::mt19937 rng(5);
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

TEST_CASE("Block IC0 needs more iterations than IC0 but fewer than Jacobi", "[precond][ic0][blocks]") {
    const CRSMatrix A = laplacian_2d(60); // numbered row by row: blocks are horizontal slabs of the grid
    const std::vector<double> b(A.nrows, 1.);
    std::vector<double> xj, x1, x8;
    const CGResult rj = cg(A, b, xj, Jacobi(A));
    const CGResult r1 = cg(A, b, x1, IC0(A));
    const CGResult r8 = cg(A, b, x8, IC0(A, 8));
    REQUIRE(rj.converged());
    REQUIRE(r1.converged());
    REQUIRE(r8.converged());
    CHECK(r1.iterations <= r8.iterations);
    CHECK(r8.iterations < rj.iterations);
}

TEST_CASE("Block IC0 with more blocks than rows", "[precond][ic0][blocks]") {
    const CRSMatrix A = laplacian_1d(5);
    const IC0 M(A, 8); // some blocks are empty
    REQUIRE(M.nblocks() == 8);
    CHECK(M.block_start.back() == 5);
    std::vector<double> x;
    CHECK(cg(A, std::vector<double>(5, 1.), x, M).converged());
}

TEST_CASE("A breakdown in one block poisons the whole factor", "[precond][ic0][blocks]") {
    // two decoupled 2x2 blocks: the first is SPD, the second has a zero diagonal entry (not SPD: a breakdown)
    const CRSMatrix A(4, 4, {{0, 0, 2.}, {0, 1, 1.}, {1, 0, 1.}, {1, 1, 2.},
                             {2, 2, 1.}, {2, 3, 2.}, {3, 2, 2.}, {3, 3, 0.}});
    const IC0 M(A, 2);
    REQUIRE(M.block_start == std::vector<int>{0, 2, 4});
    CHECK(std::ranges::all_of(M.L.val, [](double v) { return std::isnan(v); }));
    std::vector<double> x;
    CHECK(cg(A, {1., 1., 1., 1.}, x, M).status == CGStatus::breakdown);
}

#ifdef _OPENMP
TEST_CASE("Block IC0 does not depend on the number of threads", "[precond][ic0][blocks]") {
    const CRSMatrix A = laplacian_2d(40);
    const int n = A.nrows;
    std::vector<double> r(n);
    for (int i = 0; i < n; ++i) r[i] = std::sin(i + 1.);
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const IC0 M1(A, 6);
    std::vector<double> z1(n);
    M1.apply(r, z1);
    omp_set_num_threads(threads);
    const IC0 Mn(A, 6);
    std::vector<double> zn(n);
    Mn.apply(r, zn);
    CHECK(M1.L.val == Mn.L.val); // bitwise: each block is computed by one thread, in the same order
    CHECK(z1 == zn);
}
#endif

// ---- diagonal shifts on SPD matrices whose plain IC(0) fails

TEST_CASE("A small positive pivot is accepted: IC0 of a nearly singular tridiagonal matrix is exact", "[precond][ic0][pivots]") {
    // 1D Neumann Laplacian plus 1e-8 I: SPD, nearly singular. Its last Cholesky pivot is ~2e-5 of its diagonal entry,
    // and legitimately so: IC(0) is the exact Cholesky factor, so no shift is wanted, and cg converges at once.
    const int n = 2000;
    std::vector<Triplet> T;
    for (int i = 0; i < n; ++i) {
        T.push_back({i, i, (i == 0 || i == n - 1 ? 1. : 2.) + 1e-8});
        if (i > 0) T.push_back({i, i - 1, -1.});
        if (i + 1 < n) T.push_back({i, i + 1, -1.});
    }
    const CRSMatrix A(n, n, T);
    const IC0 M(A);
    CHECK(M.shift == std::vector<double>{0.});
    CHECK(M.L(n - 1, n - 1) * M.L(n - 1, n - 1) < 1e-4 * A(n - 1, n - 1));
    std::vector<double> b(n), x;
    for (int i = 0; i < n; ++i) b[i] = std::sin(i + 1.);
    const CGResult res = cg(A, b, x, M);
    CHECK(res.converged());
    CHECK(res.iterations <= 3);
}

TEST_CASE("The shift is capped at alpha_max, which makes the block diagonally dominant", "[precond][ic0][pivots]") {
    // finite, indefinite, positive diagonal: the pivot (1 + alpha) - 1e14 / (1 + alpha) is positive once alpha > 1e7 - 1.
    // The doubling reaches 1e-3 * 2^33 = 8.6e6 (fails), then would jump to 1.7e7: it is capped at alpha_max = 1.01 * 1e7 - 1.
    const CRSMatrix A(2, 2, {{0, 0, 1.}, {0, 1, 1e7}, {1, 0, 1e7}, {1, 1, 1.}});
    const IC0 M(A);
    CHECK(M.shift == std::vector<double>{1.01 * 1e7 - 1});
    CHECK(std::isfinite(M.L(1, 1)));
    CHECK(M.L(1, 1) > 0.);
    std::vector<double> x;
    CHECK(cg(A, {1., 0.}, x, M).status == CGStatus::breakdown); // M is SPD, A is not: cg finds it out
}

TEST_CASE("IC0 shifts the diagonal of Kershaw's SPD matrix", "[precond][ic0][pivots]") {
    // SPD, but its IC(0) meets a negative pivot (Kershaw 1978)
    const CRSMatrix K(4, 4, {{0, 0, 3.}, {0, 1, -2.}, {0, 3, 2.}, {1, 0, -2.}, {1, 1, 3.}, {1, 2, -2.},
                             {2, 1, -2.}, {2, 2, 3.}, {2, 3, -2.}, {3, 0, 2.}, {3, 2, -2.}, {3, 3, 3.}});
    const IC0 M(K);
    REQUIRE(M.shift.size() == 1);
    CHECK(M.shift[0] > 0.);
    for (int i = 0; i < 4; ++i) {
        CHECK(std::isfinite(M.L(i, i)));
        CHECK(M.L(i, i) > 0.);
    }
    // L L^T is the IC(0) of the shifted matrix: it matches K on its pattern, with the diagonal scaled by 1 + alpha
    const auto LLt = dense_LLt(M.L);
    for (int i = 0; i < 4; ++i)
        for (const auto [j, k] : K.row(i))
            CHECK_THAT(LLt[i][j], WithinAbs(i == j ? k * (1 + M.shift[0]) : k, 1e-12));
    std::vector<double> x;
    CHECK(cg(K, {1., 2., 3., 4.}, x, M).converged());
}

// bilinear (Q1) elements on an m x m grid of unit cells for the diffusion tensor D = R diag(1, eps) R^T (rotated by
// theta): SPD, not an M-matrix. With strong anisotropy not aligned with the grid, IC(0) meets negative pivots.
// mirror = false computes K_ij and K_ji separately: they differ by rounding, A is symmetric only up to rounding.
static CRSMatrix rotated_anisotropic_diffusion(int m, double eps, double theta, bool mirror = true) {
    const double ct = std::cos(theta), st = std::sin(theta);
    const double dxx = ct * ct + eps * st * st, dyy = st * st + eps * ct * ct, dxy = (1 - eps) * ct * st;
    double K[4][4] = {}; // element matrix, by 2 x 2 Gauss quadrature; nodes (0,0) (1,0) (1,1) (0,1)
    const double gp[2] = {0.5 - 0.5 / std::sqrt(3.), 0.5 + 0.5 / std::sqrt(3.)};
    for (double x : gp)
        for (double y : gp) {
            const double gx[4] = {-(1 - y), 1 - y, y, -y}, gy[4] = {-(1 - x), -x, x, 1 - x};
            for (int i = 0; i < 4; ++i)
                for (int j = mirror ? i : 0; j < 4; ++j)
                    K[i][j] += 0.25 * (gx[i] * (dxx * gx[j] + dxy * gy[j]) + gy[i] * (dxy * gx[j] + dyy * gy[j]));
        }
    if (mirror) // K_ji copied from K_ij: A is exactly symmetric
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < i; ++j)
                K[i][j] = K[j][i];
    const int nodes = (m + 1) * (m + 1);
    std::vector<Triplet> T;
    for (int y = 0; y < m; ++y)
        for (int x = 0; x < m; ++x) {
            const int v[4] = {x + (m + 1) * y, x + 1 + (m + 1) * y, x + 1 + (m + 1) * (y + 1), x + (m + 1) * (y + 1)};
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) T.push_back({v[i], v[j], K[i][j]});
        }
    for (int i = 0; i < nodes; ++i) T.push_back({i, i, 1e-6}); // removes the constant null space
    return CRSMatrix(nodes, nodes, T);
}

TEST_CASE("IC0 with a shifted diagonal preconditions a rotated anisotropic diffusion", "[precond][ic0][pivots]") {
    const CRSMatrix A = rotated_anisotropic_diffusion(60, 1e-2, 0.5236); // 30 degrees
    std::vector<double> b(A.nrows); // not constant: the constant vector is (almost) in the null space of A
    for (int i = 0; i < A.nrows; ++i) b[i] = std::sin(i + 1.);
    const IC0 M(A);
    CHECK(M.shift[0] > 0.); // plain IC(0) would break down here
    std::vector<double> xj, xi, xb;
    const CGResult rj = cg(A, b, xj, Jacobi(A));
    const CGResult ri = cg(A, b, xi, M);
    REQUIRE(rj.converged());
    REQUIRE(ri.converged());
    CHECK(5 * ri.iterations < rj.iterations);
    double diff = 0.;
    for (int i = 0; i < A.nrows; ++i) diff = std::max(diff, std::abs(xi[i] - xj[i]));
    CHECK(diff < 1e-6 * norm(xj));

    const IC0 Mb(A, 4); // with blocks too
    const CGResult rb = cg(A, b, xb, Mb);
    CHECK(rb.converged());
    CHECK(rb.iterations < rj.iterations);
}

// Kershaw's SPD 4x4 matrix, whose plain IC(0) meets a negative pivot, placed at rows and columns first .. first + 3
static void add_kershaw(std::vector<Triplet> &T, int first) {
    const Triplet K[] = {{0, 0, 3.}, {0, 1, -2.}, {0, 3, 2.}, {1, 0, -2.}, {1, 1, 3.}, {1, 2, -2.},
                         {2, 1, -2.}, {2, 2, 3.}, {2, 3, -2.}, {3, 0, 2.}, {3, 2, -2.}, {3, 3, 3.}};
    for (const Triplet &t : K) T.push_back({first + t.row, first + t.col, t.val});
}

TEST_CASE("Only the blocks that need it are shifted, and A at fault is a breakdown", "[precond][ic0][pivots][blocks]") {
    // block 0: Kershaw's matrix (shifted), block 1: a 1D Laplacian (plain IC(0) works), decoupled
    std::vector<Triplet> T;
    add_kershaw(T, 0);
    for (int i = 4; i < 8; ++i) {
        T.push_back({i, i, 2.});
        if (i > 4) T.push_back({i, i - 1, -1.});
        if (i < 7) T.push_back({i, i + 1, -1.});
    }
    const IC0 M(CRSMatrix(8, 8, T), 2);
    REQUIRE(M.block_start == std::vector<int>{0, 4, 8});
    CHECK(M.shift[0] > 0.);
    CHECK(M.shift[1] == 0.);

    // one block: Kershaw's rows, then a row coupled to them but without a diagonal entry: A is at fault, no shift helps
    T.clear();
    add_kershaw(T, 0);
    T.push_back({4, 0, 1.});
    T.push_back({0, 4, 1.});
    const IC0 Mb(CRSMatrix(5, 5, T));
    CHECK(std::isnan(Mb.L(0, 0)));
}

TEST_CASE("A matrix symmetric only up to rounding is accepted by cg and IC0", "[precond][ic0][symmetric]") {
    // the element matrix computed both ways: K_ij and K_ji differ in the last bits
    const CRSMatrix A = rotated_anisotropic_diffusion(30, 1e-2, 0.5236, false);
    REQUIRE_FALSE(A.is_symmetric());
    REQUIRE(A.is_symmetric(1e-12)); // what cg and IC0 assert: they must not abort here in debug builds
    std::vector<double> b(A.nrows);
    for (int i = 0; i < A.nrows; ++i) b[i] = std::sin(i + 1.);
    std::vector<double> x, xm;
    const CGResult res = cg(A, b, x, IC0(A));
    CHECK(res.converged());
    // same solution as with the exactly symmetric (mirrored) matrix
    const CRSMatrix Am = rotated_anisotropic_diffusion(30, 1e-2, 0.5236);
    REQUIRE(cg(Am, b, xm, IC0(Am)).converged());
    double diff = 0.;
    for (int i = 0; i < A.nrows; ++i) diff = std::max(diff, std::abs(x[i] - xm[i]));
    CHECK(diff < 1e-6 * norm(xm));
}
