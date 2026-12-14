#include "cgls/cg.h"
#include "cgls/reorder.h"
#include "cgls/precond.h"
#include "helpers.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

using namespace cgls;

static bool is_permutation_of_0_to_n(const std::vector<int> &p, int n) {
    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    return std::ranges::is_permutation(p, id);
}

static int bandwidth(const CRSMatrix &A) { // max |i - j| over the stored entries
    int b = 0;
    for (int i = 0; i < A.nrows; ++i)
        for (const auto [j, a] : A.row(i)) b = std::max(b, std::abs(i - j));
    return b;
}

// 5-point Laplacian on an nx x ny grid; vertex (x, y) is unknown label[x + nx * y]
static CRSMatrix grid_laplacian(int nx, int ny, const std::vector<int> &label) {
    std::vector<Triplet> T;
    auto id = [&](int x, int y) { return label[x + nx * y]; };
    for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
            T.push_back({id(x, y), id(x, y), 4.});
            if (x > 0) T.push_back({id(x, y), id(x - 1, y), -1.});
            if (x + 1 < nx) T.push_back({id(x, y), id(x + 1, y), -1.});
            if (y > 0) T.push_back({id(x, y), id(x, y - 1), -1.});
            if (y + 1 < ny) T.push_back({id(x, y), id(x, y + 1), -1.});
        }
    return CRSMatrix(nx * ny, nx * ny, T);
}

// B(i, j) == A(perm[i], perm[j]) for every stored entry of B, both store the same number of entries,
// and the rows of B are sorted by column
static bool is_symmetric_permutation(const CRSMatrix &A, const CRSMatrix &B, const std::vector<int> &perm) {
    if (B.nrows != A.nrows || B.ncols != A.ncols || B.nnz() != A.nnz()) return false;
    for (int i = 0; i < B.nrows; ++i) {
        int prev = -1;
        for (const auto [j, b] : B.row(i)) {
            if (j <= prev) return false;
            prev = j;
            const int k = A.find(perm[i], perm[j]);
            if (k < 0 || A.val[k] != b) return false;
        }
    }
    return true;
}

TEST_CASE("rcm_ordering recovers a narrow band from a shuffled grid", "[reorder]") {
    const int nx = 60, ny = 40, n = nx * ny;
    std::vector<int> natural(n);
    std::iota(natural.begin(), natural.end(), 0);
    std::vector<int> shuffled = natural;
    std::shuffle(shuffled.begin(), shuffled.end(), std::mt19937(5));
    const CRSMatrix S = grid_laplacian(nx, ny, shuffled);

    const std::vector<int> perm = rcm_ordering(S);
    REQUIRE(is_permutation_of_0_to_n(perm, n));
    const CRSMatrix B = permute(S, perm);
    CHECK(is_symmetric_permutation(S, B, perm));
    CHECK(bandwidth(S) > 1000);                                          // the shuffle destroyed the band...
    CHECK(bandwidth(B) <= bandwidth(grid_laplacian(nx, ny, natural)));   // ...and RCM is at least as narrow as row by row numbering
}

TEST_CASE("rcm_ordering numbers every vertex of a graph with several components", "[reorder]") {
    // two halves never connected, isolated vertices (every fifth), half of them without even a diagonal entry
    const int n = 3000;
    std::mt19937 rng(7);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    for (int k = 0; k < 4000; ++k) {
        const int i = pick(rng), j = pick(rng);
        if (i % 5 == 0 || j % 5 == 0 || (i < n / 2) != (j < n / 2)) continue;
        const double v = pick_val(rng);
        T.push_back({i, j, v});
        T.push_back({j, i, v});
    }
    for (int i = 0; i < n; i += 10) T.push_back({i, i, 1.});
    const CRSMatrix A(n, n, T);

    const std::vector<int> perm = rcm_ordering(A);
    REQUIRE(is_permutation_of_0_to_n(perm, n));
    CHECK(is_symmetric_permutation(A, permute(A, perm), perm));
}

TEST_CASE("rcm_ordering returns a permutation even for a non-symmetric pattern", "[reorder]") {
    // A(0, 1) without A(1, 0), A(2, 0) without A(0, 2): the searches can reach vertices numbered before
    const CRSMatrix A(3, 3, {{0, 0, 1.}, {1, 1, 1.}, {2, 2, 1.}, {0, 1, 1.}, {2, 0, 1.}});
    CHECK(is_permutation_of_0_to_n(rcm_ordering(A), 3));

    const int n = 2000; // and a large random one
    std::mt19937 rng(11);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::vector<Triplet> T;
    for (int k = 0; k < 5000; ++k) T.push_back({pick(rng), pick(rng), 1.});
    CHECK(is_permutation_of_0_to_n(rcm_ordering(CRSMatrix(n, n, T)), n));
}

TEST_CASE("rcm_ordering of trivial matrices", "[reorder]") {
    CHECK(rcm_ordering(CRSMatrix(0, 0, {})).empty());
    // two triplets summed into one entry: a single-triplet constant makes GCC 14 inline the constructor's sort here
    // and emit a false -Wstringop-overread
    CHECK(rcm_ordering(CRSMatrix(1, 1, {{0, 0, 1.}, {0, 0, 1.}})) == std::vector<int>{0});
    CHECK(is_permutation_of_0_to_n(rcm_ordering(CRSMatrix(4, 4, {})), 4)); // no entries at all
}

TEST_CASE("permute by the identity, and by p then p^-1, gives the matrix back", "[reorder]") {
    const int nx = 7, ny = 5, n = nx * ny;
    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    const CRSMatrix A = grid_laplacian(nx, ny, id);

    const CRSMatrix I = permute(A, id);
    CHECK(I.offset == A.offset);
    CHECK(I.col == A.col);
    CHECK(I.val == A.val);

    std::vector<int> p = id;
    std::shuffle(p.begin(), p.end(), std::mt19937(3));
    std::vector<int> inv(n);
    for (int i = 0; i < n; ++i) inv[p[i]] = i;
    const CRSMatrix P = permute(A, p);
    CHECK(is_symmetric_permutation(A, P, p));
    const CRSMatrix R = permute(P, inv);
    CHECK(R.offset == A.offset);
    CHECK(R.col == A.col);
    CHECK(R.val == A.val);
}

// ---- vectors in another ordering

static std::vector<int> shuffled_identity(int n, unsigned seed) {
    std::vector<int> p(n);
    std::iota(p.begin(), p.end(), 0);
    std::shuffle(p.begin(), p.end(), std::mt19937(seed));
    return p;
}

TEST_CASE("is_valid_permutation", "[reorder][vector]") {
    CHECK(is_valid_permutation({}));
    CHECK(is_valid_permutation({0}));
    CHECK(is_valid_permutation({2, 0, 1}));
    CHECK_FALSE(is_valid_permutation({0, 0, 1})); // repeated
    CHECK_FALSE(is_valid_permutation({0, 3, 1})); // out of range
    CHECK_FALSE(is_valid_permutation({0, -1, 1}));
}

TEST_CASE("unpermute undoes permute, both ways", "[reorder][vector]") {
    const int n = 500;
    const std::vector<int> p = shuffled_identity(n, 7);
    std::vector<double> x(n);
    for (int i = 0; i < n; ++i) x[i] = std::sin(i + 1.);
    CHECK(unpermute(permute(x, p), p) == x);
    CHECK(permute(unpermute(x, p), p) == x);
    for (int i = 0; i < n; ++i) CHECK(permute(x, p)[i] == x[p[i]]); // the convention: perm[new] = old

    std::vector<int> id(n);
    std::iota(id.begin(), id.end(), 0);
    CHECK(permute(x, id) == x);
    CHECK(permute(std::vector<double>{}, {}).empty());
}

TEST_CASE("Permuted vectors follow the permuted matrix: P A P^T (P x) = P (A x)", "[reorder][vector]") {
    const int nx = 30, ny = 20, n = nx * ny;
    const CRSMatrix A = grid_laplacian(nx, ny, shuffled_identity(n, 3));
    const std::vector<int> p = shuffled_identity(n, 4);
    std::vector<double> x(n), Ax, BPx;
    for (int i = 0; i < n; ++i) x[i] = std::cos(0.3 * i);
    A.mult(x, Ax);
    permute(A, p).mult(permute(x, p), BPx);
    const std::vector<double> PAx = permute(Ax, p);
    double diff = 0.;
    for (int i = 0; i < n; ++i) diff = std::max(diff, std::abs(BPx[i] - PAx[i]));
    CHECK(diff < 1e-12); // same products, summed in another order
}

TEST_CASE("cg_ic0 in the RCM ordering solves the original system, initial guess included", "[reorder][vector]") {
    const int nx = 40, ny = 30, n = nx * ny;
    const CRSMatrix A = grid_laplacian(nx, ny, shuffled_identity(n, 5)); // a badly numbered mesh
    std::vector<double> b(n);
    for (int i = 0; i < n; ++i) b[i] = 1. + 0.5 * std::sin(0.1 * i);
    const IC0Options opt{.blocks = 4, .reorder = true}; // spelled out: the test does not depend on the defaults

    std::vector<double> x; // cg_ic0 permutes A, b and x into the RCM ordering, solves there, and permutes x back
    REQUIRE(cg_ic0(A, b, x, opt).converged());

    std::vector<double> Ax; // the residual of the original system
    A.mult(x, Ax);
    double r2 = 0.;
    for (int i = 0; i < n; ++i) r2 += (b[i] - Ax[i]) * (b[i] - Ax[i]);
    CHECK(std::sqrt(r2) <= 1e-9 * norm(b));

    std::vector<double> x_direct; // same solution as solving A x = b directly
    REQUIRE(cg_jacobi(A, b, x_direct).converged());
    double diff = 0.;
    for (int i = 0; i < n; ++i) diff = std::max(diff, std::abs(x[i] - x_direct[i]));
    CHECK(diff < 1e-8 * norm(x_direct));

    // the initial guess goes through the permutation too: started from the exact solution, there is nothing left to do
    std::vector<double> x_exact(n), b_exact;
    for (int i = 0; i < n; ++i) x_exact[i] = std::cos(0.2 * i);
    A.mult(x_exact, b_exact);
    x = x_exact;
    CHECK(cg_ic0(A, b_exact, x, opt).iterations == 0);
    CHECK(x == x_exact);
}
