#include "cgls_matrix.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <random>
#include <ranges>
#include <utility>
#include <vector>

using cgls::CRSMatrix;
using cgls::Triplet;
using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

static_assert(std::forward_iterator<CRSMatrix::RowIterator>);
static_assert(std::ranges::forward_range<CRSMatrix::Row>);

// All entries of row i as (col, val) pairs.
static std::vector<std::pair<int, double>> entries(const CRSMatrix &A, int i) {
    std::vector<std::pair<int, double>> out;
    for (const auto [j, a] : A.row(i)) out.emplace_back(j, a);
    return out;
}

TEST_CASE("Rows iterate over their entries in column order", "[crs][row]") {
    // [ 1 0 2 ]
    // [ 0 0 0 ]   <- empty row
    // [ 3 4 0 ]
    const CRSMatrix A(3, 3, {{2, 1, 4.}, {0, 2, 2.}, {2, 0, 3.}, {0, 0, 1.}});
    CHECK(entries(A, 0) == std::vector<std::pair<int, double>>{{0, 1.}, {2, 2.}});
    CHECK(entries(A, 1).empty());
    CHECK(entries(A, 2) == std::vector<std::pair<int, double>>{{0, 3.}, {1, 4.}});

    CHECK(A.row(0).size() == 2);
    CHECK(A.row(1).size() == 0);
    CHECK(A.row(1).empty());
    CHECK_FALSE(A.row(2).empty());
}

TEST_CASE("Rows work with standard range algorithms", "[crs][row]") {
    const CRSMatrix A(1, 5, {{0, 0, -1.}, {0, 1, 2.}, {0, 3, 5.}, {0, 4, -3.}});
    const auto row = A.row(0);
    CHECK(std::ranges::distance(row) == 4);
    CHECK(std::ranges::count_if(row, [](const CRSMatrix::Entry &e) { return e.val > 0.; }) == 2);
    const auto max_entry = std::ranges::max(row, {}, &CRSMatrix::Entry::val);
    CHECK(max_entry.col == 3);
    CHECK(max_entry.val == 5.);
}

TEST_CASE("Iterating all rows visits every stored entry once", "[crs][row]") {
    const CRSMatrix A(4, 4, {{3, 3, 1.}, {0, 1, 1.}, {2, 0, 1.}, {0, 1, 1.}, {2, 2, 1.}});
    int count = 0;
    double sum = 0.;
    for (int i = 0; i < A.nrows; ++i)
        for (const auto [j, a] : A.row(i)) { ++count; sum += a; }
    CHECK(count == A.nnz());
    CHECK(sum == 5.); // the duplicate (0, 1) was summed into one entry worth 2
}

TEST_CASE("Default matrix is empty", "[crs]") {
    const CRSMatrix A;
    CHECK(A.nrows == 0);
    CHECK(A.ncols == 0);
    CHECK(A.nnz() == 0);
    CHECK(A.offset == std::vector<int>{0});
    std::vector<double> y{1.};
    A.mult({}, y);
    CHECK(y.empty());
}

TEST_CASE("Triplets in any order are sorted into rows", "[crs]") {
    // [ 1 0 2 ]
    // [ 0 0 0 ]   <- empty row
    // [ 3 4 0 ]
    const CRSMatrix A(3, 3, {{2, 1, 4.}, {0, 2, 2.}, {2, 0, 3.}, {0, 0, 1.}});
    CHECK(A.nnz() == 4);
    CHECK(A.offset == std::vector<int>{0, 2, 2, 4});
    CHECK(A.col == std::vector<int>{0, 2, 0, 1});
    CHECK(A.val == std::vector<double>{1., 2., 3., 4.});
}

TEST_CASE("Duplicate triplets are summed", "[crs]") {
    const CRSMatrix A(2, 2, {{1, 1, 1.5}, {0, 0, 1.}, {1, 1, 2.5}, {1, 1, -1.}});
    CHECK(A.nnz() == 2);
    CHECK(A(0, 0) == 1.);
    CHECK(A(1, 1) == 3.);
}

TEST_CASE("Explicit zeros stay in the pattern", "[crs]") {
    const CRSMatrix A(2, 2, {{0, 1, 0.}, {1, 0, 2.}, {1, 0, -2.}});
    CHECK(A.nnz() == 2);
    CHECK(A.find(0, 1) >= 0);
    CHECK(A.find(1, 0) >= 0);
    CHECK(A(1, 0) == 0.);
}

TEST_CASE("find and operator() look up entries", "[crs]") {
    const CRSMatrix A(2, 3, {{0, 1, 5.}, {1, 2, 7.}});
    CHECK(A.find(0, 1) == 0);
    CHECK(A.find(1, 2) == 1);
    CHECK(A.find(0, 0) == -1);
    CHECK(A.find(1, 0) == -1);
    CHECK(A(0, 1) == 5.);
    CHECK(A(1, 2) == 7.);
    CHECK(A(0, 2) == 0.);
}

TEST_CASE("Matrix-vector product on a small rectangular matrix", "[crs]") {
    // [ 1 0 2 ]   [1]   [ 7]
    // [ 0 3 0 ] * [2] = [ 6]
    //             [3]
    const CRSMatrix A(2, 3, {{0, 0, 1.}, {0, 2, 2.}, {1, 1, 3.}});
    std::vector<double> y;
    A.mult({1., 2., 3.}, y);
    CHECK(y == std::vector<double>{7., 6.});
}

TEST_CASE("Matrix-vector product matches a dense reference", "[crs]") {
    // Large enough that OpenMP splits the rows across threads.
    const int nrows = 20000, ncols = 15000, per_row = 8;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);

    std::vector<Triplet> T;
    for (int i = 0; i < nrows; ++i)
        if (i % 7 != 3) // leave some rows empty
            for (int k = 0; k < per_row; ++k) T.push_back({i, pick_col(rng), pick_val(rng)});
    std::vector<double> x(ncols);
    for (double &xi : x) xi = pick_val(rng);

    // Reference: y = A x computed straight from the triplets.
    std::vector<double> expected(nrows, 0.);
    for (const Triplet &t : T) expected[t.row] += t.val * x[t.col];

    const CRSMatrix A(nrows, ncols, T);
    std::vector<double> y;
    A.mult(x, y);
    REQUIRE(y.size() == static_cast<std::size_t>(nrows));
    for (int i = 0; i < nrows; ++i) {
        INFO("row " << i);
        if (expected[i] == 0.) CHECK(y[i] == 0.);
        else CHECK_THAT(y[i], WithinRel(expected[i], 1e-12));
    }
}

TEST_CASE("mult reuses the output vector", "[crs]") {
    const CRSMatrix A(2, 2, {{0, 0, 2.}, {1, 1, 3.}});
    std::vector<double> y{99., 99., 99., 99.}; // wrong size and stale content
    A.mult({1., 1.}, y);
    CHECK(y == std::vector<double>{2., 3.});
}


TEST_CASE("add and set_zero refill the values of a fixed pattern", "[crs]") {
    CRSMatrix A(2, 3, {{0, 0, 0.}, {0, 2, 0.}, {1, 1, 0.}}); // pattern only
    A.add(0, 2, 1.5);
    A.add(0, 2, 1.);
    A.add(1, 1, -4.);
    CHECK(A(0, 0) == 0.);
    CHECK(A(0, 2) == 2.5);
    CHECK(A(1, 1) == -4.);

    A.set_zero();
    CHECK(A.nnz() == 3);
    CHECK(A.val == std::vector<double>{0., 0., 0.});
    CHECK(A.find(0, 2) >= 0);
}

TEST_CASE("transpose swaps rows and columns", "[crs]") {
    // [ 1 0 2 ]
    // [ 0 3 0 ]
    const CRSMatrix A(2, 3, {{0, 0, 1.}, {0, 2, 2.}, {1, 1, 3.}});
    const CRSMatrix At = A.transpose();
    CHECK(At.nrows == 3);
    CHECK(At.ncols == 2);
    CHECK(At.nnz() == 3);
    CHECK(At(0, 0) == 1.);
    CHECK(At(2, 0) == 2.);
    CHECK(At(1, 1) == 3.);
    CHECK(At(0, 1) == 0.);

    const CRSMatrix Att = At.transpose();
    CHECK(Att.offset == A.offset);
    CHECK(Att.col == A.col);
    CHECK(Att.val == A.val);
}

TEST_CASE("mult_transpose matches the product with the transpose", "[crs]") {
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
    A.mult_transpose(x, y);
    std::vector<double> expected;
    A.transpose().mult(x, expected);
    REQUIRE(y.size() == expected.size());
    for (int j = 0; j < ncols; ++j) {
        INFO("column " << j);
        if (expected[j] == 0.) CHECK(y[j] == 0.);
        else CHECK_THAT(y[j], WithinRel(expected[j], 1e-12));
    }
}

TEST_CASE("gram matches a dense A^T A", "[crs]") {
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
    const CRSMatrix N = CRSMatrix(nrows, ncols, T).gram();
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

TEST_CASE("gram matches the sum of row outer products on a large matrix", "[crs]") {
    // Large enough to run multithreaded; the last column is left empty.
    const int nrows = 8000, ncols = 2500;
    std::mt19937 rng(9);
    std::uniform_int_distribution<int> pick_col(0, ncols - 2);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    for (int i = 0; i < nrows; ++i)
        for (int k = 0; k < 6; ++k) T.push_back({i, pick_col(rng), pick_val(rng)});
    const CRSMatrix A(nrows, ncols, T);

    // Reference: A^T A as the sum over the rows a_i of the outer products a_i^T a_i, assembled from triplets.
    std::vector<Triplet> outer;
    for (int i = 0; i < nrows; ++i)
        for (const auto [j, a] : A.row(i))
            for (const auto [k, c] : A.row(i)) outer.push_back({j, k, a * c});
    const CRSMatrix expected(ncols, ncols, outer);

    const CRSMatrix N = A.gram();
    CHECK(N.nrows == ncols);
    CHECK(N.ncols == ncols);
    REQUIRE(N.offset == expected.offset);
    REQUIRE(N.col == expected.col);
    double max_diff = 0.;
    for (int k = 0; k < N.nnz(); ++k) max_diff = std::max(max_diff, std::abs(N.val[k] - expected.val[k]));
    CHECK(max_diff <= 1e-12);
    CHECK(N.row(ncols - 1).empty());
}

TEST_CASE("Construction from many shuffled triplets with duplicates", "[crs]") {
    const int nrows = 3000, ncols = 2000;
    std::mt19937 rng(13);
    std::uniform_int_distribution<int> pick_row(0, nrows - 1), pick_col(0, ncols - 1);
    std::vector<Triplet> T;
    for (int k = 0; k < 40000; ++k) {
        // Integer values keep the sums exact whatever the order they are added in.
        T.push_back({pick_row(rng), pick_col(rng), static_cast<double>(k % 7 - 3)});
        if (k % 5 == 0) T.push_back(T.back()); // plenty of duplicates
    }
    std::map<std::pair<int, int>, double> expected;
    for (const Triplet &t : T) expected[{t.row, t.col}] += t.val;

    std::shuffle(T.begin(), T.end(), rng);
    const CRSMatrix A(nrows, ncols, T);
    REQUIRE(A.nnz() == static_cast<int>(expected.size()));
    auto it = expected.begin(); // std::map iterates in (row, col) order, like the CRS storage
    bool same = true;
    for (int i = 0; i < nrows; ++i)
        for (const auto [j, a] : A.row(i)) {
            same = same && it->first == std::pair{i, j} && it->second == a;
            ++it;
        }
    CHECK(same);
}

TEST_CASE("copy_lower_to_upper mirrors the lower triangle", "[crs]") {
    // Pattern of [ x x . x ]
    //            [ x x x . ]
    //            [ . x x . ]
    //            [ x . . x ]
    CRSMatrix A(4, 4, {{0, 0, 0.}, {0, 1, 0.}, {0, 3, 0.}, {1, 0, 0.}, {1, 1, 0.}, {1, 2, 0.},
                       {2, 1, 0.}, {2, 2, 0.}, {3, 0, 0.}, {3, 3, 0.}});
    A.add(0, 0, 1.);
    A.add(1, 0, 2.);
    A.add(1, 1, 3.);
    A.add(2, 1, 4.);
    A.add(2, 2, 5.);
    A.add(3, 0, 6.);
    A.add(3, 3, 7.);
    A.copy_lower_to_upper();
    CHECK(A(0, 1) == 2.);
    CHECK(A(1, 2) == 4.);
    CHECK(A(0, 3) == 6.);
    CHECK(A(1, 0) == 2.); // the lower triangle and the diagonal are untouched
    CHECK(A(2, 2) == 5.);
}

TEST_CASE("copy_lower_to_upper gives a symmetric matrix on a large random pattern", "[crs]") {
    const int n = 5000;
    std::mt19937 rng(17);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> pattern;
    for (int k = 0; k < 30000; ++k) {
        const int i = pick(rng), j = pick(rng);
        pattern.push_back({i, j, 0.});
        pattern.push_back({j, i, 0.});
    }
    CRSMatrix A(n, n, pattern);
    for (int i = 0; i < n; ++i) // random values on the lower triangle, garbage on the upper one
        for (int k = A.offset[i]; k < A.offset[i + 1]; ++k)
            A.val[k] = A.col[k] <= i ? pick_val(rng) : 99.;
    A.copy_lower_to_upper();

    const CRSMatrix At = A.transpose();
    CHECK(At.offset == A.offset);
    CHECK(At.col == A.col);
    CHECK(At.val == A.val);
}
