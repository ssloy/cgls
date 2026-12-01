#include "cgls_matrix.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <iterator>
#include <random>
#include <ranges>
#include <utility>
#include <vector>

using cgls::CRSMatrix;
using cgls::Triplet;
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
    CHECK((A * std::vector<double>{}).empty());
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
    CHECK(A * std::vector<double>{1., 2., 3.} == std::vector<double>{7., 6.});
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
    const std::vector<double> y = A * x;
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

