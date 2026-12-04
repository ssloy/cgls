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

    // Reference: y = A x computed straight from the triplets, in another order than mult() adds them.
    // The rounding error of a sum scales with the sum of the magnitudes of its terms, not with the result:
    // with cancellation, a relative tolerance on the result fails on correct code (e.g. on a CPU that fuses a * b + c).
    std::vector<double> expected(nrows, 0.), magnitude(nrows, 0.);
    for (const Triplet &t : T) {
        expected[t.row] += t.val * x[t.col];
        magnitude[t.row] += std::abs(t.val * x[t.col]);
    }

    const CRSMatrix A(nrows, ncols, T);
    std::vector<double> y;
    A.mult(x, y);
    REQUIRE(y.size() == static_cast<std::size_t>(nrows));
    for (int i = 0; i < nrows; ++i) {
        INFO("row " << i);
        CHECK_THAT(y[i], WithinAbs(expected[i], 1e-14 * magnitude[i])); // exact for the empty rows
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

TEST_CASE("PatternBuilder drops repeats and sorts each row", "[crs][pattern]") {
    cgls::PatternBuilder P(3, 4);
    P.add(0, 3);
    P.add(0, 1);
    P.add(0, 3); // repeat
    P.add(2, 2);
    P.add(2, 0);
    P.add(2, 2); // repeat
    const CRSMatrix A(P);
    CHECK(A.nrows == 3);
    CHECK(A.ncols == 4);
    CHECK(A.offset == std::vector<int>{0, 2, 2, 4}); // row 1 is empty
    CHECK(A.col == std::vector<int>{1, 3, 0, 2});
    CHECK(A.val == std::vector<double>{0., 0., 0., 0.});
}

TEST_CASE("PatternBuilder matches construction from zero triplets", "[crs][pattern]") {
    // A symmetric pattern where every position is added many times, as when each element adds its own pairs.
    // Rows 0, 7, 14, ... are left out entirely, so they stay empty.
    const int n = 3000;
    std::mt19937 rng(31);
    std::uniform_int_distribution<int> pick(0, n - 1), offset(-6, 6);
    cgls::PatternBuilder P(n, n);
    std::vector<Triplet> T;
    for (int e = 0; e < 60000; ++e) {
        const int i = pick(rng), j = std::clamp(i + offset(rng), 0, n - 1);
        if (i % 7 == 0 || j % 7 == 0) continue;
        P.add(i, j);
        P.add(j, i);
        T.push_back({i, j, 0.});
        T.push_back({j, i, 0.});
    }
    const CRSMatrix expected(n, n, T);
    const CRSMatrix A(P);
    REQUIRE(expected.nnz() < static_cast<int>(T.size()) / 2); // repeats were actually exercised
    CHECK(A.nrows == n);
    CHECK(A.ncols == n);
    CHECK(A.offset == expected.offset);
    CHECK(A.col == expected.col);
    CHECK(A.val == expected.val);
    CHECK(A.row(0).empty());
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

TEST_CASE("transpose matches construction from swapped triplets", "[crs]") {
    // Rectangular, with empty rows (every third one) and empty columns (a band in the middle and the last ones).
    const int nrows = 3000, ncols = 2000;
    std::mt19937 rng(23);
    std::uniform_int_distribution<int> pick_row(0, nrows - 1), pick_col(0, ncols - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    while (T.size() < 40000) {
        const int i = pick_row(rng), j = pick_col(rng);
        if (i % 3 == 0 || (j >= 800 && j < 900) || j >= ncols - 50) continue;
        T.push_back({i, j, pick_val(rng)});
    }
    const CRSMatrix A(nrows, ncols, T);

    std::vector<Triplet> swapped; // the stored entries of A, with row and column exchanged
    for (int i = 0; i < nrows; ++i)
        for (const auto [j, a] : A.row(i))
            swapped.push_back({j, i, a});
    const CRSMatrix expected(ncols, nrows, swapped);

    const CRSMatrix At = A.transpose();
    CHECK(At.nrows == expected.nrows);
    CHECK(At.ncols == expected.ncols);
    CHECK(At.offset == expected.offset);
    CHECK(At.col == expected.col);
    CHECK(At.val == expected.val);
    CHECK(At.row(850).empty());       // an empty column of A is an empty row of A^T
    CHECK(At.row(ncols - 1).empty());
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
    std::vector<double> magnitude(ncols, 0.); // tolerance scale, as in the mult test
    for (int i = 0; i < nrows; ++i)
        for (const auto [j, a] : A.row(i)) magnitude[j] += std::abs(a * x[i]);
    REQUIRE(y.size() == expected.size());
    for (int j = 0; j < ncols; ++j) {
        INFO("column " << j);
        CHECK_THAT(y[j], WithinAbs(expected[j], 1e-14 * magnitude[j]));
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

    const CRSMatrix N = A.gram();
    CHECK(N.nrows == ncols);
    CHECK(N.ncols == ncols);
    CHECK(N.offset == expected.offset);
    CHECK(N.col == expected.col);
    CHECK(N.val == expected.val);
    CHECK(N.row(1050).empty()); // an empty column of A gives an empty row of A^T A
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


