#include "cgls_matrix.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <map>
#include <random>
#include <ranges>
#include <utility>
#include <vector>

using namespace cgls;
using Catch::Matchers::WithinAbs;

static_assert(std::forward_iterator<CRSMatrix::RowIterator>);
static_assert(std::ranges::forward_range<CRSMatrix::Row>);

TEST_CASE("Rows iterate over their entries in column order", "[crs][row]") {
    // [ 1 0 2 ]
    // [ 0 0 0 ]   <- empty row
    // [ 3 4 0 ]
    const CRSMatrix A(3, 3, {{2, 1, 4.}, {0, 2, 2.}, {2, 0, 3.}, {0, 0, 1.}});

    auto entries =  [](const CRSMatrix &A, int i) -> std::vector<CRSMatrix::Entry> {
        const auto row = A.row(i);
        return { row.begin(), row.end() };
    };

    CHECK(entries(A, 0) == std::vector<CRSMatrix::Entry>{{0, 1.}, {2, 2.}});
    CHECK(entries(A, 1).empty());
    CHECK(entries(A, 2) == std::vector<CRSMatrix::Entry>{{0, 3.}, {1, 4.}});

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
        for (const auto [j, a] : A.row(i)) {
            ++count;
            sum += a;
        }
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

TEST_CASE("is_symmetric accepts symmetric matrices", "[crs][symmetric]") {
    CHECK(CRSMatrix(0, 0, {}).is_symmetric());
    CHECK(CRSMatrix(3, 3, {}).is_symmetric());                          // no entries at all
    CHECK(CRSMatrix(2, 2, {{0, 0, 1.}, {1, 1, -2.}}).is_symmetric());   // diagonal
    CHECK(CRSMatrix(3, 3, {{0, 0, 4.}, {0, 2, -1.}, {2, 0, -1.}, {1, 1, 4.}, {2, 2, 4.}}).is_symmetric());

    // large random matrix assembled symmetrically: every value added to (i, j) is also added to (j, i)
    const int n = 2000;
    std::mt19937 rng(29);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::uniform_real_distribution<double> pick_val(-1., 1.);
    std::vector<Triplet> T;
    for (int k = 0; k < 20000; ++k) {
        const int i = pick(rng), j = pick(rng);
        const double v = pick_val(rng);
        T.push_back({i, j, v});
        if (i != j) T.push_back({j, i, v});
    }
    CHECK(CRSMatrix(n, n, T).is_symmetric());
}

TEST_CASE("is_symmetric detects asymmetric values", "[crs][symmetric]") {
    // values differing by one unit in the last place
    CHECK_FALSE(CRSMatrix(2, 2, {{0, 1, 1.}, {1, 0, std::nextafter(1., 2.)}}).is_symmetric());
    // an entry above the diagonal without its mirror (a missing entry is 0), and one below
    CHECK_FALSE(CRSMatrix(3, 3, {{0, 0, 1.}, {0, 2, 1.}}).is_symmetric());
    CHECK_FALSE(CRSMatrix(3, 3, {{0, 0, 1.}, {2, 0, 1.}}).is_symmetric());
    // mirrored positions that do not match: (0, 1) above, (2, 0) below
    CHECK_FALSE(CRSMatrix(3, 3, {{0, 1, 1.}, {2, 0, 1.}}).is_symmetric());
    // an explicit zero on one side only: the patterns differ, but the matrix is symmetric (a missing entry is 0)
    CHECK(CRSMatrix(2, 2, {{0, 1, 0.}}).is_symmetric());
    // rectangular
    CHECK_FALSE(CRSMatrix(2, 3, {}).is_symmetric());
}

TEST_CASE("is_symmetric with a tolerance accepts rounding-level asymmetry only", "[crs][symmetric]") {
    const double ulp = std::nextafter(1., 2.); // 1 + 2.2e-16
    const CRSMatrix R(2, 2, {{0, 0, 1.}, {0, 1, 1.}, {1, 0, ulp}, {1, 1, 1.}});
    CHECK_FALSE(R.is_symmetric());
    CHECK(R.is_symmetric(1e-12));
    CHECK_FALSE(CRSMatrix(2, 2, {{0, 0, 1.}, {0, 1, 1.}, {1, 0, 1.001}, {1, 1, 1.}}).is_symmetric(1e-12)); // a real asymmetry

    // the scale is sqrt(|a_ii a_jj|), not |a_ij|: tiny entries left by cancellation, 100% apart, are still rounding-level
    CHECK(CRSMatrix(2, 2, {{0, 0, 1.}, {0, 1, 1e-20}, {1, 0, 2e-20}, {1, 1, 1.}}).is_symmetric(1e-12));

    // a missing mirror counts as 0: 1e-15 against 0 is rounding-level with a tolerance, an asymmetry without one
    const CRSMatrix upper_only(2, 2, {{0, 0, 1.}, {0, 1, 1e-15}, {1, 1, 1.}});
    CHECK(upper_only.is_symmetric(1e-12));
    CHECK_FALSE(upper_only.is_symmetric());
    CHECK(CRSMatrix(2, 2, {{0, 0, 1.}, {1, 0, 1e-15}, {1, 1, 1.}}).is_symmetric(1e-12));  // lower only
    CHECK_FALSE(CRSMatrix(2, 2, {{0, 0, 1.}, {0, 1, 1e-3}, {1, 1, 1.}}).is_symmetric(1e-12)); // not rounding-level
    // a zero diagonal (not SPD) gives the scale 0: only exact equality passes
    CHECK_FALSE(CRSMatrix(2, 2, {{0, 1, 1.}, {1, 0, ulp}}).is_symmetric(1e-12));
    CHECK(CRSMatrix(2, 2, {{0, 1, 1.}, {1, 0, 1.}}).is_symmetric(1e-12));

    // NaN is never symmetric
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK_FALSE(CRSMatrix(2, 2, {{0, 0, 1.}, {0, 1, nan}, {1, 0, nan}, {1, 1, 1.}}).is_symmetric(1e-12));
}
