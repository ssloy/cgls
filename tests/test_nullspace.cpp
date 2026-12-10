#include "cgls/nullspace.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

using namespace cgls;
using namespace cgls::variables;
using Status = NullSpaceBuilder::Status;

// c + sum_k a_k x[v_k]
static double value(const LinExpr &c, const std::vector<double> &x) {
    double s = c.constant;
    for (const auto [v, a] : c.terms)
        s += a * x[v];
    return s;
}

static int count_free(const NullSpaceBuilder &ns) {
    int n = 0;
    for (int i = 0; i < static_cast<int>(ns.H.size()); ++i)
        n += !ns.leading[i];
    return n;
}

TEST_CASE("The pivot is the variable of lowest priority", "[nullspace]") {
    NullSpaceBuilder ns(3);
    ns.priority = {2, 0, 1};
    REQUIRE(ns.add_constraint(X(0) + 2 * X(1) - X(2) - 4) == Status::success);
    CHECK(!ns.leading[0]);
    CHECK(ns.leading[1]);
    CHECK(!ns.leading[2]);
    CHECK(ns.H[1] == LinExpr({{0, -.5}, {2, .5}}, 2.)); // x1 = 2 - x0 / 2 + x2 / 2
}

TEST_CASE("Pairwise equalities partition the variables, like union-find", "[nullspace]") {
    NullSpaceBuilder ns(7);
    CHECK(ns.add_constraint(X(0) - X(1)) == Status::success);
    CHECK(ns.add_constraint(X(2) - X(3)) == Status::success);
    CHECK(ns.add_constraint(X(1) - X(2)) == Status::success);
    CHECK(ns.add_constraint(X(4) - X(5)) == Status::success);
    CHECK(ns.add_constraint(X(3) - X(0)) == Status::redundant);

    const auto [K, x0] = ns.basis();
    REQUIRE(K.ncols == 3); // the classes {0, 1, 2, 3}, {4, 5} and {6}
    std::vector<int> cls(7);
    for (int i = 0; i < 7; ++i) {
        REQUIRE(K.offset[i + 1] - K.offset[i] == 1); // x_i is equal to one free variable
        CHECK(K.val[K.offset[i]] == 1.);
        CHECK(x0[i] == 0.);
        cls[i] = K.col[K.offset[i]];
    }
    CHECK(cls == std::vector<int>{cls[0], cls[0], cls[0], cls[0], cls[4], cls[4], cls[6]});
    CHECK(cls[0] != cls[4]);
    CHECK(cls[0] != cls[6]);
    CHECK(cls[4] != cls[6]);
}

TEST_CASE("Constants: fixed values and affine constraints", "[nullspace]") {
    NullSpaceBuilder ns(4);
    REQUIRE(ns.add_constraint(X(0) - 1) == Status::success);        // x0 = 1
    REQUIRE(ns.add_constraint(X(0) + X(1) - 3) == Status::success); // hence x1 = 2
    CHECK(ns.H[0] == LinExpr(1.));
    CHECK(ns.H[1] == LinExpr(2.));
    REQUIRE(ns.add_constraint(X(2) + X(3)) == Status::success);

    const auto [K, x0] = ns.basis();
    CHECK(K.ncols == 1);
    CHECK(x0 == std::vector<double>{1., 2., 0., 0.});
}

TEST_CASE("Redundant and impossible constraints change nothing", "[nullspace]") {
    NullSpaceBuilder ns(3);
    REQUIRE(ns.add_constraint(X(0) - X(1) + 1) == Status::success); // x0 = x1 - 1
    REQUIRE(ns.add_constraint(X(1) - X(2) + 1) == Status::success); // x1 = x2 - 1
    CHECK(ns.add_constraint(X(0) - X(2) + 2) == Status::redundant);
    CHECK(ns.add_constraint(2 * X(2) - 2 * X(0) - 4) == Status::redundant);
    CHECK(ns.add_constraint(X(0) - X(2)) == Status::impossible);
    CHECK(count_free(ns) == 1);
}

TEST_CASE("Redundant and impossible constraints are told apart, whatever the units", "[nullspace]") {
    for (const double unit : {1e-12, 1., 1e6}) {
        NullSpaceBuilder ns(1001);
        std::mt19937 gen(3);
        std::uniform_real_distribution<double> step(.5 * unit, unit);
        double sum = 0;
        for (int i = 0; i < 1000; ++i) { // x_{i+1} = x_i + d_i
            const double d = step(gen);
            REQUIRE(ns.add_constraint(X(i + 1) - X(i) - d) == Status::success);
            sum += d;
        }
        CHECK(ns.test(X(1000) - X(0) - sum) == Status::redundant); // implied, up to rounding errors
        CHECK(ns.test(X(1000) - X(0) - sum * (1 + 1e-6)) == Status::impossible);

        NullSpaceBuilder pair(2);
        CHECK(pair.add_constraint(unit * X(0) - unit * X(1)) == Status::success); // x_0 = x_1, written in some unit
    }
}

TEST_CASE("test() returns what add_constraint() would, without adding the constraint", "[nullspace]") {
    NullSpaceBuilder ns(4);
    REQUIRE(ns.add_constraint(X(0) - X(1) + 1) == Status::success); // x0 = x1 - 1
    REQUIRE(ns.add_constraint(X(1) - X(2) + 1) == Status::success); // x1 = x2 - 1
    const std::vector<bool> leading = ns.leading;
    CHECK(ns.test(X(0) - X(2) + 2) == Status::redundant); // x0 = x2 - 2 is implied
    CHECK(ns.test(X(0) - X(2)) == Status::impossible);
    CHECK(ns.test(X(0) - X(3)) == Status::success);
    CHECK(ns.test(LinExpr()) == Status::redundant);    // 0 = 0
    CHECK(ns.test(LinExpr(1.)) == Status::impossible); // 1 = 0
    CHECK(ns.leading == leading);                      // nothing was added

    REQUIRE(ns.add_constraint(X(0) - X(3)) == Status::success);
    CHECK(ns.test(X(0) - X(3)) == Status::redundant); // now it is implied
    CHECK(count_free(ns) == 1);
}

TEST_CASE("test() agrees with add_constraint() on random constraints, and changes no outcome", "[nullspace]") {
    std::mt19937 gen(2);
    const int n = 300;
    std::uniform_int_distribution<int> var(0, n - 1), len(1, 5), coef(-2, 2);

    NullSpaceBuilder ns(n), twin(n); // the same constraints, but only ns tests each one before adding it
    std::vector<std::pair<LinExpr, Status>> added;
    for (int k = 0; k < 250; ++k) {
        std::vector<LinExpr::Term> terms(len(gen));
        for (LinExpr::Term &t : terms)
            t = {var(gen), static_cast<double>(coef(gen))};
        const LinExpr c(terms, coef(gen));
        const Status s = ns.test(c);
        CHECK(ns.add_constraint(c) == s); // in particular, test() did not add a successful c: it would be redundant now
        CHECK(twin.add_constraint(c) == s);
        added.push_back({c, s});
    }
    for (const Status s : {Status::success, Status::redundant, Status::impossible}) // every case occurs
        CHECK(std::ranges::count(added, s, &std::pair<LinExpr, Status>::second) > 0);
    CHECK(ns.leading == twin.leading); // the same pivots

    for (const auto &[c, s] : added) // once added, a constraint is implied, unless it was impossible
        CHECK(ns.test(c) == (s == Status::impossible ? Status::impossible : Status::redundant));
}

TEST_CASE("x = K y + x0 satisfies every constraint, whatever y", "[nullspace]") {
    std::mt19937 gen(1);
    const int n = 300;
    std::uniform_int_distribution<int> var(0, n - 1), len(1, 5), coef(-2, 2);

    NullSpaceBuilder ns(n);
    std::vector<LinExpr> kept; // the constraints that are not impossible
    int nsuccess = 0;
    for (int k = 0; k < 200; ++k) {
        std::vector<LinExpr::Term> terms(len(gen));
        for (LinExpr::Term &t : terms)
            t = {var(gen), static_cast<double>(coef(gen))};
        const LinExpr c(terms, coef(gen));
        const Status s = ns.add_constraint(c);
        nsuccess += s == Status::success;
        if (s != Status::impossible) kept.push_back(c);
    }

    const auto [K, x0] = ns.basis();
    CHECK(K.ncols == n - nsuccess);
    for (const LinExpr &h : ns.H) // every row is rewritten over the free variables
        for (const auto [j, b] : h.terms)
            CHECK(!ns.leading[j]);

    std::uniform_real_distribution<double> uniform(-1., 1.);
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<double> y(K.ncols), x;
        for (double &v : y) v = uniform(gen);
        K.mult(y, x);
        for (int i = 0; i < n; ++i) x[i] += x0[i];

        int violated = 0; // up to rounding, relative to the size of the terms
        for (const LinExpr &c : kept) {
            double scale = std::abs(c.constant);
            for (const auto [v, a] : c.terms) scale += std::abs(a * x[v]);
            violated += !(std::abs(value(c, x)) <= 1e-9 * scale);
        }
        CHECK(violated == 0);
    }
}
