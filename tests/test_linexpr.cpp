#include "cgls/linexpr.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <random>
#include <vector>

using namespace cgls;
using namespace cgls::linear;
using Catch::Matchers::WithinAbs;
using Term = LinExpr::Term;

// the invariant every LinExpr keeps: sorted by variable, each variable once, no zero coefficient
static bool well_formed(const LinExpr &e) {
    for (std::size_t k = 0; k < e.terms.size(); ++k) {
        if (e.terms[k].coef == 0) return false;
        if (k > 0 && e.terms[k - 1].var >= e.terms[k].var) return false;
    }
    return true;
}

TEST_CASE("Building from unsorted terms sorts them, sums repeated variables and drops zeros", "[linexpr]") {
    const LinExpr e({{6, -.1}, {2, -1.}, {3, 1.}, {2, 1.}, {6, .1}, {0, 0.}}, 7.);
    CHECK(e.constant == 7.);
    CHECK(e.terms == std::vector<Term>{{3, 1.}});
    CHECK(well_formed(e));
}

TEST_CASE("A cancellation up to rounding is dropped, a genuine small coefficient is kept", "[linexpr]") {
    REQUIRE(.1 + .2 - .3 != 0); // the rounding error this test is about
    SECTION("building from terms") {
        CHECK(LinExpr({{2, .1}, {2, .2}, {2, -.3}}).terms.empty());
    }
    SECTION("merging") {
        CHECK((.1 * X(2) + .2 * X(2) - .3 * X(2)).terms.empty());
        CHECK((1e9 * (.1 * X(2) + .2 * X(2)) - 3e8 * X(2)).terms.empty()); // relative: the scale does not matter
    }
    SECTION("small, but not rounding") {
        const LinExpr e({{2, -1.}, {2, 1. + 1e-12}});
        REQUIRE(e.terms.size() == 1);
        CHECK(e.terms[0].var == 2);
        CHECK_THAT(e.terms[0].coef, WithinAbs(1e-12, 1e-16));
        CHECK((1e-20 * X(2)).terms.size() == 1); // a small coefficient alone is not a cancellation
    }
}

TEST_CASE("Arithmetic on expressions", "[linexpr]") {
    SECTION("X and constants") {
        const LinExpr e = 2 * X(0) - X(3) + 1;
        CHECK(e.constant == 1.);
        CHECK(e.terms == std::vector<Term>{{0, 2.}, {3, -1.}});
    }
    SECTION("a variable that cancels disappears") {
        const LinExpr e = X(1) + X(2) - X(1);
        CHECK(e.terms == std::vector<Term>{{2, 1.}});
    }
    SECTION("unary minus, scaling, and scaling by zero") {
        const LinExpr e = X(4) - 3;
        CHECK(-e == LinExpr({{4, -1.}}, 3.));
        CHECK(e * 2 == 2 * e);
        CHECK((e * 2).terms == std::vector<Term>{{4, 2.}});
        CHECK(e * 0 == LinExpr());
    }
    SECTION("compound assignments") {
        LinExpr e = X(0);
        e += X(2) * 3;
        e -= 5;
        e *= -1;
        CHECK(e == LinExpr({{0, -1.}, {2, -3.}}, 5.));
    }
    SECTION("a product that underflows to zero is dropped") {
        const LinExpr e = X(0) * 1e-200 * 1e-200;
        CHECK(e.terms.empty());
    }
}

TEST_CASE("eval computes c + sum a_k x[v_k]", "[linexpr]") {
    const std::vector<double> x = {1., 2., 3., 4.};
    CHECK(LinExpr(5.).eval(x) == 5.);
    CHECK((2 * X(0) - X(3) + 1).eval(x) == 2. - 4. + 1.);
}

TEST_CASE("Merging matches building from the concatenated terms", "[linexpr]") {
    std::mt19937 gen(1);
    std::uniform_int_distribution<int> var(0, 30), len(0, 20);
    std::uniform_real_distribution<double> coef(-1., 1.);
    auto random_terms = [&] {
        std::vector<Term> t(len(gen));
        for (Term &x : t) x = {var(gen), coef(gen)};
        return t;
    };
    for (int trial = 0; trial < 200; ++trial) {
        const std::vector<Term> ta = random_terms(), tb = random_terms();
        const LinExpr a(ta, coef(gen)), b(tb, coef(gen));
        const double s = coef(gen);

        std::vector<Term> all = ta;
        for (const auto [v, c] : tb) all.push_back({v, s * c});
        const LinExpr expected(all, a.constant + s * b.constant);

        const LinExpr r = combine(a, s, b);
        CHECK(well_formed(r));
        REQUIRE(r.terms.size() == expected.terms.size());
        for (std::size_t k = 0; k < r.terms.size(); ++k) {
            CHECK(r.terms[k].var == expected.terms[k].var);
            CHECK_THAT(r.terms[k].coef, WithinAbs(expected.terms[k].coef, 1e-14));
        }
        CHECK_THAT(r.constant, WithinAbs(expected.constant, 1e-14));
    }
}
