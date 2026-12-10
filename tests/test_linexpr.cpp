#include "cgls/linexpr.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <random>
#include <vector>

using namespace cgls;
using namespace cgls::variables;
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

TEST_CASE("A cancellation gives zero, whatever the units", "[linexpr]") {
    for (const double unit : {0x1p-40, 1., 0x1p40}) { // about 1e-12, 1 and 1e12: powers of 2 scale the rounding errors exactly
        REQUIRE(.1 * unit + .2 * unit - .3 * unit != 0); // a rounding error
        CHECK(LinExpr({{2, .1 * unit}, {2, .2 * unit}, {2, -.3 * unit}}).terms.empty());
        CHECK((.1 * unit * X(2) + .2 * unit * X(2) - .3 * unit * X(2)).terms.empty());
        CHECK((X(2) + .1 * unit + .2 * unit - .3 * unit).constant == 0);
        CHECK((.1 * unit * X(2)).terms.size() == 1); // a small coefficient is not a residue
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
