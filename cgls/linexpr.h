#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace cgls {

    // A linear expression c + sum_k a_k x_{v_k}: a constant plus a list of (variable, coefficient) terms.
    // It is the input language of the least-squares front-ends: an energy term or a constraint is written as a LinExpr,
    // e.g. using namespace cgls::linear; 2 * X(0) - X(3) + 1.
    //
    // Invariant: the terms are sorted by variable, each variable appears once, and no coefficient is 0.
    // Every operation keeps it, so two expressions are combined by merging their sorted terms in one linear pass.
    //
    // A coefficient that cancels up to rounding is dropped too: when summing coefficients of the same variable,
    // the result is zeroed if |sum| <= cancel_tol * sum |summands|, e.g. 0.1 X(0) + 0.2 X(0) - 0.3 X(0) gives no term.
    // The test is relative to the summands, not absolute: a genuine small coefficient (1 + 1e-12 - 1) is kept,
    // whatever the scale of the problem.
    struct LinExpr {
        struct Term {
            int var;
            double coef;
            bool operator==(const Term &) const = default;
        };

        static constexpr double cancel_tol = 64 * std::numeric_limits<double>::epsilon(); // a few dozen ulps

        // the sum of coefficients whose magnitudes add up to abs_sum, or 0 if it vanishes up to rounding
        static double cancel(double sum, double abs_sum) { return std::abs(sum) <= cancel_tol * abs_sum ? 0 : sum; }

        double constant = 0;
        std::vector<Term> terms;

        LinExpr() = default;
        LinExpr(double constant) : constant(constant) {} // implicit: X(1) - 7 reads as X(1) - LinExpr(7)

        // From terms in any order: they are sorted, the coefficients of a repeated variable are summed, zeros are dropped
        // (including the sums that cancel up to rounding).
        // This is the way to build a long expression, rather than adding its terms one by one (each addition is linear).
        explicit LinExpr(std::vector<Term> unsorted, double constant = 0) : constant(constant), terms(std::move(unsorted)) {
            std::ranges::sort(terms, {}, &Term::var);
            std::size_t s = 0; // the compacted terms are terms[0 .. s)
            for (std::size_t i = 0; i < terms.size();) {
                Term t = terms[i++];
                double abs_sum = std::abs(t.coef);
                while (i < terms.size() && terms[i].var == t.var) {
                    t.coef  += terms[i].coef;
                    abs_sum += std::abs(terms[i++].coef);
                }
                t.coef = cancel(t.coef, abs_sum);
                if (t.coef != 0)
                    terms[s++] = t;
            }
            terms.resize(s);
            assert(terms.empty() || terms.front().var >= 0);
        }

        // c + sum_k a_k x[v_k]
        double eval(const std::vector<double> &x) const {
            double s = constant;
            for (const auto [v, a] : terms) {
                assert(v < static_cast<int>(x.size()));
                s += a * x[v];
            }
            return s;
        }

        // a + s b, merging the two sorted term lists
        friend LinExpr combine(const LinExpr &a, double s, const LinExpr &b) {
            LinExpr r(a.constant + s * b.constant);
            r.terms.reserve(a.terms.size() + b.terms.size());
            auto push = [&r](int v, double c) { if (c != 0) r.terms.push_back({v, c}); };
            std::size_t i = 0, j = 0;
            while (i < a.terms.size() || j < b.terms.size()) {
                if (j == b.terms.size() || (i < a.terms.size() && a.terms[i].var < b.terms[j].var)) {
                    r.terms.push_back(a.terms[i++]); // already non-zero
                } else if (i == a.terms.size() || b.terms[j].var < a.terms[i].var) {
                    push(b.terms[j].var, s * b.terms[j].coef);
                    ++j;
                } else { // the same variable in both
                    const double ca = a.terms[i].coef, cb = s * b.terms[j].coef;
                    push(a.terms[i].var, cancel(ca + cb, std::abs(ca) + std::abs(cb)));
                    ++i;
                    ++j;
                }
            }
            return r;
        }

        LinExpr &operator+=(const LinExpr &b) { return *this = combine(*this,  1, b); }
        LinExpr &operator-=(const LinExpr &b) { return *this = combine(*this, -1, b); }
        LinExpr &operator*=(double s) {
            constant *= s;
            for (Term &t : terms) t.coef *= s;
            std::erase_if(terms, [](const Term &t) { return t.coef == 0; }); // s = 0, or a product that underflows
            return *this;
        }

        friend LinExpr operator+(const LinExpr &a, const LinExpr &b) { return combine(a,  1, b); }
        friend LinExpr operator-(const LinExpr &a, const LinExpr &b) { return combine(a, -1, b); }
        friend LinExpr operator-(LinExpr a) { return a *= -1; }
        friend LinExpr operator*(LinExpr a, double s) { return a *= s; }
        friend LinExpr operator*(double s, LinExpr a) { return a *= s; }

        bool operator==(const LinExpr &) const = default;
    };

    namespace linear {
        inline LinExpr X(int i) { // the variable x_i
            assert(i >= 0);
            return LinExpr({{i, 1.}});
        }
    }

} // namespace cgls

