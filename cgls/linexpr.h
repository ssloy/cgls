#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace cgls {

    // A linear expression c + sum_k a_k x_{v_k}: a constant plus a list of (variable, coefficient) terms.
    // It is the input language of the least-squares front-ends: an energy term or a constraint is written as a LinExpr,
    // e.g. using namespace cgls::variables; 2 * X(0) - X(3) + 1.
    //
    // Invariant: the terms are sorted by variable, each variable appears once, and no coefficient is zero.
    // Every operation keeps it, so two expressions are combined by merging their sorted terms in one linear pass.
    // A sum whose parts cancel out, up to rounding errors, is zero (see cancelled()): e.g. 0.1 X(0) + 0.2 X(0) - 0.3 X(0) gives no term.
    // The test is relative to the parts, so it does not depend on the units: 1e-12 X(0) is a term.
    struct LinExpr {
        struct Term {
            int var;
            double coef;
            bool operator==(const Term &) const = default;
        };

        // a sum is the residue of a cancellation if it is at most drop_tol times its magnitude, the sum of the absolute values of its parts
        static constexpr double drop_tol = 1e-10;
        static bool cancelled(double sum, double magnitude) {
            return std::abs(sum) <= drop_tol * magnitude;
        }

        double constant = 0;
        std::vector<Term> terms;

        LinExpr() = default;
        LinExpr(double constant) : constant(constant) {} // implicit: X(1) - 7 reads as X(1) - LinExpr(7)

        // From terms in any order: they are sorted, the coefficients of a repeated variable are summed,
        // and the zero ones are dropped, cancellations included.
        // This is the way to build a long expression, rather than adding its terms one by one (each addition is linear).
        explicit LinExpr(std::vector<Term> unsorted, double constant = 0) : constant(constant), terms(std::move(unsorted)) {
            std::ranges::sort(terms, {}, &Term::var);
            std::size_t s = 0; // the compacted terms are terms[0 .. s)
            for (std::size_t i = 0; i < terms.size();) {
                Term t = terms[i++];
                double magnitude = std::abs(t.coef);
                while (i < terms.size() && terms[i].var == t.var) {
                    magnitude += std::abs(terms[i].coef);
                    t.coef += terms[i++].coef;
                }
                if (!cancelled(t.coef, magnitude))
                    terms[s++] = t;
            }
            terms.resize(s);
            assert(terms.empty() || terms.front().var >= 0);
        }

        // a + s b, merging the two sorted term lists
        friend LinExpr combine(const LinExpr &a, double s, const LinExpr &b) {
            LinExpr r(a.constant + s * b.constant);
            if (cancelled(r.constant, std::abs(a.constant) + std::abs(s * b.constant)))
                r.constant = 0;
            r.terms.reserve(a.terms.size() + b.terms.size());
            auto push = [&r](int v, double c, double magnitude) {
                if (!cancelled(c, magnitude))
                    r.terms.push_back({v, c});
            };
            std::size_t i = 0, j = 0;
            while (i < a.terms.size() || j < b.terms.size()) {
                if (j == b.terms.size() || (i < a.terms.size() && a.terms[i].var < b.terms[j].var)) {
                    r.terms.push_back(a.terms[i++]); // not zero, by the invariant of a
                } else if (i == a.terms.size() || b.terms[j].var < a.terms[i].var) {
                    const double cb = s * b.terms[j].coef;
                    push(b.terms[j].var, cb, std::abs(cb)); // zero if s = 0, or an underflow
                    ++j;
                } else { // the same variable in both
                    const double ca = a.terms[i].coef, cb = s * b.terms[j].coef;
                    push(a.terms[i].var, ca + cb, std::abs(ca) + std::abs(cb));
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
            std::erase_if(terms, [](const Term &t) { return t.coef == 0; }); // s = 0, or an underflow
            return *this;
        }

        friend LinExpr operator+(const LinExpr &a, const LinExpr &b) { return combine(a,  1, b); }
        friend LinExpr operator-(const LinExpr &a, const LinExpr &b) { return combine(a, -1, b); }
        friend LinExpr operator-(LinExpr a) { return a *= -1; }
        friend LinExpr operator*(LinExpr a, double s) { return a *= s; }
        friend LinExpr operator*(double s, LinExpr a) { return a *= s; }

        bool operator==(const LinExpr &) const = default;
    };

    namespace variables {
        inline LinExpr X(int i) { // the variable x_i
            assert(i >= 0);
            return LinExpr({{i, 1.}});
        }
    }

} // namespace cgls

