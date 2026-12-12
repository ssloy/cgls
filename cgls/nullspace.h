#pragma once

#include "linexpr.h"
#include "sparse.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace cgls {

    // Builds the solutions of affine constraints c + sum_k a_k x_{v_k} = 0, added one at a time,
    // in the form x = K y + x0 for any y (see basis()).
    // N.B.: reduced variables y form a subset of original variables x.
    struct NullSpaceBuilder {
        enum class Status {
            success    = 0, // the pivot of the constraint became leading
            redundant  = 1, // the constraint reduces to 0 = 0, nothing changes
            impossible = 2  // the constraint reduces to 0 = c with c != 0, nothing changes
        };

        std::vector<LinExpr> H;    // H[i]: x_i as an affine expression
        std::vector<bool> leading; // leading[i] = true if x_i is not free, i.e. it was the pivot of a constraint
        std::vector<int> priority; // the pivot of a constraint is its variable of lowest priority

        explicit NullSpaceBuilder(int nvars, unsigned seed = 1337) : H(nvars), leading(nvars, false), priority(nvars) {
            for (int i = 0; i < nvars; ++i)
                H[i] = variables::X(i);
            std::iota(priority.begin(), priority.end(), 0);
            std::shuffle(priority.begin(), priority.end(), std::mt19937(seed));
        }

        // true if H[i] refers to a leading variable, i.e. leading_to_free() must rewrite it
        bool is_stale(int i) const {
            return std::ranges::any_of(H[i].terms, [this](const LinExpr::Term &t) { return leading[t.var]; });
        }

        // rewrite v in terms of free variables; do path compression while at it
        LinExpr leading_to_free(const LinExpr &v) {
            std::vector<LinExpr::Term> terms; // unmerged terms, summed by the constructor of LinExpr, which drops the eventual cancellations
            double constant  = v.constant;    // summed here, the same way
            double magnitude = std::abs(v.constant);
            for (const auto [i, a] : v.terms) {
                assert(i < static_cast<int>(H.size()));
                if (is_stale(i))
                    H[i] = leading_to_free(H[i]); // path compression
                for (const auto [j, b] : H[i].terms)
                    terms.push_back({j, a * b});
                constant += a * H[i].constant;
                magnitude += std::abs(a * H[i].constant);
            }
            if (LinExpr::cancelled(constant, magnitude))
                constant = 0;
            return LinExpr(std::move(terms), constant);
        }

        // whether the constraint c = 0 is redundant, impossible, or neither (success): what add_constraint(c) would return, but without actually adding c to H 
        // some stale rows of H may still be rewritten due to path compression
        Status test(const LinExpr &c) {
            const LinExpr v = leading_to_free(c);
            if (v.terms.empty())
                return v.constant == 0 ? Status::redundant : Status::impossible;
            return Status::success;
        }

        // add the constraint c = 0
        Status add_constraint(const LinExpr &c) {
            LinExpr v = leading_to_free(c);
            if (v.terms.empty())
                return v.constant == 0 ? Status::redundant : Status::impossible;
            const auto pivot = std::ranges::min_element(v.terms, {}, [this](const LinExpr::Term &t) { return priority[t.var]; });
            const int i = pivot->var;
            const double a = pivot->coef;
            v.terms.erase(pivot);
            H[i] = v * (-1 / a);
            leading[i] = true;
            return Status::success;
        }

        // The solutions of the constraints, as x = K y + x0.
        // y is a subset of x: y_k = x_{f_k}, where f_0 < f_1 < ... are the free variables
        // (row f_k of K is the unit vector e_k, and x0[f_k] = 0); a leading x_i is affine in y.
        // For any y, x satisfies every constraint added so far, except the impossible ones (that were ignored by add_constraint()); conversely, every such x is K y + x0
        struct Basis {
            CRSMatrix K;            // n x (number of free variables)
            std::vector<double> x0; // n
        };

        // compute the basis (well duh); the method is not constant because it rewrites all stale rows of H (the builder stays usable)
        Basis basis() {
            const int n = static_cast<int>(H.size());
            std::vector<int> column(n, -1); // the column of K of each free variable
            int nfree = 0;
            for (int i = 0; i < n; ++i)
                if (!leading[i]) column[i] = nfree++;

            // K is filled row by row, directly in CRS: the terms of H[i] are sorted and unique, and column[] keeps their order,
            // so the column indices of each row come out strictly increasing, as CRSMatrix requires
            CRSMatrix K;
            K.nrows = n;
            K.ncols = nfree;
            K.offset.assign(n + 1, 0);
            std::vector<double> x0(n);
            for (int i = 0; i < n; ++i) {
                if (is_stale(i))
                    H[i] = leading_to_free(H[i]);
                for (const auto [j, b] : H[i].terms) {
                    assert(column[j] >= 0 && "basis: a rewritten row refers to a leading variable");
                    K.col.push_back(column[j]);
                    K.val.push_back(b);
                }
                x0[i] = H[i].constant;
                K.offset[i + 1] = static_cast<int>(K.col.size());
            }
            return {std::move(K), std::move(x0)};
        }
    };

} // namespace cgls

