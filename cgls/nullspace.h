#pragma once

#include "linexpr.h"
#include "sparse.h"

#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

namespace cgls {

    // Builds the solutions of affine constraints c + sum_k a_k x_{v_k} = 0, added one at a time,
    // in the form x = K y + x0 for any y (see basis()).
    //
    // The variables are split into free and leading ones, and H[i] expresses x_i in terms of the free variables:
    // H[i] = X(i) if x_i is free, otherwise H[i] does not contain x_i. Initially every variable is free.
    // A new constraint is rewritten over the free variables (leading_to_free), then one of its variables, the pivot,
    // becomes leading: the constraint is solved for it. So each constraint makes one variable leading,
    // unless it reduces to 0 = 0 (redundant) or to 0 = c with c != 0 (impossible).
    //
    // H[i] may refer to variables that became leading after it was written. leading_to_free substitutes them
    // recursively, and stores the rewritten rows back (path compression, as in union-find).
    // The pivot is the variable of lowest priority. The priorities are a random permutation unless overwritten:
    // for pairwise equalities x_i = x_j, this is union-find with linking by random index.
    struct NullSpaceBuilder {
        enum class Status {
            success,   // the pivot of the constraint became leading
            redundant, // the constraint reduces to 0 = 0, nothing changes
            impossible // the constraint reduces to 0 = c with c != 0, nothing changes
        };

        std::vector<LinExpr> H;    // H[i]: x_i in terms of the free variables
        std::vector<int> priority; // the pivot of a constraint is its variable of lowest priority

        explicit NullSpaceBuilder(int nvars, unsigned seed = 0) : H(nvars), priority(nvars) {
            for (int i = 0; i < nvars; ++i)
                H[i] = linear::X(i);
            std::iota(priority.begin(), priority.end(), 0);
            std::shuffle(priority.begin(), priority.end(), std::mt19937(seed));
        }

        bool is_free(int i) const { return H[i].terms.size() == 1 && H[i].terms.front().var == i; }

        // true if H[i] refers only to free variables (a free row, or a leading row already rewritten):
        // leading_to_free would rebuild it unchanged, so it is skipped
        bool is_final(int i) const {
            return std::ranges::all_of(H[i].terms, [this](const LinExpr::Term &t) { return is_free(t.var); });
        }

        // v rewritten over the free variables
        LinExpr leading_to_free(const LinExpr &v) {
            std::vector<LinExpr::Term> terms;
            double constant = v.constant;
            for (const auto [i, a] : v.terms) {
                assert(i < static_cast<int>(H.size()));
                if (!is_final(i))
                    H[i] = leading_to_free(H[i]); // path compression
                for (const auto [j, b] : H[i].terms)
                    terms.push_back({j, a * b});
                constant += a * H[i].constant;
            }
            return LinExpr(std::move(terms), constant);
        }

        // add the constraint c = 0
        Status add_constraint(const LinExpr &c) {
            LinExpr v = leading_to_free(c);
            if (v.terms.empty())
                return LinExpr::negligible(v.constant) ? Status::redundant : Status::impossible;
            const auto pivot = std::ranges::min_element(v.terms, {}, [this](const LinExpr::Term &t) { return priority[t.var]; });
            const int i = pivot->var;
            const double a = pivot->coef;
            v.terms.erase(pivot);
            H[i] = v * (-1 / a); // solve a x_i + (the rest of v) = 0 for x_i
            return Status::success;
        }

        // x = K y + x0 satisfies every constraint that was not impossible, whatever y, and every solution is of this form.
        // K has one column per free variable, in increasing order of the variables.
        struct Basis {
            CRSMatrix K;
            std::vector<double> x0;
        };

        // every row of H is first rewritten over the free variables
        Basis basis() {
            const int n = static_cast<int>(H.size());
            std::vector<int> column(n, -1); // the column of K of each free variable
            int nfree = 0;
            for (int i = 0; i < n; ++i)
                if (is_free(i)) column[i] = nfree++;

            // K is filled row by row, directly in CRS: the terms of H[i] are sorted and unique, and column[] keeps their order,
            // so the column indices of each row come out strictly increasing, as CRSMatrix requires
            CRSMatrix K;
            K.nrows = n;
            K.ncols = nfree;
            K.offset.assign(n + 1, 0);
            std::vector<double> x0(n);
            for (int i = 0; i < n; ++i) {
                if (!is_final(i))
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
