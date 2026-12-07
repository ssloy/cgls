#pragma once

#include "cgls_matrix.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <ranges>
#include <vector>

namespace cgls {

    // Reverse Cuthill-McKee ordering of the graph of a structurally symmetric matrix: perm[new] = old.
    // RCM renumbers the unknowns so that neighbours in the graph of A get close numbers, i.e. the nonzeros of P A P^T gather near the diagonal (small bandwidth).
    // How: a breadth-first search from a peripheral vertex (one end of the graph), numbering each vertex's
    // new neighbours consecutively, lowest degree first; then the whole numbering is reversed.
    // Each BFS level gets a contiguous range of numbers, and a vertex only touches its own level and the two next to it.
    // Why: IC(0) by contiguous blocks drops fewer couplings. Moreover, it is worth to do even for Jacobi, to gain memory locality.
    // Why reversed: same bandwidth, but a smaller envelope (less fill in a Cholesky factor).
    //
    // N.B. The code is built for (structurally) symmetric matrices; a non-symmetric pattern still gives a valid permutation, but the ordering is poorer: order the pattern of A + A^T instead.
    inline std::vector<int> rcm_ordering(const CRSMatrix &A) {
        assert(A.nrows == A.ncols && "rcm_ordering: the matrix must be square");
        const int n = A.nrows;
        auto degree = [&A](int v) { return A.row(v).size(); };

        std::vector<int> perm;                // Cuthill-McKee order (reversed at the end), also the queue of its BFS
        perm.reserve(n);
        std::vector<bool> numbered(n, false); // already in perm
        std::vector<int> dist(n, -1);         // distance from the start of the current search, -1 outside it
        std::vector<int> comp;                // vertices reached by the current search, in BFS order, i.e. by increasing dist

        // BFS from s over the vertices not yet in the permutation (not numbered).
        // The function fills comp and dist, and returns the eccentricity of the source s.
        // (A vertex's eccentricity is its distance to the farthest vertex)
        auto bfs = [&A, &comp, &dist, &numbered](int s) {
            for (int v : comp) dist[v] = -1; // forget the previous search
            comp.assign(1, s);
            dist[s] = 0;
            for (std::size_t h = 0; h < comp.size(); ++h) // /!\ comp is growing
                for (const auto [j, a] : A.row(comp[h]))
                    if (dist[j] < 0 && !numbered[j]) { // numbered vertices are reachable only through a non-symmetric entry
                        dist[j] = dist[comp[h]] + 1;
                        comp.push_back(j);
                    }
            return dist[comp.back()];
        };

        // A peripheral vertex is one with the largest eccentricity.
        // Finding a truly peripheral vertex is expensive: you'd need a BFS from every vertex => we are looking for a cheap approximation (George-Liu).
        // Here is the algorithm:
        //   1. Start anywhere, call it s.
        //   2. Do a BFS
        //   3. Jump to the far end, deepest leaves of the BFS tree. Take the one leaf with the lowest degree, call it x.
        //   4. Is x better? Search from it. The key fact: x's eccentricity is at least as large as s's.
        //      Each search can only keep or increase the eccentricity (at least for a symmetric pattern).
        auto pseudo_peripheral = [&bfs, &comp, &dist, &degree](int s) {
            const int max_searches = 8;
            for (int search = 0, ecc = -1; search < max_searches; ++search) {
                const int e = bfs(s);
                if (e <= ecc) break; // For a symmetric pattern, eccentricity is monotone. Less-than here is to catch a non-symmetric pattern.
                ecc = e;
                // comp is computed by the BFS, thus its entries are laid in increasing distance order.
                // => comp[ last_level .. comp.end() ) has distance e from s.
                const auto last_level = std::ranges::partition_point(comp, [&dist, e](int v) { return dist[v] < e; });
                s = std::ranges::min(std::ranges::subrange(last_level, comp.end()), {}, degree); // tie-break by lowest degree
            }
            return s;
        };

        // Give new numbers to every vertex reachable from s, in BFS order.
        // Each vertex's new neighbours get consecutive numbers, lowest degree first.
        // N.B. perm is both the result and the queue:
        //   perm holds earlier components, this call appends after them.
        //   At any moment during the call:
        //     * perm[0 .. h) is processsed.
        //     * perm[h .. end) is the queue: numbered, neighbours not yet looked at.
        auto number_from = [&A, &perm, &numbered, &degree](int s) {
            std::size_t h = perm.size();
            perm.push_back(s);
            numbered[s] = true;
            for (; h < perm.size(); ++h) {
                const std::size_t added = perm.size();
                for (const auto [j, a] : A.row(perm[h]))
                    if (!numbered[j]) {
                        numbered[j] = true;
                        perm.push_back(j);
                    }
                std::ranges::sort(perm.begin() + added, perm.end(), {}, degree);
            }
        };

        // seed advances only once it is numbered: with a non-symmetric pattern, the vertices numbered from pseudo_peripheral(seed) may not include seed
        for (int seed = 0; seed < n;) {
            if (numbered[seed])
                ++seed;
            else
                number_from(pseudo_peripheral(seed));
        }
        std::ranges::reverse(perm);
        return perm;
    }

    // build B = P A P^T, i.e. B(i, j) = A(perm[i], perm[j]). Convention: perm[new] = old
    inline CRSMatrix permute(const CRSMatrix &A, const std::vector<int> &perm) {
        const int n = A.nrows;
        assert(n == A.ncols && "permute: the matrix must be square");
        assert(static_cast<int>(perm.size()) == n && "permute: perm has the wrong size");

        std::vector<int> inv(n, -1); // inv[old] = new, the inverse of perm
        for (int i = 0; i < n; ++i) {
            assert(perm[i] >= 0 && perm[i] < n && inv[perm[i]] < 0 && "permute: perm is not a permutation");
            inv[perm[i]] = i;
        }

        // prepare B: each row i of B is row perm[i] of A, with the same number of entries (not the same order)
        CRSMatrix B;
        B.nrows = B.ncols = n;
        B.offset.assign(n + 1, 0);
        for (int i = 0; i < n; ++i)
            B.offset[i + 1] = static_cast<int>(A.row(perm[i]).size());
        std::partial_sum(B.offset.begin(), B.offset.end(), B.offset.begin());
        B.col.resize(A.nnz());
        B.val.resize(A.nnz());

        // columns of B are renamed by inv, which unsorts them: sort each row in a buffer, then copy it into B
        // in c++23 the buffer can be removed (with #include <span>): fill row i of B directly, then sort col and val together:
        //   const int k0 = B.offset[i], k1 = B.offset[i + 1];
        //   auto row = std::views::zip(std::span(B.col).subspan(k0, k1 - k0), std::span(B.val).subspan(k0, k1 - k0));
        //   std::ranges::sort(row, {}, [](const auto &e) { return std::get<0>(e); });
#pragma omp parallel
        {
            std::vector<CRSMatrix::Entry> row; // one buffer per thread
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                row.clear();
                for (const auto [j, a] : A.row(perm[i]))
                    row.push_back({inv[j], a});
                std::ranges::sort(row, {}, &CRSMatrix::Entry::col);
                int k = B.offset[i];
                for (const auto &[j, a] : row) {
                    B.col[k] = j;
                    B.val[k] = a;
                    ++k;
                }
            }
        }
        return B;
    }

    // Solving A x = b in another ordering. With B = P A P^T = permute(A, perm), and since P^T P = I,
    //     A x = b  <=>  P A P^T (P x) = P b  <=>  B y = c, with y = P x and c = P b
    // so: B = permute(A, perm), c = permute(b, perm), solve B y = c, then x = unpermute(y, perm).

    // perm holds each of 0, ..., n-1 exactly once (used in assertions)
    inline bool is_valid_permutation(const std::vector<int> &perm) {
        const int n = static_cast<int>(perm.size());
        std::vector<bool> seen(n, false);
        for (int v : perm) {
            if (v < 0 || v >= n || seen[v])
                return false;
            seen[v] = true;
        }
        return true;
    }

    // compute y = P x, i.e. y[i] = x[perm[i]]: the vector x in the new ordering. Convention: perm[new] = old
    inline std::vector<double> permute(const std::vector<double> &x, const std::vector<int> &perm) {
        assert(perm.size() == x.size() && "permute: perm has the wrong size");
        assert(is_valid_permutation(perm) && "permute: perm is not a permutation");
        const int n = static_cast<int>(x.size());
        std::vector<double> y(n);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            y[i] = x[perm[i]];
        return y;
    }

    // compute x = P^T y, i.e. x[perm[i]] = y[i]: back to the original ordering, the inverse of permute(x, perm)
    inline std::vector<double> unpermute(const std::vector<double> &y, const std::vector<int> &perm) {
        assert(perm.size() == y.size() && "unpermute: perm has the wrong size");
        assert(is_valid_permutation(perm) && "unpermute: perm is not a permutation");
        const int n = static_cast<int>(y.size());
        std::vector<double> x(n);
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) // each x[perm[i]] is written once: no two threads write the same entry
            x[perm[i]] = y[i];
        return x;
    }

} // namespace cgls

