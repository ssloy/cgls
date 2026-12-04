#pragma once

#include "cgls_matrix.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

namespace cgls {

    // RCM ordering of the graph of a structurally symmetric matrix: perm[new] = old.
    // Each connected component starts from a pseudo-peripheral vertex (repeated BFS to the farthest, lowest-degree vertex),
    // then is numbered breadth first, visiting neighbours by increasing degree; the whole order is finally reversed.
    // A pattern that is not symmetric still gives a valid permutation, but the search follows the stored entries of each
    // row only, so the ordering is poorer: order the pattern of A + A^T instead.
    inline std::vector<int> rcm_ordering(const CRSMatrix &A) {
        assert(A.nrows == A.ncols && "rcm_ordering: the matrix must be square");
        const int n = A.nrows;
        auto degree = [&](int v) { return A.row(v).size(); };

        std::vector<int> perm;
        perm.reserve(n);
        std::vector<int> level(n, -1);  // BFS level while searching for a start vertex
        std::vector<bool> numbered(n, false);
        std::vector<int> nbr;

        auto bfs_levels = [&](int s, std::vector<int> &visited) { // returns the last level; visited lists the component
            visited.assign(1, s);
            level[s] = 0;
            for (std::size_t h = 0; h < visited.size(); ++h)
                for (const auto [j, a] : A.row(visited[h]))
                    if (level[j] < 0 && !numbered[j]) { // numbered vertices are reachable only through a non-symmetric entry
                        level[j] = level[visited[h]] + 1;
                        visited.push_back(j);
                    }
            return level[visited.back()];
        };

        // seed advances only once it is numbered: with a non-symmetric pattern, the vertices numbered from it may not include it
        for (int seed = 0; seed < n;) {
            if (numbered[seed]) {
                ++seed;
                continue;
            }
            // pseudo-peripheral start vertex
            int s = seed, ecc = -1;
            std::vector<int> comp;
            for (int iter = 0; iter < 8; ++iter) {
                const int e = bfs_levels(s, comp);
                int next = s;
                for (int v : comp) // lowest-degree vertex of the last level
                    if (level[v] == e && (next == s || degree(v) < degree(next))) next = v;
                for (int v : comp) level[v] = -1;
                if (e <= ecc) break;
                ecc = e;
                s = next;
            }
            // Cuthill-McKee from s
            const std::size_t first = perm.size();
            perm.push_back(s);
            numbered[s] = true;
            for (std::size_t h = first; h < perm.size(); ++h) {
                nbr.clear();
                for (const auto [j, a] : A.row(perm[h]))
                    if (!numbered[j]) {
                        numbered[j] = true;
                        nbr.push_back(j);
                    }
                std::ranges::sort(nbr, {}, degree);
                perm.insert(perm.end(), nbr.begin(), nbr.end());
            }
        }
        std::ranges::reverse(perm);
        return perm;
    }

    // B = P A P^T, i.e. B(i, j) = A(perm[i], perm[j]); perm must hold each of 0, ..., n-1 exactly once.
    inline CRSMatrix permute(const CRSMatrix &A, const std::vector<int> &perm) {
        assert(A.nrows == A.ncols && "permute: the matrix must be square");
        assert(static_cast<int>(perm.size()) == A.nrows && "permute: perm has the wrong size");
        const int n = A.nrows;
        std::vector<int> inv(n, -1);
        for (int i = 0; i < n; ++i) {
            assert(perm[i] >= 0 && perm[i] < n && inv[perm[i]] < 0 && "permute: perm is not a permutation");
            inv[perm[i]] = i;
        }
        CRSMatrix B;
        B.nrows = B.ncols = n;
        B.offset.assign(n + 1, 0);
        for (int i = 0; i < n; ++i) B.offset[i + 1] = B.offset[i] + static_cast<int>(A.row(perm[i]).size());
        B.col.resize(A.nnz());
        B.val.resize(A.nnz());
#pragma omp parallel
        {
            std::vector<CRSMatrix::Entry> row;
#pragma omp for schedule(static)
            for (int i = 0; i < n; ++i) {
                row.clear();
                for (const auto [j, a] : A.row(perm[i])) row.push_back({inv[j], a});
                std::ranges::sort(row, {}, &CRSMatrix::Entry::col);
                for (std::size_t k = 0; k < row.size(); ++k) {
                    B.col[B.offset[i] + k] = row[k].col;
                    B.val[B.offset[i] + k] = row[k].val;
                }
            }
        }
        return B;
    }

} // namespace cgls

