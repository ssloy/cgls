#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <numeric>
#include <ranges>
#include <vector>

namespace cgls {

    struct Triplet { // used to build a CRSMatrix
        int row;
        int col;
        double val;
    };

    // Collects a sparsity pattern one (i, j) position at a time; CRSMatrix(pattern) turns it into a matrix of zeros.
    // Repeated positions are dropped as they come, so memory stays proportional to the number of distinct positions.
    // This beats a vector of zero triplets when each position is added many times, e.g. once per element that touches it (cf volume meshes).
    // add() scans row i, so it is meant for short rows (tens of entries).
    struct PatternBuilder {
        int nrows = 0;
        int ncols = 0;
        std::vector<std::vector<int>> rows; // distinct columns of each row, in insertion order

        PatternBuilder(int nrows, int ncols) : nrows(nrows), ncols(ncols), rows(nrows) {
            assert(nrows >= 0 && ncols >= 0);
        }

        void add(int i, int j) { // put (i, j) in the pattern; does nothing if it is already there
            assert(i >= 0 && i < nrows && "PatternBuilder::add: row index out of range");
            assert(j >= 0 && j < ncols && "PatternBuilder::add: column index out of range");
            std::vector<int> &r = rows[i];
            if (std::ranges::find(r, j) == r.end())
                r.push_back(j);
        }
    };

    struct CRSMatrix {
        struct Entry { // one stored coefficient, as yielded by iterating over a row
            int col;
            double val;
            bool operator==(const Entry &) const = default;
        };

        // In C++23 RowIterator can be removed (with #include <span>):
        //
        //     using Row = std::ranges::zip_view<std::span<const int>, std::span<const double>>;
        //
        //     Row row(int i) const {
        //         assert(i >= 0 && i < nrows);
        //         const std::size_t k0 = offset[i], k1 = offset[i + 1];
        //         return std::views::zip(std::span(col).subspan(k0, k1 - k0), std::span(val).subspan(k0, k1 - k0));
        //     }
        //
        // The interface changes, though. The entries become std::tuple<const int &, const double &> instead of Entry,
        // so structured bindings still work, but e.col, e.val and projections such as &Entry::val do not.

        struct RowIterator { // forward iterator over the entries of one row
            using iterator_concept = std::forward_iterator_tag;
            using iterator_category = std::input_iterator_tag; // *it returns a value, not a reference => read-only
            using value_type = Entry;
            using difference_type = std::ptrdiff_t;

            RowIterator() : c(nullptr), v(nullptr) {}
            RowIterator(const int *c, const double *v) : c(c), v(v) {}

            Entry operator*() const { return {*c, *v}; }
            RowIterator &operator++() { ++c; ++v; return *this; }
            RowIterator operator++(int) { RowIterator old = *this; ++*this; return old; }
            bool operator==(const RowIterator &o) const { return c == o.c; }
            difference_type operator-(const RowIterator &o) const { return c - o.c; } // lets a row know its size
        private:
            const int *c;
            const double *v;
        };

        using Row = std::ranges::subrange<RowIterator>; // the entries of one row, in increasing column order: for (auto [j, v] : A.row(i)) ...

        int nrows = 0;
        int ncols = 0;
        std::vector<int> offset{0}; // size nrows + 1, offset[0] = 0, offset[nrows] = nnz()
        std::vector<int> col;       // size nnz(); within a row, column indices are strictly increasing (no duplicates)
        std::vector<double> val;    // size nnz()

        CRSMatrix() = default;

        // Build an nrows x ncols matrix from triplets in any order.
        // Triplets with the same (row, col) are summed into a single entry.
        CRSMatrix(int nrows, int ncols, const std::vector<Triplet> &triplets)
            : nrows(nrows), ncols(ncols), offset(nrows + 1, 0) {
                assert(nrows >= 0 && ncols >= 0);

                // bucket the triplets by row (counting sort): row i gets entries[start[i], start[i + 1])
                std::vector<int> start(nrows + 1, 0);
                for (const Triplet &t : triplets) {
                    assert(t.row >= 0 && t.row < nrows && "Triplet row index out of range");
                    assert(t.col >= 0 && t.col < ncols && "Triplet column index out of range");
                    ++start[t.row + 1];
                }
                for (int i = 0; i < nrows; ++i)
                    start[i + 1] += start[i];
                std::vector<Entry> entries(triplets.size());
                std::vector<int> next(start.begin(), start.end() - 1); // next free slot of each row
                for (const Triplet &t : triplets)
                    entries[next[t.row]++] = {t.col, t.val};

                // sort each row by column and sum the duplicates
                col.reserve(triplets.size());
                val.reserve(triplets.size());
                for (int i = 0; i < nrows; ++i) {
                    const auto first = entries.begin() + start[i];
                    const auto last  = entries.begin() + start[i + 1];
                    std::ranges::sort(first, last, {}, &Entry::col); // by column only: the values may hold NaN
                    for (auto e = first; e != last; ++e) {
                        if (e != first && e->col == col.back()) { // duplicate of the previous entry of the row
                            val.back() += e->val;
                            continue;
                        }
                        col.push_back(e->col);
                        val.push_back(e->val);
                    }
                    offset[i + 1] = static_cast<int>(col.size());
                }
            }

        // Build the pattern collected by a PatternBuilder, with all values zero.
        explicit CRSMatrix(const PatternBuilder &pattern)
            : nrows(pattern.nrows), ncols(pattern.ncols), offset(pattern.nrows + 1, 0) {
                for (int i = 0; i < nrows; ++i)
                    offset[i + 1] = offset[i] + static_cast<int>(pattern.rows[i].size());
                col.resize(offset[nrows]);
                val.assign(offset[nrows], 0.);
#pragma omp parallel for schedule(static)
                for (int i = 0; i < nrows; ++i) {
                    const auto first = col.begin() + offset[i], last = col.begin() + offset[i + 1];
                    std::ranges::copy(pattern.rows[i], first);
                    std::ranges::sort(first, last);
                }
            }

        int nnz() const { return static_cast<int>(col.size()); }

        Row row(int i) const { // read-only view on the row i
            assert(i >= 0 && i < nrows);
            const int k0 = offset[i], k1 = offset[i + 1];
            return { RowIterator(col.data() + k0, val.data() + k0), RowIterator(col.data() + k1, val.data() + k1) };
        }

        int find(int i, int j) const { // index of (i, j) in col/val, or -1 if (i, j) is not stored
            assert(i >= 0 && i < nrows);
            const auto first = col.begin() + offset[i];
            const auto last  = col.begin() + offset[i + 1];
            const auto it = std::lower_bound(first, last, j);
            return it != last && *it == j ? static_cast<int>(it - col.begin()) : -1;
        }

        double operator()(int i, int j) const { // coefficient of (i, j); zero if it is not stored
            const int k = find(i, j);
            return k < 0 ? 0 : val[k];
        }

        void add(int i, int j, double v) { // A(i, j) += v; (i, j) must be in the sparsity pattern
            const int k = find(i, j);
            assert(k >= 0 && "add: (i, j) is not in the sparsity pattern");
            val[k] += v;
        }

        void set_zero() { // zero all the values, keep the sparsity pattern
            std::ranges::fill(val, 0.);
        }

        void mult(const std::vector<double> &x, std::vector<double> &y) const { // y = A x
            assert(static_cast<int>(x.size()) == ncols);
            assert(&x != &y && "mult: x and y must be different vectors");
            y.resize(nrows);
            // dynamic: on hybrid CPUs a static split leaves the fast cores waiting for the slow ones
#pragma omp parallel for schedule(dynamic, 512)
            for (int i = 0; i < nrows; ++i) {
                double s = 0;
                for (const auto [j, a] : row(i))
                    s += a * x[j];
                y[i] = s;
            }
        }

        void mult_transpose(const std::vector<double> &x, std::vector<double> &y) const { // y = A^T x (single-threaded)
            assert(static_cast<int>(x.size()) == nrows);
            assert(&x != &y && "mult_transpose: x and y must be different vectors");
            y.assign(ncols, 0.);
            for (int i = 0; i < nrows; ++i)
                for (const auto [j, a] : row(i))
                    y[j] += a * x[i];
        }

        CRSMatrix transpose() const { // counting sort of the entries by column: it is better than creating triplets and relying on the counting sort in the constructor
            CRSMatrix T;
            T.nrows = ncols;
            T.ncols = nrows;
            T.col.resize(nnz());
            T.val.resize(nnz());

            // row j of A^T starts where the entries of the columns before j end
            T.offset.assign(ncols + 1, 0);
            for (int j : col)
                ++T.offset[j + 1];
            std::partial_sum(T.offset.begin(), T.offset.end(), T.offset.begin());

            // visiting the rows of A in order fills each row of A^T in increasing column order
            std::vector<int> next = T.offset; // next free slot in each row of A^T
            for (int i = 0; i < nrows; ++i)
                for (const auto [j, a] : row(i)) {
                    T.col[next[j]] = i;
                    T.val[next[j]] = a;
                    ++next[j];
                }
            return T;
        }

        CRSMatrix gram() const {
            // Build A^T A one row at a time. Row j of A^T A is the sum, over the entries a_ij in column j of A, of a_ij times row i of A.
            // Those entries are row j of A^T, which is why it calls transpose() first.
            // Each row is summed in a dense array, then the touched columns are sorted and copied out.
            const CRSMatrix At = transpose();
            std::vector<std::vector<Entry>> rows(ncols);
#pragma omp parallel
            {
                std::vector<double> sum(ncols, 0.);    // dense accumulator for the current row
                std::vector<bool> used(ncols, false);  // columns touched in the current row
                std::vector<int> cols;                 // the same, as a list
#pragma omp for schedule(dynamic, 64)
                for (int j = 0; j < ncols; ++j) {
                    for (const auto [i, a] : At.row(j))
                        for (const auto [k, c] : row(i)) {
                            if (!used[k]) {
                                used[k] = true;
                                cols.push_back(k);
                            }
                            sum[k] += a * c;
                        }
                    std::ranges::sort(cols);
                    rows[j].reserve(cols.size());
                    for (int k : cols) {
                        rows[j].push_back({k, sum[k]});
                        sum[k] = 0.;
                        used[k] = false;
                    }
                    cols.clear();
                }
            }

            CRSMatrix N;
            N.nrows = N.ncols = ncols;
            N.offset.assign(ncols + 1, 0);
            for (int j = 0; j < ncols; ++j)
                N.offset[j + 1] = N.offset[j] + static_cast<int>(rows[j].size());
            N.col.reserve(N.offset[ncols]);
            N.val.reserve(N.offset[ncols]);
            for (const auto &r : rows)
                for (const auto &[k, v] : r) {
                    N.col.push_back(k);
                    N.val.push_back(v);
                }
            return N;
        }
    };

} // namespace cgls

