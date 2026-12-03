#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <vector>

namespace cgls {

    struct Triplet { // used to build a CRSMatrix
        int row;
        int col;
        double val;
    };

    struct CRSMatrix {
        struct Entry { // one stored coefficient, as yielded by iterating over a row
            int col;
            double val;
        };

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
                    std::ranges::sort(first, last, {}, &Entry::col);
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

        // Fill the strict upper triangle from the lower one: A(j, i) = A(i, j) for every stored (i, j) with j < i.
        void copy_lower_to_upper() {
            assert(nrows == ncols && "copy_lower_to_upper: the matrix must be square");
            // Visiting the rows i in increasing order meets the lower entries (i, j) of each column j in increasing i,
            // which is the order of their mirrors (j, i) in row j: one cursor per row finds the mirrors without searching.
            std::vector<int> next(nrows); // next upper entry of each row
            for (int j = 0; j < nrows; ++j)
                next[j] = static_cast<int>(std::upper_bound(col.begin() + offset[j], col.begin() + offset[j + 1], j) - col.begin());
            for (int i = 0; i < nrows; ++i)
                for (int k = offset[i]; k < offset[i + 1] && col[k] < i; ++k) {
                    const int j = col[k];
                    assert(next[j] < offset[j + 1] && col[next[j]] == i && "copy_lower_to_upper: the pattern is not symmetric");
                    val[next[j]++] = val[k];
                }
        }

        void mult(const std::vector<double> &x, std::vector<double> &y) const { // y = A x
            assert(static_cast<int>(x.size()) == ncols);
            assert(&x != &y && "mult: x and y must be different vectors");
            y.resize(nrows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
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

        CRSMatrix transpose() const {
            // Counting sort, in parallel over fixed blocks of rows: count[b][j] = number of entries of column j in block b.
            const int nblocks = 16;
            auto first_row = [&](int b) { return static_cast<int>(static_cast<long long>(nrows) * b / nblocks); };
            std::vector<std::vector<int>> count(nblocks, std::vector<int>(ncols, 0));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int b = 0; b < nblocks; ++b)
                for (int i = first_row(b); i < first_row(b + 1); ++i)
                    for (const auto [j, a] : row(i))
                        ++count[b][j];

            // Turn the counts into write positions: within row j of A^T, block 0 comes first, then block 1, ...
            CRSMatrix T;
            T.nrows = ncols;
            T.ncols = nrows;
            T.offset.assign(ncols + 1, 0);
            int pos = 0;
            for (int j = 0; j < ncols; ++j) {
                T.offset[j] = pos;
                for (int b = 0; b < nblocks; ++b) {
                    const int c = count[b][j];
                    count[b][j] = pos;
                    pos += c;
                }
            }
            T.offset[ncols] = pos;

            // Scatter the entries. Rows are visited in increasing order, so each row of A^T comes out sorted.
            T.col.resize(pos);
            T.val.resize(pos);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int b = 0; b < nblocks; ++b)
                for (int i = first_row(b); i < first_row(b + 1); ++i)
                    for (const auto [j, a] : row(i)) {
                        const int k = count[b][j]++;
                        T.col[k] = i;
                        T.val[k] = a;
                    }
            return T;
        }

        CRSMatrix gram() const {
            // Build A^T A one row at a time. Row j of A^T A is the sum, over the entries a_ij in column j of A, of a_ij times row i of A.
            // Those entries are row j of A^T, which is why it calls transpose() first.
            // Each row is summed in a dense array, then the touched columns are sorted and copied out.
            const CRSMatrix At = transpose();
            std::vector<std::vector<Entry>> rows(ncols);
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<double> sum(ncols, 0.);    // dense accumulator for the current row
                std::vector<bool> used(ncols, false);  // columns touched in the current row
                std::vector<int> cols;                 // the same, as a list
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 64)
#endif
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
            N.col.resize(N.offset[ncols]);
            N.val.resize(N.offset[ncols]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int j = 0; j < ncols; ++j) {
                int k = N.offset[j];
                for (const auto [c, v] : rows[j]) {
                    N.col[k] = c;
                    N.val[k] = v;
                    ++k;
                }
            }
            return N;
        }
    };

} // namespace cgls

