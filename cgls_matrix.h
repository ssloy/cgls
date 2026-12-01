#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <utility>
#include <vector>

namespace cgls {

    struct Triplet { // used to build a CRSMatrix
        int row;
        int col;
        double val;
    };

    struct CRSMatrix {
        struct Entry { // read-only iterator
            int col;
            double val;
        };

        struct RowIterator { // forward iterator over the entries of one row
            using iterator_concept = std::forward_iterator_tag;
            using iterator_category = std::input_iterator_tag; // *it returns a value, not a reference => read-only
            using value_type = Entry;
            using difference_type = std::ptrdiff_t;

            RowIterator() = default;
            RowIterator(const int *c, const double *v) : c(c), v(v) {}

            Entry operator*() const { return {*c, *v}; }
            RowIterator &operator++() { ++c; ++v; return *this; }
            RowIterator operator++(int) { RowIterator old = *this; ++*this; return old; }
            bool operator==(const RowIterator &o) const { return c == o.c; }
        private:
            const int *c = nullptr;
            const double *v = nullptr;
        };

        struct Row { // the entries of one row, in increasing column order: for (auto [j, v] : A.row(i)) ...
            Row() = default;
            Row(RowIterator first, RowIterator last, int size) : first(first), last(last), n(size) {}
            RowIterator begin() const { return first; }
            RowIterator end()   const { return last;  }
            int size() const { return n; }
            bool empty() const { return n == 0; }
        private:
            RowIterator first, last;
            int n = 0;
        };

        int nrows = 0;
        int ncols = 0;
        std::vector<int> offset{0}; // size nrows + 1, offset[0] = 0, offset[nrows] = nnz()
        std::vector<int> col;       // size nnz(); within a row, column indices are strictly increasing (no duplicates)
        std::vector<double> val;    // size nnz()

        CRSMatrix() = default;

        // Build an nrows x ncols matrix from triplets in any order. Triplets with the same (row, col) are summed into a single entry.
        CRSMatrix(int nrows, int ncols, std::vector<Triplet> triplets)
            : nrows(nrows), ncols(ncols), offset(nrows + 1, 0) {
                assert(nrows >= 0 && ncols >= 0);
                std::ranges::sort(triplets, {}, [](const Triplet &t) { return std::pair{t.row, t.col}; });
                col.reserve(triplets.size());
                val.reserve(triplets.size());
                int last_row = -1; // row of the last stored entry; col.back() is its column
                for (const Triplet &t : triplets) {
                    assert(t.row >= 0 && t.row < nrows && "Triplet row index out of range");
                    assert(t.col >= 0 && t.col < ncols && "Triplet column index out of range");
                    if (t.row == last_row && t.col == col.back()) { // duplicate of the last entry
                        val.back() += t.val;
                        continue;
                    }
                    last_row = t.row;
                    col.push_back(t.col);
                    val.push_back(t.val);
                    ++offset[t.row + 1];
                }
                for (int i = 0; i < nrows; ++i)
                    offset[i + 1] += offset[i];
            }

        int nnz() const { return static_cast<int>(col.size()); }

        Row row(int i) const { // read-only view on the row i
            assert(i >= 0 && i < nrows);
            const int k0 = offset[i], k1 = offset[i + 1];
            return { {col.data() + k0, val.data() + k0}, { col.data() + k1, val.data() + k1 }, k1 - k0 };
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

        void mult(const std::vector<double> &x, std::vector<double> &y) const { // y = A x
            assert(static_cast<int>(x.size()) == ncols);
            assert(&x != &y && "mult: x and y must be different vectors");
            y.resize(nrows);
            const double *px = x.data();
            double *py = y.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int i = 0; i < nrows; ++i) {
                double s = 0;
                for (const auto [j, a] : row(i))
                    s += a * px[j];
                py[i] = s;
            }
        }

        std::vector<double> operator*(const std::vector<double> &x) const {
            std::vector<double> y;
            mult(x, y);
            return y;
        }
    };

} // namespace cgls

