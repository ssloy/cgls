#pragma once
// Small utilities shared by the tests.

#include <cmath>
#include <vector>

inline double norm(const std::vector<double> &v) { // Euclidean norm
    double s = 0.;
    for (double a : v) s += a * a;
    return std::sqrt(s);
}
