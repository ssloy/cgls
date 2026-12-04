#pragma once

#include <cmath>
#include <vector>

inline double norm(const std::vector<double> &v) {
    double s = 0.;
    for (double a : v) s += a * a;
    return std::sqrt(s);
}
