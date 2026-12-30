#pragma once
inline const char* kTemplate = R"(// Edit fit and predict. Features arrive imputed, encoded and scaled.
class MyModel {
    double mean = 0;
public:
    // Learns from training rows X and answers y. The template just stores the average.
    void fit(const Rows& X, const std::vector<double>& y) { for (double v : y) mean += v / y.size(); }
    // Returns the prediction for one row.
    double predict(const std::vector<double>& x) const { return mean; }
};
)";
inline const char* kHarness = R"(#include <cmath>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>
using Rows = std::vector<std::vector<double>>;
#include "model.cpp"
// Loads the data, trains MyModel and prints its test scores.
int main() {
    std::ifstream in("data.txt"); size_t n = 0, t = 0, p = 0; in >> n >> t >> p;
    Rows X(n + t, std::vector<double>(p)); std::vector<double> y(n + t);
    for (size_t i = 0; i < n + t; ++i) { for (double& v : X[i]) in >> v; in >> y[i]; }
    if (!in || !t) return 1;
    MyModel m; m.fit(Rows(X.begin(), X.begin() + n), std::vector<double>(y.begin(), y.begin() + n));
    double ae = 0, se = 0, hit = 0;
    for (size_t i = n; i < n + t; ++i) { double q = m.predict(X[i]), e = q - y[i]; ae += std::abs(e); se += e * e; hit += (q >= 0.5) == (y[i] >= 0.5); }
    std::cout << "MAE: " << ae / t << "\nRMSE: " << std::sqrt(se / t) << "\nAccuracy (0/1 targets only): " << hit / t << "\n";
}
)";
