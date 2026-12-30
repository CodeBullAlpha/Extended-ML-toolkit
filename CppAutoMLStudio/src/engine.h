#pragma once
#include <atomic>
#include <string>
#include <vector>
struct Table { std::vector<std::string> cols; std::vector<std::vector<std::string>> rows; };
// algo order
enum { Linear, Logistic, Network, KMeans, Ridge, Lasso, Polynomial, TreeReg, TreeClass, Knn, Bayes };
struct Options { int algo = Linear; unsigned seed = 42; std::vector<int> features; int impute = 0; double param = 0; int scale = 0, maxFeatures = 0, fold = -1; bool clip = false, dedup = false, balance = false, dropCorrelated = false; }; // scale: 0 standard, 1 min-max, 2 robust // impute: 0 drop, 1 mean, 2 median; param 0 = default
struct Column { std::string name; std::vector<std::string> categories; double fill = 0; bool drop = true; double lo = -1e300, hi = 1e300; };
struct Model { int algo = -1; std::vector<Column> columns; std::vector<double> mean, sd, w; double ym = 0; int k = 5; };
struct Result { std::string report, data; std::vector<double> actual, predicted; double mae = 0, rmse = 0, accuracy = 0, f1 = 0; };
// Grid search scored by 5-fold CV on training rows only. metric: 0 = F1 or MAE, 1 = accuracy or RMSE
std::string autoML(const Table& t, int target, const Options& base, int metric, int seconds, const std::atomic<bool>& stop, Options& best);
Table loadCsv(const std::string& text);
Result runModel(const Table& t, int target, const Options& o, Model* model = nullptr);
std::string saveModel(const Model& m);
Model loadModel(const std::string& text);
std::vector<double> predict(const Model& m, const Table& t);   // NaN where a row cannot be used
