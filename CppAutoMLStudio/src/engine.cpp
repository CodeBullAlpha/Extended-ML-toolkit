#include "engine.h"
#include "toolkit/NeuralNetwork.cpp"
#include <numeric>
#include <random>
#include <sstream>
#include <set>
#include <chrono>
using V = std::vector<double>;

// Splits CSV text into column names and rows. Rows with the wrong number of cells are skipped.
Table loadCsv(const std::string& text) {   // simple CSV: no quoted commas
    Table t; std::istringstream in(text); std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cells; std::string c; std::istringstream ls(line + ",");
        while (std::getline(ls, c, ',')) cells.push_back(c);
        if (t.cols.empty()) t.cols = cells;
        else if (cells.size() == t.cols.size()) t.rows.push_back(cells);
    }
    if (t.rows.empty()) throw std::runtime_error("No data rows found");
    return t;
}

// Converts text to a number; returns false if the text is not entirely a finite number.
static bool number(const std::string& s, double& v) {
    std::istringstream in(s); in.imbue(std::locale::classic());
    return (in >> v) && (in >> std::ws).eof() && std::isfinite(v);
}

// Turns one cell into model input (fill, clip or one-hot). Returns false if the row must be dropped.
static bool usable(const Column& c, const std::vector<std::string>& r, size_t at, V& x) {
    const std::string& s = r[at]; double v = 0;
    if (!c.categories.empty()) {                       // one-hot; unseen or empty = all zeros
        if (s.empty() && c.drop) return false;
        for (auto& k : c.categories) x.push_back(s == k);
        return true;
    }
    if (!number(s, v)) { if (c.drop) return false; v = c.fill; }
    x.push_back(std::clamp(v, c.lo, c.hi)); return true;
}

// Predicts one prepared row using the stored weights of whichever algorithm the model uses.
static double predictRow(const Model& m, const V& x) {   // x is already scaled
    size_t p = x.size();
    // Squared distance from this row to a point.
    auto dist = [&](const double* c) { double d = 0; for (size_t j = 0; j < p; ++j) d += std::pow(x[j] - c[j], 2); return d; };
    if (m.algo == Network) {                         // 8 sigmoid hidden units, 1 output
        // Sigmoid function.
        auto sig = [](double z) { return 1 / (1 + std::exp(-z)); };
        double out = m.w.at(8 * p + 16);
        for (size_t h = 0; h < 8; ++h) {
            double z = m.w[8 * p + h]; for (size_t j = 0; j < p; ++j) z += m.w[h * p + j] * x[j];
            out += m.w[8 * p + 8 + h] * sig(z);
        }
        return sig(out);
    }
    if (m.algo == KMeans) {
        int best = 0; for (int g = 1; g < 3; ++g) if (dist(&m.w[g * p]) < dist(&m.w[best * p])) best = g;
        return best + 1;
    }
    if (m.algo == TreeReg || m.algo == TreeClass) {
        size_t n = 0; while (m.w[n] >= 0) n = m.w[n + (x[(size_t)m.w[n]] <= m.w[n + 1] ? 2 : 3)];
        return m.w[n + 1];
    }
    if (m.algo == Knn) {
        std::vector<std::pair<double, double>> d;
        for (size_t i = 0; i < m.w.size(); i += p + 1) d.push_back({dist(&m.w[i]), m.w[i + p]});
        size_t k = std::min<size_t>(m.k, d.size()); std::partial_sort(d.begin(), d.begin() + k, d.end());
        double s = 0; for (size_t i = 0; i < k; ++i) s += d[i].second / k; return s;
    }
    if (m.algo == Bayes) {
        double score[2] = {std::log(1 - m.w[0] + 1e-9), std::log(m.w[0] + 1e-9)};
        for (int g = 0; g < 2; ++g) for (size_t j = 0; j < p; ++j) {
            double mu = m.w[1 + g * 2 * p + j], var = m.w[1 + g * 2 * p + p + j];
            score[g] -= 0.5 * (std::log(var) + std::pow(x[j] - mu, 2) / var);
        }
        return 1 / (1 + std::exp(score[0] - score[1]));
    }
    double z = m.w[0];
    for (size_t j = 0; j < p; ++j) z += m.w[j + 1] * x[j];
    if (m.algo == Polynomial) for (size_t j = 0; j < p; ++j) z += m.w[p + j + 1] * x[j] * x[j];
    return m.algo == Logistic ? 1 / (1 + std::exp(-z)) : z + m.ym;
}

// nodes are [feature or -1, threshold or value, left, right]; works for 0/1 targets too
// Builds a decision tree recursively, choosing the split that most reduces the error.
static size_t grow(V& w, const std::vector<V>& X, const V& y, std::vector<size_t> rows, int depth) {
    double sum = 0; for (size_t i : rows) sum += y[i];
    size_t node = w.size(), n = rows.size(); w.insert(w.end(), {-1, sum / n, 0, 0});
    double best = sum * sum / n + 1e-9, cut = 0; int feat = -1;
    for (size_t j = 0; depth > 0 && j < X[0].size(); ++j) {
        std::sort(rows.begin(), rows.end(), [&](size_t a, size_t b) { return X[a][j] < X[b][j]; });
        double left = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            left += y[rows[i]];
            double a = X[rows[i]][j], b = X[rows[i + 1]][j], gain = left * left / (i + 1) + std::pow(sum - left, 2) / (n - i - 1);
            if (a < b && gain > best) { best = gain; feat = j; cut = (a + b) / 2; }
        }
    }
    if (feat < 0) return node;
    std::vector<size_t> l, r; for (size_t i : rows) (X[i][feat] <= cut ? l : r).push_back(i);
    size_t a = grow(w, X, y, l, depth - 1), b = grow(w, X, y, r, depth - 1);
    w[node] = feat; w[node + 1] = cut; w[node + 2] = a; w[node + 3] = b;
    return node;
}

// The main pipeline: split the rows, learn preparation from training rows, train, then score on the other rows.
Result runModel(const Table& t, int target, const Options& o, Model* model) {
    int algo = o.algo; bool cluster = algo == KMeans;
    bool classify = algo == Logistic || algo == Network || algo == TreeClass || algo == Bayes || algo == Knn;
    std::vector<size_t> rows; V y; std::set<std::vector<std::string>> unique; bool binary = !cluster;
    for (size_t i = 0; i < t.rows.size(); ++i) {
        double v = 0;
        if (o.dedup && !unique.insert(t.rows[i]).second) continue;
        if (cluster || number(t.rows[i][target], v)) { rows.push_back(i); y.push_back(v); binary = binary && (v == 0 || v == 1); }
    }
    if (rows.size() < 5) throw std::runtime_error("Need 5+ rows with a numeric target");
    if (classify) for (double v : y) if (v != 0 && v != 1) throw std::runtime_error("Classification target must be 0 or 1");
    std::vector<size_t> order(rows.size()); std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(o.seed));
    size_t nFit = cluster ? rows.size() : rows.size() * 4 / 5;

    if (binary) {                                        // stratified 80/20 split
        std::vector<size_t> fit, test;
        for (int cls = 0; cls < 2; ++cls) {
            std::vector<size_t> g; for (size_t i : order) if (y[i] == cls) g.push_back(i);
            fit.insert(fit.end(), g.begin(), g.begin() + g.size() * 4 / 5); test.insert(test.end(), g.begin() + g.size() * 4 / 5, g.end());
        }
        std::shuffle(fit.begin(), fit.end(), std::mt19937(o.seed + 1));
        nFit = fit.size(); order = fit; order.insert(order.end(), test.begin(), test.end());
    }
    if (o.fold >= 0) {                                   // validation fold taken from training rows; test rows unused
        std::vector<size_t> fit, val;
        for (size_t i = 0; i < nFit; ++i) (i % 5 == (size_t)o.fold ? val : fit).push_back(order[i]);
        nFit = fit.size(); order = fit; order.insert(order.end(), val.begin(), val.end());
    }
    // Strength (0 to 1) of the straight-line relationship between two lists of numbers.
    auto corr = [](const V& a, const V& b) {
        double ma = std::accumulate(a.begin(), a.end(), 0.0) / a.size(), mb = std::accumulate(b.begin(), b.end(), 0.0) / b.size(), ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) { ab += (a[i] - ma) * (b[i] - mb); aa += (a[i] - ma) * (a[i] - ma); bb += (b[i] - mb) * (b[i] - mb); }
        return aa > 0 && bb > 0 ? std::abs(ab) / std::sqrt(aa * bb) : 0.0;
    };
    V fitY; for (size_t i = 0; i < nFit; ++i) fitY.push_back(y[order[i]]);
    std::vector<V> kept; V score;
    Model m; m.algo = algo; std::string skipped; std::vector<size_t> at;
    for (int c : o.features) {
        if (!cluster && c == target) continue;
        Column col; col.name = t.cols[c]; col.drop = o.impute == 0;
        size_t filled = 0, numeric = 0; double v;
        for (auto& r : t.rows) { filled += !r[c].empty(); numeric += number(r[c], v); }
        V seen; std::vector<std::string> cats;
        for (size_t i = 0; i < nFit; ++i) {              // fitted on training rows only
            const std::string& s = t.rows[rows[order[i]]][c];
            if (number(s, v)) seen.push_back(v);
            if (!s.empty() && std::find(cats.begin(), cats.end(), s) == cats.end()) cats.push_back(s);
        }
        if (numeric * 5 >= filled * 4 && !seen.empty()) {
            std::sort(seen.begin(), seen.end());
            col.fill = o.impute == 2 ? (seen[(seen.size() - 1) / 2] + seen[seen.size() / 2]) / 2
                                     : std::accumulate(seen.begin(), seen.end(), 0.0) / seen.size();
            // Returns the value a fraction f of the way through the sorted training values.
            auto q = [&](double f) { return seen[size_t(f * (seen.size() - 1))]; };
            if (o.clip) { double iqr = q(0.75) - q(0.25); if (iqr > 0) { col.lo = q(0.25) - 1.5 * iqr; col.hi = q(0.75) + 1.5 * iqr; } }
        } else if (cats.size() > 1 && cats.size() <= 20) col.categories = cats;
        else { skipped += " " + col.name; continue; }
        V values; double best = 0;
        if (col.categories.empty()) {
            for (size_t i = 0; i < nFit; ++i) { double x; if (!number(t.rows[rows[order[i]]][c], x)) x = col.fill; values.push_back(std::clamp(x, col.lo, col.hi)); }
            auto [mn, mx] = std::minmax_element(values.begin(), values.end());
            bool drop = *mn == *mx;
            if (o.dropCorrelated) for (auto& k : kept) drop = drop || (!k.empty() && corr(k, values) > 0.95);
            if (drop) { skipped += " " + col.name; continue; }
            best = corr(values, fitY);
        } else for (auto& k : col.categories) {
            V hot; for (size_t i = 0; i < nFit; ++i) hot.push_back(t.rows[rows[order[i]]][c] == k);
            best = std::max(best, corr(hot, fitY));
        }
        m.columns.push_back(col); at.push_back(c); kept.push_back(values); score.push_back(best);
    }
    while (!cluster && o.maxFeatures > 0 && m.columns.size() > (size_t)o.maxFeatures) {   // drop the weakest
        size_t i = std::min_element(score.begin(), score.end()) - score.begin();
        skipped += " " + m.columns[i].name; m.columns.erase(m.columns.begin() + i); at.erase(at.begin() + i); score.erase(score.begin() + i);
    }
    if (m.columns.empty()) throw std::runtime_error("Select at least one usable feature");
    std::vector<V> X; V yy; size_t nTrain = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        V x; bool ok = true;
        for (size_t j = 0; j < at.size(); ++j) ok = ok && usable(m.columns[j], t.rows[rows[order[i]]], at[j], x);
        if (ok) { X.push_back(x); yy.push_back(y[order[i]]); nTrain += i < nFit; }
    }
    if (nTrain < 3 || (!cluster && X.size() == nTrain)) throw std::runtime_error("Too few complete rows; try mean or median imputation");
    size_t used = X.size();
    if (o.balance && binary) {                           // oversample the minority class, training rows only
        std::vector<size_t> g[2]; for (size_t i = 0; i < nTrain; ++i) g[(int)yy[i]].push_back(i);
        int few = g[0].size() < g[1].size() ? 0 : 1;
        for (size_t k = 0; !g[few].empty() && k < g[1 - few].size() - g[few].size(); ++k) {
            V x = X[g[few][k % g[few].size()]]; X.insert(X.begin() + nTrain, x); yy.insert(yy.begin() + nTrain, few); ++nTrain;
        }
    }
    size_t p = X[0].size(); m.mean.assign(p, 0); m.sd.assign(p, 0);
    for (size_t i = 0; i < nTrain; ++i) for (size_t j = 0; j < p; ++j) m.mean[j] += X[i][j] / nTrain;
    for (size_t i = 0; i < nTrain; ++i) for (size_t j = 0; j < p; ++j) m.sd[j] += std::pow(X[i][j] - m.mean[j], 2) / nTrain;
    for (double& s : m.sd) s = std::sqrt(s + 1e-8);
    if (o.scale) for (size_t j = 0; j < p; ++j) {
        V v; for (size_t i = 0; i < nTrain; ++i) v.push_back(X[i][j]);
        std::sort(v.begin(), v.end());
        double base = o.scale == 1 ? v.front() : v[v.size() / 2];
        double range = o.scale == 1 ? v.back() - v.front() : v[3 * (v.size() - 1) / 4] - v[(v.size() - 1) / 4];
        m.mean[j] = base; m.sd[j] = range > 0 ? range : 1;
    }
    for (auto& x : X) for (size_t j = 0; j < p; ++j) x[j] = (x[j] - m.mean[j]) / m.sd[j];

    std::vector<V> train(X.begin(), X.begin() + nTrain); V ty(yy.begin(), yy.begin() + nTrain);
    double param = o.param > 0 ? o.param : (algo == Ridge || algo == Lasso) ? 0.1 : 5;
    if (algo == Linear || algo == Logistic || algo == Polynomial) {
        if (algo == Polynomial) for (auto& x : train) for (size_t j = 0; j < p; ++j) x.push_back(x[j] * x[j]);
        size_t q = train[0].size();
        if (algo != Logistic) m.ym = std::accumulate(ty.begin(), ty.end(), 0.0) / nTrain;
        Matrix A(nTrain, q + 1); V b(nTrain); m.w.assign(q + 1, 0);
        for (size_t i = 0; i < nTrain; ++i) {
            A.setElements(i, 0, 1); for (size_t j = 0; j < q; ++j) A.setElements(i, j + 1, train[i][j]);
            b[i] = ty[i] - m.ym;
        }
        GradientDescent gd;
        if (algo == Linear) gd.gradientDescent(A, b, m.w, 0.05, 2000);
        else for (int it = 0; it < 3000; ++it) {
            V h = gd.hypothesis(A, m.w), g(q + 1, 0);
            for (size_t i = 0; i < nTrain; ++i) {
                double e = (algo == Logistic ? 1 / (1 + std::exp(-h[i])) : h[i]) - b[i];
                for (size_t j = 0; j <= q; ++j) g[j] += e * A(i, j) / nTrain;
            }
            for (size_t j = 0; j <= q; ++j) m.w[j] -= (algo == Logistic ? 0.1 : 0.03) * g[j];
        }
    } else if (algo == Ridge || algo == Lasso) {          // coordinate descent
        m.ym = std::accumulate(ty.begin(), ty.end(), 0.0) / nTrain; m.w.assign(p + 1, 0);
        V res(nTrain); for (size_t i = 0; i < nTrain; ++i) res[i] = ty[i] - m.ym;
        for (int it = 0; it < 500; ++it) for (size_t j = 0; j < p; ++j) {
            double rho = 0, z = 0, old = m.w[j + 1];
            for (size_t i = 0; i < nTrain; ++i) { rho += train[i][j] * (res[i] + old * train[i][j]) / nTrain; z += train[i][j] * train[i][j] / nTrain; }
            double next = algo == Ridge ? rho / (z + param) : std::copysign(std::max(std::abs(rho) - param, 0.0), rho) / (z + 1e-12);
            for (size_t i = 0; i < nTrain; ++i) res[i] -= (next - old) * train[i][j];
            m.w[j + 1] = next;
        }
    } else if (algo == TreeReg || algo == TreeClass) {
        std::vector<size_t> all(nTrain); std::iota(all.begin(), all.end(), 0);
        grow(m.w, train, ty, all, (int)param);
    } else if (algo == Knn) {
        m.k = (int)std::max(param, 1.0);
        for (size_t i = 0; i < nTrain; ++i) { m.w.insert(m.w.end(), train[i].begin(), train[i].end()); m.w.push_back(ty[i]); }
    } else if (algo == Bayes) {
        m.w.assign(1 + 4 * p, 0); double count[2] = {0, 0};
        for (double v : ty) ++count[(int)v];
        if (!count[0] || !count[1]) throw std::runtime_error("Training rows contain only one class");
        m.w[0] = count[1] / nTrain;
        for (size_t i = 0; i < nTrain; ++i) for (size_t j = 0; j < p; ++j) m.w[1 + (int)ty[i] * 2 * p + j] += train[i][j] / count[(int)ty[i]];
        for (size_t i = 0; i < nTrain; ++i) for (size_t j = 0; j < p; ++j) {
            int g = ty[i]; m.w[1 + g * 2 * p + p + j] += std::pow(train[i][j] - m.w[1 + g * 2 * p + j], 2) / count[g];
        }
        for (int g = 0; g < 2; ++g) for (size_t j = 0; j < p; ++j) m.w[1 + g * 2 * p + p + j] += 1e-3;
    } else if (cluster) {
        for (int g = 0; g < 3; ++g) m.w.insert(m.w.end(), train[g].begin(), train[g].end());
        for (int it = 0; it < 100; ++it) {
            V sum(3 * p, 0); int n[3] = {0, 0, 0};
            for (auto& x : train) { int g = predictRow(m, x) - 1; ++n[g]; for (size_t j = 0; j < p; ++j) sum[g * p + j] += x[j]; }
            for (size_t j = 0; j < 3 * p; ++j) if (n[j / p]) m.w[j] = sum[j] / n[j / p];
        }
    } else {                                              // your NeuralNetwork
        std::vector<V> tg; for (double v : ty) tg.push_back({v});
        NeuralNetwork nn(p, 8, 1, 0.1); nn.reseed(o.seed); nn.train(train, tg, 300); m.w = nn.flatWeights();
    }

    Result r; std::ostringstream out, data;
    out << "Rows used: " << used << " of " << t.rows.size() << "\nFeatures:";
    for (auto& c : m.columns) out << ' ' << c.name << (c.categories.empty() ? "" : "(encoded)");
    if (!skipped.empty()) out << "\nSkipped:" << skipped;
    out << "\nSeed: " << o.seed << "\n";
    if (cluster) {
        r.predicted.assign(3, 0); double inertia = 0;
        for (auto& x : X) { int g = predictRow(m, x) - 1; ++r.predicted[g]; for (size_t j = 0; j < p; ++j) inertia += std::pow(x[j] - m.w[g * p + j], 2); }
        for (int g = 0; g < 3; ++g) out << "Cluster " << g + 1 << ": " << r.predicted[g] << " rows\n";
        out << "Inertia: " << inertia << "\n";
    } else {
        for (size_t i = nTrain; i < X.size(); ++i) { r.actual.push_back(yy[i]); r.predicted.push_back(predictRow(m, X[i])); }
        size_t n = r.actual.size(); double ae = 0, se = 0, tot = 0, avg = std::accumulate(r.actual.begin(), r.actual.end(), 0.0) / n;
        int c[2][2] = {{0, 0}, {0, 0}};
        for (size_t i = 0; i < n; ++i) {
            double a = r.actual[i], e = r.predicted[i] - a;
            ae += std::abs(e); se += e * e; tot += (a - avg) * (a - avg);
            if (classify) ++c[a == 1][r.predicted[i] >= 0.5];
        }
        out << "Test rows: " << n << "\n";
        if (classify) {
            double tp = c[1][1], pr = tp ? tp / (tp + c[0][1]) : 0, re = tp ? tp / (tp + c[1][0]) : 0;
            r.accuracy = (c[0][0] + tp) / n; r.f1 = tp ? 2 * pr * re / (pr + re) : 0;
            out << "Accuracy: " << (c[0][0] + tp) / n << "\nPrecision: " << pr << "\nRecall: " << re << "\nF1: " << (tp ? 2 * pr * re / (pr + re) : 0)
                << "\nConfusion (TN FP / FN TP): " << c[0][0] << ' ' << c[0][1] << " / " << c[1][0] << ' ' << c[1][1] << "\n";
        } else { r.mae = ae / n; r.rmse = std::sqrt(se / n); out << "MAE: " << ae / n << "\nRMSE: " << std::sqrt(se / n) << "\n"; if (tot > 0) out << "R2: " << 1 - se / tot << "\n"; }
        data << nTrain << ' ' << n << ' ' << p << "\n";
        for (size_t i = 0; i < X.size(); ++i) { for (double v : X[i]) data << v << ' '; data << yy[i] << "\n"; }
    }
    if (model) *model = m;
    r.report = out.str(); r.data = data.str();
    return r;
}

// Writes a model and its preparation steps as text.
std::string saveModel(const Model& m) {
    if (m.algo < 0) throw std::runtime_error("Train a built-in model first");
    std::ostringstream o; o.precision(17);
    o << "CAMS3\n" << m.algo << ' ' << m.k << ' ' << m.ym << ' ' << m.columns.size() << "\n";
    for (auto& c : m.columns) { o << c.name << "\n" << c.fill << ' ' << c.drop << ' ' << c.lo << ' ' << c.hi << ' ' << c.categories.size() << "\n"; for (auto& k : c.categories) o << k << "\n"; }
    for (const V* v : {&m.mean, &m.sd, &m.w}) { o << v->size(); for (double d : *v) o << ' ' << d; o << "\n"; }
    return o.str();
}

// Reads saved model text, including the two older formats.
Model loadModel(const std::string& text) {
    std::istringstream in(text); std::string magic, line; Model m; size_t n = 0;
    // Stops loading if the file is damaged.
    auto check = [&] { if (!in || n > 2000000) throw std::runtime_error("Not a valid model file"); };
    in >> magic >> m.algo >> m.k >> m.ym; if (magic != "CAMS1") { in >> n; check(); }
    if (magic == "CAMS1") {                             // oldest layout: algo, feature count, ym
        size_t p = m.k; m.k = 5; m.columns.resize(n = 0); std::istringstream old(text); old >> magic >> m.algo >> p >> m.ym; std::getline(old, line);
        if (!old || !p || p > 10000) throw std::runtime_error("Not a valid model file");
        m.columns.resize(p); for (auto& c : m.columns) std::getline(old, c.name);
        // Reads a known number of values from an old-format file.
        auto read = [&](V& v, size_t count) { v.resize(count); for (double& d : v) old >> d; };
        read(m.mean, p); read(m.sd, p); read(m.w, m.algo == KMeans ? 3 * p : p + 1);
        if (!old) throw std::runtime_error("Model file is incomplete");
        return m;
    }
    if (magic != "CAMS2" && magic != "CAMS3") throw std::runtime_error("Not a model file");
    std::getline(in, line); m.columns.resize(n);
    for (auto& c : m.columns) {
        std::getline(in, c.name); in >> c.fill >> c.drop; if (magic == "CAMS3") in >> c.lo >> c.hi; in >> n; check(); std::getline(in, line);
        c.categories.resize(n); for (auto& k : c.categories) std::getline(in, k);
    }
    for (V* v : {&m.mean, &m.sd, &m.w}) { in >> n; check(); v->resize(n); for (double& d : *v) in >> d; }
    check(); return m;      // open only model files you trust
}

// Applies a saved model to every row of a table.
std::vector<double> predict(const Model& m, const Table& t) {
    std::vector<size_t> at;
    for (auto& c : m.columns) {
        at.push_back(std::find(t.cols.begin(), t.cols.end(), c.name) - t.cols.begin());
        if (at.back() == t.cols.size()) throw std::runtime_error("Dataset is missing column " + c.name);
    }
    V result;
    for (auto& r : t.rows) {
        V x; bool ok = true;
        for (size_t j = 0; j < at.size(); ++j) ok = ok && usable(m.columns[j], r, at[j], x);
        if (ok) for (size_t j = 0; j < x.size(); ++j) x[j] = (x[j] - m.mean.at(j)) / m.sd.at(j);
        result.push_back(ok ? predictRow(m, x) : NAN);
    }
    return result;
}

// Scores each candidate with 5-fold cross-validation, returns a leaderboard and the best settings.
std::string autoML(const Table& t, int target, const Options& base, int metric, int seconds, const std::atomic<bool>& stop, Options& best) {
    bool binary = true; double v;
    for (auto& r : t.rows) if (number(r[target], v)) binary = binary && (v == 0 || v == 1);
    std::vector<std::pair<int, double>> grid;
    if (binary) grid = {{Logistic, 0}, {Bayes, 0}, {TreeClass, 3}, {TreeClass, 6}, {Knn, 3}, {Knn, 7}, {Knn, 15}, {Network, 0}};
    else grid = {{Linear, 0}, {Ridge, 0.01}, {Ridge, 0.1}, {Ridge, 1}, {Lasso, 0.01}, {Lasso, 0.1}, {Polynomial, 0}, {TreeReg, 3}, {TreeReg, 6}};
    const char* names[] = {"Linear", "Logistic", "Network", "KMeans", "Ridge", "Lasso", "Polynomial", "Tree", "Tree", "KNN", "Bayes"};
    std::vector<std::pair<double, std::string>> board; double top = -1e300;
    auto start = std::chrono::steady_clock::now();
    for (auto [algo, param] : grid) {
        if (stop || std::chrono::steady_clock::now() - start > std::chrono::seconds(seconds)) break;
        try {
            Options o = base; o.algo = algo; o.param = param; double s = 0;
            for (o.fold = 0; o.fold < 5; ++o.fold) {
                Result r = runModel(t, target, o);
                s += (binary ? (metric ? r.accuracy : r.f1) : -(metric ? r.rmse : r.mae)) / 5;
            }
            std::ostringstream line; line << names[algo] << " (param " << param << "): " << std::abs(s);
            board.push_back({s, line.str()});
            if (s > top) { top = s; best = o; best.fold = -1; }
        } catch (const std::exception&) {}              // candidate cannot run on this data
    }
    if (board.empty()) throw std::runtime_error("AutoML could not train any candidate");
    std::sort(board.rbegin(), board.rend());
    std::string out = std::string("AutoML leaderboard, 5-fold CV ") + (binary ? (metric ? "accuracy" : "F1") : (metric ? "RMSE" : "MAE"))
        + " (" + std::to_string(board.size()) + " of " + std::to_string(grid.size()) + " candidates)\n";
    for (size_t i = 0; i < board.size(); ++i) out += std::to_string(i + 1) + ". " + board[i].second + "\n";
    return out;
}
