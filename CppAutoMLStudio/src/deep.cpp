#include "deep.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>
namespace {
using V = std::vector<double>;
struct Mat { size_t r = 0, c = 0; V v; Mat() = default; Mat(size_t r, size_t c) : r(r), c(c), v(r * c, 0) {}
    double* row(size_t i) { return &v[i * c]; } };
struct Node { Layer l; size_t h, w, ch; V W, b, mW, vW, mb, vb, gW, gb; Mat in, out; std::vector<size_t> arg; };
using Graph = std::vector<std::vector<std::pair<size_t, double>>>;

// Squared distance between two rows of length n.
double dist(const double* a, const double* b, size_t n) { double d = 0; for (size_t j = 0; j < n; ++j) d += (a[j] - b[j]) * (a[j] - b[j]); return d; }

// Links each row to its 5 most similar rows and normalises the weights (the graph used by GCN layers).
Graph buildGraph(Mat& X) {
    std::vector<std::vector<size_t>> n(X.r);
    for (size_t i = 0; i < X.r; ++i) {
        std::vector<std::pair<double, size_t>> d;
        for (size_t j = 0; j < X.r; ++j) if (i != j) d.push_back({dist(X.row(i), X.row(j), X.c), j});
        size_t k = std::min<size_t>(5, d.size()); std::partial_sort(d.begin(), d.begin() + k, d.end());
        n[i].push_back(i);
        for (size_t a = 0; a < k; ++a) { n[i].push_back(d[a].second); n[d[a].second].push_back(i); }
    }
    for (auto& e : n) { std::sort(e.begin(), e.end()); e.erase(std::unique(e.begin(), e.end()), e.end()); }
    Graph g(X.r);
    for (size_t i = 0; i < X.r; ++i) for (size_t j : n[i]) g[i].push_back({j, 1 / std::sqrt(double(n[i].size()) * n[j].size())});
    return g;
}
// Mixes each row with its neighbours (the graph is symmetric, so this also serves the backward pass).
Mat spread(const Graph& g, Mat& M) {
    Mat o(M.r, M.c);
    for (size_t i = 0; i < M.r; ++i) for (auto [j, a] : g[i]) for (size_t c = 0; c < M.c; ++c) o.row(i)[c] += a * M.row(j)[c];
    return o;
}
// Runs one layer forwards and remembers what the backward pass needs.
Mat forward(Node& n, const Mat& x, const Graph& g) {
    n.in = x; int t = n.l.type; size_t N = x.r;
    if (t == LDense || t == LGcn) {
        size_t u = n.l.units; Mat o(N, u);
        for (size_t i = 0; i < N; ++i) for (size_t j = 0; j < x.c; ++j) { double a = x.v[i * x.c + j]; for (size_t k = 0; k < u; ++k) o.v[i * u + k] += a * n.W[j * u + k]; }
        if (t == LGcn) o = spread(g, o);
        for (size_t i = 0; i < N; ++i) for (size_t k = 0; k < u; ++k) o.v[i * u + k] += n.b[k];
        return n.out = o;
    }
    if (t == LConv) {                                   // 3x3 filters, no padding
        size_t H = n.h - 2, W = n.w - 2, F = n.l.units; Mat o(N, H * W * F);
        for (size_t i = 0; i < N; ++i) for (size_t r = 0; r < H; ++r) for (size_t c = 0; c < W; ++c) for (size_t f = 0; f < F; ++f) {
            double s = n.b[f];
            for (size_t a = 0; a < 3; ++a) for (size_t b = 0; b < 3; ++b) for (size_t q = 0; q < n.ch; ++q)
                s += x.v[i * x.c + ((r + a) * n.w + c + b) * n.ch + q] * n.W[((f * 3 + a) * 3 + b) * n.ch + q];
            o.v[i * o.c + (r * W + c) * F + f] = s;
        }
        return n.out = o;
    }
    if (t == LPool) {                                   // 2x2 max pooling
        size_t H = n.h / 2, W = n.w / 2; Mat o(N, H * W * n.ch); n.arg.assign(o.v.size(), 0);
        for (size_t i = 0; i < N; ++i) for (size_t r = 0; r < H; ++r) for (size_t c = 0; c < W; ++c) for (size_t q = 0; q < n.ch; ++q) {
            size_t best = i * x.c + (2 * r * n.w + 2 * c) * n.ch + q;
            for (size_t a = 0; a < 2; ++a) for (size_t b = 0; b < 2; ++b) { size_t p = i * x.c + ((2 * r + a) * n.w + 2 * c + b) * n.ch + q; if (x.v[p] > x.v[best]) best = p; }
            size_t at = i * o.c + (r * W + c) * n.ch + q; o.v[at] = x.v[best]; n.arg[at] = best;
        }
        return n.out = o;
    }
    Mat o = x;                                          // activation functions
    for (double& a : o.v) a = t == LRelu ? std::max(a, 0.0) : t == LLeaky ? (a > 0 ? a : 0.01 * a) : t == LSigmoid ? 1 / (1 + std::exp(-a)) : std::tanh(a);
    return n.out = o;
}
// Takes the error arriving from the next layer, stores weight gradients and returns the error for the previous layer.
Mat backward(Node& n, Mat d, const Graph& g) {
    int t = n.l.type; Mat& x = n.in; Mat o(x.r, x.c);
    std::fill(n.gW.begin(), n.gW.end(), 0); std::fill(n.gb.begin(), n.gb.end(), 0);
    if (t == LDense || t == LGcn) {
        size_t u = n.l.units;
        for (size_t i = 0; i < d.r; ++i) for (size_t k = 0; k < u; ++k) n.gb[k] += d.v[i * u + k];
        if (t == LGcn) d = spread(g, d);
        for (size_t i = 0; i < x.r; ++i) for (size_t j = 0; j < x.c; ++j) for (size_t k = 0; k < u; ++k) {
            n.gW[j * u + k] += x.v[i * x.c + j] * d.v[i * u + k]; o.v[i * x.c + j] += d.v[i * u + k] * n.W[j * u + k];
        }
    } else if (t == LConv) {
        size_t H = n.h - 2, W = n.w - 2, F = n.l.units;
        for (size_t i = 0; i < x.r; ++i) for (size_t r = 0; r < H; ++r) for (size_t c = 0; c < W; ++c) for (size_t f = 0; f < F; ++f) {
            double e = d.v[i * d.c + (r * W + c) * F + f]; n.gb[f] += e;
            for (size_t a = 0; a < 3; ++a) for (size_t b = 0; b < 3; ++b) for (size_t q = 0; q < n.ch; ++q) {
                size_t p = i * x.c + ((r + a) * n.w + c + b) * n.ch + q, k = ((f * 3 + a) * 3 + b) * n.ch + q;
                n.gW[k] += e * x.v[p]; o.v[p] += e * n.W[k];
            }
        }
    } else if (t == LPool) for (size_t i = 0; i < d.v.size(); ++i) o.v[n.arg[i]] += d.v[i];
    else for (size_t i = 0; i < d.v.size(); ++i) {
        double a = x.v[i], y = n.out.v[i];
        o.v[i] = d.v[i] * (t == LRelu ? (a > 0) : t == LLeaky ? (a > 0 ? 1 : 0.01) : t == LSigmoid ? y * (1 - y) : 1 - y * y);
    }
    return o;
}
// Adam optimiser step for one set of weights.
void adam(V& w, V& g, V& m, V& v, double rate, int step) {
    for (size_t i = 0; i < w.size(); ++i) {
        m[i] = 0.9 * m[i] + 0.1 * g[i]; v[i] = 0.999 * v[i] + 0.001 * g[i] * g[i];
        w[i] -= rate * (m[i] / (1 - std::pow(0.9, step))) / (std::sqrt(v[i] / (1 - std::pow(0.999, step))) + 1e-8);
    }
}
}

// Builds the chosen architecture, trains it on the training rows and reports accuracy on the rest.
std::string trainDeep(std::vector<V> X, const std::vector<int>& y, size_t nTrain, int classes,
                      const std::vector<Layer>& layers, int head, int epochs, double rate, unsigned seed) {
    size_t N = X.size(), d = X.at(0).size();
    if (N > 5000 || d > 1024) throw std::runtime_error("Limit: 5000 rows and 1024 features");
    Mat data(N, d); for (size_t i = 0; i < N; ++i) std::copy(X[i].begin(), X[i].end(), data.row(i));
    size_t side = std::lround(std::sqrt(double(d))), h = 1, w = 1, ch = d;
    if (side >= 4 && side * side == d) { h = w = side; ch = 1; }          // square inputs are treated as images
    std::vector<Layer> all = layers; all.push_back({LDense, classes});    // output layer is added automatically
    std::vector<Node> net; std::mt19937 rng(seed); bool graph = false;
    std::ostringstream shape; shape << "Layer sizes: " << d;
    for (auto& l : all) {
        Node n{l, h, w, ch}; size_t in = h * w * ch, nw = 0, nb = 0;
        if ((l.type <= LGcn && l.type != LPool) && (l.units < 1 || l.units > 256)) throw std::runtime_error("Units must be 1 to 256");
        if (l.type == LDense || l.type == LGcn) { nw = in * l.units; nb = l.units; h = w = 1; ch = l.units; graph = graph || l.type == LGcn; }
        if (l.type == LConv) { if (h < 3 || w < 3) throw std::runtime_error("Conv needs a square image input (for example 64 pixel columns)"); nw = 9 * ch * l.units; nb = l.units; h -= 2; w -= 2; ch = l.units; }
        if (l.type == LPool) { if (h < 2 || w < 2) throw std::runtime_error("Pooling needs an image at least 2x2"); h /= 2; w /= 2; }
        std::normal_distribution<double> init(0, std::sqrt(2.0 / (l.type == LConv ? 9.0 * n.ch : double(in))));
        n.W.resize(nw); for (double& a : n.W) a = init(rng);
        n.b.assign(nb, 0); n.mW = n.vW = n.gW = V(nw, 0); n.mb = n.vb = n.gb = V(nb, 0);
        net.push_back(n); shape << " -> " << h * w * ch;
    }
    Graph g = graph ? buildGraph(data) : Graph{};
    double loss = 0; Mat out, features;
    for (int step = 1; step <= epochs + 1; ++step) {
        out = data;
        for (size_t l = 0; l < net.size(); ++l) { if (l + 1 == net.size()) features = out; out = forward(net[l], out, g); }
        if (step > epochs) break;                        // last pass is for evaluation only
        Mat grad(N, classes); loss = 0;
        for (size_t i = 0; i < nTrain; ++i) {            // softmax + cross-entropy on training rows
            double* o = out.row(i); double top = *std::max_element(o, o + classes), sum = 0;
            V p(classes); for (int c = 0; c < classes; ++c) sum += p[c] = std::exp(o[c] - top);
            for (int c = 0; c < classes; ++c) grad.row(i)[c] = (p[c] / sum - (y[i] == c)) / nTrain;
            loss -= std::log(p[y[i]] / sum + 1e-12) / nTrain;
        }
        for (size_t l = net.size(); l-- > 0;) { grad = backward(net[l], grad, g); adam(net[l].W, net[l].gW, net[l].mW, net[l].vW, rate, step); adam(net[l].b, net[l].gb, net[l].mb, net[l].vb, rate, step); }
    }
    size_t hit = 0; double confidence = 0;
    for (size_t i = nTrain; i < N; ++i) {
        V score(classes, 0);
        if (head == 0) for (int c = 0; c < classes; ++c) score[c] = out.row(i)[c];
        else {                                           // vote of the 7 nearest training rows
            std::vector<std::pair<double, size_t>> near;
            for (size_t j = 0; j < nTrain; ++j) near.push_back({dist(features.row(i), features.row(j), features.c), j});
            size_t k = std::min<size_t>(7, near.size()); std::partial_sort(near.begin(), near.begin() + k, near.end());
            for (size_t a = 0; a < k; ++a) score[y[near[a].second]] += 1.0 / k;
        }
        auto best = std::max_element(score.begin(), score.end()); hit += best - score.begin() == y[i];
        if (head == 2) { double sum = 0; for (double s : score) sum += std::exp(s); confidence += std::exp(*best) / sum / (N - nTrain); }
    }
    std::ostringstream r;
    r << shape.str() << "\nTraining loss: " << loss << "\nTest rows: " << N - nTrain << "\nAccuracy: " << double(hit) / (N - nTrain) << "\n";
    if (head == 2) r << "Mean softmax confidence after KNN: " << confidence << "\n";
    return r.str();
}
