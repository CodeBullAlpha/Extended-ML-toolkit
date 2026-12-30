#include "engine.h"
#include "labs.h"
#include "store.h"
#include "studio_code.h"
#include <cmath>
#include <cstdio>
#define CHECK(x) if (!(x)) { std::printf("FAILED line %d algo %d: %s\n", __LINE__, o.algo, #x); return 1; }
// Automated checks for algorithms, saving and loading, AutoML, the database and the Code Studio template.
int main(int argc, char** argv) {
    QCoreApplication app(argc, argv);
    {   // three-class images: each class lights a different row
        std::vector<std::vector<double>> X; std::vector<int> y;
        for (int i = 0; i < 60; ++i) { std::vector<double> x(36, 0); for (int c = 0; c < 6; ++c) x[(i % 3) * 12 + c] = 1; X.push_back(x); y.push_back(i % 3); }
        std::vector<Layer> net = {{LConv, 4}, {LRelu, 0}, {LPool, 0}, {LDense, 8}, {LTanh, 0}, {LGcn, 8}, {LLeaky, 0}};
        for (int head = 0; head < 3; ++head)
            if (trainDeep(X, y, 45, 3, net, head, 150, 0.02, 1).find("Accuracy: 1\n") == std::string::npos) { std::puts("FAILED deep"); return 1; }
        if (qLearn(std::vector<bool>(25, false), 1)[23] != 3) { std::puts("FAILED q-learning"); return 1; }
    }
    std::string a = "x,colour,y\n", b = a;
    for (int i = 0; i < 60; ++i) {
        std::string x = i % 17 == 3 ? "" : std::to_string(i), c = i % 2 ? "red" : "blue";
        a += x + "," + c + "," + std::to_string(2 * i + 1) + "\n"; b += x + "," + c + "," + std::to_string(i >= 30) + "\n";
    }
    Table reg = loadCsv(a), cls = loadCsv(b);
    Options o; o.features = {0, 1}; o.impute = 2; std::string data;
    for (int algo = 0; algo <= Bayes; ++algo) {
        o.algo = algo; Model m;
        bool classify = algo == Logistic || algo == Network || algo == TreeClass || algo == Knn || algo == Bayes;
        const Table& t = classify ? cls : reg;
        Result r = runModel(t, 2, o, &m); CHECK(!r.report.empty());
        if (algo == Linear) data = r.data;
        auto p = predict(loadModel(saveModel(m)), t); CHECK(p.size() == 60 && !std::isnan(p[3]));
        if (classify) { CHECK(p[0] < 0.5 && p[59] > 0.5); }
        else if (algo != KMeans) { CHECK(std::abs(p[50] - 101) < 8); }
    }
    o.algo = Logistic; o.clip = o.dedup = o.balance = o.dropCorrelated = true; o.scale = 2; o.maxFeatures = 1;
    Model pm; runModel(cls, 2, o, &pm); CHECK(pm.columns.size() == 1 && predict(loadModel(saveModel(pm)), cls).size() == 60);
    std::atomic<bool> stop{false}; Options best; CHECK(autoML(cls, 2, o, 0, 60, stop, best).find("1.") != std::string::npos);
    CHECK(loadModel("CAMS1\n0 1 2\nx\n0\n1\n0 3\n").columns.size() == 1);
    bool rejected = false; try { loadModel("junk"); } catch (const std::exception&) { rejected = true; }
    CHECK(rejected);
    QTemporaryDir dir;
    CHECK(openStore(dir.path()) && record("h", "a", "t", 1, "r"));
    // Writes a test file into the temporary folder.
    auto put = [&](const char* n, const QByteArray& x) { QFile f(dir.filePath(n)); return f.open(QIODevice::WriteOnly) && f.write(x) == x.size(); };
    CHECK(put("model.cpp", kTemplate) && put("harness.cpp", kHarness) && put("data.txt", QByteArray::fromStdString(data)));
    QProcess g; g.setWorkingDirectory(dir.path()); g.start("g++", {"-std=c++20", "harness.cpp", "-o", "model.exe"});
    CHECK(g.waitForFinished(60000) && g.exitCode() == 0);
    g.start(dir.filePath("model.exe"), QStringList{}); CHECK(g.waitForFinished(10000) && g.readAll().contains("MAE"));
    std::puts("all tests passed");
}
