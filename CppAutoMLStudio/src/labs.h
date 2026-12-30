#pragma once
#include <QtWidgets>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include "deep.h"
#include "engine.h"

// Draws the architecture as a row of boxes: input, each chosen layer, then the output head.
struct Diagram : QWidget {
    QStringList boxes;
    // Called by Qt to repaint the boxes and arrows.
    void paintEvent(QPaintEvent*) override {
        QPainter g(this); g.setRenderHint(QPainter::Antialiasing);
        double step = double(width()) / std::max<int>(boxes.size(), 1);
        for (int i = 0; i < boxes.size(); ++i) {
            QRectF r(i * step + 6, 20, step - 18, height() - 40);
            g.setPen(QColor("#4f8cff")); g.setBrush(QColor("#2a3142")); g.drawRoundedRect(r, 8, 8);
            g.setPen(Qt::white); g.drawText(r, Qt::AlignCenter | Qt::TextWordWrap, boxes[i]);
            if (i + 1 < boxes.size()) g.drawText(QPointF(r.right() + 1, r.center().y()), "→");
        }
    }
};

// Network Builder tab: choose layers and output, then train on the loaded data (any number of classes).
inline QWidget* makeBuilder(std::function<std::pair<Table, std::vector<int>>()> source) {
    auto* w = new QWidget; auto* lay = new QVBoxLayout(w); auto layers = std::make_shared<std::vector<Layer>>();
    auto* type = new QComboBox; type->addItems({"Dense", "Conv 3x3", "Max pool", "GCN", "ReLU", "Leaky ReLU", "Sigmoid", "Tanh"});
    auto* units = new QSpinBox; units->setRange(1, 256); units->setValue(16); units->setPrefix("Units ");
    auto* head = new QComboBox; head->addItems({"Output: Softmax", "Output: KNN", "Output: KNN then Softmax"});
    auto* epochs = new QSpinBox; epochs->setRange(1, 2000); epochs->setValue(150); epochs->setPrefix("Epochs ");
    auto* target = new QLineEdit; target->setPlaceholderText("Target column name, e.g. weather");
    auto* add = new QPushButton("Add layer"); auto* remove = new QPushButton("Remove selected"); auto* up = new QPushButton("Move left"); auto* train = new QPushButton("Train network");
    auto* list = new QListWidget; auto* diagram = new Diagram; diagram->setMinimumHeight(130); auto* out = new QPlainTextEdit; out->setReadOnly(true);
    type->setToolTip("Layer to add."); units->setToolTip("Neurons (Dense, GCN) or filters (Conv)."); add->setToolTip("Add this layer to the end.");
    remove->setToolTip("Delete the highlighted layer."); up->setToolTip("Move the highlighted layer earlier."); train->setToolTip("Train on 80% of rows, test on 20%.");
    head->setToolTip("How the final class is chosen."); epochs->setToolTip("Training passes over the data.");
    auto* bar = new QHBoxLayout; for (QWidget* x : {(QWidget*)type, (QWidget*)units, (QWidget*)add, (QWidget*)remove, (QWidget*)up}) bar->addWidget(x);
    auto* bar2 = new QHBoxLayout; bar2->addWidget(target, 1); for (QWidget* x : {(QWidget*)head, (QWidget*)epochs, (QWidget*)train}) bar2->addWidget(x);
    lay->addLayout(bar); lay->addWidget(diagram); lay->addWidget(list, 1); lay->addLayout(bar2); lay->addWidget(out, 1);
    // Rebuilds the list and diagram after any change.
    auto refresh = [=] {
        list->clear(); diagram->boxes = {"Input\n(ticked features)"};
        for (auto& l : *layers) {
            QString name = type->itemText(l.type); if (l.type == LDense || l.type == LConv || l.type == LGcn) name += QString("\n%1").arg(l.units);
            list->addItem(QString(name).replace('\n', ' ')); diagram->boxes << name;
        }
        diagram->boxes << "Dense\n(classes)" << head->currentText().mid(8); diagram->update();
    };
    refresh();
    QObject::connect(head, &QComboBox::currentIndexChanged, w, refresh);
    QObject::connect(add, &QPushButton::clicked, w, [=] { if (layers->size() < 12) layers->push_back({type->currentIndex(), units->value()}); refresh(); });
    QObject::connect(remove, &QPushButton::clicked, w, [=] { int i = list->currentRow(); if (i >= 0) layers->erase(layers->begin() + i); refresh(); });
    QObject::connect(up, &QPushButton::clicked, w, [=] { int i = list->currentRow(); if (i > 0) std::swap((*layers)[i], (*layers)[i - 1]); refresh(); list->setCurrentRow(std::max(i - 1, 0)); });
    // Prepares numeric features and class labels, then trains on a background thread.
    QObject::connect(train, &QPushButton::clicked, w, [=] {
        auto [t, ticked] = source();
        int tc = std::find(t.cols.begin(), t.cols.end(), target->text().trimmed().toStdString()) - t.cols.begin();
        if (tc == (int)t.cols.size()) { out->setPlainText("Load a CSV on the Models tab and type the exact target column name."); return; }
        std::vector<int> cols; QStringList used;
        for (int c : ticked) {
            bool numeric = c != tc; for (auto& r : t.rows) { bool ok; QString::fromStdString(r[c]).toDouble(&ok); numeric = numeric && ok; }
            if (numeric) { cols.push_back(c); used << QString::fromStdString(t.cols[c]); }
        }
        std::set<std::string> names; for (auto& r : t.rows) names.insert(r[tc]);
        if (cols.empty() || names.size() < 2 || names.size() > 50 || t.rows.size() < 10) { out->setPlainText("Need numeric ticked features, 2 to 50 classes and 10+ rows."); return; }
        std::vector<size_t> order(t.rows.size()); std::iota(order.begin(), order.end(), 0); std::shuffle(order.begin(), order.end(), std::mt19937(42));
        size_t nTrain = order.size() * 4 / 5;
        std::vector<std::vector<double>> X; std::vector<int> y;
        for (size_t i : order) {
            X.emplace_back(); for (int c : cols) X.back().push_back(std::stod(t.rows[i][c]));
            y.push_back(std::distance(names.begin(), names.find(t.rows[i][tc])));
        }
        for (size_t j = 0; j < cols.size(); ++j) {       // scaling learned from training rows only
            double mean = 0, var = 0; for (size_t i = 0; i < nTrain; ++i) mean += X[i][j] / nTrain;
            for (size_t i = 0; i < nTrain; ++i) var += (X[i][j] - mean) * (X[i][j] - mean) / nTrain;
            for (auto& x : X) x[j] = (x[j] - mean) / std::sqrt(var + 1e-8);
        }
        train->setEnabled(false); out->setPlainText("Training...");
        auto result = std::make_shared<QString>("Features used: " + used.join(", ") + "\n");
        QThread* job = QThread::create([=, ls = *layers, h = head->currentIndex(), e = epochs->value(), k = (int)names.size()] {
            try { *result += QString::fromStdString(trainDeep(X, y, nTrain, k, ls, h, e, 0.01, 42)); } catch (const std::exception& ex) { *result = ex.what(); }
        });
        QObject::connect(job, &QThread::finished, w, [=] { out->setPlainText(*result); train->setEnabled(true); job->deleteLater(); });
        job->start();
    });
    return w;
}

// Q-learning on a 5x5 grid: returns the best action (0 up, 1 down, 2 left, 3 right) for every cell.
inline std::vector<int> qLearn(const std::vector<bool>& wall, unsigned seed) {
    double q[25][4] = {}; std::mt19937 rng(seed);
    // Next cell after an action; walls and edges keep the agent where it is.
    auto move = [&](int s, int a) {
        int r = s / 5 + (a == 1) - (a == 0), c = s % 5 + (a == 3) - (a == 2);
        return r < 0 || r > 4 || c < 0 || c > 4 || wall[r * 5 + c] ? s : r * 5 + c;
    };
    for (int episode = 0; episode < 3000; ++episode) {
        int s = 0;
        for (int step = 0; step < 100 && s != 24; ++step) {
            int a = rng() % 10 == 0 ? rng() % 4 : std::max_element(q[s], q[s] + 4) - q[s];   // explore 10% of the time
            int n = move(s, a);
            double reward = n == 24 ? 100 : -1, future = n == 24 ? 0 : *std::max_element(q[n], q[n] + 4);
            q[s][a] += 0.5 * (reward + 0.95 * future - q[s][a]); s = n;
        }
    }
    std::vector<int> policy; for (auto& a : q) policy.push_back(std::max_element(a, a + 4) - a);
    return policy;
}

// Reinforcement tab: click cells to add walls, then watch the learned policy as arrows.
inline QWidget* makeQLab() {
    auto* w = new QWidget; auto* lay = new QVBoxLayout(w); auto* grid = new QTableWidget(5, 5); auto* run = new QPushButton("Learn policy");
    auto wall = std::make_shared<std::vector<bool>>(25, false);
    grid->setEditTriggers(QAbstractItemView::NoEditTriggers); grid->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch); grid->verticalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    for (int i = 0; i < 25; ++i) { auto* item = new QTableWidgetItem(i == 0 ? "Start" : i == 24 ? "Goal" : ""); item->setTextAlignment(Qt::AlignCenter); grid->setItem(i / 5, i % 5, item); }
    run->setToolTip("Train a Q-learning agent to reach the goal.");
    lay->addWidget(new QLabel("Click a cell to add or remove a wall, then learn the route.")); lay->addWidget(grid, 1); lay->addWidget(run);
    QObject::connect(grid, &QTableWidget::cellClicked, w, [=](int r, int c) {
        int i = r * 5 + c; if (i == 0 || i == 24) return;
        (*wall)[i] = !(*wall)[i]; grid->item(r, c)->setText((*wall)[i] ? "■ wall" : "");
    });
    QObject::connect(run, &QPushButton::clicked, w, [=] {
        auto p = qLearn(*wall, 42);
        for (int i = 1; i < 24; ++i) if (!(*wall)[i]) grid->item(i / 5, i % 5)->setText(QStringList{"↑", "↓", "←", "→"}[p[i]]);
    });
    return w;
}
