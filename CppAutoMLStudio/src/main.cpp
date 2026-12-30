#include <QtWidgets>
#include <memory>
#include "engine.h"
#include "store.h"
#include "chart.h"
#include "studio.h"
#include "theme.h"
#include "labs.h"
#include "genai/assistant.h"
#include "genai/context.h"

// Program entry: builds the window, connects each control to its action and starts the app.
int main(int argc, char** argv) {
    QApplication app(argc, argv);
    applyTheme(app);
    QTabWidget tabs; QWidget win; tabs.setWindowTitle("CppAutoMLStudio"); tabs.resize(900, 700);
    auto* open = new QPushButton("Open CSV");
    auto* target = new QComboBox; auto* algo = new QComboBox;
    algo->addItems({"Linear regression", "Logistic regression", "Neural network", "K-means (3 clusters)", "Ridge", "Lasso", "Polynomial (degree 2)", "Decision tree (regression)", "Decision tree (classifier)", "KNN classifier", "Naive Bayes"});
    auto* train = new QPushButton("Train"); train->setEnabled(false);
    auto* table = new QTableWidget; auto* log = new QPlainTextEdit; log->setReadOnly(true);
    auto* bar = new QHBoxLayout;
    bar->addWidget(open); bar->addWidget(new QLabel("Target:")); bar->addWidget(target, 1);
    bar->addWidget(algo, 1); bar->addWidget(train);
    auto* lay = new QVBoxLayout(&win); lay->addLayout(bar); lay->addWidget(table, 2); lay->addWidget(log, 1);
    Table data; QString report, project, hash; Model model;
    auto* seed = new QSpinBox; seed->setRange(0, 1000000); seed->setValue(42); seed->setPrefix("Seed ");
    auto* openProject = new QPushButton("Project folder..."); auto* stats = new QPushButton("Column stats");
    auto* saveBtn = new QPushButton("Save model"); auto* loadBtn = new QPushButton("Load model and predict");
    auto* extra = new QHBoxLayout; for (QWidget* b : {(QWidget*)openProject, (QWidget*)stats, (QWidget*)seed, (QWidget*)saveBtn, (QWidget*)loadBtn}) extra->addWidget(b);
    lay->insertLayout(0, extra);
    auto* runs = new QTableWidget(0, 6); runs->setHorizontalHeaderLabels({"Time (UTC)", "Dataset", "Algorithm", "Target", "Seed", "Result"});
    runs->setEditTriggers(QAbstractItemView::NoEditTriggers); runs->horizontalHeader()->setStretchLastSection(true);
    auto* features = new QListWidget; features->setMaximumHeight(90); features->setFlow(QListView::LeftToRight); features->setWrapping(true);
    auto* impute = new QComboBox; impute->addItems({"Missing: drop rows", "Missing: fill mean", "Missing: fill median"});
    auto* param = new QDoubleSpinBox; param->setRange(0, 1000); param->setPrefix("Param "); param->setSpecialValueText("Param: default");
    param->setToolTip("Ridge/Lasso: penalty. Trees: max depth. KNN: neighbours.");
    extra->addWidget(impute); extra->addWidget(param);
    auto* pre = new QHBoxLayout; auto* scale = new QComboBox; scale->addItems({"Scale: standard", "Scale: min-max", "Scale: robust"});
    auto* clip = new QCheckBox("Clip outliers"); auto* dedup = new QCheckBox("Remove duplicates"); auto* balance = new QCheckBox("Balance classes"); auto* uncorr = new QCheckBox("Drop correlated");
    auto* top = new QSpinBox; top->setRange(0, 1000); top->setPrefix("Top features "); top->setSpecialValueText("All features");
    for (QWidget* b : {(QWidget*)scale, (QWidget*)clip, (QWidget*)dedup, (QWidget*)balance, (QWidget*)uncorr, (QWidget*)top}) pre->addWidget(b);
    auto* autoBtn = new QPushButton("AutoML"); auto* metric = new QComboBox; metric->addItems({"Objective: F1 / MAE", "Objective: accuracy / RMSE"});
    auto* budget = new QSpinBox; budget->setRange(5, 3600); budget->setValue(60); budget->setSuffix(" s budget");
    pre->addWidget(metric); pre->addWidget(budget); pre->addWidget(autoBtn); lay->insertLayout(1, pre);
    QStringList custom; const int builtIn = Bayes + 1; auto stop = std::make_shared<std::atomic<bool>>(false);
    // Collects the current screen settings for the engine.
    auto options = [&, scale, clip, dedup, balance, uncorr, top, impute, param, seed, features] {
        Options o; o.algo = algo->currentIndex(); o.seed = seed->value(); o.impute = impute->currentIndex(); o.param = param->value();
        o.scale = scale->currentIndex(); o.clip = clip->isChecked(); o.dedup = dedup->isChecked(); o.balance = balance->isChecked();
        o.dropCorrelated = uncorr->isChecked(); o.maxFeatures = top->value();
        for (int i = 0; i < features->count(); ++i) if (features->item(i)->checkState() == Qt::Checked) o.features.push_back(i);
        return o;
    };
    // Adds a user-written model to the algorithm list.
    auto addCustom = [&](const QString& name, const QString& source) { custom << source; algo->addItem("Custom: " + name); };
    auto* chart = new Chart; chart->setMinimumHeight(180); std::string studioData;
    lay->insertWidget(2, new QLabel("Features (tick to use). Click a column header for its histogram.")); lay->insertWidget(3, features); lay->addWidget(chart, 2);
    // Clicking a column header draws a histogram of that column.
    QObject::connect(table->horizontalHeader(), &QHeaderView::sectionClicked, [&](int c) {
        if (c >= (int)data.cols.size()) return;
        std::vector<double> v; for (auto& r : data.rows) { bool ok; double d = QString::fromStdString(r[c]).toDouble(&ok); if (ok) v.push_back(d); }
        if (v.empty()) return;
        auto [lo, hi] = std::minmax_element(v.begin(), v.end()); std::vector<double> bins(12, 0);
        for (double d : v) ++bins[std::min(11, int(12 * (d - *lo) / (*hi - *lo + 1e-12)))];
        chart->show_({}, bins, QString("Histogram of %1 (%2 to %3)").arg(QString::fromStdString(data.cols[c])).arg(*lo).arg(*hi));
    });
    // Reloads the Experiments table from the project database.
    auto refresh = [&] {
        runs->setRowCount(0);
        QSqlQuery q("SELECT * FROM experiments ORDER BY rowid DESC");
        while (q.next()) {
            int r = runs->rowCount(); runs->insertRow(r);
            for (int c = 0; c < 6; ++c) runs->setItem(r, c, new QTableWidgetItem(c == 5 ? q.value(c).toString().simplified() : q.value(c).toString()));
        }
        runs->resizeColumnsToContents();
    };
    tabs.addTab(&win, "Models");
    tabs.addTab(runs, "Experiments");
    auto* studio = makeStudio([&] { return studioData; }, [&](QString name, QString source) {
        QString clean = name; clean.replace(QRegularExpression("[^A-Za-z0-9_-]"), "_");
        if (!project.isEmpty()) {
            QDir(project).mkpath("custom_algorithms"); QFile f(project + "/custom_algorithms/" + clean + ".cpp");
            if (!f.open(QIODevice::WriteOnly) || f.write(source.toUtf8()) < 0) log->appendPlainText("Could not save the algorithm in the project");
        }
        addCustom(clean, source); log->appendPlainText("Registered " + clean);
    });
    tabs.addTab(studio, "Code Studio");
    tabs.addTab(makeAssistant([&] { return datasetProfile(data) + "\nLatest training result:\n" + (report.isEmpty() ? "none" : report); }), "AI Assistant");

    // Reads a CSV file and fills the table, target list and feature list.
    auto loadData = [&](const QString& path) {
        report.clear(); model = Model{}; studioData.clear();
        QFile f(path);
        try {
            if (!f.open(QIODevice::ReadOnly)) throw std::runtime_error("Cannot open file");
            QByteArray bytes = f.readAll();
            data = loadCsv(bytes.toStdString());
            hash = QCryptographicHash::hash(bytes, QCryptographicHash::Sha256).toHex().left(12);
            QString copy = project + "/data.csv";
            if (!project.isEmpty() && QFileInfo(path) != QFileInfo(copy)) {
                QFile out(copy);
                if (!out.open(QIODevice::WriteOnly) || out.write(bytes) != bytes.size()) log->appendPlainText("Could not copy the data into the project");
            }
        } catch (const std::exception& e) { log->appendPlainText(e.what()); return; }
        QStringList names; for (auto& c : data.cols) names << QString::fromStdString(c);
        target->clear(); target->addItems(names); target->setCurrentIndex(names.size() - 1);
        int shown = std::min<int>(data.rows.size(), 200);
        table->setColumnCount(names.size()); table->setRowCount(shown); table->setHorizontalHeaderLabels(names);
        for (int r = 0; r < shown; ++r) for (int c = 0; c < names.size(); ++c)
            table->setItem(r, c, new QTableWidgetItem(QString::fromStdString(data.rows[r][c])));
        log->appendPlainText(QString("Loaded %1 rows, %2 columns").arg(data.rows.size()).arg(names.size()));
        features->clear();
        for (auto& n : names) { auto* item = new QListWidgetItem(n, features); item->setCheckState(Qt::Checked); }
        chart->show_({}, {}, "");
        train->setEnabled(true);
    };
    // Open CSV button.
    QObject::connect(open, &QPushButton::clicked, [&] {
        QString path = QFileDialog::getOpenFileName(&win, "Open CSV", "examples", "CSV (*.csv)");
        if (!path.isEmpty()) loadData(path);
    });
    // Project folder button.
    QObject::connect(openProject, &QPushButton::clicked, [&] {
        QString dir = QFileDialog::getExistingDirectory(&win, "New or existing project folder");
        if (dir.isEmpty()) return;
        if (!openStore(dir)) { project.clear(); runs->setRowCount(0); log->appendPlainText("Could not open the project database"); return; }
        project = dir; QDir(dir).mkpath("models");
        while (algo->count() > builtIn) algo->removeItem(builtIn);
        custom.clear();
        for (auto& info : QDir(dir + "/custom_algorithms").entryInfoList({"*.cpp"}, QDir::Files)) {
            QFile f(info.filePath()); if (f.open(QIODevice::ReadOnly)) addCustom(info.completeBaseName(), f.readAll());
        } refresh(); log->appendPlainText("Project: " + dir);
        if (QFile::exists(dir + "/data.csv")) loadData(dir + "/data.csv");
    });
    // Column stats button.
    QObject::connect(stats, &QPushButton::clicked, [&] { log->appendPlainText(datasetProfile(data)); });
    // Save model button.
    QObject::connect(saveBtn, &QPushButton::clicked, [&] {
        try {
            std::string text = saveModel(model);
            QString path = QFileDialog::getSaveFileName(&win, "Save model", project.isEmpty() ? "model.cams" : project + "/models/model.cams", "Model (*.cams)");
            if (path.isEmpty()) return;
            QSaveFile f(path);
            if (!f.open(QIODevice::WriteOnly) || f.write(text.data(), text.size()) < 0 || !f.commit()) throw std::runtime_error("Could not save the model");
            log->appendPlainText("Saved " + path);
        } catch (const std::exception& e) { log->appendPlainText(e.what()); }
    });
    // Load model and predict button.
    QObject::connect(loadBtn, &QPushButton::clicked, [&] {
        QString path = QFileDialog::getOpenFileName(&win, "Load model", project + "/models", "Model (*.cams)");
        QFile f(path);
        if (path.isEmpty() || !f.open(QIODevice::ReadOnly)) return;
        try {
            auto values = predict(loadModel(f.readAll().toStdString()), data);
            int col = data.cols.size(); table->setColumnCount(col + 1);
            table->setHorizontalHeaderItem(col, new QTableWidgetItem("prediction"));
            for (int r = 0; r < table->rowCount(); ++r) table->setItem(r, col, new QTableWidgetItem(QString::number(values[r])));
            log->appendPlainText("Predictions added as the last column");
        } catch (const std::exception& e) { log->appendPlainText(e.what()); }
    });
    // Train button: runs training on a background thread so the window stays responsive.
    QObject::connect(train, &QPushButton::clicked, [&] {
        for (QWidget* b : {(QWidget*)train, (QWidget*)open, (QWidget*)openProject, (QWidget*)loadBtn, (QWidget*)saveBtn, (QWidget*)autoBtn}) b->setEnabled(false); log->appendPlainText("\nTraining...");
        auto result = std::make_shared<Result>();
        Options o = options(); int chosen = o.algo; if (chosen >= builtIn) o.algo = Linear;   // custom models reuse the prepared split
        model = Model{}; studioData.clear();
        QThread* job = QThread::create([result, copy = data, t = target->currentIndex(), o, &model] {
            try { *result = runModel(copy, t, o, &model); }
            catch (const std::exception& e) { result->report = e.what(); }
        });
        QObject::connect(job, &QThread::finished, &win, [=, &report, &project, &hash, &refresh, &studioData, &model, &custom, &win] {
            QString text = QString::fromStdString(result->report); studioData = result->data;
            if (chosen >= builtIn) {
                model = Model{}; chart->show_({}, {}, "");
                auto finish = [=, &report, &project, &hash, &refresh](bool ok, QString output) {
                    log->appendPlainText(output);
                    for (QWidget* b : {(QWidget*)train, (QWidget*)open, (QWidget*)openProject, (QWidget*)loadBtn, (QWidget*)saveBtn, (QWidget*)autoBtn}) b->setEnabled(true);
                    if (ok) report = "Algorithm: " + algo->itemText(chosen) + "\n" + output;
                    if (ok && !project.isEmpty()) { record(hash, algo->itemText(chosen), target->currentText(), o.seed, output); refresh(); }
                };
                if (studioData.empty()) finish(false, text); else runCustom(&win, custom[chosen - builtIn], studioData, finish);
                job->deleteLater(); return;
            }
            bool bars = algo->currentIndex() == KMeans || text.contains("Accuracy");
            if (algo->currentIndex() == KMeans) chart->show_({}, result->predicted, "Rows per cluster");
            else if (bars) { std::vector<double> c(4, 0); for (size_t i = 0; i < result->actual.size(); ++i) ++c[2 * (result->actual[i] == 1) + (result->predicted[i] >= 0.5)]; chart->show_({}, c, "Confusion counts: TN, FP, FN, TP"); }
            else chart->show_(result->actual, result->predicted, "Actual (across) vs predicted (up), test rows");
            report = "Algorithm: " + algo->currentText() + "\nTarget: " + target->currentText() + "\n" + text;
            log->appendPlainText(text);
            for (QWidget* b : {(QWidget*)train, (QWidget*)open, (QWidget*)openProject, (QWidget*)loadBtn, (QWidget*)saveBtn, (QWidget*)autoBtn}) b->setEnabled(true);
            if (!project.isEmpty() && text.startsWith("Rows used")) {
                if (!record(hash, algo->currentText(), target->currentText(), seed->value(), text)) log->appendPlainText("Could not record the experiment");
                refresh();
            } job->deleteLater();
        });
        job->start();
    });
    // AutoML button: starts the search, or asks a running one to stop.
    QObject::connect(autoBtn, &QPushButton::clicked, [&, metric, budget, autoBtn] {
        if (autoBtn->text() == "Stop AutoML") { *stop = true; return; }
        if (data.rows.empty()) return;
        *stop = false; autoBtn->setText("Stop AutoML"); train->setEnabled(false); open->setEnabled(false); openProject->setEnabled(false);
        log->appendPlainText("AutoML running...");
        auto text = std::make_shared<std::string>(); auto best = std::make_shared<Options>(); best->algo = -1;
        QThread* job = QThread::create([=, copy = data, t = target->currentIndex(), o = options(), m = metric->currentIndex(), sec = budget->value()] {
            try { *text = autoML(copy, t, o, m, sec, *stop, *best); } catch (const std::exception& e) { *text = e.what(); }
        });
        QObject::connect(job, &QThread::finished, &win, [=, &project, &hash, &refresh] {
            log->appendPlainText(QString::fromStdString(*text)); autoBtn->setText("AutoML");
            train->setEnabled(true); open->setEnabled(true); openProject->setEnabled(true); job->deleteLater();
            if (best->algo < 0) return;
            if (!project.isEmpty()) { record(hash, "AutoML", target->currentText(), best->seed, QString::fromStdString(*text)); refresh(); }
            algo->setCurrentIndex(best->algo); param->setValue(best->param); train->click();   // one final test-set evaluation
        });
        job->start();
    });
    tabs.addTab(makeBuilder([&] { return std::make_pair(data, options().features); }), "Network Builder");
    tabs.addTab(makeQLab(), "Reinforcement");
    // Convert button: adds a numbered copy of the selected text column.
    auto* convert = new QPushButton("Convert to numbers"); extra->addWidget(convert);
    convert->setToolTip("Click a cell in a column, then add a numeric code for each category.");
    QObject::connect(convert, &QPushButton::clicked, [&] {
        int c = table->currentColumn(), n = data.cols.size();
        if (c < 0 || c >= n || !train->isEnabled()) { log->appendPlainText("Click a cell in the column first."); return; }
        std::string name = data.cols[c] + "_code";
        if (std::find(data.cols.begin(), data.cols.end(), name) != data.cols.end()) return;
        std::map<std::string, int> codes; for (auto& r : data.rows) codes[r[c]] = 0;
        int next = 0; QString map; for (auto& [k, v] : codes) { v = next++; if (next <= 50) map += QString("%1 = %2  ").arg(QString::fromStdString(k)).arg(v); }
        data.cols.push_back(name); for (auto& r : data.rows) r.push_back(std::to_string(codes[r[c]]));
        QString title = QString::fromStdString(name);
        table->setColumnCount(n + 1); table->setHorizontalHeaderItem(n, new QTableWidgetItem(title));
        for (int r = 0; r < table->rowCount(); ++r) table->setItem(r, n, new QTableWidgetItem(QString::fromStdString(data.rows[r][n])));
        target->addItem(title);
        auto* item = new QListWidgetItem(title, features); item->setCheckState(Qt::Unchecked);   // unticked so it cannot leak the answer
        log->appendPlainText("Added " + title + ": " + map);
    });
    applyTooltips(&tabs);
    tabs.resize(1150, 850);
    tabs.show();
    int code = app.exec();
    tabs.removeTab(0);   // win lives on the stack, so detach it first
    win.setParent(nullptr);
    return code;
}
