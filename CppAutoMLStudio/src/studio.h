#pragma once
#include <QtWidgets>
#include <memory>
#include "studio_code.h"
// Colours C++ keywords, numbers, strings and comments in the editor.
struct Highlighter : QSyntaxHighlighter {
    using QSyntaxHighlighter::QSyntaxHighlighter;
    // Called by Qt for each line of code to apply the colours.
    void highlightBlock(const QString& text) override {
        static const std::pair<QRegularExpression, QColor> rules[] = {
            {QRegularExpression("\\b(class|struct|public|private|const|double|int|void|for|if|else|while|return|auto|using|size_t|bool)\\b"), QColor("#2f7bd6")},
            {QRegularExpression("\\b[0-9]+(\\.[0-9]+)?\\b"), QColor("#b5651d")}, {QRegularExpression("\"[^\"]*\""), QColor("#2e8b57")},
            {QRegularExpression("^\\s*#.*"), QColor("#8a4fbf")}, {QRegularExpression("//.*"), QColor("#808080")}};
        for (auto& [re, colour] : rules) for (auto it = re.globalMatch(text); it.hasNext();) { auto m = it.next(); setFormat(m.capturedStart(), m.capturedLength(), colour); }
    }
};
// Builds and runs user code in child processes with time limits. This is NOT a security sandbox.
// Asks permission, compiles the user code in a temporary folder, runs it and reports the output.
inline void runCustom(QWidget* owner, const QString& source, const std::string& data, std::function<void(bool, QString)> done) {
    if (QMessageBox::warning(owner, "Run this code?", "It runs with your Windows permissions and can read, change or send your files. Only run code you have read and trust.",
                             QMessageBox::Ok | QMessageBox::Cancel, QMessageBox::Cancel) != QMessageBox::Ok) { done(false, "Cancelled"); return; }
    auto dir = std::make_shared<QTemporaryDir>();
    // Writes one file into the temporary folder.
    auto put = [&](const char* name, const QByteArray& b) { QFile f(dir->filePath(name)); return f.open(QIODevice::WriteOnly) && f.write(b) == b.size(); };
    if (!put("model.cpp", source.toUtf8()) || !put("harness.cpp", kHarness) || !put("data.txt", QByteArray::fromStdString(data))) { done(false, "Cannot write build files"); return; }
    QProcessEnvironment all = QProcessEnvironment::systemEnvironment(), env;   // keep other variables (API keys) out
    for (const char* k : {"PATH", "TEMP", "TMP", "SystemRoot"}) if (all.contains(k)) env.insert(k, all.value(k));
    // Starts a child process with a time limit and calls next when it ends.
    auto start = [=](const QString& program, const QStringList& args, int ms, std::function<void(bool, QString)> next) {
        auto* proc = new QProcess(owner); proc->setWorkingDirectory(dir->path()); proc->setProcessEnvironment(env); proc->setProcessChannelMode(QProcess::MergedChannels);
        auto text = std::make_shared<QByteArray>();
        QObject::connect(proc, &QProcess::readyRead, owner, [=] { text->append(proc->readAll()); if (text->size() > 100000) proc->kill(); });
        // Collects the output and cleans up the process.
        auto end = [=](bool ok) { proc->deleteLater(); next(ok, QString::fromUtf8(text->left(100000))); };
        QObject::connect(proc, &QProcess::finished, owner, [=](int rc, QProcess::ExitStatus st) { end(rc == 0 && st == QProcess::NormalExit); });
        QObject::connect(proc, &QProcess::errorOccurred, owner, [=](QProcess::ProcessError e) { if (e == QProcess::FailedToStart) end(false); });
        QTimer::singleShot(ms, proc, [=] { proc->kill(); });
        proc->start(program, args);
    };
    start("g++", {"-std=c++20", "-O2", "harness.cpp", "-o", "model.exe"}, 60000, [=](bool built, QString log) {
        if (!built) { done(false, "Build failed (is g++ available?)\n" + log); return; }
        start(dir->filePath("model.exe"), {}, 10000, [=](bool ok, QString result) { done(ok, (ok ? "" : "Run failed or timed out\n") + result); });
    });
}
// Creates the Code Studio tab and connects its buttons.
inline QWidget* makeStudio(std::function<std::string()> data, std::function<void(QString, QString)> add) {
    auto* w = new QWidget; auto* lay = new QVBoxLayout(w);
    auto* code = new QPlainTextEdit(kTemplate); auto* out = new QPlainTextEdit; out->setReadOnly(true);
    code->setFont(QFontDatabase::systemFont(QFontDatabase::FixedFont)); new Highlighter(code->document());
    auto* bar = new QHBoxLayout; auto* open = new QPushButton("Open"); auto* save = new QPushButton("Save"); auto* run = new QPushButton("Build and run");
    auto* reg = new QPushButton("Register as algorithm"); reg->setEnabled(false);
    bar->addWidget(open); bar->addWidget(save); bar->addStretch(); bar->addWidget(run); bar->addWidget(reg);
    lay->addLayout(bar); lay->addWidget(code, 3); lay->addWidget(out, 1);
    QObject::connect(code, &QPlainTextEdit::textChanged, w, [=] { if (code->document()->isModified()) reg->setEnabled(false); code->document()->setModified(false); });
    QObject::connect(open, &QPushButton::clicked, w, [=] {
        QFile f(QFileDialog::getOpenFileName(w, "Open", {}, "C++ (*.cpp)"));
        if (f.open(QIODevice::ReadOnly)) { code->setPlainText(f.readAll()); reg->setEnabled(false); }
    });
    QObject::connect(save, &QPushButton::clicked, w, [=] {
        QString path = QFileDialog::getSaveFileName(w, "Save", "model.cpp", "C++ (*.cpp)"); if (path.isEmpty()) return;
        QSaveFile f(path); bool ok = f.open(QIODevice::WriteOnly) && f.write(code->toPlainText().toUtf8()) >= 0 && f.commit();
        out->appendPlainText(ok ? "Saved" : "Save failed");
    });
    QObject::connect(run, &QPushButton::clicked, w, [=] {
        std::string d = data();
        if (d.empty()) { out->setPlainText("Train a regression or classification model first; its data split is used here."); return; }
        QString source = code->toPlainText(); run->setEnabled(false); out->setPlainText("Building...");
        runCustom(w, source, d, [=](bool ok, QString text) { out->setPlainText(text); run->setEnabled(true); reg->setEnabled(ok && source == code->toPlainText()); });
    });
    QObject::connect(reg, &QPushButton::clicked, w, [=] {
        QString name = QInputDialog::getText(w, "Register", "Algorithm name").trimmed();
        if (!name.isEmpty()) add(name, code->toPlainText());
    });
    return w;
}
