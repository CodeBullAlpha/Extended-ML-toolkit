#pragma once
#include <QtWidgets>

// Gives the whole application a flat dark look: Fusion style, a dark palette and a small style sheet.
inline void applyTheme(QApplication& app) {
    app.setStyle("Fusion");
    QColor base("#161a22"), panel("#1f2430"), text("#e6e9ef"), accent("#4f8cff");
    QPalette p;
    for (auto role : {QPalette::Window, QPalette::AlternateBase}) p.setColor(role, base);
    for (auto role : {QPalette::Base, QPalette::Button, QPalette::ToolTipBase}) p.setColor(role, panel);
    for (auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText, QPalette::ToolTipText}) p.setColor(role, text);
    p.setColor(QPalette::Highlight, accent); p.setColor(QPalette::HighlightedText, Qt::white);
    for (auto role : {QPalette::WindowText, QPalette::Text, QPalette::ButtonText}) p.setColor(QPalette::Disabled, role, QColor("#6b7280"));
    app.setPalette(p);
    app.setStyleSheet(R"(
        QWidget { font-family: "Segoe UI"; font-size: 10pt; }
        QPushButton { background: #2a3142; border: 1px solid #39425a; border-radius: 6px; padding: 6px 14px; }
        QPushButton:hover { border-color: #4f8cff; background: #323b50; }
        QPushButton[primary="true"] { background: #4f8cff; border-color: #4f8cff; color: white; font-weight: 600; }
        QPushButton:disabled, QPushButton[primary="true"]:disabled { background: #222734; border-color: #2c3344; color: #6b7280; }
        QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit { background: #1f2430; border: 1px solid #39425a; border-radius: 6px; padding: 4px 8px; }
        QPlainTextEdit, QTableWidget, QListWidget { background: #1f2430; border: 1px solid #2c3344; border-radius: 8px; }
        QHeaderView::section { background: #2a3142; border: none; padding: 6px; }
        QTabWidget::pane { border: none; }
        QTabBar::tab { padding: 8px 20px; color: #9aa3b5; border-bottom: 2px solid transparent; }
        QTabBar::tab:selected { color: white; border-bottom: 2px solid #4f8cff; }
        QToolTip { background: #2a3142; color: #e6e9ef; border: 1px solid #4f8cff; padding: 6px; }
    )");
}

// Adds a hover description to every button, drop-down and number box inside root.
inline void applyTooltips(QWidget* root) {
    static const QHash<QString, QString> tips = {
        {"Open CSV", "Load a CSV file. The first row must contain column names."},
        {"Train", "Train the chosen algorithm and score it on rows it has not seen."},
        {"Project folder...", "Open or create a folder that keeps your data, history and custom algorithms."},
        {"Column stats", "Show missing values, ranges and duplicate rows."},
        {"Save model", "Save the last trained model and its preparation steps."},
        {"Load model and predict", "Open a saved model and add predictions for the loaded data."},
        {"AutoML", "Compare several algorithms automatically. Click again while it runs to stop."},
        {"Clip outliers", "Limit extreme numbers using the interquartile range."},
        {"Remove duplicates", "Ignore exact repeated rows."},
        {"Balance classes", "Repeat rows of the rarer class during training."},
        {"Drop correlated", "Skip columns that nearly copy an earlier column."},
        {"Open", "Open a C++ source file."}, {"Save", "Save the code to a file."},
        {"Build and run", "Compile your model and test it on the prepared data."},
        {"Register as algorithm", "Add your model to the algorithm list. Available after a successful run."},
        {"Save key", "Store the API key in Windows Credential Manager."},
        {"Forget key", "Delete the stored key for this service."},
        {"Send", "Preview the message, then send it to the AI provider."},
        {"Cancel", "Stop waiting for the current reply."},
        {"New chat", "Clear the conversation."}};
    for (auto* b : root->findChildren<QAbstractButton*>()) {
        if (tips.contains(b->text())) b->setToolTip(tips[b->text()]);
        if (b->text() == "Train" || b->text() == "Send" || b->text() == "Build and run") b->setProperty("primary", true);
    }
    for (auto* c : root->findChildren<QComboBox*>()) {
        QString first = c->itemText(0);
        c->setToolTip(first.startsWith("Linear") ? "Algorithm to train." : first.startsWith("Missing") ? "What to do with empty values."
            : first.startsWith("Scale") ? "How numbers are rescaled before training." : first.startsWith("Objective") ? "Score AutoML uses to rank models."
            : first == "Anthropic" ? "AI service to use." : first.startsWith("Quick") ? "Pick a ready-made question." : "Target: the column to predict.");
    }
    for (auto* s : root->findChildren<QSpinBox*>())
        s->setToolTip(s->prefix().startsWith("Seed") ? "Same seed gives the same data split." : s->prefix().startsWith("Top") ? "Keep only the most useful columns." : "Time limit for AutoML.");
}
