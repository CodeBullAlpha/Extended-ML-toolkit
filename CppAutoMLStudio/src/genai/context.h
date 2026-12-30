#pragma once
#include <QtCore>
#include <set>
#include "../engine.h"
// Summary statistics only: no rows and no text values are included.
// Summarises each column (no data rows) for Column stats and the AI Assistant.
inline QString datasetProfile(const Table& t) {
    if (t.cols.empty()) return "No dataset loaded.\n";
    QString s = QString("Dataset: %1 rows, %2 columns\n").arg(t.rows.size()).arg(t.cols.size());
    std::set<std::vector<std::string>> unique(t.rows.begin(), t.rows.end());
    s += QString("Duplicate rows: %1\n").arg(t.rows.size() - unique.size());
    for (size_t c = 0; c < t.cols.size(); ++c) {
        int n = 0, missing = 0; double sum = 0, lo = 0, hi = 0;
        for (auto& r : t.rows) {
            QString cell = QString::fromStdString(r[c]).trimmed(); bool ok; double v = cell.toDouble(&ok);
            if (cell.isEmpty()) ++missing;
            else if (ok) { lo = n ? std::min(lo, v) : v; hi = n ? std::max(hi, v) : v; sum += v; ++n; }
        }
        s += QString("- %1: %2 missing, %3 numeric").arg(QString::fromStdString(t.cols[c])).arg(missing).arg(n);
        if (n) s += QString(", min %1, max %2, mean %3").arg(lo).arg(hi).arg(sum / n);
        s += "\n";
    }
    return s;
}
