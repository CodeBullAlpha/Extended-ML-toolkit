#pragma once
#include <QtWidgets>
#include "engine.h"
// scatter (actual vs predicted) when x and y are both given, otherwise bars of y
// A small widget that draws scatter plots and bar charts.
struct Chart : QWidget {
    std::vector<double> x, y; QString title;
    // Stores new chart data and redraws.
    void show_(std::vector<double> a, std::vector<double> b, QString t) { x = a; y = b; title = t; update(); }
    // Called by Qt to draw the chart.
    void paintEvent(QPaintEvent*) override {
        QPainter g(this); g.drawText(8, 16, title); if (y.empty()) return;
        QRectF r = rect().adjusted(50, 26, -12, -22);
        g.drawLine(r.bottomLeft(), r.bottomRight()); g.drawLine(r.bottomLeft(), r.topLeft());
        double lo = x.empty() ? 0 : y[0], hi = y[0];
        for (auto* v : {&x, &y}) for (double d : *v) { lo = std::min(lo, d); hi = std::max(hi, d); }
        if (hi <= lo) hi = lo + 1;
        // Maps a value to a position between 0 and 1.
        auto f = [&](double d) { return (d - lo) / (hi - lo); };
        g.drawText(4, r.top() + 10, QString::number(hi, 'g', 4)); g.drawText(4, r.bottom(), QString::number(lo, 'g', 4));
        g.setBrush(palette().highlight());
        if (x.empty()) for (size_t i = 0; i < y.size(); ++i) {
            double w = r.width() / y.size();
            g.drawRect(QRectF(r.left() + i * w + 2, r.bottom() - f(y[i]) * r.height(), std::max(w - 4, 1.0), f(y[i]) * r.height()));
        } else {
            g.drawLine(r.bottomLeft(), r.topRight());
            for (size_t i = 0; i < y.size(); ++i) g.drawEllipse(QPointF(r.left() + f(x[i]) * r.width(), r.bottom() - f(y[i]) * r.height()), 3, 3);
        }
    }
};
