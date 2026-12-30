#pragma once
#include <QWidget>
#include <functional>
QWidget* makeAssistant(std::function<QString()> context);
