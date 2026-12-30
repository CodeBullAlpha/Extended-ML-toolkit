#pragma once
#include <QtNetwork>
struct Provider { bool anthropic; QUrl url; QString model, key; };
QString checkProvider(const Provider& p);   // empty when usable
QNetworkReply* sendChat(QNetworkAccessManager& net, const Provider& p, const QString& system, const QJsonArray& messages);
QString parseReply(bool anthropic, const QByteArray& body, QString& error);
QString loadKey(const QString& host);
bool storeKey(const QString& host, const QString& key);
