#include "provider.h"
#ifdef Q_OS_WIN
#include <windows.h>
#include <wincred.h>
#endif

// Returns a message if the settings are unsafe or incomplete.
QString checkProvider(const Provider& p) {
    bool local = p.url.host() == "localhost" || p.url.host() == "127.0.0.1";
    if (!p.url.isValid() || p.url.host().isEmpty()) return "Enter a valid endpoint URL.";
    if (p.url.scheme() != "https" && !(local && p.url.scheme() == "http")) return "Use https (http is allowed for localhost only).";
    if (p.model.isEmpty()) return "Enter a model name.";
    if (p.key.isEmpty() && !local) return "Enter your API key.";
    return {};
}

// Builds and sends the request in Anthropic or OpenAI format.
QNetworkReply* sendChat(QNetworkAccessManager& net, const Provider& p, const QString& system, const QJsonArray& messages) {
    QNetworkRequest req(p.url);
    req.setHeader(QNetworkRequest::ContentTypeHeader, "application/json");
    req.setAttribute(QNetworkRequest::RedirectPolicyAttribute, QNetworkRequest::ManualRedirectPolicy);  // never forward the key
    req.setTransferTimeout(120000);
    QJsonObject body{{"model", p.model}};
    if (p.anthropic) {
        req.setRawHeader("x-api-key", p.key.toUtf8());
        req.setRawHeader("anthropic-version", "2023-06-01");
        body["max_tokens"] = 4096; body["system"] = system; body["messages"] = messages;
    } else {
        if (!p.key.isEmpty()) req.setRawHeader("Authorization", "Bearer " + p.key.toUtf8());
        QJsonArray all{QJsonObject{{"role", "system"}, {"content", system}}};
        for (const auto& m : messages) all.append(m);
        body["messages"] = all;
    }
    return net.post(req, QJsonDocument(body).toJson());
}

// Extracts the answer text, or an error message, from the response.
QString parseReply(bool anthropic, const QByteArray& body, QString& error) {
    QJsonObject o = QJsonDocument::fromJson(body).object();
    if (o["error"].isObject()) { error = o["error"].toObject()["message"].toString("Provider error"); return {}; }
    QString text;
    if (anthropic) {
        for (const auto& b : o["content"].toArray())
            if (b.toObject()["type"] == "text") text += b.toObject()["text"].toString();
    } else text = o["choices"].toArray().at(0).toObject()["message"].toObject()["content"].toString();
    if (text.isEmpty()) error = "The provider returned no text.";
    return text;
}

#ifdef Q_OS_WIN
// Reads an API key from Windows Credential Manager.
QString loadKey(const QString& host) {
    std::wstring name = ("CppAutoMLStudio/" + host).toStdWString();
    PCREDENTIALW c = nullptr;
    if (!CredReadW(name.c_str(), CRED_TYPE_GENERIC, 0, &c)) return {};
    QString key = QString::fromUtf8(reinterpret_cast<char*>(c->CredentialBlob), c->CredentialBlobSize);
    CredFree(c); return key;
}
// Saves, or deletes if empty, an API key in Windows Credential Manager.
bool storeKey(const QString& host, const QString& key) {
    std::wstring name = ("CppAutoMLStudio/" + host).toStdWString();
    if (key.isEmpty()) return CredDeleteW(name.c_str(), CRED_TYPE_GENERIC, 0);
    QByteArray k = key.toUtf8(); CREDENTIALW c{};
    c.Type = CRED_TYPE_GENERIC; c.TargetName = name.data(); c.Persist = CRED_PERSIST_LOCAL_MACHINE;
    c.CredentialBlob = reinterpret_cast<LPBYTE>(k.data()); c.CredentialBlobSize = k.size();
    return CredWriteW(&c, 0);
}
#else
// Non-Windows stand-in: no key storage.
QString loadKey(const QString&) { return {}; }
// Non-Windows stand-in: nothing is saved.
bool storeKey(const QString&, const QString&) { return false; }
#endif
