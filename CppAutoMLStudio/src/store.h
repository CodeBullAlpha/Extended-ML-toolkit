#pragma once
#include <QtSql>
// Experiment history kept in <project>/project.db
// Opens the project database and creates the experiments table if needed.
inline bool openStore(const QString& dir) {
    QSqlDatabase db = QSqlDatabase::contains() ? QSqlDatabase::database(QSqlDatabase::defaultConnection, false) : QSqlDatabase::addDatabase("QSQLITE");
    db.close(); db.setDatabaseName(dir + "/project.db");
    return db.open() && QSqlQuery().exec("CREATE TABLE IF NOT EXISTS experiments(time TEXT, dataset TEXT, algorithm TEXT, target TEXT, seed INTEGER, result TEXT)");
}
// Adds one training run to the history.
inline bool record(const QString& hash, const QString& algo, const QString& target, int seed, const QString& result) {
    QSqlQuery q; q.prepare("INSERT INTO experiments VALUES(datetime('now'),?,?,?,?,?)");
    for (const QVariant& v : {QVariant(hash), QVariant(algo), QVariant(target), QVariant(seed), QVariant(result)}) q.addBindValue(v);
    return q.exec();
}
