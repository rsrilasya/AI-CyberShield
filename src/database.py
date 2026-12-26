
import sqlite3
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "reports" / "cybershield.db"


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                anomaly INTEGER NOT NULL,
                severity TEXT NOT NULL,
                risk_score REAL NOT NULL
            )
        """)
        conn.commit()


def save_alerts(results):
    initialize_database()

    rows = [
        (
            datetime.now().isoformat(timespec="seconds"),
            str(row["prediction"]),
            float(row["confidence"]),
            int(row["anomaly"]),
            str(row["severity"]),
            float(row["risk_score"])
        )
        for _, row in results.iterrows()
    ]

    with get_connection() as conn:
        conn.executemany("""
            INSERT INTO alerts
            (timestamp, prediction, confidence, anomaly, severity, risk_score)
            VALUES (?, ?, ?, ?, ?, ?)
        """, rows)
        conn.commit()


def get_alert_history(limit=1000):
    initialize_database()

    with get_connection() as conn:
        return __import__("pandas").read_sql_query(
            """
            SELECT * FROM alerts
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(limit,)
        )


def clear_alert_history():
    initialize_database()

    with get_connection() as conn:
        conn.execute("DELETE FROM alerts")
        conn.commit()
