"""SQLite violation log. One row per violation type per confirmed event."""
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id       TEXT NOT NULL,
    timestamp      TEXT NOT NULL,          -- ISO 8601, local time
    source         TEXT NOT NULL,
    violation_type TEXT NOT NULL,          -- No-Hardhat | No-Safety-Vest
    confidence     REAL NOT NULL,
    video_time     REAL,                   -- seconds into the video, NULL for images/webcam
    snapshot_path  TEXT,
    report_text    TEXT,
    report_source  TEXT,                   -- gemini | template
    alert_status   TEXT                    -- sent | dry_run | cooldown | disabled | error | off
);
CREATE INDEX IF NOT EXISTS idx_violations_ts ON violations(timestamp);
"""

COLUMNS = ["id", "event_id", "timestamp", "source", "violation_type", "confidence", "video_time",
           "snapshot_path", "report_text", "report_source", "alert_status"]


class ViolationDB:
    """Opens a short-lived connection per call, so it is safe to use from a worker thread."""

    def __init__(self, path="outputs/violations.db"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._mem = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)

    def _conn(self):
        if self._mem is not None:
            return _NoClose(self._mem)
        conn = sqlite3.connect(self.path, timeout=10)
        return closing_commit(conn)

    def log_event(self, event_id, timestamp, source, confidences, snapshot_path=None,
                  video_time=None, report_text=None, report_source=None, alert_status=None):
        """Insert one row per violation type in `confidences` ({label: conf}). Returns row ids."""
        ids = []
        with self._conn() as c:
            for vtype, conf in sorted(confidences.items()):
                cur = c.execute(
                    "INSERT INTO violations (event_id, timestamp, source, violation_type, confidence,"
                    " video_time, snapshot_path, report_text, report_source, alert_status)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (event_id, timestamp, source, vtype, float(conf), video_time,
                     str(snapshot_path) if snapshot_path else None, report_text, report_source, alert_status),
                )
                ids.append(cur.lastrowid)
        return ids

    def update_event(self, event_id, **values):
        allowed = {"report_text", "report_source", "alert_status", "snapshot_path"}
        bad = set(values) - allowed
        if bad:
            raise ValueError(f"cannot update {sorted(bad)}")
        if not values:
            return
        sets = ", ".join(f"{k} = ?" for k in values)
        with self._conn() as c:
            c.execute(f"UPDATE violations SET {sets} WHERE event_id = ?", (*values.values(), event_id))

    def recent(self, limit=200, source=None):
        q = f"SELECT {', '.join(COLUMNS)} FROM violations"
        args = []
        if source:
            q += " WHERE source = ?"
            args.append(source)
        q += " ORDER BY timestamp DESC, id DESC LIMIT ?"
        args.append(int(limit))
        with self._conn() as c:
            return [dict(zip(COLUMNS, row)) for row in c.execute(q, args)]

    def counts_by_type(self):
        with self._conn() as c:
            rows = c.execute("SELECT violation_type, COUNT(*) FROM violations GROUP BY violation_type"
                             " ORDER BY violation_type").fetchall()
        return dict(rows)

    def counts_over_time(self, bucket="hour"):
        """[(bucket_start, violation_type, count)]; bucket is 'minute', 'hour' or 'day'."""
        lengths = {"minute": 16, "hour": 13, "day": 10}
        if bucket not in lengths:
            raise ValueError("bucket must be minute, hour or day")
        n = lengths[bucket]
        with self._conn() as c:
            return c.execute(
                f"SELECT substr(timestamp, 1, {n}) AS b, violation_type, COUNT(*) FROM violations"
                " GROUP BY b, violation_type ORDER BY b", ()).fetchall()

    def count(self):
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM violations").fetchone()[0]

    def clear(self):
        with self._conn() as c:
            c.execute("DELETE FROM violations")


class closing_commit:
    """Context manager: commit on success, roll back on error, always close."""

    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self.conn

    def __exit__(self, exc_type, *_):
        with closing(self.conn):
            if exc_type is None:
                self.conn.commit()
            else:
                self.conn.rollback()


class _NoClose(closing_commit):
    def __exit__(self, exc_type, *_):
        if exc_type is None:
            self.conn.commit()
        else:
            self.conn.rollback()
