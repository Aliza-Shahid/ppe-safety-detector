import sqlite3

import pytest

from src.db import ViolationDB


@pytest.fixture
def db(tmp_path):
    return ViolationDB(tmp_path / "sub" / "v.db")


def test_creates_file_and_logs_one_row_per_type(db, tmp_path):
    ids = db.log_event("e1", "2026-12-13T10:15:00", "a.mp4", {"No-Hardhat": 0.8, "No-Safety-Vest": 0.6},
                       snapshot_path=tmp_path / "s.jpg", video_time=1.5)
    assert len(ids) == 2 and (tmp_path / "sub" / "v.db").exists()
    rows = db.recent()
    assert {r["violation_type"] for r in rows} == {"No-Hardhat", "No-Safety-Vest"}
    assert rows[0]["snapshot_path"].endswith("s.jpg") and rows[0]["video_time"] == 1.5


def test_update_event_and_whitelist(db):
    db.log_event("e1", "2026-12-13T10:15:00", "a", {"No-Hardhat": 0.8})
    db.update_event("e1", report_text="r", report_source="template", alert_status="sent")
    row = db.recent()[0]
    assert (row["report_text"], row["report_source"], row["alert_status"]) == ("r", "template", "sent")
    with pytest.raises(ValueError):
        db.update_event("e1", confidence=1.0)


def test_query_helpers(db):
    db.log_event("e1", "2026-12-13T10:15:00", "a", {"No-Hardhat": 0.8})
    db.log_event("e2", "2026-12-13T10:45:00", "b", {"No-Hardhat": 0.7, "No-Safety-Vest": 0.9})
    db.log_event("e3", "2026-12-14T09:00:00", "a", {"No-Safety-Vest": 0.55})
    assert db.counts_by_type() == {"No-Hardhat": 2, "No-Safety-Vest": 2}
    assert db.counts_over_time("day") == [("2026-12-13", "No-Hardhat", 2), ("2026-12-13", "No-Safety-Vest", 1),
                                          ("2026-12-14", "No-Safety-Vest", 1)]
    assert [r["event_id"] for r in db.recent(limit=1)] == ["e3"]
    assert {r["event_id"] for r in db.recent(source="a")} == {"e1", "e3"}
    assert db.count() == 4
    with pytest.raises(ValueError):
        db.counts_over_time("week")
    db.clear()
    assert db.count() == 0


def test_persists_across_instances(tmp_path):
    p = tmp_path / "v.db"
    ViolationDB(p).log_event("e1", "2026-12-13T10:15:00", "a", {"No-Hardhat": 0.8})
    assert ViolationDB(p).count() == 1


def test_parameterised_queries_are_injection_safe(db):
    evil = "x'); DROP TABLE violations; --"
    db.log_event("e1", "2026-12-13T10:15:00", evil, {"No-Hardhat": 0.8})
    assert db.recent(source=evil)[0]["source"] == evil


def test_in_memory(no_network):
    db = ViolationDB(":memory:")
    db.log_event("e1", "2026-12-13T10:15:00", "a", {"No-Hardhat": 0.8})
    assert db.count() == 1
