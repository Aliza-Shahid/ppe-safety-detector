from datetime import datetime

from src.alerts import TelegramAlerter
from src.db import ViolationDB
from src.incidents import IncidentHandler, build_caption
from src.report import Incident, ReportGenerator
from src.rules import Detection
from tests.conftest import FakeResponse, FakeSession

NOW = lambda: datetime(2026, 12, 13, 10, 0, 0)  # noqa: E731
VIOLS = [Detection("No-Hardhat", 0.81, (0, 0, 5, 5)), Detection("No-Safety-Vest", 0.66, (0, 0, 5, 5))]


def test_full_flow_logs_reports_and_alerts(tmp_path, frame, clock, no_network):
    db = ViolationDB(tmp_path / "v.db")
    session = FakeSession(FakeResponse(200))
    alerter = TelegramAlerter("tok", "1", session=session, clock=clock, log=lambda m: None)
    h = IncidentHandler(db, alerter, ReportGenerator(None), snapshot_dir=tmp_path / "snaps", background=True, now=NOW)
    event_id, inc = h.handle(frame, VIOLS, "site.mp4", video_time=4.0, checks=3)
    h.close()
    rows = db.recent()
    assert len(rows) == 2 and {r["event_id"] for r in rows} == {event_id}
    assert all(r["alert_status"] == "sent" and r["report_source"] == "template" for r in rows)
    assert (tmp_path / "snaps" / f"{event_id}.jpg").exists()
    caption = session.calls[0][1]["data"]["caption"]
    assert "NO HELMET, NO VEST" in caption and "site.mp4 (t=4.0s)" in caption and "2026-12-13T10:00:00" in caption


def test_alert_failure_is_recorded_not_raised(tmp_path, frame, clock, no_network):
    db = ViolationDB(tmp_path / "v.db")
    alerter = TelegramAlerter("tok", "1", session=FakeSession(FakeResponse(500)), clock=clock, log=lambda m: None)
    h = IncidentHandler(db, alerter, None, snapshot_dir=tmp_path, background=False, now=NOW, log=lambda m: None)
    h.handle(frame, VIOLS[:1], "x.jpg")
    assert db.recent()[0]["alert_status"] == "error"


def test_broken_parts_never_crash(tmp_path, frame):
    class Boom:
        def __getattr__(self, name):
            raise RuntimeError("boom")
    logs = []
    h = IncidentHandler(Boom(), Boom(), Boom(), snapshot_dir=tmp_path, background=False, log=logs.append)
    h.handle(frame, VIOLS, "x.jpg")
    assert any("[db]" in m for m in logs) and any("[alert]" in m for m in logs)


def test_no_alerter_marks_off(tmp_path, frame):
    db = ViolationDB(tmp_path / "v.db")
    IncidentHandler(db, None, None, snapshot_dir=tmp_path, background=False).handle(frame, VIOLS[:1], "x")
    assert db.recent()[0]["alert_status"] == "off"


def test_caption_appends_report():
    inc = Incident("t", "webcam", ["NO VEST"], {"No-Safety-Vest": 0.7})
    assert build_caption(inc).endswith("No-Safety-Vest 0.70")
    assert build_caption(inc, "R").endswith("\n\nR")
