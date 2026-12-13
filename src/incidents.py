"""What happens after a confirmed violation: snapshot -> SQLite row -> report -> Telegram alert.

Report generation and the Telegram upload run on one background worker thread so a slow
network never stalls the video loop. Every step is wrapped so a failure is logged, not raised.
"""
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2

from src.report import Incident
from src.rules import max_conf_by_label, violation_kinds


def build_caption(inc, report_text=None):
    where = inc.source + (f" (t={inc.video_time:.1f}s)" if inc.video_time is not None else "")
    conf = ", ".join(f"{k} {v:.2f}" for k, v in sorted(inc.confidences.items()))
    caption = (f"⚠️ PPE VIOLATION: {', '.join(inc.kinds)}\n"
               f"Time: {inc.timestamp}\nSource: {where}\nConfidence: {conf}")
    if report_text:
        caption += f"\n\n{report_text}"
    return caption


class IncidentHandler:
    def __init__(self, db=None, alerter=None, reporter=None, snapshot_dir="outputs/snapshots",
                 background=True, log=print, now=datetime.now):
        self.db = db
        self.alerter = alerter
        self.reporter = reporter
        self.snapshot_dir = Path(snapshot_dir)
        self._now = now
        self._log = log
        self._pool = ThreadPoolExecutor(max_workers=1) if background else None
        self._futures = []

    def handle(self, frame, viols, source, video_time=None, checks=1):
        """Record one confirmed violation event. `frame` should be the annotated frame."""
        event_id = uuid.uuid4().hex[:12]
        inc = Incident(timestamp=self._now().isoformat(timespec="seconds"), source=str(source),
                       kinds=violation_kinds(viols), confidences=max_conf_by_label(viols),
                       video_time=video_time, checks=checks)
        snapshot = self._save_snapshot(frame, event_id)
        if self.db is not None:
            try:
                self.db.log_event(event_id, inc.timestamp, inc.source, inc.confidences,
                                  snapshot_path=snapshot, video_time=video_time,
                                  alert_status="pending" if self.alerter else "off")
            except Exception as e:  # noqa: BLE001
                self._log(f"[db] could not log event: {e}")
        job = (event_id, inc, frame.copy())
        if self._pool:
            self._futures.append(self._pool.submit(self._follow_up, *job))
        else:
            self._follow_up(*job)
        return event_id, inc

    def _save_snapshot(self, frame, event_id):
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            path = self.snapshot_dir / f"{event_id}.jpg"
            return path if cv2.imwrite(str(path), frame) else None
        except Exception as e:  # noqa: BLE001
            self._log(f"[snapshot] could not save: {e}")
            return None

    def _follow_up(self, event_id, inc, frame):
        updates = {}
        report = None
        if self.reporter is not None:
            try:
                report = self.reporter.generate(inc)
                updates.update(report_text=report.text, report_source=report.source)
                if report.error:
                    self._log(f"[report] Gemini failed, used template: {report.error}")
            except Exception as e:  # noqa: BLE001
                self._log(f"[report] failed: {e}")
        if self.alerter is not None:
            try:
                # The template repeats the caption fields, so only an LLM report is worth appending.
                extra = report.text if report is not None and report.source == "gemini" else None
                res = self.alerter.send(frame, build_caption(inc, extra))
                updates["alert_status"] = res.status
                if res.status == "cooldown":
                    self._log(f"[alert] skipped: {res.detail}")
            except Exception as e:  # noqa: BLE001
                self._log(f"[alert] failed: {type(e).__name__}")
                updates["alert_status"] = "error"
        if self.db is not None and updates:
            try:
                self.db.update_event(event_id, **updates)
            except Exception as e:  # noqa: BLE001
                self._log(f"[db] could not update event: {e}")
        return updates

    def wait(self):
        """Block until queued reports/alerts are done."""
        for f in self._futures:
            f.result()
        self._futures.clear()

    def close(self):
        self.wait()
        if self._pool:
            self._pool.shutdown(wait=True)
