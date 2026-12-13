"""PPE violation detector: YOLOv8 inference + violation rules (images, video, webcam).

CLI:  python -m src.detector --source <image|video|0> [--alert] [--dry-run] [--report]
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

from src.config import check_weights, env_hint, load_settings
from src.rules import (SHOWN, VIOLATION_LABELS, ConfirmationTracker, Detection, find_violations,
                       violation_kinds)

GREEN, RED, BLUE = (0, 200, 0), (0, 0, 255), (255, 160, 0)  # BGR colors
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

__all__ = ["PPEDetector", "Detection", "VIOLATION_LABELS", "process_image", "process_video", "main"]


class PPEDetector:
    def __init__(self, weights="models/best.pt", conf=0.4, violation_conf=0.5, imgsz=640):
        from ultralytics import YOLO  # imported here so the rule/alert modules load without torch

        self.model = YOLO(str(check_weights(weights)))
        self.conf = conf                      # minimum confidence to keep a detection
        self.violation_conf = violation_conf  # higher bar to count something as a violation
        self.imgsz = imgsz

    def detect(self, frame):
        r = self.model(frame, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        dets = []
        for b in r.boxes:
            label = r.names[int(b.cls[0])]
            if label in SHOWN:
                x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
                dets.append(Detection(label, float(b.conf[0]), (x1, y1, x2, y2)))
        return dets

    def violations(self, dets):
        return find_violations(dets, self.violation_conf)

    @staticmethod
    def draw(frame, dets, viols):
        out = frame.copy()
        viol_ids = {id(v) for v in viols}
        for d in dets:
            if id(d) in viol_ids:
                color = RED
            elif d.label in VIOLATION_LABELS:
                continue  # violation class below the violation threshold: don't draw
            elif d.label == "Person":
                color = BLUE
            else:
                color = GREEN
            x1, y1, x2, y2 = d.box
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            text = f"{VIOLATION_LABELS.get(d.label, d.label)} {d.conf:.2f}"
            cv2.putText(out, text, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        if viols:
            kinds = ", ".join(violation_kinds(viols))
            cv2.rectangle(out, (0, 0), (out.shape[1], 32), RED, -1)
            cv2.putText(out, f"VIOLATION: {kinds}", (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return out


def analyze_frame(det, frame):
    dets = det.detect(frame)
    viols = det.violations(dets)
    return dets, viols, det.draw(frame, dets, viols)


def process_image(det, path, out_path=None, handler=None, source_name=None):
    """Single image = one check: any violation is recorded immediately (no streak possible)."""
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Could not read image: {path}")
    dets, viols, annotated = analyze_frame(det, frame)
    if out_path:
        cv2.imwrite(str(out_path), annotated)
    kinds = violation_kinds(viols)
    print(f"{Path(path).name}: {len(dets)} detections, violations: {kinds or 'none'} -> {out_path}")
    if viols and handler is not None:
        handler.handle(annotated, viols, source_name or Path(path).name, checks=1)
    return dets, viols, annotated


def process_video(det, source, out_path=None, skip=5, confirm=3, show=False, handler=None,
                  progress=None, source_name=None, max_frames=None):
    """Run on a video file or webcam index. Returns a list of confirmed events.

    The model runs every `skip` frames; a violation is confirmed after `confirm` consecutive
    checks contain one. `progress(done, total)` is called after each check (total may be 0
    for webcams).
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"Could not open video source: {source}")
    is_cam = isinstance(source, int)
    name = source_name or ("webcam" if is_cam else Path(str(source)).name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not is_cam else 0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out_path else None
    tracker = ConfirmationTracker(confirm)
    dets, viols, events, i, t0 = [], [], [], 0, time.time()
    try:
        while max_frames is None or i < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            checked = i % skip == 0  # run the model only every `skip` frames (CPU is slow)
            if checked:
                dets = det.detect(frame)
                viols = det.violations(dets)
            annotated = det.draw(frame, dets, viols)
            if checked and tracker.update(bool(viols)):
                stamp = (time.time() - t0) if is_cam else i / fps
                kinds = violation_kinds(viols)
                event = {"t": round(stamp, 1), "kinds": kinds, "frame": i}
                print(f"[CONFIRMED VIOLATION] t={stamp:.1f}s {kinds}")
                if handler is not None:
                    event["event_id"], _ = handler.handle(
                        annotated, viols, name, video_time=None if is_cam else round(stamp, 1), checks=confirm)
                events.append(event)
            if checked and progress is not None:
                progress(i + 1, total)
            if writer:
                writer.write(annotated)
            if show:
                cv2.imshow("PPE detector (press q to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            i += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    print(f"Done. {i} frames, {len(events)} confirmed violation event(s). Output: {out_path}")
    return events


def build_handler(settings, alert=False, dry_run=False, report=False, log_db=True):
    """Wire up DB / Telegram / report according to flags. Imports stay local and cheap."""
    from src.alerts import TelegramAlerter
    from src.db import ViolationDB
    from src.incidents import IncidentHandler
    from src.report import ReportGenerator

    alerter = TelegramAlerter.from_env(cooldown=settings.cooldown, dry_run=dry_run) if (alert or dry_run) else None
    reporter = ReportGenerator.from_env() if report else None
    db = ViolationDB(settings.db_path) if log_db else None
    for part in (alerter, reporter):
        if part is not None:
            print(part.status_line())
    if alerter is not None and not alerter.configured and not dry_run:
        hint = env_hint()
        print(hint or "Telegram is not configured: alerts will be skipped (detection continues).")
    return IncidentHandler(db=db, alerter=alerter, reporter=reporter, snapshot_dir=settings.snapshot_dir)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Detect missing hardhats / safety vests.")
    ap.add_argument("--source", required=True, help="image path, video path, or 0 for webcam")
    ap.add_argument("--out", default=None, help="annotated output path (default: outputs/<name>_pred.*)")
    ap.add_argument("--config", default=None, help="optional YAML settings file (see config.yaml)")
    ap.add_argument("--weights", default=None, help="model weights (default models/best.pt)")
    ap.add_argument("--conf", type=float, default=None, help="min detection confidence (default 0.4)")
    ap.add_argument("--viol-conf", type=float, default=None, help="min violation confidence (default 0.5)")
    ap.add_argument("--skip", type=int, default=None, help="run the model every N frames (default 5)")
    ap.add_argument("--confirm", type=int, default=None, help="checks in a row to confirm (default 3)")
    ap.add_argument("--cooldown", type=float, default=None, help="seconds between alerts (default 30)")
    ap.add_argument("--show", action="store_true", help="show a live window")
    ap.add_argument("--alert", action="store_true", help="send Telegram alerts (needs .env)")
    ap.add_argument("--dry-run", action="store_true", help="print the alerts instead of sending them")
    ap.add_argument("--report", action="store_true", help="add an incident report (Gemini or template)")
    ap.add_argument("--no-log", action="store_true", help="do not write to the SQLite log")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    try:
        s = load_settings(a.config, weights=a.weights, conf=a.conf, violation_conf=a.viol_conf,
                          skip=a.skip, confirm=a.confirm, cooldown=a.cooldown)
        det = PPEDetector(s.weights, s.conf, s.violation_conf, s.imgsz)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2

    Path("outputs").mkdir(exist_ok=True)
    handler = build_handler(s, alert=a.alert, dry_run=a.dry_run, report=a.report, log_db=not a.no_log)
    try:
        if a.source.isdigit():
            out = a.out or "outputs/webcam_pred.mp4"
            process_video(det, int(a.source), out, s.skip, s.confirm, show=True, handler=handler)
        elif Path(a.source).suffix.lower() in IMAGE_EXT:
            out = a.out or f"outputs/{Path(a.source).stem}_pred.jpg"
            process_image(det, a.source, out, handler=handler)
        else:
            out = a.out or f"outputs/{Path(a.source).stem}_pred.mp4"
            process_video(det, a.source, out, s.skip, s.confirm, show=a.show, handler=handler)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    finally:
        handler.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
