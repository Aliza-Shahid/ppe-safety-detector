"""Streamlit dashboard for the PPE violation detector.

Run from the repo root:  streamlit run app/dashboard.py
"""
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import Settings, env_hint  # noqa: E402
from src.db import ViolationDB  # noqa: E402
from src.detector import PPEDetector, process_video  # noqa: E402
from src.rules import violation_kinds  # noqa: E402

DEFAULTS = Settings()
st.set_page_config(page_title="PPE Safety Violation Detector", page_icon="🦺", layout="wide")


@st.cache_resource(show_spinner="Loading YOLOv8s model…")
def load_detector(weights):
    return PPEDetector(weights, DEFAULTS.conf, DEFAULTS.violation_conf, DEFAULTS.imgsz)


def get_db(path):
    return ViolationDB(path)


def make_handler(db, alerts_on, dry_run, cooldown, reports_on):
    """Alerter keeps its cooldown across Streamlit reruns via session_state."""
    from src.alerts import TelegramAlerter
    from src.incidents import IncidentHandler
    from src.report import ReportGenerator

    alerter = None
    if alerts_on:
        key = ("alerter", dry_run)
        if key not in st.session_state:
            st.session_state[key] = TelegramAlerter.from_env(cooldown=cooldown, dry_run=dry_run)
        alerter = st.session_state[key]
        alerter.cooldown = cooldown
    reporter = ReportGenerator.from_env() if reports_on else None
    return IncidentHandler(db=db, alerter=alerter, reporter=reporter, background=False,
                           snapshot_dir=str(ROOT / DEFAULTS.snapshot_dir), log=lambda m: None), alerter, reporter


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
weights = st.sidebar.text_input("Weights", str(ROOT / DEFAULTS.weights))
conf = st.sidebar.slider("Detection confidence", 0.05, 0.95, DEFAULTS.conf, 0.05)
viol_conf = st.sidebar.slider("Violation confidence", 0.05, 0.95, DEFAULTS.violation_conf, 0.05,
                              help="No-Hardhat / No-Safety-Vest must reach this to count.")
skip = st.sidebar.number_input("Run model every N frames (video)", 1, 30, DEFAULTS.skip)
confirm = st.sidebar.number_input("Checks in a row to confirm (video)", 1, 20, DEFAULTS.confirm)
st.sidebar.divider()
alerts_on = st.sidebar.toggle("Telegram alerts", value=False)
dry_run = st.sidebar.toggle("Dry run (don't actually send)", value=True, disabled=not alerts_on)
cooldown = st.sidebar.number_input("Alert cooldown (s)", 0, 3600, int(DEFAULTS.cooldown), disabled=not alerts_on)
reports_on = st.sidebar.toggle("Incident report (Gemini or template)", value=False)
log_on = st.sidebar.toggle("Log violations to SQLite", value=True)
db_path = st.sidebar.text_input("Database", str(ROOT / DEFAULTS.db_path))
hint = env_hint() if (alerts_on or reports_on) and not (ROOT / ".env").is_file() else None
if hint:
    st.sidebar.info(hint)

st.title("🦺 PPE Safety Violation Detector")
st.caption("YOLOv8s fine-tuned on a construction-site dataset. Flags missing hardhats and vests. "
           "Automated detections can be wrong: review before acting.")

try:
    det = load_detector(weights)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()
det.conf, det.violation_conf = conf, viol_conf

db = get_db(db_path)
handler, alerter, reporter = make_handler(db if log_on else None, alerts_on, dry_run, cooldown, reports_on)
status = [s.status_line() for s in (alerter, reporter) if s is not None]
if status:
    st.caption(" · ".join(status))

tab_detect, tab_log = st.tabs(["Detect", "Violation log"])

# ---------------------------------------------------------------- detect tab
with tab_detect:
    mode = st.radio("Input", ["Image", "Video", "Webcam snapshot"], horizontal=True)

    if mode in ("Image", "Webcam snapshot"):
        if mode == "Image":
            up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"])
            name = f"upload: {up.name}" if up else None
        else:
            st.caption("Takes one photo from your browser's camera. For a live stream use the CLI: "
                       "`python -m src.detector --source 0`.")
            up = st.camera_input("Take a snapshot")
            name = "webcam snapshot"
        if up is not None:
            frame = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                st.error("Could not read that image.")
            else:
                with st.spinner("Running the model (about 0.4 s on CPU)…"):
                    dets = det.detect(frame)
                    viols = det.violations(dets)
                    annotated = det.draw(frame, dets, viols)
                c1, c2 = st.columns([3, 2])
                c1.image(bgr_to_rgb(annotated), caption="Annotated result", width="stretch")
                with c2:
                    if viols:
                        st.error(f"Violation: {', '.join(violation_kinds(viols))}")
                    else:
                        st.success("No violation above the threshold.")
                    st.dataframe(pd.DataFrame([{"label": d.label, "confidence": round(d.conf, 2)}
                                               for d in dets]), hide_index=True, width="stretch")
                    # Streamlit reruns the script on every widget change: record each upload once.
                    key = (name, hash(up.getvalue()), conf, viol_conf)
                    if viols and st.session_state.get("last_logged") != key:
                        st.session_state["last_logged"] = key
                        event_id, _ = handler.handle(annotated, viols, name)
                        handler.close()
                        if log_on:
                            row = next((r for r in db.recent(5) if r["event_id"] == event_id), None)
                            if row:
                                st.caption(f"Logged. Alert: {row['alert_status']}")
                                if row["report_text"]:
                                    st.text(row["report_text"])

    else:  # video
        up = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        if up is not None and st.button("Process video", type="primary"):
            tmpdir = Path(tempfile.mkdtemp(prefix="ppe_"))
            src_path = tmpdir / up.name
            src_path.write_bytes(up.getvalue())
            out_path = tmpdir / f"{src_path.stem}_pred.mp4"
            bar = st.progress(0.0, text="Starting…")
            preview = st.empty()

            def on_progress(done, total):
                frac = min(done / total, 1.0) if total else 0.0
                bar.progress(frac, text=f"Frame {done} of {total or '?'} (CPU is slow: ~0.4 s per check)")

            with st.spinner("Processing video…"):
                events = process_video(det, str(src_path), str(out_path), int(skip), int(confirm),
                                       handler=handler, progress=on_progress, source_name=f"upload: {up.name}")
                handler.close()
            bar.progress(1.0, text="Done")
            st.success(f"{len(events)} confirmed violation event(s).")
            if events:
                st.dataframe(pd.DataFrame([{k: v for k, v in e.items() if k != "event_id"} for e in events]),
                             hide_index=True)
            st.download_button("Download annotated video (mp4)", out_path.read_bytes(),
                               file_name=out_path.name, mime="video/mp4")

# ---------------------------------------------------------------- log tab
with tab_log:
    rows = db.recent(500)
    if not rows:
        st.info("No violations logged yet. Run a detection with logging on.")
    else:
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Violations logged", len(df))
        m2.metric("Events", df["event_id"].nunique())
        m3.metric("Sources", df["source"].nunique())

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("By type")
            st.bar_chart(pd.Series(db.counts_by_type(), name="count"))
        with c2:
            st.subheader("Over time")
            bucket = st.selectbox("Bucket", ["hour", "day", "minute"], index=0)
            ot = pd.DataFrame(db.counts_over_time(bucket), columns=["time", "type", "count"])
            if not ot.empty:
                suffix = {"hour": ":00", "minute": "", "day": ""}[bucket]
                ot["time"] = ot["time"].str.replace("T", " ") + suffix
                # Stacked bars stay readable even when there is only one time bucket.
                st.bar_chart(ot.pivot_table(index="time", columns="type", values="count", fill_value=0))

        st.subheader("Log")
        show_cols = ["timestamp", "source", "violation_type", "confidence", "video_time",
                     "alert_status", "report_source", "snapshot_path"]
        st.dataframe(df[show_cols], hide_index=True, width="stretch")
        with st.expander("Reports"):
            for _, r in df.dropna(subset=["report_text"]).drop_duplicates("event_id").head(20).iterrows():
                st.text(r["report_text"])
        with st.expander("Danger zone"):
            sure = st.checkbox("I understand this deletes every logged violation")
            if st.button("Clear log", disabled=not sure):
                db.clear()
                st.rerun()
