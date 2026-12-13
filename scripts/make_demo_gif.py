"""Make the README demo GIF from a clip you place in data/videos/ (git-ignored).

    python scripts/make_demo_gif.py                       # first video in data/videos/
    python scripts/make_demo_gif.py --video data/videos/site.mp4 --start 12 --duration 6

Only use footage you have the right to publish, and avoid identifiable people (or have their
consent). Review the GIF before committing it.
"""
import argparse
import sys
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Settings  # noqa: E402
from src.detector import PPEDetector  # noqa: E402

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def pick_video(arg):
    if arg:
        return Path(arg)
    folder = ROOT / "data" / "videos"
    vids = sorted(p for p in folder.glob("*") if p.suffix.lower() in VIDEO_EXT) if folder.is_dir() else []
    if not vids:
        sys.exit(f"No video found. Put a clip in {folder} or pass --video <path>.")
    return vids[0]


def main(argv=None):
    d = Settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="input clip (default: first video in data/videos/)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "demo.gif"))
    ap.add_argument("--start", type=float, default=0.0, help="start time in seconds")
    ap.add_argument("--duration", type=float, default=6.0, help="seconds of video to use")
    ap.add_argument("--fps", type=float, default=8.0, help="GIF frame rate")
    ap.add_argument("--width", type=int, default=640, help="GIF width in pixels")
    ap.add_argument("--weights", default=str(ROOT / d.weights))
    ap.add_argument("--conf", type=float, default=d.conf)
    ap.add_argument("--viol-conf", type=float, default=d.violation_conf)
    a = ap.parse_args(argv)

    video = pick_video(a.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        sys.exit(f"Could not open {video}")
    det = PPEDetector(a.weights, a.conf, a.viol_conf)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(int(round(src_fps / a.fps)), 1)
    first, last = int(a.start * src_fps), int((a.start + a.duration) * src_fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    frames, i = [], first
    while i < last:
        ok, frame = cap.read()
        if not ok:
            break
        if (i - first) % step == 0:  # every sampled frame is a model check
            dets = det.detect(frame)
            out = det.draw(frame, dets, det.violations(dets))
            h, w = out.shape[:2]
            out = cv2.resize(out, (a.width, int(h * a.width / w)), interpolation=cv2.INTER_AREA)
            frames.append(Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)))
            print(f"\rframe {len(frames)}", end="", flush=True)
        i += 1
    cap.release()
    if not frames:
        sys.exit("No frames read: check --start/--duration against the clip length.")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(a.out, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(1000 / a.fps), optimize=False)
    size = Path(a.out).stat().st_size / 1e6
    print(f"\nWrote {a.out}: {len(frames)} frames, {size:.1f} MB. Review it before committing.")
    if size > 10:
        print("Tip: GitHub renders big GIFs slowly; try --width 480, --fps 6 or a shorter --duration.")


if __name__ == "__main__":
    main()
