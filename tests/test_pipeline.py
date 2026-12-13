"""process_video / process_image with a fake detector (no model, no GPU)."""
import cv2
import numpy as np
import pytest

from src import detector as dmod
from src.rules import Detection, find_violations


class FakeDetector:
    """Returns a violation for the frames whose brightness is > 0 (frame i is filled with i)."""

    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        self.calls += 1
        return [Detection("No-Hardhat", 0.9, (1, 1, 5, 5))] if frame.mean() > 100 else []

    def violations(self, dets):
        return find_violations(dets, 0.5)

    draw = staticmethod(dmod.PPEDetector.draw)


class Recorder:
    def __init__(self):
        self.events = []

    def handle(self, frame, viols, source, video_time=None, checks=1):
        self.events.append((source, video_time, checks))
        return f"e{len(self.events)}", None


def write_video(path, values, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (32, 32))
    for v in values:
        w.write(np.full((32, 32, 3), v, np.uint8))
    w.release()


@pytest.fixture
def video(tmp_path):
    # 40 frames: dark for 10, bright (violation) for 20, dark for 10
    p = tmp_path / "clip.avi"
    write_video(p, [0] * 10 + [255] * 20 + [0] * 10)
    return p


def test_skip_and_confirm(video, tmp_path):
    det, rec, prog = FakeDetector(), Recorder(), []
    events = dmod.process_video(det, str(video), tmp_path / "out.avi", skip=5, confirm=3, handler=rec,
                                progress=lambda d, t: prog.append((d, t)))
    assert det.calls == 8                        # every 5th of 40 frames
    assert len(events) == 1 and events[0]["frame"] == 20  # checks at 10, 15, 20 -> confirmed at 20
    assert events[0]["t"] == 2.0 and rec.events == [("clip.avi", 2.0, 3)]
    assert prog[-1][1] == 40


def test_confirm_too_high_never_fires(video):
    assert dmod.process_video(FakeDetector(), str(video), None, skip=5, confirm=5) == []


def test_bad_source_raises_clear_error(tmp_path):
    with pytest.raises(ValueError, match="Could not open"):
        dmod.process_video(FakeDetector(), str(tmp_path / "missing.mp4"), None)


def test_image_violation_goes_to_handler(tmp_path):
    p = tmp_path / "img.jpg"
    cv2.imwrite(str(p), np.full((32, 32, 3), 255, np.uint8))
    rec = Recorder()
    _, viols, _ = dmod.process_image(FakeDetector(), p, tmp_path / "o.jpg", handler=rec)
    assert len(viols) == 1 and rec.events == [("img.jpg", None, 1)] and (tmp_path / "o.jpg").exists()
    with pytest.raises(ValueError, match="Could not read"):
        dmod.process_image(FakeDetector(), tmp_path / "nope.jpg")


def test_cli_missing_weights_exits_cleanly(tmp_path, capsys):
    rc = dmod.main(["--source", "x.jpg", "--weights", str(tmp_path / "none.pt")])
    assert rc == 2 and "weights not found" in capsys.readouterr().err
