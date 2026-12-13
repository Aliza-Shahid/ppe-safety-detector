"""Smoke test on the real model. Skips cleanly when weights or test images are absent."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "best.pt"
IMAGES = sorted((ROOT / "data" / "ppe" / "test" / "images").glob("*.jpg"))[:3]

pytestmark = [
    pytest.mark.skipif(not WEIGHTS.is_file(), reason="models/best.pt not present"),
    pytest.mark.skipif(not IMAGES, reason="no test images in data/ppe/test/images"),
]

EXPECTED = {0: "Mask", 1: "Safety-Vest", 2: "No-Safety-Vest", 3: "Person", 4: "machinery",
            5: "Safety-Cone", 6: "vehicle", 7: "Hardhat", 8: "No-Mask", 9: "No-Hardhat"}


@pytest.fixture(scope="module")
def det():
    pytest.importorskip("ultralytics")
    from src.detector import PPEDetector
    return PPEDetector(WEIGHTS)


def test_class_mapping_unchanged(det):
    assert det.model.names == EXPECTED


def test_runs_on_test_images(det, tmp_path):
    from src.detector import process_image
    for img in IMAGES:
        dets, viols, annotated = process_image(det, img, tmp_path / f"{img.stem}.jpg")
        assert annotated.ndim == 3
        assert all(0 <= d.conf <= 1 for d in dets)
        assert all(v.conf >= 0.5 and v.label in ("No-Hardhat", "No-Safety-Vest") for v in viols)
