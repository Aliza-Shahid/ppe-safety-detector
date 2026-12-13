"""Runtime settings: defaults here, optionally overridden by a YAML file, then by CLI flags."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml

ENV_FILE = Path(".env")


@dataclass
class Settings:
    weights: str = "models/best.pt"
    conf: float = 0.4            # minimum confidence to keep (and draw) a detection
    violation_conf: float = 0.5  # higher bar to count No-Hardhat / No-Safety-Vest as a violation
    imgsz: int = 640
    skip: int = 5                # run the model on every Nth video frame (CPU is ~368 ms/frame)
    confirm: int = 3             # consecutive checks with a violation before it is confirmed
    cooldown: float = 30.0       # seconds between Telegram alerts
    db_path: str = "outputs/violations.db"
    snapshot_dir: str = "outputs/snapshots"

    def validate(self):
        for name in ("conf", "violation_conf"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {v}")
        if self.skip < 1:
            raise ValueError(f"skip must be >= 1, got {self.skip}")
        if self.confirm < 1:
            raise ValueError(f"confirm must be >= 1, got {self.confirm}")
        if self.cooldown < 0:
            raise ValueError(f"cooldown must be >= 0, got {self.cooldown}")
        return self

    def as_dict(self):
        return asdict(self)


def load_settings(path=None, **overrides):
    """Defaults <- YAML file (if given) <- non-None keyword overrides (e.g. CLI flags)."""
    data = {}
    if path:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        known = {f.name for f in fields(Settings)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown keys in {p}: {sorted(unknown)}. Allowed: {sorted(known)}")
    data.update({k: v for k, v in overrides.items() if v is not None})
    return Settings(**data).validate()


def check_weights(path):
    """Fail early with a helpful message instead of an Ultralytics download attempt/stack trace."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"Model weights not found at '{p}'. Download best.pt (see README, 'Model weights') "
            f"and put it in models/, or pass --weights <path>."
        )
    return p


def env_hint():
    """One-line note about .env for startup messages. Never reads or prints values."""
    if ENV_FILE.is_file():
        return None
    return ("No .env file found: Telegram alerts and Gemini reports are disabled. "
            "Copy .env.example to .env and fill it in to enable them.")
