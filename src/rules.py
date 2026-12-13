"""Pure violation logic (no model, no I/O) so it can be unit-tested quickly."""
from dataclasses import dataclass

VIOLATION_LABELS = {"No-Hardhat": "NO HELMET", "No-Safety-Vest": "NO VEST"}
SHOWN = {"Person", "Hardhat", "Safety-Vest", "No-Hardhat", "No-Safety-Vest"}


@dataclass
class Detection:
    label: str
    conf: float
    box: tuple  # x1, y1, x2, y2


def find_violations(dets, violation_conf=0.5):
    """Only No-Hardhat / No-Safety-Vest at or above `violation_conf` count as violations."""
    return [d for d in dets if d.label in VIOLATION_LABELS and d.conf >= violation_conf]


def violation_kinds(viols):
    """Sorted human-readable kinds, e.g. ['NO HELMET', 'NO VEST']."""
    return sorted({VIOLATION_LABELS[v.label] for v in viols})


def max_conf_by_label(viols):
    """{'No-Hardhat': 0.81, ...}: highest confidence per violation class."""
    out = {}
    for v in viols:
        out[v.label] = max(out.get(v.label, 0.0), v.conf)
    return out


class ConfirmationTracker:
    """Confirms a violation after `confirm` consecutive checks that contain one.

    Fires once per uninterrupted run: the streak keeps growing after confirmation and only a
    clean check (no violation) resets it, so a person standing still is not re-confirmed on
    every check. Repeated alerts for long runs are further limited by the alert cooldown.
    """

    def __init__(self, confirm=3):
        if confirm < 1:
            raise ValueError("confirm must be >= 1")
        self.confirm = confirm
        self.streak = 0

    def update(self, has_violation):
        self.streak = self.streak + 1 if has_violation else 0
        return self.streak == self.confirm

    def reset(self):
        self.streak = 0
