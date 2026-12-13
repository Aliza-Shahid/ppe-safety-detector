import pytest

from src.rules import ConfirmationTracker, Detection, find_violations, max_conf_by_label, violation_kinds


def d(label, conf):
    return Detection(label, conf, (0, 0, 10, 10))


def test_only_no_hardhat_and_no_vest_count():
    dets = [d("Person", 0.9), d("Hardhat", 0.9), d("Safety-Vest", 0.9), d("No-Hardhat", 0.9), d("No-Safety-Vest", 0.9)]
    assert {v.label for v in find_violations(dets)} == {"No-Hardhat", "No-Safety-Vest"}


def test_violation_threshold_is_inclusive_and_default_half():
    dets = [d("No-Hardhat", 0.5), d("No-Hardhat", 0.49), d("No-Safety-Vest", 0.51)]
    assert [v.conf for v in find_violations(dets)] == [0.5, 0.51]
    assert find_violations(dets, violation_conf=0.6) == []


def test_kinds_and_max_conf():
    viols = [d("No-Hardhat", 0.6), d("No-Hardhat", 0.8), d("No-Safety-Vest", 0.7)]
    assert violation_kinds(viols) == ["NO HELMET", "NO VEST"]
    assert max_conf_by_label(viols) == {"No-Hardhat": 0.8, "No-Safety-Vest": 0.7}


def test_confirms_after_three_consecutive_checks_once():
    t = ConfirmationTracker(3)
    assert [t.update(True) for _ in range(6)] == [False, False, True, False, False, False]


def test_clean_check_resets_streak():
    t = ConfirmationTracker(3)
    seq = [True, True, False, True, True, True]
    assert [t.update(x) for x in seq] == [False, False, False, False, False, True]


def test_new_run_after_reset_confirms_again():
    t = ConfirmationTracker(2)
    out = [t.update(x) for x in [True, True, True, False, True, True]]
    assert out == [False, True, False, False, False, True]


def test_confirm_one_and_invalid():
    t = ConfirmationTracker(1)
    assert t.update(True) is True
    with pytest.raises(ValueError):
        ConfirmationTracker(0)
