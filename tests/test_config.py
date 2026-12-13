import pytest

from src.config import Settings, check_weights, load_settings


def test_defaults_match_documented_values():
    s = load_settings()
    assert (s.conf, s.violation_conf, s.skip, s.confirm, s.cooldown) == (0.4, 0.5, 5, 3, 30.0)


def test_yaml_then_overrides(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("skip: 10\nconfirm: 4\n")
    s = load_settings(p, confirm=2, conf=None)
    assert (s.skip, s.confirm, s.conf) == (10, 2, 0.4)


def test_repo_config_yaml_equals_defaults():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert load_settings(root / "config.yaml") == Settings()


@pytest.mark.parametrize("bad", [{"conf": 1.5}, {"skip": 0}, {"confirm": 0}, {"cooldown": -1}])
def test_validation(bad):
    with pytest.raises(ValueError):
        load_settings(**bad)


def test_unknown_key_and_missing_file(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("skp: 3\n")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_settings(p)
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.yaml")


def test_missing_weights_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        check_weights(tmp_path / "best.pt")
