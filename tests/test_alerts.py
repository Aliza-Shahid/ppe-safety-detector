import requests

from src.alerts import CAPTION_LIMIT, TelegramAlerter, redact
from tests.conftest import FakeResponse, FakeSession

TOKEN = "123456:SECRET-token-value"


def make(clock, session, **kw):
    logs = []
    a = TelegramAlerter(TOKEN, "42", cooldown=30, clock=clock, session=session, log=logs.append, **kw)
    return a, logs


def test_sends_photo_with_caption(frame, clock, no_network):
    s = FakeSession(FakeResponse(200, {"ok": True}))
    a, _ = make(clock, s)
    res = a.send(frame, "hello")
    assert res.status == "sent" and res.ok
    url, kw = s.calls[0]
    assert url.endswith("/sendPhoto")
    assert kw["data"] == {"chat_id": "42", "caption": "hello"}
    assert kw["files"]["photo"][2] == "image/jpeg"
    assert kw["timeout"] > 0


def test_cooldown_blocks_then_allows(frame, clock, no_network):
    s = FakeSession()
    a, _ = make(clock, s)
    assert a.send(frame, "1").status == "sent"
    clock.advance(10)
    assert a.send(frame, "2").status == "cooldown"
    clock.advance(20)
    assert a.send(frame, "3").status == "sent"
    assert len(s.calls) == 2


def test_failed_send_does_not_start_cooldown(frame, clock, no_network):
    s = FakeSession(FakeResponse(500, {"description": "oops"}), FakeResponse(200))
    a, _ = make(clock, s)
    assert a.send(frame, "x").status == "error"
    assert a.send(frame, "x").status == "sent"


def test_missing_keys_disable_without_raising(frame, clock, no_network):
    a = TelegramAlerter(None, None, clock=clock, log=lambda m: None)
    assert not a.configured
    assert a.send(frame, "x").status == "disabled"


def test_from_env_without_keys(monkeypatch, tmp_path):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)  # ignore a real .env
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert not TelegramAlerter.from_env().configured


def test_network_error_never_leaks_token(frame, clock, no_network):
    err = requests.ConnectionError(f"Max retries exceeded with url: /bot{TOKEN}/sendPhoto")
    a, logs = make(clock, FakeSession(err))
    res = a.send(frame, "x")
    assert res.status == "error"
    assert TOKEN not in res.detail and all(TOKEN not in m for m in logs)


def test_telegram_error_description_is_redacted(frame, clock, no_network):
    s = FakeSession(FakeResponse(401, {"ok": False, "description": f"Unauthorized {TOKEN}"}))
    a, logs = make(clock, s)
    res = a.send(frame, "x")
    assert res.status == "error" and "401" in res.detail
    assert TOKEN not in res.detail and all(TOKEN not in m for m in logs)


def test_rate_limit_and_non_json_responses(frame, clock, no_network):
    s = FakeSession(FakeResponse(429, {"description": "Too Many Requests", "parameters": {"retry_after": 7}}),
                    FakeResponse(502, bad_json=True))
    a, _ = make(clock, s)
    assert "retry after 7s" in a.send(frame, "x").detail
    assert "unreadable" in a.send(frame, "x").detail


def test_dry_run_prints_and_never_posts(frame, clock, no_network):
    s = FakeSession()
    a, logs = make(clock, s, dry_run=True)
    res = a.send(frame, "caption text")
    assert res.status == "dry_run" and not s.calls
    assert "DRY RUN" in logs[0] and "caption text" in logs[0]
    assert a.send(frame, "again").status == "cooldown"  # dry run honours the cooldown too


def test_dry_run_works_without_keys(frame, clock):
    a = TelegramAlerter(None, None, dry_run=True, clock=clock, log=lambda m: None)
    assert a.send(frame, "x").status == "dry_run"


def test_long_caption_is_trimmed(frame, clock, no_network):
    s = FakeSession()
    a, _ = make(clock, s)
    a.send(frame, "a" * 5000)
    assert len(s.calls[0][1]["data"]["caption"]) == CAPTION_LIMIT


def test_redact():
    assert redact(f"x {TOKEN} y", TOKEN, None) == "x *** y"
