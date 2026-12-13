import requests

from src.report import Incident, ReportGenerator, template_report
from tests.conftest import FakeResponse, FakeSession

KEY = "AIza-test-key-not-real"
INC = Incident("2026-12-13T10:00:00", "site.mp4", ["NO HELMET"], {"No-Hardhat": 0.81}, video_time=12.4, checks=3)
OK = FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": "LLM report."}]}}]})


def gen(session, **kw):
    return ReportGenerator(KEY, "test-model", session=session, sleep=lambda s: None, **kw)


def test_template_is_deterministic_and_complete():
    a, b = template_report(INC), template_report(INC)
    assert a == b
    for piece in ("NO HELMET", "2026-12-13T10:00:00", "site.mp4 at 12.4s", "No-Hardhat 0.81", "3 consecutive", "false positive"):
        assert piece in a


def test_no_key_uses_template_without_network(no_network):
    r = ReportGenerator(None).generate(INC)
    assert r.source == "template" and r.error is None


def test_disabled_uses_template(no_network):
    assert ReportGenerator(KEY, enabled=False).generate(INC).source == "template"


def test_gemini_success_key_in_header_not_url(no_network):
    s = FakeSession(OK)
    r = gen(s).generate(INC)
    assert (r.source, r.text) == ("gemini", "LLM report.")
    url, kw = s.calls[0]
    assert KEY not in url and kw["headers"]["x-goog-api-key"] == KEY
    assert "test-model" in url and kw["timeout"]


def test_timeout_falls_back(no_network):
    r = gen(FakeSession(requests.Timeout("slow"))).generate(INC)
    assert r.source == "template" and "timed out" in r.error


def test_network_error_falls_back_without_leaking_key(no_network):
    r = gen(FakeSession(requests.ConnectionError(f"bad {KEY}"))).generate(INC)
    assert r.source == "template" and KEY not in r.error


def test_rate_limit_retries_once_then_succeeds(no_network):
    waits = []
    s = FakeSession(FakeResponse(429, headers={"Retry-After": "3"}), OK)
    g = ReportGenerator(KEY, session=s, sleep=waits.append)
    assert g.generate(INC).source == "gemini"
    assert 3.0 in waits and len(s.calls) == 2


def test_rate_limit_twice_falls_back(no_network):
    s = FakeSession(FakeResponse(429), FakeResponse(429))
    r = gen(s).generate(INC)
    assert r.source == "template" and "429" in r.error


def test_long_retry_after_is_not_waited_for(no_network):
    waits = []
    s = FakeSession(FakeResponse(429, headers={"Retry-After": "120"}))
    r = ReportGenerator(KEY, session=s, sleep=waits.append).generate(INC)
    assert r.source == "template" and 120.0 not in waits and len(s.calls) == 1


def test_http_error_and_empty_candidates_fall_back(no_network):
    assert "HTTP 500" in gen(FakeSession(FakeResponse(500))).generate(INC).error
    assert "no text" in gen(FakeSession(FakeResponse(200, {"candidates": []}))).generate(INC).error


def test_min_interval_between_calls(no_network, clock):
    waits = []
    g = ReportGenerator(KEY, session=FakeSession(OK, OK), clock=clock, sleep=waits.append, min_interval=4)
    g.generate(INC)
    clock.advance(1)
    g.generate(INC)
    assert waits == [3.0]
