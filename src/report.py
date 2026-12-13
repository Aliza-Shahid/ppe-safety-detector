"""Short incident reports: Gemini when a key is set, a deterministic template otherwise.

Only structured violation data (types, confidences, time, source) is sent to the API, never
the image. The API key travels in a header (x-goog-api-key), not in the URL.
"""
import os
import time
from dataclasses import dataclass, field

import requests

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_MODEL = "gemini-flash-latest"
MAX_RETRY_WAIT = 10.0  # seconds we are willing to wait after a 429 before falling back


@dataclass
class Incident:
    timestamp: str                       # human-readable local time
    source: str                          # file name, "webcam", "upload: x.jpg", ...
    kinds: list                          # ["NO HELMET", ...]
    confidences: dict = field(default_factory=dict)  # {"No-Hardhat": 0.81, ...}
    video_time: float = None             # seconds into the video, if any
    checks: int = 1                      # consecutive checks that confirmed it


@dataclass
class Report:
    text: str
    source: str           # "gemini" | "template"
    error: str = None     # why Gemini was not used, if it was attempted


def template_report(inc):
    """Deterministic fallback: same input, same text."""
    where = inc.source + (f" at {inc.video_time:.1f}s" if inc.video_time is not None else "")
    conf = ", ".join(f"{k} {v:.2f}" for k, v in sorted(inc.confidences.items())) or "n/a"
    kinds = " and ".join(inc.kinds) if inc.kinds else "PPE violation"
    checked = (f"Confirmed over {inc.checks} consecutive checks."
               if inc.checks > 1 else "Single-image check (no temporal confirmation).")
    return (
        f"Incident report: {kinds}\n"
        f"Time: {inc.timestamp}\n"
        f"Source: {where}\n"
        f"Detector confidence: {conf}. {checked}\n"
        f"Action: a supervisor should review the snapshot and remind the worker of PPE rules. "
        f"This is an automated detection and may be a false positive."
    )


def _prompt(inc):
    return (
        "Write a short, factual workplace safety incident note (max 80 words, plain text, no "
        "markdown, no invented names or details). Say it is an automated detection that needs "
        "human review. Data:\n"
        f"- time: {inc.timestamp}\n- source: {inc.source}\n"
        f"- video time (s): {inc.video_time if inc.video_time is not None else 'n/a'}\n"
        f"- violations: {', '.join(inc.kinds)}\n"
        f"- detector confidences: {inc.confidences}\n"
        f"- consecutive checks: {inc.checks}"
    )


class ReportGenerator:
    def __init__(self, api_key=None, model=None, timeout=(5, 20), min_interval=4.0,
                 session=None, clock=time.monotonic, sleep=time.sleep, enabled=True):
        self.api_key = api_key
        self.model = model or DEFAULT_MODEL
        self.timeout = timeout
        self.min_interval = min_interval   # simple client-side rate limit between calls
        self.enabled = enabled
        self._session = session or requests
        self._clock = clock
        self._sleep = sleep
        self._last_call = None

    @classmethod
    def from_env(cls, **kwargs):
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        return cls(os.getenv("GEMINI_API_KEY") or None, os.getenv("GEMINI_MODEL") or None, **kwargs)

    @property
    def uses_llm(self):
        return bool(self.enabled and self.api_key)

    def status_line(self):
        if not self.enabled:
            return "Incident reports: off"
        return (f"Incident reports: Gemini ({self.model}), template fallback" if self.api_key
                else "Incident reports: template (no GEMINI_API_KEY in .env)")

    def generate(self, inc):
        """Never raises: any problem falls back to the template."""
        if not self.uses_llm:
            return Report(template_report(inc), "template")
        try:
            text = self._call_gemini(inc)
            return Report(text, "gemini")
        except Exception as e:  # noqa: BLE001 - any failure must fall back, not crash detection
            msg = str(e).replace(self.api_key, "***") if self.api_key else str(e)
            return Report(template_report(inc), "template", error=msg)

    def _call_gemini(self, inc):
        if self._last_call is not None:
            wait = self.min_interval - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)
        body = {"contents": [{"parts": [{"text": _prompt(inc)}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 200}}
        for attempt in range(2):
            self._last_call = self._clock()
            try:
                resp = self._session.post(
                    GEMINI_URL.format(model=self.model), json=body, timeout=self.timeout,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                )
            except requests.Timeout:
                raise RuntimeError("Gemini request timed out") from None
            except requests.RequestException as e:
                raise RuntimeError(f"Gemini network error ({type(e).__name__})") from None
            if resp.status_code == 429 and attempt == 0:
                wait = _retry_after(resp)
                if wait is not None and wait <= MAX_RETRY_WAIT:
                    self._sleep(wait)
                    continue
                raise RuntimeError("Gemini rate limit (429)")
            if resp.status_code != 200:
                raise RuntimeError(f"Gemini HTTP {resp.status_code}")
            return _extract_text(resp.json())
        raise RuntimeError("Gemini rate limit (429) after retry")


def _retry_after(resp):
    try:
        return float(resp.headers.get("Retry-After", 2))
    except (TypeError, ValueError):
        return 2.0


def _extract_text(data):
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("Gemini returned no text (blocked or empty response)") from None
    if not text:
        raise RuntimeError("Gemini returned empty text")
    return text
