"""Telegram photo alerts with a cooldown.

Credentials come from the environment (.env), never from code. Nothing in here raises on a
missing key, a network problem or a Telegram error: detection must keep running. The bot
token is part of the Telegram API URL, so every message we print goes through `redact()`.
"""
import os
import time
from dataclasses import dataclass

import cv2
import requests

API_URL = "https://api.telegram.org/bot{token}/sendPhoto"
CAPTION_LIMIT = 1024  # Telegram's limit for photo captions


@dataclass
class AlertResult:
    status: str        # sent | dry_run | cooldown | disabled | error
    detail: str = ""

    @property
    def ok(self):
        return self.status in ("sent", "dry_run")


def redact(text, *secrets):
    text = str(text)
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


class TelegramAlerter:
    def __init__(self, token=None, chat_id=None, cooldown=30.0, dry_run=False,
                 timeout=10.0, clock=time.monotonic, session=None, log=print):
        self.token = token
        self.chat_id = chat_id
        self.cooldown = float(cooldown)
        self.dry_run = dry_run
        self.timeout = timeout
        self._clock = clock
        self._session = session or requests
        self._log = log
        self._last = None  # clock time of the last sent (or dry-run) alert

    @classmethod
    def from_env(cls, **kwargs):
        """Build from TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID. Loads .env if python-dotenv is present."""
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        return cls(os.getenv("TELEGRAM_BOT_TOKEN") or None, os.getenv("TELEGRAM_CHAT_ID") or None, **kwargs)

    @property
    def configured(self):
        return bool(self.token and self.chat_id)

    def status_line(self):
        if self.dry_run:
            return "Telegram alerts: dry run (nothing is sent)"
        if self.configured:
            return f"Telegram alerts: on (cooldown {self.cooldown:.0f}s)"
        return "Telegram alerts: off (set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env)"

    def _cooling_down(self, now):
        return self._last is not None and now - self._last < self.cooldown

    def send(self, frame, caption):
        """Send `frame` (BGR ndarray) with `caption`. Never raises."""
        now = self._clock()
        caption = caption if len(caption) <= CAPTION_LIMIT else caption[: CAPTION_LIMIT - 1] + "…"
        if self._cooling_down(now):
            left = self.cooldown - (now - self._last)
            return AlertResult("cooldown", f"{left:.0f}s of cooldown left")
        if self.dry_run:
            self._last = now
            h, w = frame.shape[:2]
            self._log(f"[alert] DRY RUN: would send a {w}x{h} snapshot with caption:\n{caption}")
            return AlertResult("dry_run", caption)
        if not self.configured:
            return AlertResult("disabled", "TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set")
        try:
            ok, buf = cv2.imencode(".jpg", frame)
        except cv2.error as e:
            return self._fail(f"could not encode snapshot: {e}")
        if not ok:
            return self._fail("could not encode snapshot")
        try:
            resp = self._session.post(
                API_URL.format(token=self.token),
                data={"chat_id": self.chat_id, "caption": caption},
                files={"photo": ("snapshot.jpg", buf.tobytes(), "image/jpeg")},
                timeout=self.timeout,
            )
        except requests.RequestException as e:
            # The exception text can contain the URL (and so the token): log the type only.
            return self._fail(f"network error ({type(e).__name__})")
        if resp.status_code != 200:
            return self._fail(f"Telegram error {resp.status_code}: {self._describe(resp)}")
        self._last = now
        return AlertResult("sent")

    @staticmethod
    def _describe(resp):
        try:
            body = resp.json()
        except ValueError:
            return "unreadable response"
        desc = body.get("description", "no description")
        retry = (body.get("parameters") or {}).get("retry_after")
        return f"{desc} (retry after {retry}s)" if retry else desc

    def _fail(self, detail):
        detail = redact(detail, self.token, self.chat_id)
        self._log(f"[alert] {detail}")
        return AlertResult("error", detail)
