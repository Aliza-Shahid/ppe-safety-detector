"""Telegram alerts with a cooldown. Keys come from .env, never from code."""
import os
import time

import cv2
import requests
from dotenv import load_dotenv

load_dotenv()


class TelegramAlerter:
    def __init__(self, cooldown=30):
        self.token = os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = os.getenv("TELEGRAM_CHAT_ID")
        self.cooldown = cooldown
        self._last = 0.0
        if not self.token or not self.chat_id:
            raise RuntimeError("Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in your .env file")

    def send(self, frame, caption):
        """Send a snapshot with a caption. Returns True if sent, False if skipped or failed."""
        now = time.time()
        if now - self._last < self.cooldown:
            return False
        ok, buf = cv2.imencode(".jpg", frame)
        if not ok:
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendPhoto"
        try:
            resp = requests.post(
                url,
                data={"chat_id": self.chat_id, "caption": caption},
                files={"photo": ("snapshot.jpg", buf.tobytes(), "image/jpeg")},
                timeout=15,
            )
        except requests.RequestException as e:
            # print only the error type: the full message would include the URL, which contains the token
            print(f"[alert] network error: {type(e).__name__}")
            return False
        if resp.status_code != 200:
            print(f"[alert] Telegram error {resp.status_code}: {resp.json().get('description')}")
            return False
        self._last = now
        return True
