import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def frame():
    return np.zeros((48, 64, 3), dtype=np.uint8)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


@pytest.fixture
def clock():
    return FakeClock()


class FakeResponse:
    def __init__(self, status=200, json_data=None, headers=None, bad_json=False):
        self.status_code = status
        self._json = json_data if json_data is not None else {}
        self.headers = headers or {}
        self._bad = bad_json

    def json(self):
        if self._bad:
            raise ValueError("not json")
        return self._json


class FakeSession:
    """Records posts; returns queued responses or raises queued exceptions."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        r = self.responses.pop(0) if self.responses else FakeResponse()
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture
def no_network(monkeypatch):
    """Fail loudly if anything tries real HTTP."""
    import requests

    def boom(*a, **k):
        raise AssertionError("real network call attempted in a test")
    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(requests.Session, "request", boom)
