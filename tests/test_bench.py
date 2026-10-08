import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pandas as pd
import pytest

from hkjc_bench import APIError, Client, Report


class _Stub(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Authorization") != "Bearer hkjc_good":
            return self._send(401, {"error": "missing or invalid API key"})
        self._send(200, {"races": [{"race_key": "2026-10-01_ST_01", "runners": 2}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["basis"] == "form" and len(body["predictions"]) == 2
        self._send(200, {"races": 1, "basis": "form", "skipped": {}, "vs_model_c": -0.01,
                         "chance_better_than_model_c": 0.95,
                         "logloss": {"yours": 2.0, "model_c": 2.01, "current": 2.02, "market": 1.99},
                         "by_season": [{"season": 2025, "yours": 2.0, "races": 1}],
                         "skill": {"yours": 40.0, "model_c": 38.5, "current": 35.0, "market": 100.0}})


@pytest.fixture()
def url():
    s = HTTPServer(("127.0.0.1", 0), _Stub)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}"
    s.shutdown()


def test_score_and_races(url):
    c = Client("hkjc_good", url)
    assert c.races().iloc[0]["race_key"] == "2026-10-01_ST_01"
    r = c.score(pd.DataFrame({"race_key": ["a", "a"], "horse_no": [1, 2], "p_win": [0.6, 0.4]}))
    assert isinstance(r, Report) and "better than Model C" in r.summary() and len(r.by_season()) == 1


def test_errors_are_clear(url):
    with pytest.raises(APIError, match="401"):
        Client("hkjc_bad", url).races()
    with pytest.raises(ValueError, match="missing"):
        Client("hkjc_good", url).score(pd.DataFrame({"race_key": ["a"]}))
