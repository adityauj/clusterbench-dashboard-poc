"""docker/healthcheck.py against a throwaway local HTTP server.

The server answers 200 only when the request carries Accept-Encoding: gzip --
the header that makes the probe catch the starlette gzip regression (see
requirements.txt) -- so a probe that dropped it would fail here.
"""
import http.server
import runpy
import threading
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parent.parent / "docker" / "healthcheck.py"
healthcheck = runpy.run_path(str(_SCRIPT))


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        gzip = "gzip" in self.headers.get("Accept-Encoding", "")
        expected = {"/_stcore/health", "/dash/_stcore/health"}
        self.send_response(200 if gzip and self.path in expected else 500)
        self.end_headers()

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", str(httpd.server_port))
    monkeypatch.delenv("STREAMLIT_SERVER_BASE_URL_PATH", raising=False)
    yield httpd
    httpd.shutdown()


def test_the_url_follows_port_and_base_path(monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", "8601")
    monkeypatch.setenv("STREAMLIT_SERVER_BASE_URL_PATH", "/dash/")
    assert healthcheck["health_url"]() == "http://127.0.0.1:8601/dash/_stcore/health"


def test_a_healthy_server_passes(server):
    assert healthcheck["main"]([]) == 0


def test_a_base_path_is_probed_under_it(server, monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_BASE_URL_PATH", "dash")
    assert healthcheck["main"]([]) == 0


def test_nothing_listening_fails(monkeypatch):
    monkeypatch.setenv("STREAMLIT_SERVER_PORT", "1")
    assert healthcheck["main"]([]) == 1
    assert healthcheck["main"](["--wait", "1"]) == 1
