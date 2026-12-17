"""Container health probe, and a wait-until-healthy helper for CI.

The same request as `make smoke`: GET /_stcore/health with Accept-Encoding:
gzip. The header matters -- Streamlit's gzip middleware only runs on requests
that send it, and a starlette incompatibility there (see requirements.txt)
returns HTTP 500 to every browser while a header-less probe still sees 200.

Usage: python healthcheck.py              # one probe; exit 0 when healthy
       python healthcheck.py --wait 90    # probe every second for up to 90 s
"""
import os
import sys
import time
import urllib.error
import urllib.request


def health_url():
    port = os.environ.get("STREAMLIT_SERVER_PORT", "8501")
    base = os.environ.get("STREAMLIT_SERVER_BASE_URL_PATH", "").strip("/")
    prefix = f"/{base}" if base else ""
    return f"http://127.0.0.1:{port}{prefix}/_stcore/health"


def probe(url):
    request = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
    try:
        with urllib.request.urlopen(request, timeout=4) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def main(argv):
    url = health_url()
    if len(argv) == 2 and argv[0] == "--wait":
        deadline = time.monotonic() + float(argv[1])
        while time.monotonic() < deadline:
            if probe(url):
                return 0
            time.sleep(1)
        print(f"healthcheck: no HTTP 200 from {url} within {argv[1]} s", file=sys.stderr)
        return 1
    return 0 if probe(url) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
