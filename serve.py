#!/usr/bin/env python3
"""FoodWaste AI Research Suite — zero-dependency web server.

Serves the website/ frontend and exposes a research API:
  GET /api/health          → {"ok": true}
  GET /api/run?seed=N      → re-runs the full Stage-2 Python pipeline with
                             that seed and returns metrics.json (~2 s)
  GET /api/report          → the latest generated REPORT.md (plain text)

Usage:  python serve.py [port]        (default port 8000)
Then open http://localhost:8000/
"""
import json
import subprocess
import sys
import tempfile
import threading
import urllib.parse
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
SITE = ROOT / "website"
PIPELINE = ROOT / "pipeline" / "run_analysis.py"
REPORT = ROOT / "results" / "REPORT.md"

_run_lock = threading.Lock()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SITE), **kwargs)

    def _send(self, code, body, ctype="application/json"):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/health":
            self._send(200, '{"ok": true}')
            return

        if parsed.path == "/api/report":
            if REPORT.exists():
                self._send(200, REPORT.read_text(encoding="utf-8"), "text/plain")
            else:
                self._send(404, '{"error": "run the pipeline first"}')
            return

        if parsed.path == "/api/run":
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                seed = int(qs.get("seed", ["42"])[0])
            except ValueError:
                self._send(400, '{"error": "seed must be an integer"}')
                return
            seed = max(0, min(999_999, seed))
            with _run_lock:  # one pipeline run at a time
                try:
                    with tempfile.TemporaryDirectory() as td:
                        proc = subprocess.run(
                            [sys.executable, str(PIPELINE), "--seed", str(seed), "--out", td],
                            capture_output=True, text=True, timeout=180)
                        if proc.returncode != 0:
                            self._send(500, json.dumps({"error": proc.stderr[-2000:]}))
                            return
                        body = (Path(td) / "metrics.json").read_text(encoding="utf-8")
                except subprocess.TimeoutExpired:
                    self._send(504, '{"error": "pipeline timed out"}')
                    return
            self._send(200, body)
            return

        if parsed.path == "/":
            self.path = "/index.html"
        super().do_GET()

    def log_message(self, fmt, *args):
        sys.stdout.write("  [http] %s\n" % (fmt % args))


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://localhost:{port}/"
    print("=" * 60)
    print("  FoodWaste AI Research Suite")
    print(f"  Serving {SITE}")
    print(f"  Open {url}   (Ctrl+C to stop)")
    print("=" * 60)
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  bye.")


if __name__ == "__main__":
    main()
