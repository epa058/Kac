"""
Run the Kac drum viewer locally with the native Python solver.

    python serve.py                  # opens http://127.0.0.1:8000
    python serve.py --port 8123 --no-browser

The page in this folder is also published as a static site (GitHub Pages); there,
with no server, the same solver.py runs inside the browser via Pyodide. When the
page is served by this script it detects the /api endpoints and uses native
Python instead, which is faster. Open http://127.0.0.1:8000/?engine=pyodide to
try the in-browser engine locally.

Requires numpy and scipy (python -m pip install -r requirements.txt).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import traceback
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

try:
    import numpy  # noqa: F401
    import scipy  # noqa: F401
except ImportError:
    sys.exit("This program needs numpy and scipy. Install them with:\n"
             "    python -m pip install -r requirements.txt")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from solver import PolygonError, fitpoly_payload, reconstruct_payload, solve_payload  # noqa: E402

# Explicit MIME types: on Windows the registry can map .js to text/plain,
# which makes browsers refuse to load ES modules.
MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".py": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=HERE, **kwargs)

    def guess_type(self, path):
        ext = os.path.splitext(path)[1].lower()
        return MIME.get(ext) or super().guess_type(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/"):
            sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), fmt % args))

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/health":
            self._send_json(200, {"ok": True, "engine": "python"})
            return
        super().do_GET()

    def do_POST(self):
        if self.path not in ("/api/solve", "/api/reconstruct", "/api/fitpoly"):
            self._send_json(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/solve":
                result = solve_payload(payload)
                sys.stderr.write("  solved: %d nodes, %d modes, %.2fs (%s)\n"
                                 % (result["n_nodes"], result["n_modes"], result["time_total"],
                                    result["eigensolver"]))
            elif self.path == "/api/fitpoly":
                result = fitpoly_payload(payload)
                sys.stderr.write("  best-fit polygon: %d vertices, eigenvalue mismatch %.1e, vertex mismatch %.1e"
                                 " (%s), %.1fs\n"
                                 % (result["n_vertices"], result["rms_mismatch"], result["vertex_mismatch"],
                                    "consistent" if result["consistent"] else "inconsistent", result["time"]))
            else:
                result = reconstruct_payload(payload)
                sys.stderr.write("  reconstructed from N = %d modes: lambda %.4g (true %.4g), "
                                 "Hausdorff %.3g, %.2fs + %.2fs\n"
                                 % (result["n_lambda"], result["coupling_estimate"], result["coupling"],
                                    result["hausdorff"], result["time_data"], result["time_reconstruct"]))
            self._send_json(200, result)
        except PolygonError as e:
            self._send_json(400, {"error": str(e)})
        except Exception as e:  # report anything else to the browser too
            traceback.print_exc()
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = ap.parse_args()

    server = None
    for port in range(args.port, args.port + 20):
        try:
            server = ThreadingHTTPServer((args.host, port), Handler)
            break
        except OSError:
            continue
    if server is None:
        sys.exit(f"could not bind to any port in {args.port}..{args.port + 19}")

    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"Kac drum viewer running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
