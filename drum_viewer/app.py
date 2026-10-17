"""
Kac drum viewer: draw a polygon in the browser, compute its Dirichlet eigenmodes
in Python, and look at them in 2D (level curves) or 3D (surfaces).

Run:
    python app.py            # opens http://127.0.0.1:8000 in your browser
    python app.py --port 8123 --no-browser

Requires numpy and scipy (pip install -r requirements.txt).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import threading
import traceback
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

try:
    import numpy as np
    import scipy  # noqa: F401
except ImportError:
    sys.exit("This program needs numpy and scipy. Install them with:\n"
             "    python -m pip install -r requirements.txt")

from solver import PolygonError, dirichlet_modes

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(HERE, "static")

# Explicit MIME types: on Windows the registry can map .js to text/plain,
# which makes browsers refuse to load ES modules.
MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def _b64_float32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def _b64_uint32(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype="<u4").tobytes()).decode("ascii")


def solve_request(payload: dict) -> dict:
    r = dirichlet_modes(payload.get("vertices", []),
                        n_modes=payload.get("n_modes", 40),
                        target_nodes=payload.get("target_nodes", 4000))
    k, n = r["modes"].shape
    return {
        "polygon": r["polygon"].tolist(),
        "n_nodes": int(n),
        "n_triangles": int(len(r["triangles"])),
        "n_modes": int(k),
        "nodes": _b64_float32(r["nodes"]),            # n x 2, row-major
        "triangles": _b64_uint32(r["triangles"]),     # m x 3, row-major
        "boundary": r["boundary"].astype(int).tolist(),
        "eigenvalues": r["eigenvalues"].tolist(),     # omega_n, -Delta u = omega u
        "modes": _b64_float32(r["modes"]),            # k x n, row-major
        "h": r["h"],
        "area": r["area"],
        "mesh_area": r["mesh_area"],
        "perimeter": r["perimeter"],
        "time_mesh": r["time_mesh"],
        "time_total": r["time_total"],
    }


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=STATIC, **kwargs)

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

    def do_POST(self):
        if self.path != "/api/solve":
            self._send_json(404, {"error": "unknown endpoint"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            result = solve_request(payload)
            sys.stderr.write("  solved: %d nodes, %d modes, %.2fs\n"
                             % (result["n_nodes"], result["n_modes"], result["time_total"]))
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
