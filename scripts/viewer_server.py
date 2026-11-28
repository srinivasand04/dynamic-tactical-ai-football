"""The viewer's web server, with the coach board: serves viewer/ like `python -m http.server`, and when the coach presses
Play on the board it saves the board and runs scripts/coach_board.py (GRF) in the background.

    POST /api/board          body = board JSON from the viewer  -> {"id": ...}
    GET  /api/board/<id>     -> {"state": "running" | "done" | "failed", "line": last log line, "file": viewer file}
Coach Lab live mode (viewer/coach_lab.html; any spot, not only the precomputed moves; one run at a time):
    GET  /api/health         -> {"live": true}  (the page shows its live card only when this answers)
    POST /api/lab            body = {"moment": id, "slot": k, "to": [x, y], "seeds": 2-10} -> {"id": ...}
    GET  /api/lab/<id>       -> {"state", "line", "file": "live_<id>.json" in viewer/data/coach_lab/}
To demo it from anywhere for free: cloudflared tunnel --url http://localhost:8765  (a public link while this PC is on)

Local only (127.0.0.1). Usage: .venv\\Scripts\\python.exe scripts\\viewer_server.py      then open http://localhost:8765/
"""
import functools
import json
import os
import re
import subprocess
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "coach_board")
JOBS = {}
LAB = os.path.join(ROOT, "viewer", "data", "coach_lab")
LIVE = {}


class Handler(SimpleHTTPRequestHandler):
    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path == "/api/lab":
            return self.lab_post()
        if self.path != "/api/board":
            return self._json({"error": "not found"}, 404)
        try:
            b = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            assert b.get("board") in ("forward", "midfield", "defence") and b.get("moves") and re.fullmatch(r"[A-Za-z0-9]+", str(b.get("match", "")))
        except (ValueError, AssertionError):
            return self._json({"error": "bad board"}, 400)
        os.makedirs(OUT, exist_ok=True)
        bid = time.strftime("%Y%m%d_%H%M%S")
        b["id"] = bid
        path = os.path.join(OUT, f"{bid}.json")
        json.dump(b, open(path, "w", encoding="utf-8"), indent=1)
        log = open(os.path.join(OUT, f"{bid}.log"), "w", encoding="utf-8")
        JOBS[bid] = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "scripts", "coach_board.py"), "--board", path],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"coach board {bid}: {b['board']} board, {len(b['moves'])} player(s) moved -> GRF running", flush=True)
        self._json({"id": bid})

    # ---- Coach Lab live mode: one move to any spot, played in GRF on this PC (scripts/coach_lab.py --live); one at a time
    def lab_post(self):
        try:
            b = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 4096)))
            mid, slot, to, seeds = str(b["moment"]), int(b["slot"]), [float(v) for v in b["to"]], int(b.get("seeds", 6))
            assert re.fullmatch(r"[A-Za-z0-9_]+", mid) and os.path.exists(os.path.join(LAB, f"{mid}.json"))
            assert 0 <= slot < 22 and len(to) == 2 and 0 <= to[0] <= 105 and 0 <= to[1] <= 68 and 2 <= seeds <= 10
        except (ValueError, KeyError, TypeError, AssertionError):
            return self._json({"error": "bad move"}, 400)
        if any(p.poll() is None for p in LIVE.values()):
            return self._json({"error": "a live run is already playing, try again in a minute"}, 429)
        lid = time.strftime("%Y%m%d_%H%M%S")
        os.makedirs(OUT, exist_ok=True)
        log = open(os.path.join(OUT, f"lab_{lid}.log"), "w", encoding="utf-8")
        LIVE[lid] = subprocess.Popen([sys.executable, "-u", os.path.join(ROOT, "scripts", "coach_lab.py"), "--live", mid, "--slot", str(slot),
                                      "--to", f"{to[0]:.1f}", f"{to[1]:.1f}", "--seeds", str(seeds), "--live-id", lid],
                                     cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        print(f"coach lab live {lid}: {mid}, slot {slot} -> ({to[0]:.1f}, {to[1]:.1f}), {seeds} seeds", flush=True)
        self._json({"id": lid})

    def do_GET(self):
        if self.path == "/api/health":
            return self._json({"live": True})
        m = re.fullmatch(r"/api/lab/([0-9_]+)", self.path)
        if m:
            p = LIVE.get(m.group(1))
            if p is None:
                return self._json({"error": "unknown run"}, 404)
            lines = [l.strip() for l in open(os.path.join(OUT, f"lab_{m.group(1)}.log"), encoding="utf-8", errors="replace")
                     if l.strip() and "Warning" not in l]
            rc = p.poll()
            return self._json({"state": "running" if rc is None else ("done" if rc == 0 else "failed"),
                               "line": lines[-1][:160] if lines else "starting GRF…", "file": f"live_{m.group(1)}.json"})
        m = re.fullmatch(r"/api/board/([0-9_]+)", self.path)
        if not m:
            return super().do_GET()
        bid = m.group(1)
        p = JOBS.get(bid)
        if p is None:
            return self._json({"error": "unknown board"}, 404)
        lines = [l.strip() for l in open(os.path.join(OUT, f"{bid}.log"), encoding="utf-8", errors="replace") if l.strip()]
        rc = p.poll()
        state = "running" if rc is None else ("done" if rc == 0 else "failed")
        self._json({"state": state, "line": lines[-1] if lines else "starting GRF…", "file": f"board_{bid}.json"})

    def log_message(self, fmt, *args):            # keep the console quiet (only the board messages)
        pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    srv = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=os.path.join(ROOT, "viewer")))
    print(f"viewer + coach board on http://localhost:{port}/  (Ctrl+C to stop)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
