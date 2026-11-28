"""Coach Lab as a free static website: copies the page and the what-if library (scripts/coach_lab.py) into site/,
ready for Cloudflare Pages (free, works with a private repo) or any static host. No server, no GPU: every move is
precomputed; the space map runs in the visitor's browser. Live runs (live_*.json) stay out.

Only openly licensed data goes on the public site: the DFL open matches (Bassek et al. 2025, CC BY 4.0), credited on the page.

Usage : .venv\\Scripts\\python.exe scripts\\build_site.py
        npx wrangler pages deploy site --project-name coach-lab      (first time: npx wrangler login)
"""
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, LAB = os.path.join(ROOT, "viewer"), os.path.join(ROOT, "viewer", "data", "coach_lab")
OUT = os.path.join(ROOT, "site")
OPEN = {"J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"}       # the DFL open-data matches


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "data", "coach_lab"))
    html = open(os.path.join(SRC, "coach_lab.html"), encoding="utf-8").read()
    open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(html)
    for f in ("coach_lab.js", "coach_lab.html", "coach_lab_3d.html", "coach_lab_3d.js"):         # 2D board (also index.html) + 3D replay
        shutil.copy(os.path.join(SRC, f), OUT)
    idx = json.load(open(os.path.join(LAB, "index.json"), encoding="utf-8"))
    keep = [m for m in idx["moments"] if m["id"].split("_")[0] in OPEN]
    size = 0
    for m in keep:
        shutil.copy(os.path.join(LAB, m["file"]), os.path.join(OUT, "data", "coach_lab"))
        size += os.path.getsize(os.path.join(LAB, m["file"]))
    json.dump(dict(idx, moments=keep), open(os.path.join(OUT, "data", "coach_lab", "index.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(OUT, "_headers"), "w").write("/data/*\n  Cache-Control: public, max-age=3600\n")
    print(f"site/: {len(keep)} moments ({size / 1e6:.1f} MB). Deploy free:  npx wrangler pages deploy site --project-name coach-lab")


if __name__ == "__main__":
    main()
