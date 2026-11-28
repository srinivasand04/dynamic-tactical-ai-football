"""Coach Lab, phase 1: the what-if library. For a few real moments, every key attacker gets every coach move
(8 directions x 2 distances), each played in GRF with the same seeds as the moment's 'no change' runs (coach_run.py logic:
he runs to the spot, the team plays him there, the team models play on). Everything is saved as small static JSON, so the
Coach Lab page (viewer/coach_lab.html) plays any move at once from a free static host - no server, no GPU.

Output: viewer/data/coach_lab/index.json         the moments (the page's dropdown)
        viewer/data/coach_lab/<id>.json          one moment: real 12 s, the no-change runs, every move with its numbers
                                                 (paired difference + 95% interval) and two runs to watch (typical, scoring)
A moment that is already done is skipped (the run can be stopped and started again); --force redoes it.

Live mode (phase 4, called by scripts/viewer_server.py): one move to any spot, written to viewer/data/coach_lab/live_<id>.json
        .venv\\Scripts\\python.exe scripts\\coach_lab.py --live <moment id> --slot 7 --to 92 30 --seeds 6 --live-id abc

Stages (--stage all runs them in order; each skips what is already done, so it can be stopped and started again):
  library   8 moments x 3 players x 8 directions x 2 distances, 10 seeds (paired with 'no change')
  refine    the 3 best moves of each moment get 4 spots 2 m around them (same 10 seeds)
  confirm   the 3 best moves (after refine) on 30 NEW seeds, run started now / after 1 s / after 2 s (timing)
  extras    player cards (runs in behind per 90 vs his role, movement model) and a reality check (real vs model no change)

Usage : .venv\\Scripts\\python.exe scripts\\coach_lab.py                       (everything missing)
        .venv\\Scripts\\python.exe scripts\\coach_lab.py --moments 1 --players 1 --dirs 2 --seeds 2      (smoke test)
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

os.environ.setdefault("GRF_PACE", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import whatif as WI  # noqa: E402
import coach_run as C  # noqa: E402

ROOT, L, W, FPS = WI.ROOT, WI.L, WI.W, WI.FPS
OUT = os.environ.get("COACH_LAB_OUT") or os.path.join(ROOT, "viewer", "data", "coach_lab")   # env: a test folder
STEP = 2                                                    # tracks saved at FPS / STEP (5 per second); the page interpolates
DIRS = [("forward", 0), ("forward-left", 45), ("left", 90), ("back-left", 135),
        ("back", 180), ("back-right", 225), ("right", 270), ("forward-right", 315)]   # attacking frame: +x to goal, +y to his left
# (segment, start s, a player who must be in the three): moments from coach_run.py / coach_search.py with a free carrier
MOMENTS = [("J03WOH_segment_1589", 1621.0, "Klaus"), ("J03WR9_segment_2070", 2082.5, "Karbownik"),
           ("J03WOY_segment_10", 147.5, "Sobottka"), ("J03WR9_segment_1706", 1766.0, None),
           ("J03WQQ_segment_1482", 1545.0, None), ("J03WOH_segment_2451", 2510.5, None),
           ("J03WOY_segment_2938", 2996.0, None), ("J03WQQ_segment_3044", 3160.5, None)]       # last two: the away team attacks
KEEP = ("goal", "goal_s", "xg", "shots", "max_threat", "lost_ball_s", "touched", "touch_s", "arrive_s", "pass_s")
METRICS = [("goal", "Goal"), ("xg", "xG"), ("shots", "Shots"), ("max_threat", "Max threat"), ("touched", "He gets the ball")]


def seg_path(s):
    return os.path.join(ROOT, "data", "real", "processed", f"{s}.npz")


def moment_id(seg, t):
    return f"{seg.replace('_segment_', '_')}_{int(round(t * 10))}"


def to_att(xy, att):
    """GRF frame (home attacks +x) -> attacking frame (the team with the ball attacks +x); works on any (..., 2) array."""
    return np.asarray(xy, float) if att == "home" else WI.flip(np.asarray(xy, float))


def pack(pl, bl, att):
    """(22, T, 2) players + (T, 2) ball -> attacking frame, every STEP-th frame, decimetres as ints (-999 = missing)."""
    P = to_att(np.asarray(pl, float), att)[:, ::STEP]
    B = to_att(np.asarray(bl, float), att)[::STEP]
    q = lambda a: np.where(np.isfinite(a), np.round(a * 10), -999).astype(int).tolist()
    return {"p": q(P), "b": q(B)}


def clean(res):
    return {k: (None if isinstance(v, float) and not np.isfinite(v) else (int(v) if isinstance(v, (np.integer, bool)) else v))
            for k, v in res.items() if k in KEEP}


def nn(o):
    """NaN -> None everywhere (the browser's JSON.parse has no NaN)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: nn(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nn(v) for v in o]
    return o


def save(d, f):
    json.dump(nn(d), open(f, "w", encoding="utf-8"), separators=(",", ":"), allow_nan=False)


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (float("nan"), float("nan"))


# ---------------------------------------------------------------- one moment: who, where, which moves

def setup(seg, t, must=None, n_players=3):
    z = np.load(seg_path(seg), allow_pickle=True)
    pos, ball, _, att, mirrored, i = WI.moment(seg_path(seg), t, "baseline", 3.0)
    own = list(range(11)) if att == "home" else list(range(11, 22))
    opp = list(range(11, 22)) if att == "home" else list(range(11))
    A = to_att(pos[:, -1], att)                                            # (22, 2) attacking frame
    V = (to_att(pos[:, -1], att) - to_att(pos[:, -2], att)) * FPS          # m/s, for the page's space control
    b = to_att(ball[-1], att)
    carrier = min(own, key=lambda k: np.hypot(*(A[k] - b)))
    names = [str(n) for n in z["name_home"]] + [str(n) for n in z["name_away"]]
    field = [k for k in own[1:] if k != carrier]
    keys = sorted(field, key=lambda k: -A[k][0])[:n_players]               # the most advanced attackers
    if must:
        hit = [k for k in field if must.lower() in names[k].lower()]
        if hit and hit[0] not in keys:
            keys = [hit[0]] + keys[: n_players - 1]
    return z, pos, att, i, A, V, b, carrier, names, keys, opp


def moves_for(A, keys, dirs, dists):
    out = []
    for k in keys:
        for dname, deg in dirs:
            for d in dists:
                a = np.deg2rad(deg)
                to = np.clip(A[k] + d * np.array([np.cos(a), np.sin(a)]), [1.0, 1.0], [L - 1.0, W - 1.0])
                out.append({"slot": int(k), "dir": dname, "deg": deg, "dist": d, "to": np.round(to, 2).tolist()})
    return out


# ---------------------------------------------------------------- GRF jobs (coach_run.play with the instruction set per job)

def _init(dataset):
    C._init(dataset, None, (0.0, 0.0), True)


def _job(j):
    mid, seg, t, slot, to_grf, seed, seconds, att = j[:8]
    delay = j[8] if len(j) > 8 else 0.0
    C._R.update(slot=slot, to=to_grf, delay=delay, **{"pass": True})
    try:
        res, pl, bl, _ = C.play(seg_path(seg), t, "baseline" if slot is None else "run", seed, seconds, WI._M["models"])
        out = clean(res)
        out["tr"] = pack(pl, bl, att)
    except Exception as e:
        out = {"error": repr(e)}
    out.update(mid=mid, slot=slot, to=to_grf, seed=seed, delay=delay)
    return out


def run_jobs(pool, jobs, what):
    t0, rows = time.time(), []
    for n, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), 1):
        rows.append(r)
        if n % 50 == 0 or n == len(jobs):
            el = time.time() - t0
            print(f"  {what}: {n}/{len(jobs)} runs, {el:.0f}s, about {el / n * (len(jobs) - n) / 60:.0f} min left", flush=True)
    errs = [r for r in rows if "error" in r]
    if errs:
        print(f"  {len(errs)} runs failed, first: {errs[0]['error']}", flush=True)
    return rows


def rank_key(m):
    g = m["goal"]["diff"]
    return (g if g is not None else -9, m["xg"]["diff"] if m["xg"]["diff"] is not None else -9,
            m["max_threat"]["diff"] if m["max_threat"]["diff"] is not None else -9)


def move_rows(rows, m, delay=0.0):
    return [r for r in rows if r["slot"] == m["slot"] and r["to"] == to_grf_team(m["to"], m["slot"]) and r.get("delay", 0.0) == delay]


def per_seed(runs):
    return [{k: r.get(k) for k in ("seed", "goal", "goal_s", "xg", "max_threat", "touched")}
            for r in sorted(runs, key=lambda x: x["seed"]) if "error" not in r]


def to_grf_team(to_att_xy, slot):
    """coach_run's --to is in his team's view (his team attacks +x); the attacking frame is that same view."""
    return tuple(float(v) for v in to_att_xy)


def summarise(base, runs):
    """Paired numbers of one move vs no change (same seeds)."""
    b = {r["seed"]: r for r in base if "error" not in r}
    r = {x["seed"]: x for x in runs if "error" not in x}
    seeds = sorted(set(b) & set(r))
    out = {"seeds": len(seeds)}
    for m, _ in METRICS:
        mb = np.array([np.nan if b[s].get(m) is None else float(b[s][m]) for s in seeds])
        mr = np.array([np.nan if r[s].get(m) is None else float(r[s][m]) for s in seeds])
        d, h = ci(mr - mb)
        mean = lambda x: round(float(np.mean(x[np.isfinite(x)])), 3) if np.isfinite(x).any() else None
        out[m] = {"no_change": mean(mb), "move": mean(mr),
                  "diff": round(d, 3) if np.isfinite(d) else None, "ci95": round(h, 3) if np.isfinite(h) else None,
                  "verdict": "noise" if not np.isfinite(h) or abs(d) <= h else ("up" if d > 0 else "down")}
    rr = [r[s] for s in seeds]
    if rr:
        thr = np.array([x.get("max_threat") or 0.0 for x in rr])
        typ = rr[int(np.argmin(np.abs(thr - np.median(thr))))]["seed"]
        goals = [x["seed"] for x in rr if x.get("goal")]
        out["show"] = {"typical": int(typ), "goal": int(goals[0]) if goals else None}
    return out


def run_moment(pool, seg, t, must, a, live=None):
    """Plays one moment (all its moves, or one live move) and returns the moment JSON."""
    z, pos, att, i, A, V, b, carrier, names, keys, opp = setup(seg, t, must, a.players)
    mid = moment_id(seg, t)
    if live is not None:
        moves = [{"slot": int(live[0]), "dir": "free", "deg": None, "dist": round(float(np.hypot(*(np.array(live[1]) - A[live[0]]))), 1),
                  "to": [round(float(v), 2) for v in np.clip(live[1], [1, 1], [L - 1, W - 1])]}]
    else:
        moves = moves_for(A, keys, DIRS[: a.dirs], a.dists)
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    jobs = [(mid, seg, t, None, None, s, a.seconds, att) for s in seeds]
    jobs += [(mid, seg, t, m["slot"], to_grf_team(m["to"], m["slot"]), s, a.seconds, att) for m in moves for s in seeds]
    print(f"{mid}: {att} attacks, carrier {names[carrier]}, players {[names[k] for k in keys]}; "
          f"{len(moves)} moves x {len(seeds)} seeds = {len(jobs)} GRF runs", flush=True)
    rows = run_jobs(pool, jobs, "library")
    base = [r for r in rows if r["slot"] is None]
    tr_base = {r["seed"]: r.pop("tr") for r in base if "tr" in r}
    out_moves = []
    for m in moves:
        runs = [r for r in rows if r["slot"] == m["slot"] and r["to"] == to_grf_team(m["to"], m["slot"])]
        s = summarise(base, runs)
        tr = {r["seed"]: r.pop("tr") for r in runs if "tr" in r}
        show = s.get("show", {})
        m.update(s)
        m["runs"] = {str(k): tr[k] for k in {show.get("typical"), show.get("goal")} if k is not None and k in tr}
        m["per_seed"] = per_seed(runs)
        out_moves.append(m)
    # the real 12 s and the no-change runs, for every seed (a move's runs are paired with the same seed)
    real_slot = keys[0]
    pl_real, bl_real, _ = C.real_part(z, i, a.seconds, real_slot, tuple(A[real_slot]))
    reg = pd.read_csv(os.path.join(ROOT, "data", "real", "matches.csv"), encoding="utf-8").set_index("match_id")
    match = seg.split("_")[0]
    home, away = (str(reg.at[match, "home"]), str(reg.at[match, "away"])) if match in reg.index else ("Home", "Away")
    bstat = {m: round(float(np.mean(v)), 3) if len(v) else None
             for m, _ in METRICS for v in [[float(r[m]) for r in base if "error" not in r and r.get(m) is not None]]}
    free = float(min(np.hypot(*(A[k] - b)) for k in opp))
    return {"id": mid, "match": match, "segment": seg, "start_s": t, "clock": C.match_clock(match, t), "home": home, "away": away,
            "att": att, "att_team": home if att == "home" else away, "def_team": away if att == "home" else home,
            "fps": FPS / STEP, "seconds": a.seconds, "names": names,
            "shirts": [int(x) for x in z["jersey_home"]] + [int(x) for x in z["jersey_away"]],
            "roles": [str(x) for x in z["role_home"]] + [str(x) for x in z["role_away"]],
            "own": list(range(11)) if att == "home" else list(range(11, 22)), "carrier": int(carrier), "carrier_free_m": round(free, 1),
            "keys": [int(k) for k in keys], "start": np.round(A, 2).tolist(), "vel": np.round(V, 2).tolist(), "ball": np.round(b, 2).tolist(),
            "real": pack(pl_real, bl_real, att), "base": {"stats": bstat, "runs": {str(k): v for k, v in tr_base.items()},
                                                          "per_seed": per_seed(base)},
            "moves": out_moves, "seeds": len(seeds), "dists": list(a.dists),
            "made": time.strftime("%Y-%m-%d %H:%M"), "dataset": a.dataset}


# ---------------------------------------------------------------- stage 2: a finer grid around the best moves (2 m steps)

def refine(pool, d, a):
    if any(m.get("fine") for m in d["moves"]):
        print(f"{d['id']}: refined already")
        return False
    top = sorted([m for m in d["moves"] if not m.get("fine")], key=rank_key, reverse=True)[: a.top]
    A = np.array(d["start"])
    new = []
    for m in top:
        u = np.array(m["to"]) - A[m["slot"]]
        u = u / max(np.hypot(*u), 1e-6)
        v = np.array([-u[1], u[0]])
        for off in (2 * u, -2 * u, 2 * v, -2 * v):
            to = np.clip(np.array(m["to"]) + off, [1.0, 1.0], [L - 1.0, W - 1.0])
            if min(np.hypot(*(np.array(x["to"]) - to)) for x in d["moves"] + new if x["slot"] == m["slot"]) < 1.0:
                continue
            new.append({"slot": m["slot"], "dir": m["dir"], "deg": m["deg"], "dist": round(float(np.hypot(*(to - A[m["slot"]]))), 1),
                        "to": np.round(to, 2).tolist(), "fine": True})
    seeds = list(range(d["seeds"]))
    jobs = [(d["id"], d["segment"], d["start_s"], None, None, s, a.seconds, d["att"]) for s in seeds]
    jobs += [(d["id"], d["segment"], d["start_s"], m["slot"], to_grf_team(m["to"], m["slot"]), s, a.seconds, d["att"]) for m in new for s in seeds]
    print(f"{d['id']}: refine the {len(top)} best moves -> {len(new)} spots 2 m around them, {len(jobs)} GRF runs", flush=True)
    rows = run_jobs(pool, jobs, "refine")
    base = [r for r in rows if r["slot"] is None]
    for m in new:
        runs = move_rows(rows, m)
        m.update(summarise(base, runs))
        show = m.get("show", {})
        m["runs"] = {str(r["seed"]): r["tr"] for r in runs if "tr" in r and r["seed"] in (show.get("typical"), show.get("goal"))}
        m["per_seed"] = per_seed(runs)
    d["moves"] += new
    return True


# ---------------------------------------------------------------- stage 3: confirm the best moves on NEW seeds, with run timing

def confirm(pool, d, a):
    if d.get("confirm_base", {}).get("seeds", 0) >= a.confirm_seeds:
        print(f"{d['id']}: confirmed already")
        return False
    top = sorted(d["moves"], key=rank_key, reverse=True)[: a.top]
    seeds = list(range(a.confirm_seed0, a.confirm_seed0 + a.confirm_seeds))
    jobs = [(d["id"], d["segment"], d["start_s"], None, None, s, a.seconds, d["att"]) for s in seeds]
    jobs += [(d["id"], d["segment"], d["start_s"], m["slot"], to_grf_team(m["to"], m["slot"]), s, a.seconds, d["att"], float(dl))
             for m in top for dl in a.delays for s in seeds]
    print(f"{d['id']}: confirm the {len(top)} best moves x run timing {a.delays} s x {len(seeds)} new seeds = {len(jobs)} GRF runs", flush=True)
    rows = run_jobs(pool, jobs, "confirm")
    base = [r for r in rows if r["slot"] is None]
    shown = set()
    for m in d["moves"]:
        m.pop("confirm", None)
    for m in top:
        by = {}
        for dl in a.delays:
            runs = move_rows(rows, m, float(dl))
            sm = summarise(base, runs)
            show = sm.get("show", {})
            shown |= {show.get("typical"), show.get("goal")}
            sm["runs"] = {str(r["seed"]): r["tr"] for r in runs if "tr" in r and r["seed"] in (show.get("typical"), show.get("goal"))}
            sm["per_seed"] = per_seed(runs)
            by[str(int(dl))] = sm
        m["confirm"] = {"seeds": len(seeds), "by_delay": by}
    bstat = {k: round(float(np.mean(v)), 3) if len(v) else None
             for k, _ in METRICS for v in [[float(r[k]) for r in base if "error" not in r and r.get(k) is not None]]}
    d["confirm_base"] = {"seeds": len(seeds), "seed0": a.confirm_seed0, "stats": bstat, "per_seed": per_seed(base),
                         "runs": {str(r["seed"]): r["tr"] for r in base if "tr" in r and r["seed"] in shown}}
    return True


# ---------------------------------------------------------------- stage 4: player cards and a reality check (no GRF)

_BEHIND = []


def behind_table():
    if not _BEHIND:
        f = os.path.join(ROOT, "outputs", "coach_lab", "runs_in_behind.csv")
        if os.path.exists(f):
            R = pd.read_csv(f, index_col=0)
        else:
            print("player cards: counting runs in behind in all 7 matches (real tracking, once)...", flush=True)
            R = C.runs_in_behind(["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WPY", "J03WQQ", "J03WR9"])
            os.makedirs(os.path.dirname(f), exist_ok=True)
            R.to_csv(f)
        _BEHIND.append(R)
    return _BEHIND[0]


def cards(d):
    R = behind_table()
    pm = json.load(open(os.path.join(ROOT, "viewer", "data", "player_models.json"), encoding="utf-8"))["movement"]
    pl = pd.read_csv(os.path.join(ROOT, "data", "real", "raw", f"{d['match']}_players.csv"), encoding="utf-8")
    side = "home" if d["att"] == "home" else "away"
    out = {}
    for k in d["keys"]:
        hit = pl[(pl.ground == side) & (pl.jersey_no == d["shirts"][k])]
        pid = str(hit.player_id.iloc[0]) if len(hit) else None
        c = {"name": d["names"][k], "position": str(hit.position.iloc[0]) if len(hit) else d["roles"][k], "dfl_id": pid}
        if pid in R.index:
            me = R.loc[pid]
            same = R[(R.role == me.role) & (R.minutes >= 90)]
            c.update(role=str(me.role), behind90=round(float(me.per90), 2), behind_runs=int(me.runs), minutes=int(round(me.minutes)),
                     matches=int(me.matches), role_median90=round(float(same.per90.median()), 2), role_n=int(len(same)),
                     pct=int(round(float((same.per90 < me.per90).mean() * 100))))
        mv = pm.get(pid) if pid else None
        if mv:
            ph = mv.get("phases", {})
            c["movement"] = {"with_ball_fwd_m": ph.get("with ball", {}).get("real_forward_m"),
                             "without_ball_fwd_m": ph.get("without ball", {}).get("real_forward_m"),
                             "verdict": mv.get("test", {}).get("verdict")}
        out[str(k)] = c
    d["cards"] = out


def reality(d):
    """Is the no-change model believable here? The real 12 s against the spread of the model's no-change runs."""
    def stats(tr):
        b = np.array(tr["b"], float)
        b = b[b[:, 0] > -999] / 10
        box = (b[:, 0] > 88.5) & (b[:, 1] > 13.84) & (b[:, 1] < 54.16)
        return (float(b[:, 0].max()) if len(b) else np.nan), bool(box.any())
    rx, rbox = stats(d["real"])
    mx = [stats(tr) for tr in d["base"]["runs"].values() if tr]
    xs = np.array([x for x, _ in mx])
    d["reality"] = {"real_furthest_x": round(rx, 1), "model_furthest_x": [round(float(np.percentile(xs, q)), 1) for q in (10, 50, 90)],
                    "real_pct": int(round(float((xs < rx).mean() * 100))), "real_box": rbox,
                    "model_box": round(float(np.mean([bx for _, bx in mx])), 2), "runs": len(mx)}


def write_index():
    items = []
    for f in sorted(os.listdir(OUT)):
        if not f.endswith(".json") or f == "index.json" or f.startswith("live_"):
            continue
        d = json.load(open(os.path.join(OUT, f), encoding="utf-8"))
        best = max(d["moves"], key=rank_key)
        items.append({"id": d["id"], "file": f, "label": f"{d['home']} v {d['away']}, {d['clock']}: {d['att_team']} on the ball",
                      "players": [d["names"][k].split(" ")[-1] for k in d["keys"]], "moves": len(d["moves"]), "seeds": d["seeds"],
                      "goal_no_change": d["base"]["stats"]["goal"], "att_team": d["att_team"],
                      "confirmed": d.get("confirm_base", {}).get("seeds", 0),
                      "best": f"{d['names'][best['slot']].split(' ')[-1]} {best['dist']} m {best['dir']}"})
    json.dump({"moments": items, "made": time.strftime("%Y-%m-%d %H:%M")}, open(os.path.join(OUT, "index.json"), "w", encoding="utf-8"), indent=1)
    print(f"index: {len(items)} moments -> {os.path.join(OUT, 'index.json')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moments", type=int, default=len(MOMENTS), help="first N of the built-in moments")
    ap.add_argument("--only", help="only moments whose id contains this text")
    ap.add_argument("--players", type=int, default=3)
    ap.add_argument("--dirs", type=int, default=8, help="first N of the 8 directions (smoke tests)")
    ap.add_argument("--dists", type=float, nargs="+", default=[5.0, 10.0])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--dataset", default="pff")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--live", help="live mode: a moment id from index.json")
    ap.add_argument("--slot", type=int)
    ap.add_argument("--to", type=float, nargs=2)
    ap.add_argument("--live-id", default="test")
    ap.add_argument("--stage", choices=["all", "library", "refine", "confirm", "extras"], default="all",
                    help="all = library (missing moments) -> refine -> confirm -> extras; each skips what is done")
    ap.add_argument("--top", type=int, default=3, help="best moves per moment to refine and to confirm")
    ap.add_argument("--confirm-seeds", type=int, default=30)
    ap.add_argument("--confirm-seed0", type=int, default=100, help="new seeds, never used by the library (no winner's curse)")
    ap.add_argument("--delays", type=float, nargs="+", default=[0.0, 1.0, 2.0], help="run timing to confirm: start the run after N s")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(a.procs, initializer=_init, initargs=(a.dataset,)) as pool:
        if a.live:
            seg, t, must = next((s, tt, m) for s, tt, m in MOMENTS if moment_id(s, tt) == a.live)
            d = run_moment(pool, seg, t, must, a, live=(a.slot, a.to))
            f = os.path.join(OUT, f"live_{a.live_id}.json")
            save(d, f)
            print(f"wrote {f}")
            return
        for seg, t, must in [m for m in MOMENTS[: a.moments] if not a.only or a.only in moment_id(m[0], m[1])]:
            f = os.path.join(OUT, f"{moment_id(seg, t)}.json")
            if a.stage not in ("all", "library"):
                continue
            if os.path.exists(f) and not a.force:
                old = json.load(open(f, encoding="utf-8"))
                if old.get("seeds", 0) >= a.seeds and len(old.get("moves", [])) >= a.players * a.dirs * len(a.dists):
                    print(f"{moment_id(seg, t)}: done already ({old['seeds']} seeds; --force to redo)")
                    continue
            d = run_moment(pool, seg, t, must, a)
            save(d, f)
            print(f"  wrote {f} ({os.path.getsize(f) // 1024} KB)", flush=True)
        for seg, t, must in [m for m in MOMENTS[: a.moments] if not a.only or a.only in moment_id(m[0], m[1])]:
            f = os.path.join(OUT, f"{moment_id(seg, t)}.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f, encoding="utf-8"))
            changed = False
            if a.stage in ("all", "refine"):
                changed |= refine(pool, d, a)
                if changed:
                    save(d, f)
            if a.stage in ("all", "confirm"):
                if confirm(pool, d, a):
                    changed = True
                    save(d, f)
            if a.stage in ("all", "extras", "refine", "confirm"):
                cards(d)
                reality(d)
                save(d, f)
                print(f"{d['id']}: player cards + reality check ({os.path.getsize(f) // 1024} KB)", flush=True)
    write_index()
    print(f"[done in {(time.time() - t0) / 60:.1f} min]")


if __name__ == "__main__":
    main()
