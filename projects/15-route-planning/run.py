"""Can a zone-by-zone route plan match experienced drivers without costing much? See PRD.md.

python -P projects/15-route-planning/run.py --check
    Runs every check on the 13 sample routes. Prints all the results and saves them to
    results/check_results.json, including how the planners compare on the samples and any failed checks.
    If the sample files are already downloaded, it doesn't use the internet.

python -P projects/15-route-planning/run.py
    Repeats those checks first and stops if any fail. Then it downloads the evaluation files (about 1 GB of
    JSON data) and scores them.

The only downloads are JSON data files. No downloaded code is run: the official scoring functions are in
official_score.py, so they can be read first.
"""
import collections
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import official_score
import planners as P
from common.casebook import INK_2, REPO, SERIES, download, project_dir, raw_dir, results_dir, save_json, style

CHECK = "--check" in sys.argv
OUT = results_dir(project_dir(__file__))
D = raw_dir("almrrc")
SEED = 42
BASE = "https://amazon-last-mile-challenges.s3.us-west-2.amazonaws.com/almrrc2021/"
TRAIN, EVAL = BASE + "almrrc2021-data-training/", BASE + "almrrc2021-data-evaluation/"
SAMPLES = {"routes": TRAIN + "model_apply_inputs/new_route_data.json",
           "packages": TRAIN + "model_apply_inputs/new_package_data.json",
           "times": TRAIN + "model_apply_inputs/new_travel_times.json",
           "actual": TRAIN + "model_score_inputs/new_actual_sequences.json"}
TEST = {"routes": EVAL + "model_apply_inputs/eval_route_data.json",
        "packages": EVAL + "model_apply_inputs/eval_package_data.json",
        "times": EVAL + "model_apply_inputs/eval_travel_times.json",
        "actual": EVAL + "model_score_inputs/eval_actual_sequences.json"}
PLANNERS = ["A", "B", "C", "D"]
NAMES = {"A": "A. Nearest stop", "B": "B. Fastest time", "C": "C. Nearest, zone by zone", "D": "D. Zones first"}


# ---------------- reading the data ----------------
def stream(path, chunk=1 << 24):
    """Yield (key, value) pairs from one big JSON object without loading the whole file."""
    dec = json.JSONDecoder()
    with open(path, encoding="utf-8") as f:
        buf, eof = f.read(chunk), False
        pos = buf.index("{") + 1
        while True:
            try:
                while buf[pos] in " \r\n\t,":
                    pos += 1
                if buf[pos] == "}":
                    return
                key, p = dec.raw_decode(buf, pos)
                while buf[p] in " \r\n\t:":
                    p += 1
                value, p = dec.raw_decode(buf, p)
            except (json.JSONDecodeError, IndexError):  # the buffer ends partway through an item: read more
                if eof:
                    raise
                more = f.read(chunk)
                eof = not more
                buf, pos = buf[pos:] + more, 0
                continue
            pos = p
            yield key, value


def is_missing(x):
    return x is None or x != x


def seconds_after(stamp, depart):
    return np.nan if is_missing(stamp) else (pd.Timestamp(stamp) - depart).total_seconds()


def prepare(route, times, packages, actual):
    """Return (record, None), or (None, reason) if the route's data is missing or doesn't match."""
    if route is None or times is None or packages is None or actual is None:
        return None, "missing from at least one file"
    ids = sorted(route["stops"])
    stations = [i for i, s in enumerate(ids) if route["stops"][s]["type"] == "Station"]
    if len(stations) != 1:
        return None, "not exactly one station"
    station = stations[0]
    if set(times) != set(ids) or any(set(times[s]) != set(ids) for s in ids):
        return None, "travel times don't match the stops"
    C = np.array([[times[a][b] for b in ids] for a in ids], dtype=np.float64)
    if not np.isfinite(C).all() or (C < 0).any():
        return None, "invalid travel time"
    if set(packages) - {ids[station]} != set(ids) - {ids[station]}:
        return None, "packages don't match the stops"
    if set(actual) != set(ids) or sorted(actual.values()) != list(range(len(ids))) or actual[ids[station]] != 0:
        return None, "driver sequence doesn't match the stops"
    depart = pd.Timestamp(f"{route['date_YYYY_MM_DD']} {route['departure_time_utc']}")
    n = len(ids)
    service, start, end = np.zeros(n), np.full(n, np.nan), np.full(n, np.nan)
    for i, s in enumerate(ids):
        for pk in packages.get(s, {}).values():
            if is_missing(pk["planned_service_time_seconds"]):
                return None, "missing planned service time"
            service[i] += pk["planned_service_time_seconds"]
            start[i] = np.fmin(start[i], seconds_after(pk["time_window"]["start_time_utc"], depart))
            end[i] = np.fmin(end[i], seconds_after(pk["time_window"]["end_time_utc"], depart))
    raw = [route["stops"][s]["zone_id"] for s in ids]
    codes = {z: k for k, z in enumerate(sorted({z for z in raw if not is_missing(z)}))}
    zone = np.array([-2 if is_missing(z) else codes[z] for z in raw], dtype=np.int64)
    zone[station] = -1
    driver = np.empty(n, np.int64)
    for i, s in enumerate(ids):
        driver[actual[s]] = i
    return {"C": C, "station": station, "zone": zone, "service": service, "start": start, "end": end,
            "driver": driver, "cluster": f"{route['station_code']}|{route['date_YYYY_MM_DD']}",
            "quality": route.get("route_score")}, None


def load(files):
    """Yield (record, reason) for every route in any of the four files, streaming the big travel-time file."""
    routes, packages, actual = (json.loads(files[k].read_text(encoding="utf-8")) for k in ("routes", "packages", "actual"))
    seen = set()
    for rid, times in stream(files["times"]):
        seen.add(rid)
        yield prepare(routes.get(rid), times, packages.get(rid), actual.get(rid, {}).get("actual"))
    for _ in (set(routes) | set(packages) | set(actual)) - seen:
        yield None, "missing from at least one file"


# ---------------- planning and scoring one route ----------------
def evaluate(r):
    """Plan the route first. Only then compare the plans with the driver's order."""
    C = np.ascontiguousarray(r["C"])
    tours, info = P.plan_all(C, r["station"], r["zone"])
    for t in tours.values():
        if t[0] != r["station"] or sorted(t.tolist()) != list(range(len(C))):
            raise ValueError("a planner returned an invalid route")
    M = P.normalise(C)
    z = P.fill_zones(C, r["station"], r["zone"])[tours["D"][1:]]
    out = {"cluster": r["cluster"], "quality": r["quality"], "stops": len(C) - 1,
           "windows": int(np.sum(~np.isnan(r["end"]))),
           "D_zones_together": int(np.sum(z[1:] != z[:-1])) == len(set(z.tolist())) - 1}
    for k in PLANNERS:
        out[f"score_{k}"] = P.official_score(r["driver"], tours[k], M)
    for k, t in {**tours, "driver": r["driver"]}.items():
        out[f"time_{k}"] = P.cost(t, C)
        out[f"late_{k}"], out[f"wait_{k}"] = P.simulate(t, C, r["service"], r["start"], r["end"])
    for k, (steps, capped) in info.items():
        out[f"steps_{k}"], out[f"capped_{k}"] = steps, capped
    return out


def summarise(df):
    """Totals and averages only, for each planner and for the drivers' routes."""
    windows = int(df.windows.sum())
    res = {}
    for k in PLANNERS + ["driver"]:
        s = {"planned_time_hours_per_route": float(df[f"time_{k}"].mean() / 3600),
             "late_stops": int(df[f"late_{k}"].sum()),
             "late_share_of_stops_with_a_window": float(df[f"late_{k}"].sum() / windows) if windows else None,
             "waiting_minutes_per_route": float(df[f"wait_{k}"].mean() / 60)}
        if k != "driver":
            s |= {"mean_score": float(df[f"score_{k}"].mean()), "median_score": float(df[f"score_{k}"].median())}
        res[k] = s
    return {"routes": len(df), "stops": int(df.stops.sum()), "stops_with_a_window": windows, "planners": res,
            "search": {k: {"median_steps": float(df[f"steps_{k}"].median()),
                           "routes_at_step_limit": int(df[f"capped_{k}"].sum())} for k in "BD"},
            "D_keeps_every_zone_together_share": float(df.D_zones_together.mean())}


# ---------------- checks (nothing is hidden: failures are recorded, printed and saved) ----------------
def check_score(samples, rng):
    """Compare my score with the official functions, using stop orders made up for this check."""
    rows = []
    for number, r in enumerate(samples, 1):
        n, s0 = len(r["C"]), r["station"]
        others = np.array([i for i in range(n) if i != s0])
        x, y = np.append(s0, rng.permutation(others)), np.append(s0, rng.permutation(others))
        near = x.copy()
        for _ in range(5):
            a, b = rng.integers(1, n, 2)
            near[[a, b]] = near[[b, a]]
        mat = {f"{i:03d}": {f"{j:03d}": float(r["C"][i, j]) for j in range(n)} for i in range(n)}
        M = P.normalise(r["C"])
        for kind, u, v in [("two random orders", x, y), ("one order with up to 5 swaps", x, near), ("same order", x, x)]:
            lists = [[f"{i:03d}" for i in t] + [f"{t[0]:03d}"] for t in (u, v)]
            want = float(official_score.score(*lists, copy.deepcopy(mat)))  # it changes the matrix, so pass a copy
            got = P.official_score(u, v, M)
            rows.append({"sample": number, "orders": kind, "official": want, "mine": got,
                         "relative_difference": abs(got - want) / abs(want) if want else abs(got)})
    return rows


def check_search(rng, trials=40):
    """On small random routes, compare every step of the search with a full recount of every allowed change."""
    steps, problems = 0, []
    for trial in range(trials):
        n, max_run = int(rng.integers(5, 12)), int(rng.integers(1, 5))
        C = rng.uniform(10, 1000, (n, n))
        np.fill_diagonal(C, 0)
        start = np.append(0, rng.permutation(np.arange(1, n))).astype(np.int64)
        t = start
        while True:
            d, kind, i, j, k = P.best_move(t, C, max_run)
            options = []
            for a in range(1, n):
                for b in range(a, min(a + max_run, n)):
                    run, rest = t[a:b + 1], np.concatenate([t[:a], t[b + 1:]])
                    options += [np.concatenate([rest[:q], run, rest[q:]]) for q in range(1, len(rest) + 1)]
                for b in range(a + 1, n):
                    options.append(np.concatenate([t[:a], t[a:b + 1][::-1], t[b + 1:]]))
            brute = min(0.0, min(P.cost(o.astype(np.int64), C) for o in options) - P.cost(t, C))
            steps += 1
            if abs(brute - d) > 1e-6:
                problems.append(f"trial {trial}: best saving {d}, full recount {brute}")
                break
            if kind == 0 or d >= -P.MIN_SAVING:
                break
            new = P.apply_move(t, kind, i, j, k)
            if new[0] != 0 or sorted(new.tolist()) != list(range(n)) or abs(P.cost(new, C) - P.cost(t, C) - d) > 1e-6:
                problems.append(f"trial {trial}: the change wasn't applied correctly")
                break
            t = new
        final, _, _ = P.search(start, C, max_run)
        if not problems and final.tolist() != t.tolist():
            problems.append(f"trial {trial}: search() finished on a different route")
    return {"random_routes": trials, "search_steps_compared": steps, "problems": problems}


def check_examples():
    """Small examples worked out by hand."""
    nan = np.nan
    C = np.array([[0, 5, 1, 9], [5, 0, 4, 1], [1, 4, 0, 2], [9, 1, 2, 0]], dtype=np.float64)
    z = lambda *v: np.array(v, dtype=np.int64)
    penalty = P.with_zone_penalty(C, 0, z(-1, 0, 0, 1)) - C
    ten = np.full((3, 3), 10.0)
    late, waited = P.simulate(z(0, 1, 2), ten, np.array([0, 5.0, 0]), np.array([nan, 30, nan]), np.array([nan, 30, 40]))
    cases = [
        ("A goes to the nearest stop each time", P.nearest(C, 0, z(-1, 0, 0, 1), False).tolist(), [0, 2, 3, 1]),
        ("C finishes a zone before leaving it", P.nearest(C, 0, z(-1, 0, 0, 1), True).tolist(), [0, 2, 1, 3]),
        ("a stop with no zone uses its quickest neighbour's zone", P.fill_zones(C, 0, z(-1, -2, 0, 1)).tolist(), [-1, 1, 0, 1]),
        ("if no stop has a zone, the route is one zone", P.fill_zones(C, 0, z(-1, -2, -2, -2)).tolist(), [-1, 0, 0, 0]),
        ("zone penalty: none to or from the station or within a zone; 1,000,000 between zones",
         [float(penalty[0].sum()), float(penalty[:, 0].sum()), float(penalty[1, 2]), float(penalty[1, 3]), float(penalty[3, 2])],
         [0.0, 0.0, 0.0, 1e6, 1e6]),
        ("windows: reach stop 1 at 10s, wait until 30s, serve for 5s, reach stop 2 at 45s (window ended at 40s)",
         [int(late), float(waited)], [1, 20.0]),
    ]
    return [{"example": name, "result": got, "expected": want, "matches": got == want} for name, got, want in cases]


def run_checks(samples, reasons):
    """Run every check. Return the full report, including how the planners compare on the samples."""
    rng = np.random.default_rng(SEED)
    score_rows = check_score(samples, rng)
    search_report = check_search(rng)
    examples = check_examples()
    whole = json.loads(sample_files["routes"].read_text(encoding="utf-8"))
    reader_ok = dict(stream(sample_files["routes"], chunk=5003)) == whole
    planner_error, comparison = None, None
    t0 = time.time()
    try:
        with ThreadPoolExecutor(10) as ex:
            comparison = summarise(pd.DataFrame(list(ex.map(evaluate, samples))))
        comparison["seconds_to_plan_and_score"] = round(time.time() - t0, 1)
    except Exception as e:  # noqa: BLE001  (reported as a failure below, not hidden)
        planner_error = f"{type(e).__name__}: {e}"
    worst = max((r["relative_difference"] for r in score_rows), default=None)
    failures = []
    if len(samples) != 13:
        failures.append(f"expected 13 usable samples, got {len(samples)}: {dict(reasons)}")
    if len(score_rows) != 39 or any(not r["relative_difference"] <= 1e-9 for r in score_rows):
        failures.append("my score doesn't match the official functions in all 39 comparisons")
    if search_report["problems"]:
        failures.append("search check")
    failures += [f"example: {e['example']}" for e in examples if not e["matches"]]
    if not reader_ok:
        failures.append("the file reader returned different data")
    if planner_error:
        failures.append(f"planners on the samples: {planner_error}")
    return {"failures": failures, "samples_used": len(samples), "samples_left_out": dict(reasons),
            "score_check": {"largest_relative_difference": worst, "limit": 1e-9, "comparisons": score_rows},
            "search_check": search_report, "examples": examples, "file_reader_matches_normal_load": reader_ok,
            "planner_comparison_on_samples": comparison,
            "note": "The samples are development data, so their planner comparison isn't a test result. The driver "
                    "row's planned time is context only, not evidence of time saved (see PRD.md)."}


sample_files = {k: download(u, D / "dev" / u.rsplit("/", 1)[-1]) for k, u in SAMPLES.items()}
loaded = list(load(sample_files))
report = run_checks([r for r, _ in loaded if r], collections.Counter(why for _, why in loaded if why))
if CHECK:
    save_json(report, OUT / "check_results.json")
print(json.dumps(report, indent=1))
if report["failures"]:
    sys.exit("CHECKS FAILED. Stopping:\n- " + "\n- ".join(report["failures"]))
print("All checks passed.", flush=True)
if CHECK:
    sys.exit(0)

# ---------------- the scored run ----------------
files = {k: download(u, D / "eval" / u.rsplit("/", 1)[-1], timeout=600) for k, u in TEST.items()}
t0, reasons, rows, batch = time.time(), collections.Counter(), [], []
with ThreadPoolExecutor(10) as ex:
    for rec, why in load(files):
        if why:
            reasons[why] += 1
            continue
        batch.append(rec)
        if len(batch) == 100:
            rows += list(ex.map(evaluate, batch))
            batch = []
            print(f"{len(rows)} routes, {time.time() - t0:.0f}s", flush=True)
    rows += list(ex.map(evaluate, batch))
df = pd.DataFrame(rows)
cache = REPO / "data" / "interim" / "15-route-planning"  # results for individual routes stay out of Git
cache.mkdir(parents=True, exist_ok=True)
df.to_parquet(cache / "per_route.parquet")

groups = [g.index.to_numpy() for _, g in df.groupby("cluster")]
rng = np.random.default_rng(SEED)
resamples = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))]) for _ in range(2000)]
col = {c: df[c].to_numpy(dtype=float) for c in df.columns if c.startswith(("score_", "time_", "late_")) or c == "windows"}


def interval(fn):
    lo, hi = np.quantile([fn(ix) for ix in resamples], [0.05, 0.95])
    return [float(lo), float(hi)]


everything = np.arange(len(df))
best = min("ABC", key=lambda k: col[f"score_{k}"].mean())
match = lambda ix: 1 - col["score_D"][ix].mean() / col[f"score_{best}"][ix].mean()
extra_time = lambda ix: col["time_D"][ix].sum() / col["time_B"][ix].sum() - 1
late_gap = lambda ix: (col["late_D"][ix].sum() - col["late_driver"][ix].sum()) / col["windows"][ix].sum()
(v1, v2, v3), (ci1, ci2, ci3) = [float(f(everything)) for f in (match, extra_time, late_gap)], \
    [interval(f) for f in (match, extra_time, late_gap)]
tests = {"1_match": {"best_of_A_B_C": best, "relative_improvement": v1, "ci90": ci1,
                     "passed": bool(v1 >= 0.10 and ci1[0] > 0)},
         "2_time_cost": {"D_vs_B_planned_time": v2, "ci90": ci2, "passed": bool(v2 <= 0.05 and ci2[1] <= 0.05)},
         "3_delivery_windows": {"D_minus_driver_late_share": v3, "ci90": ci3,
                                "passed": bool(v3 <= 0.01 and ci3[1] <= 0.01)}}
tests["all_passed"] = all(t["passed"] for t in tests.values())
res = {"routes_left_out": dict(reasons), "station_days": len(groups), "tests": tests, "results": summarise(df),
       "quality_ratings": df.quality.fillna("not given").value_counts().to_dict(),
       "minutes_to_run": round((time.time() - t0) / 60, 1)}
if df.quality.notna().any():
    res["mean_score_by_quality_rating"] = df.groupby("quality")[[f"score_{k}" for k in PLANNERS]].mean().to_dict("index")
save_json(res, OUT / "metrics.json")

summary = res["results"]["planners"]
plt = style()
fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
for ax, (title, vals, fmt) in zip(axes, [
        ("Average score (lower = closer to the driver)", [summary[k]["mean_score"] for k in PLANNERS], "{:.4f}"),
        ("Planned travel time per route (hours)", [summary[k]["planned_time_hours_per_route"] for k in PLANNERS], "{:.2f}")]):
    ax.barh([NAMES[k] for k in PLANNERS], vals, color=[SERIES[0] if k == "D" else SERIES[1] for k in PLANNERS], height=0.55)
    for i, v in enumerate(vals):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=9, color=INK_2)
    ax.invert_yaxis()
    ax.margins(x=0.18)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", visible=False)
fig.tight_layout()
fig.savefig(OUT / "figures" / "planners.png")
print(json.dumps(json.loads((OUT / "metrics.json").read_text(encoding="utf-8")), indent=1))
