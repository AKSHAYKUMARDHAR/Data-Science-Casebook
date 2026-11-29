"""Does an optimised shuttle network beat a simple one, and how many riders would need to switch? See PRD.md.

python -P projects/23-shuttle-network/run.py --check
    Runs the checks on made-up data. Downloads March and April 2026 (about 1 GB) if they aren't already here, and
    checks them. Prints every check result (including failures) and saves them to results/check_results.json.
    If every check passes, it builds the networks from March and April and saves them to results/plan.json.
    It doesn't download or open May's file.

python -P projects/23-shuttle-network/run.py
    The scored run. Commit results/plan.json first. It repeats every check and recalculates the plan's figures.
    Then it downloads May 2026 (about 0.5 GB), checks it, and scores the plan once. It stops if any check fails.
    It doesn't build the networks again. To redraw the charts without scoring again, run charts.py.

Only totals, shares and averages covering at least 20 mornings are printed or saved in results/, plus each
network's list of zones.
"""
import datetime as dt
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import polars as pl

import charts
import checks
import core
from common.casebook import REPO, download, project_dir, raw_dir, results_dir, save_json

if sys.argv[1:] not in ([], ["--check"]):  # so that a typo can't start the scored run
    sys.exit(f"Not recognised: {sys.argv[1:]}. Use --check, or nothing for the scored run.")
CHECK = sys.argv[1:] == ["--check"]
OUT = results_dir(project_dir(__file__))
PLAN = OUT / "plan.json"
RAW = raw_dir("nyc_tlc")
BASE = "https://d37ci6vzurychx.cloudfront.net/"
PLANNING, TEST = ["2026-03", "2026-04"], "2026-05"
HEADER_BYTES = {"2026-03": 532_615_621, "2026-04": 509_865_567, "2026-05": 537_576_484}  # seen on 29 November 2026
EXPECTED_MORNINGS = {"2026-03": 22, "2026-04": 22, "2026-05": 20}
MEMORIAL_DAY = dt.date(2026, 5, 25)
SIZE = 266                                     # zone IDs are 1 to 265
EXCLUDED_ZONES = [1, 132, 138, 264, 265]       # airports, then unknown or outside the city
FLAGS = ["shared_request_flag", "shared_match_flag", "access_a_ride_flag"]
COLUMNS = ["hvfhs_license_num", "pickup_datetime", "dropoff_datetime", "PULocationID", "DOLocationID",
           "trip_miles", "trip_time", *FLAGS]
COMPANIES = {"HV0002": "Juno", "HV0003": "Uber", "HV0004": "Via", "HV0005": "Lyft"}
SCENARIOS = {"main": (1.5, 90, 20 * 60), "detour limit 1.25": (1.25, 90, 5 * 60), "detour limit 2": (2.0, 90, 5 * 60),
             "45 vehicle-hours": (1.5, 45, 5 * 60), "180 vehicle-hours": (1.5, 180, 5 * 60)}  # detour, budget, seconds
RATES = [0, .01, .02, .03, .05, .075, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9, 1]

results = []


def report(name, passed, detail):
    print(f"{'PASS' if passed else 'FAIL'}  {name}\n      {json.dumps(detail, default=str)}", flush=True)
    results.append({"check": name, "passed": bool(passed), "detail": detail})


def stop_if_any_failed(path):
    """Save every result so far, including failures, and stop if any check failed."""
    failed = [r["check"] for r in results if not r["passed"]]
    save_json({"all_passed": not failed, "failed": failed, "results": results}, path)
    if failed:
        print(f"\nSTOPPED: {len(failed)} check(s) failed. Nothing after them was run: {failed}")
        sys.exit(1)


# ---------------- data ----------------
def trip_file(month):
    return download(f"{BASE}trip-data/fhvhv_tripdata_{month}.parquet", RAW / f"fhvhv_tripdata_{month}.parquet")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def mornings(month):
    """The weekday mornings expected in this month."""
    day, out = dt.date.fromisoformat(month + "-01"), []
    while day.isoformat().startswith(month):
        if day.weekday() < 5 and day != MEMORIAL_DAY:
            out.append(day)
        day += dt.timedelta(days=1)
    return out


def before_access_rule(month, path):
    """Trips that follow the day, time and zone rules, before leaving out Access-A-Ride trips."""
    pickup, start, end = pl.col("pickup_datetime"), pl.col("PULocationID"), pl.col("DOLocationID")
    return (pl.scan_parquet(path).select(COLUMNS)
            .filter(pickup.dt.date().is_in(mornings(month)), pickup.dt.hour().is_between(7, 9),
                    start.is_between(1, SIZE - 1), end.is_between(1, SIZE - 1), start != end,
                    ~start.is_in(EXCLUDED_ZONES), ~end.is_in(EXCLUDED_ZONES))
            .with_columns(start.cast(pl.Int64), end.cast(pl.Int64),
                          pl.col("trip_miles").cast(pl.Float64), pl.col("trip_time").cast(pl.Float64),
                          *[pl.col(f).cast(pl.String).fill_null("").str.strip_chars() for f in FLAGS],
                          pickup.dt.date().alias("date"),
                          (((pickup.dt.hour().cast(pl.Int64) - 7) * 60 + pickup.dt.minute().cast(pl.Int64)) // 20)
                          .alias("departure")))


def morning_trips(month, path):
    return before_access_rule(month, path).filter(pl.col("access_a_ride_flag") != "Y")


def counted_trips(month, path):
    return morning_trips(month, path).filter(pl.col("trip_miles").is_between(2, 15))


def check_file(month, path):
    """Check 5 for one month. Returns the file's SHA-256 code."""
    code, size = sha256(path), path.stat().st_size
    missing = [c for c in COLUMNS if c not in pl.scan_parquet(path).collect_schema().names()]
    report(f"5. {month}: file and columns", not missing,
           {"bytes": size, "same_size_as_header": size == HEADER_BYTES[month], "sha256": code, "missing_columns": missing})
    if missing:
        return code

    zone_list = set(pl.read_csv(zone_path)["LocationID"].to_list())
    in_file = pl.scan_parquet(path).select(
        pl.len().alias("rows"), pl.col("PULocationID").drop_nulls().unique().implode().alias("pu"),
        pl.col("DOLocationID").drop_nulls().unique().implode().alias("do")).collect().row(0, named=True)
    unknown = sorted((set(in_file["pu"]) | set(in_file["do"])) - zone_list)
    report(f"5. {month}: only known zones", zone_list == set(range(1, SIZE)) and not unknown,
           {"rows_in_file": in_file["rows"], "zones_in_list": len(zone_list), "unknown_zones": unknown[:10]})

    flags = before_access_rule(month, path).group_by(FLAGS).len().collect()
    total, detail, ok = flags["len"].sum(), {}, True
    for f in FLAGS:
        values = dict(flags.group_by(f).agg(pl.col("len").sum()).iter_rows())
        blank = values.pop("", 0) / total if total else 1.0
        other = sorted(set(values) - {"Y", "N"})
        ok = ok and not other and (f == "access_a_ride_flag" or blank <= 0.01)
        detail[f] = {"blank_or_missing_percent": round(100 * blank, 3), "unexpected_values": other[:10]}
    report(f"5. {month}: flags", ok and total > 0, detail)

    per_morning = dict(counted_trips(month, path).group_by("date").len().collect().iter_rows())
    expected = mornings(month)
    enough = sum(per_morning.get(d, 0) >= 1000 for d in expected)
    report(f"5. {month}: mornings with at least 1,000 counted trips",
           len(expected) == EXPECTED_MORNINGS[month] and enough == len(expected),
           {"expected": EXPECTED_MORNINGS[month], "with_enough_trips": enough,
            "average_counted_trips": round(sum(per_morning.values()) / len(expected), 1)})
    show_recording(month, path)
    return code


def sharing(trips):
    """How each company records sharing. These shares don't decide anything."""
    asked, matched = pl.col("shared_request_flag") == "Y", pl.col("shared_match_flag") == "Y"
    rows = trips.group_by("hvfhs_license_num").agg(
        pl.len().alias("trips"), (100 * asked.mean()).alias("agreed_to_share_percent"),
        (100 * matched.mean()).alias("matched_percent"),
        (100 * (matched & ~asked).mean()).alias("matched_without_agreeing_percent")).sort("hvfhs_license_num").collect()
    return {COMPANIES.get(r["hvfhs_license_num"], r["hvfhs_license_num"]):
            {k: round(v, 3) for k, v in r.items() if k != "hvfhs_license_num"} for r in rows.iter_rows(named=True)}


def show_recording(month, path):
    """Printed and saved with the checks, but it can't pass or fail."""
    seconds = (pl.col("dropoff_datetime") - pl.col("pickup_datetime")).dt.total_seconds()
    trips = counted_trips(month, path)
    within = trips.select((100 * ((seconds - pl.col("trip_time")).abs() <= 60).mean()).alias("p")).collect().item()
    detail = {"trip_time_within_a_minute_of_pickup_to_dropoff_percent": round(within, 2), "by_company": sharing(trips)}
    print(f"INFO  5. {month}: how fields are recorded\n      {json.dumps(detail)}", flush=True)
    results.append({"check": f"5. {month}: how fields are recorded (information only)", "passed": True,
                    "information_only": True, "detail": detail})


def planning_data():
    """Direct times (T) and average counted trips per morning (D), from March and April."""
    zones = ["PULocationID", "DOLocationID"]
    trips = pl.concat([morning_trips(m, files[m]).select(*zones, "trip_miles", "trip_time", *FLAGS) for m in PLANNING])
    times = (trips.filter(pl.col("trip_miles") > 0, pl.col("trip_time").is_between(60, 3 * 60 * 60),
                          pl.col("shared_request_flag") == "N", pl.col("shared_match_flag") == "N")
             .group_by(zones)
             .agg(pl.len().alias("n"), pl.col("trip_time").median().alias("seconds"))
             .filter(pl.col("n") >= 20).collect())
    counts = (pl.concat([counted_trips(m, files[m]).select(zones) for m in PLANNING])
              .group_by(zones).len().collect())
    T, D = np.full((SIZE, SIZE), np.inf), np.zeros((SIZE, SIZE))
    T[times["PULocationID"].to_numpy(), times["DOLocationID"].to_numpy()] = times["seconds"].to_numpy() / 60
    D[counts["PULocationID"].to_numpy(), counts["DOLocationID"].to_numpy()] = (
        counts["len"].to_numpy() / sum(EXPECTED_MORNINGS[m] for m in PLANNING))
    return T, D


# ---------------- checks, then the plan ----------------
checks.run_all(report)
zone_path = download(f"{BASE}misc/taxi_zone_lookup.csv", RAW / "taxi_zone_lookup.csv")
files = {m: trip_file(m) for m in PLANNING}
codes = {m: check_file(m, files[m]) for m in PLANNING}
saved_checks = OUT / ("check_results.json" if CHECK else "scored_run_checks.json")
stop_if_any_failed(saved_checks)
T, D = planning_data()
city_planned = float(D.sum())

if CHECK:
    print("\nEvery check passed. Building the networks from March and April. May isn't used.", flush=True)
    plan = {"built_from": PLANNING, "planning_mornings": sum(EXPECTED_MORNINGS[m] for m in PLANNING),
            "sha256": codes, "pairs_with_a_direct_time": int(np.isfinite(T).sum()),
            "counted_trips_per_morning": city_planned,
            "counted_trips_per_morning_with_a_direct_time": float(D[np.isfinite(T)].sum()), "scenarios": {}}
    for name, (detour, budget, seconds) in SCENARIOS.items():
        began = time.time()
        s = plan["scenarios"][name] = core.build_networks(T, D, detour, budget, seconds)
        print(f"\n{name}: {s['possible_lines']:,} possible lines, built in {time.time() - began:.0f} seconds. "
              f"Optimised network from: {s['optimised_network_comes_from']}. Solver gap: {s['solver']['full_gap']}")
        for k, n in s["networks"].items():
            print(f"  {k:<10}{len(n['lines']):>3} lines, {n['vehicle_hours']:.2f} vehicle-hours, "
                  f"{n['planned_reach']:.1f} planned trips per morning", flush=True)
    save_json(plan, PLAN)
    print(f"\nSaved {PLAN.name} (SHA-256 {sha256(PLAN)}). Commit it before the scored run.")
    sys.exit(0)


# ---------------- scored run ----------------
def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)


def check_plan(plan):
    """The plan must be committed, unchanged and match figures recalculated from March and April."""
    tracked = git("ls-files", "--error-unmatch", str(PLAN)).returncode == 0
    status = git("status", "--porcelain", "--", str(PLAN))
    unchanged = status.returncode == 0 and not status.stdout.strip()
    report("6. The plan is committed and unchanged", tracked and unchanged,
           {"committed": tracked, "unchanged": unchanged, "sha256": sha256(PLAN)})
    report("6. The plan used the same files and settings",
           plan["sha256"] == codes and list(plan["scenarios"]) == list(SCENARIOS)
           and all((plan["scenarios"][k]["detour"], plan["scenarios"][k]["budget"]) == v[:2] for k, v in SCENARIOS.items()),
           {"planning_files": plan["sha256"], "scenarios": list(plan["scenarios"])})
    problems = []
    for name, s in plan["scenarios"].items():
        for k, n in s["networks"].items():
            lines = [tuple(line) for line in n["lines"]]
            cost = core.network_cost(lines, T)
            ok = (lines and len(set(lines)) == len(lines) and all(core.follows_rules(line, T) for line in lines)
                  and cost <= s["budget"] + core.BUDGET_EPS and abs(cost - n["vehicle_hours"]) < 1e-6
                  and abs(core.planned_reach(lines, T, D, s["detour"]) - n["planned_reach"]) < 1e-6)
            if not ok:
                problems.append(f"{name}: {k}")
    report("6. Every line follows the rules, and the planned figures match", not problems, {"problems": problems})


if not PLAN.exists():
    sys.exit("There's no plan to score. Run --check first.")
plan = json.loads(PLAN.read_text(encoding="utf-8"))
check_plan(plan)
stop_if_any_failed(saved_checks)

print("\nEvery check passed, and the plan's figures match. Using May for the first time.", flush=True)
files[TEST] = trip_file(TEST)
check_file(TEST, files[TEST])
stop_if_any_failed(saved_checks)

days = mornings(TEST)
may = counted_trips(TEST, files[TEST]).group_by("PULocationID", "DOLocationID", "date", "departure").len().collect()
counts = np.zeros((SIZE, SIZE, len(days), core.DEPARTURES))
day_number = np.array([days.index(d) for d in may["date"].to_list()])
counts[may["PULocationID"].to_numpy(), may["DOLocationID"].to_numpy(), day_number, may["departure"].to_numpy()] = may["len"].to_numpy()
city_may = float(counts.sum() / len(days))

scored, by_morning, loads = {}, {}, {}
for name, s in plan["scenarios"].items():
    scored[name] = {"networks": {}}
    for k, n in s["networks"].items():
        lines = [tuple(line) for line in n["lines"]]
        by_morning[name, k] = core.reach_by_morning(lines, T, s["detour"], counts)
        loads[name, k] = core.trips_on_board(lines, T, s["detour"], counts)
        reach = float(by_morning[name, k].mean())
        needed = core.needed_conversion(*loads[name, k])
        scored[name]["networks"][k] = {
            "lines": len(lines), "zones": len({z for line in lines for z in line}),
            "average_zones_per_line": float(np.mean([len(line) for line in lines])),
            "vehicle_hours": n["vehicle_hours"], "planned_reach": n["planned_reach"], "may_reach": reach,
            "may_reach_per_vehicle_hour": reach / n["vehicle_hours"],
            "share_of_planned_city_trips": n["planned_reach"] / city_planned,
            "share_of_may_city_trips": reach / city_may,
            "needed_conversion": "not possible" if needed is None else needed,
            "test_2": core.test_2(n["planned_reach"], by_morning[name, k]), "test_3": core.test_3(needed)}
    scored[name]["optimised_against_better_simple_network"] = core.test_1(
        *(by_morning[name, k] for k in ("optimised", "direct", "greedy")))

main = scored["main"]
first = main["optimised_against_better_simple_network"]
tested = core.network_to_test(first["passed"], {k: n["planned_reach"] for k, n in main["networks"].items()})
tests = {"test_1": first, "network_used_for_tests_2_and_3": tested,
         "test_2": main["networks"][tested]["test_2"], "test_3": main["networks"][tested]["test_3"]}
for k in main["networks"]:
    main["networks"][k]["how_full_by_conversion"] = {str(r): core.how_full(*loads["main", k], r) for r in RATES}

tested_lines = [tuple(line) for line in plan["scenarios"]["main"]["networks"][tested]["lines"]]
pairs = pl.DataFrame(core.reached_pairs(tested_lines, T, plan["scenarios"]["main"]["detour"]),
                     schema={"PULocationID": pl.Int64, "DOLocationID": pl.Int64}, orient="row").lazy()
reachable = counted_trips(TEST, files[TEST]).join(pairs, on=["PULocationID", "DOLocationID"], how="semi")
save_json({"tests": tests, "test_mornings": len(days),
           "city_counted_trips_per_morning": {"march_and_april": city_planned, "may": city_may},
           "main": main,
           "sharing_on_the_tested_networks_reachable_may_trips": sharing(reachable),
           "other_settings_that_dont_affect_the_tests": {k: v for k, v in scored.items() if k != "main"}},
          OUT / "metrics.json")
print("\n" + json.dumps(tests, indent=2))

charts.draw(OUT)
print("\nSaved metrics.json and two charts.")
