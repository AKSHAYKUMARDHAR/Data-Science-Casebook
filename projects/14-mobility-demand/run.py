"""Week-ahead ride-hail demand by zone and hour, and whether summer's top commuter routes hold in September.

python -P projects/14-mobility-demand/run.py --check   # tests the pipeline; prints nothing about September
python -P projects/14-mobility-demand/run.py           # the one scored run
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import polars as pl
from lightgbm import LGBMRegressor

from common.casebook import INK_2, REPO, SERIES, download, project_dir, raw_dir, results_dir, save_json, style

CHECK = "--check" in sys.argv
OUT = results_dir(project_dir(__file__))
D = raw_dir("nyc_tlc")
CACHE = REPO / "data" / "interim" / "14-mobility-demand"
CACHE.mkdir(parents=True, exist_ok=True)
BASE = "https://d37ci6vzurychx.cloudfront.net/"
MONTHS = ["2026-06", "2026-07", "2026-08", "2026-09"]
SEED, N_ZONES, WEEK, WINDOW = 42, 150, 168, 28 * 24
UNKNOWN, AIRPORTS = [264, 265], [1, 132, 138]
HOLIDAYS = pd.to_datetime(["2026-07-03", "2026-07-04", "2026-09-07"])
NO_COMMUTE = pd.to_datetime(["2026-06-19", "2026-07-03", "2026-09-07"])
HOURS = pd.date_range("2026-06-01", "2026-09-30 23:00", freq="h")
TRAIN_START, TEST_START = pd.Timestamp("2026-06-29"), pd.Timestamp("2026-09-01")

files = {m: download(f"{BASE}trip-data/fhvhv_tripdata_{m}.parquet", D / f"fhvhv_tripdata_{m}.parquet") for m in MONTHS}
zones = pd.read_csv(download(f"{BASE}misc/taxi_zone_lookup.csv", D / "taxi_zone_lookup.csv")).set_index("LocationID")


def trips(month):
    """Trips whose pickup is inside the file's month and starts in a known zone."""
    start = pd.Timestamp(month + "-01")
    return pl.scan_parquet(files[month]).filter(
        pl.col("pickup_datetime").is_between(start, start + pd.offsets.MonthBegin(1), closed="left")
        & pl.col("PULocationID").is_not_null() & ~pl.col("PULocationID").is_in(UNKNOWN))


def commute(month):
    """Weekday 07:00-09:59 trips of 2-15 miles between two different, known, non-airport zones."""
    bad = UNKNOWN + AIRPORTS
    t = pl.col("pickup_datetime")
    return trips(month).filter(
        (t.dt.weekday() <= 5) & t.dt.hour().is_between(7, 9)
        & ~t.dt.date().is_in([x.date() for x in NO_COMMUTE]) & pl.col("trip_miles").is_between(2, 15)
        & pl.col("DOLocationID").is_not_null() & (pl.col("PULocationID") != pl.col("DOLocationID"))
        & ~pl.col("DOLocationID").is_in(bad) & ~pl.col("PULocationID").is_in(bad))


def cached(name, build):
    f = CACHE / f"{name}.parquet"
    if not f.exists():
        build().write_parquet(f)
    return pd.read_parquet(f)


def month_counts(month):
    raw = pl.scan_parquet(files[month]).select(pl.len()).collect().item()
    kept = trips(month).select(pl.len()).collect().item()
    return pl.DataFrame({"month": [month], "rows_in_file": [raw], "trips_kept": [kept]})


hourly = pd.concat([cached(f"hourly_{m}", lambda m=m: trips(m).group_by(
    pl.col("PULocationID").alias("zone"), pl.col("pickup_datetime").dt.truncate("1h").alias("hour"))
    .agg(pl.len().alias("n")).collect(engine="streaming")) for m in MONTHS])
routes = pd.concat([cached(f"routes_{m}", lambda m=m: commute(m).group_by(
    pl.col("PULocationID").alias("pu"), pl.col("DOLocationID").alias("do"))
    .agg(pl.len().alias("n")).collect(engine="streaming")).assign(month=m) for m in MONTHS])
sizes = pd.concat([cached(f"counts_{m}", lambda m=m: month_counts(m)) for m in MONTHS])

# ---------------- Part 1: demand ----------------
summer = hourly[hourly.hour < TEST_START].groupby("zone").n.sum()
top = summer.reset_index().sort_values(["n", "zone"], ascending=[False, True]).zone.head(N_ZONES).sort_values().to_numpy()
A = (hourly[hourly.zone.isin(top)].pivot(index="hour", columns="zone", values="n")
     .reindex(index=HOURS, columns=top).fillna(0).to_numpy(dtype=np.float64))
assert A.shape == (len(HOURS), N_ZONES)


def build(a):
    """Inputs for every hour x zone. Row t uses only rows <= t - 168."""
    lags = np.full((4, *a.shape), np.nan)
    for k in range(4):
        s = WEEK * (k + 1)
        lags[k, s:] = a[:-s]
    c = np.vstack([np.zeros((1, a.shape[1])), np.cumsum(a, axis=0)])
    zone_avg = np.full(a.shape, np.nan)
    for t in range(WEEK, len(a)):
        end = t - WEEK + 1                # window covers hours [lo, t - 168]
        lo = max(0, end - WINDOW)
        zone_avg[t] = (c[end] - c[lo]) / (end - lo)
    return lags, zone_avg


lags, zone_avg = build(A)
t0 = HOURS.get_loc(TEST_START)
tr0 = HOURS.get_loc(TRAIN_START)

# No-look-ahead check: rewriting everything after t - 168 must not change the inputs for hour t
for t in (tr0, t0, t0 + 24 * 10 + 5, len(HOURS) - 1):
    b = A.copy()
    b[t - WEEK + 1:] = 1e6
    l2, z2 = build(b)
    assert np.array_equal(l2[:, t], lags[:, t]) and np.allclose(z2[t], zone_avg[t]), f"look-ahead at {HOURS[t]}"
assert not np.isnan(lags[:, tr0:]).any() and not np.isnan(zone_avg[tr0:]).any()
first_full = HOURS[WEEK + WINDOW - 1]
assert first_full == pd.Timestamp("2026-07-05 23:00") and t0 >= WEEK + WINDOW - 1


def table(rows):
    idx = np.arange(rows.start, rows.stop)
    h = HOURS[idx]
    f = {"zone": np.tile(top, len(idx)), "borough": np.tile(zones.Borough.reindex(top).to_numpy(), len(idx)),
         "hour": np.repeat(h.hour, N_ZONES), "dow": np.repeat(h.dayofweek, N_ZONES),
         "holiday": np.repeat(h.normalize().isin(HOLIDAYS).astype(int), N_ZONES),
         **{f"lag_{k + 1}w": lags[k, idx].ravel() for k in range(4)},
         "lag_mean": lags[:, idx].mean(0).ravel(), "lag_std": lags[:, idx].std(0).ravel(),
         "zone_avg_28d": zone_avg[idx].ravel()}
    X = pd.DataFrame(f)
    X["zone"] = pd.Categorical(X.zone, categories=top)
    X["borough"] = pd.Categorical(X.borough, categories=sorted(zones.Borough.dropna().unique()))
    return X


def make_model(n_trees):
    return LGBMRegressor(objective="regression_l1", n_estimators=n_trees, learning_rate=0.05, num_leaves=63,
                         min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                         random_state=SEED, verbose=-1)


# ---------------- Part 2: routes ----------------
def mornings(start, end):
    d = pd.date_range(start, end)
    return int(((d.dayofweek < 5) & ~d.isin(NO_COMMUTE)).sum())


M_SUMMER, M_SEPT = mornings("2026-06-01", "2026-08-31"), mornings("2026-09-01", "2026-09-30")


def rank(frame, n_mornings):
    r = frame.groupby(["pu", "do"], as_index=False).n.sum()
    r["per_morning"] = r.n / n_mornings
    return r.sort_values(["n", "pu", "do"], ascending=[False, True, True]).reset_index(drop=True)


if CHECK:
    # Pipeline test: fit 5 trees on one training week, then predict the next one. Nothing from September.
    fit, nxt = slice(tr0, tr0 + WEEK), slice(tr0 + WEEK, tr0 + 2 * WEEK)
    m = make_model(5).fit(table(fit), A[fit].ravel())
    assert len(m.predict(table(nxt))) == WEEK * N_ZONES
    r = rank(routes[routes.month != "2026-09"], M_SUMMER)
    assert len(r) >= 20 and not r[["pu", "do"]].isin(UNKNOWN + AIRPORTS).any().any()
    assert (r.pu != r.do).all() and M_SUMMER > 0 and M_SEPT > 0
    print("check passed: inputs use nothing from the last 168 hours; model and route code run. Eligible mornings:",
          M_SUMMER, "summer,", M_SEPT, "September. September results not shown.")
    sys.exit(0)

train, test = slice(tr0, t0), slice(t0, len(HOURS))
model = make_model(600).fit(table(train), A[train].ravel())
actual = A[test]
L = lags[:, test]
pred = {"B1 last week": L[0], "B2 four-week average": L.mean(0),
        "B3 weighted four weeks": np.tensordot([0.4, 0.3, 0.2, 0.1], L, axes=1),
        "LightGBM": np.clip(model.predict(table(test)), 0, None).reshape(actual.shape)}
abs_err = {k: np.abs(v - actual) for k, v in pred.items()}
wape = {k: float(e.sum() / actual.sum()) for k, e in abs_err.items()}
best = min((k for k in pred if k != "LightGBM"), key=wape.get)
improvement = 1 - wape["LightGBM"] / wape[best]
day_err = {k: abs_err[k].sum(1).reshape(-1, 24).sum(1) for k in ("LightGBM", best)}
rng = np.random.default_rng(SEED)
n_days = len(day_err[best])
boot = []
for _ in range(2000):
    ix = rng.integers(0, n_days, n_days)
    boot.append(1 - day_err["LightGBM"][ix].sum() / day_err[best][ix].sum())
lo, hi = (float(x) for x in np.quantile(boot, [0.05, 0.95]))
bias = {k: float(v.sum() / actual.sum() - 1) for k, v in pred.items()}
g1 = {"best_baseline": best, "relative_improvement": float(improvement), "ci90": [lo, hi],
      "improvement_at_least_10pct": bool(improvement >= 0.10), "ci_above_zero": bool(lo > 0),
      "total_within_5pct": bool(abs(bias["LightGBM"]) <= 0.05)}
g1["passed"] = bool(g1["improvement_at_least_10pct"] and g1["ci_above_zero"] and g1["total_within_5pct"])

rs, rk = rank(routes[routes.month != "2026-09"], M_SUMMER), rank(routes[routes.month == "2026-09"], M_SEPT)
top_s = rs.head(20).copy()
sept_top = set(map(tuple, rk.head(20)[["pu", "do"]].to_numpy()))
top_s["in_sept_top20"] = [(a, b) in sept_top for a, b in zip(top_s.pu, top_s.do)]
top_s = top_s.merge(rk[["pu", "do", "per_morning"]].rename(columns={"per_morning": "sept_per_morning"}), on=["pu", "do"], how="left")
top_s["sept_per_morning"] = top_s.sept_per_morning.fillna(0)
keys = pl.DataFrame({"PULocationID": top_s.pu.to_numpy(), "DOLocationID": top_s.do.to_numpy()})
detail = pl.concat([commute(m).select("PULocationID", "DOLocationID", "trip_miles", "trip_time", "base_passenger_fare",
                                      "shared_request_flag") for m in MONTHS[:3]])
schema = detail.collect_schema()
keys = keys.with_columns(pl.col(c).cast(schema[c]) for c in ("PULocationID", "DOLocationID"))
detail = detail.join(keys.lazy(), on=["PULocationID", "DOLocationID"], how="semi").group_by("PULocationID", "DOLocationID").agg(
    pl.col("trip_miles").median().alias("median_miles"), (pl.col("trip_time").median() / 60).alias("median_minutes"),
    pl.col("base_passenger_fare").median().alias("median_base_fare_usd"),
    (pl.col("shared_request_flag") == "Y").mean().alias("shared_request_share")).collect()
detail = pd.DataFrame(detail.to_dict(as_series=False)).rename(columns={"PULocationID": "pu", "DOLocationID": "do"})
top_s = top_s.merge(detail, on=["pu", "do"], how="left")
top_s["from"] = zones.Zone.reindex(top_s.pu).to_numpy()
top_s["to"] = zones.Zone.reindex(top_s.do).to_numpy()
overlap = int(top_s.in_sept_top20.sum())
g2 = {"summer_top20_still_in_september_top20": overlap, "needed": 14, "passed": bool(overlap >= 14)}

res = {"files": {m: {"bytes": files[m].stat().st_size, **sizes[sizes.month == m].iloc[0].drop("month").astype(int).to_dict()} for m in MONTHS},
       "part1": {"zones": N_ZONES, "share_of_summer_pickups_in_these_zones": float(summer.loc[top].sum() / summer.sum()),
                 "train_hours": t0 - tr0, "test_hours": len(HOURS) - t0, "test_pickups": int(actual.sum()),
                 "wape": wape, "total_bias": bias, "gate1": g1,
                 "wape_labor_day": {k: float(e[6 * 24:7 * 24].sum() / actual[6 * 24:7 * 24].sum()) for k, e in abs_err.items()},
                 "zones_where_model_beats_best_baseline": int((abs_err["LightGBM"].sum(0) < abs_err[best].sum(0)).sum())},
       "part2": {"eligible_mornings": {"june_to_august": M_SUMMER, "september": M_SEPT}, "gate2": g2,
                 "top20_june_to_august": top_s.drop(columns="n").round(3).to_dict("records")}}
save_json(res, OUT / "metrics.json")

plt = style()
fig, ax = plt.subplots(figsize=(6.8, 3.2))
ks = list(pred)
ax.barh(ks, [wape[k] * 100 for k in ks], color=[SERIES[0] if k == "LightGBM" else SERIES[1] for k in ks], height=0.55)
for i, k in enumerate(ks):
    ax.text(wape[k] * 100, i, f" {wape[k]:.1%}", va="center", fontsize=9, color=INK_2)
ax.invert_yaxis()
ax.margins(x=0.12)
ax.set_xlabel("WAPE, September 2026 (lower is better)")
ax.set_title("Week-ahead hourly pickups, 150 zones")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "figures" / "wape.png")

fig, ax = plt.subplots(figsize=(8.6, 7))
yy = np.arange(len(top_s))
ax.hlines(yy, top_s.per_morning, top_s.sept_per_morning, color=INK_2, lw=1, zorder=1)
ax.scatter(top_s.per_morning, yy, s=45, color=SERIES[0], label="June-August", zorder=2)
ax.scatter(top_s.sept_per_morning, yy, s=45, color=SERIES[1], label="September", zorder=2)
ax.set_yticks(yy, [f"{a} → {b}" + ("" if s else "  (not in Sept top 20)") for a, b, s in
                   zip(top_s["from"], top_s["to"], top_s.in_sept_top20)], fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Average trips per eligible weekday morning, 07:00-09:59")
ax.set_title("Top 20 morning routes from June-August")
ax.legend(loc="lower right")
fig.savefig(OUT / "figures" / "routes.png")
print(json.dumps(json.loads((OUT / "metrics.json").read_text(encoding="utf-8")), indent=1))
