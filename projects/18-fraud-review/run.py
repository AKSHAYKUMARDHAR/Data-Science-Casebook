"""Which card transactions should a fraud team check first? See PRD.md.

python -P projects/18-fraud-review/run.py --check
    Downloads the dataset (about 151 MB) if it isn't already here, and confirms its size and MD5 code before
    opening it. Runs every check, prints all the results (including failures) and saves them to
    results/check_results.json. Shows the number of second-day frauds, then discards the second day. No method
    is scored on it.

python -P projects/18-fraud-review/run.py
    Repeats those checks first and stops if any fail. Then it scores the second day.

The only download is one CSV data file. No downloaded code is run.
"""
import base64
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import core
from common.casebook import INK_2, REPO, SERIES, download, project_dir, raw_dir, results_dir, save_json, style

CHECK = "--check" in sys.argv
OUT = results_dir(project_dir(__file__))
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
SIZE, MD5 = 150_828_752, "6Q78uD1p+vmfyriwJVAk3g=="  # both published with TensorFlow's copy
ROWS, FRAUDS, MIN_TEST_FRAUDS = 284_807, 492, 100
NAMES = {"B1": "B1. Largest amounts first", "B2": "B2. Logistic regression",
         "B2+": "B2+. Logistic regression, more options", "candidate": "Candidate. LightGBM"}
COLOURS = {"candidate": SERIES[0], "B1": SERIES[1], "B2": SERIES[2], "B2+": SERIES[3]}  # the same in both charts


# ---------------- checks (nothing is hidden: failures are recorded, printed and saved) ----------------
def check_examples():
    rows = []

    def case(name, got, want):
        rows.append({"example": name, "result": got, "expected": want, "matches": bool(got == want)})

    case("number of checks: 1 in 400, rounded up", [core.n_checks(n) for n in (1, 400, 401, 142_403)], [1, 1, 2, 357])
    case("ties use the shared random order", np.flatnonzero(core.choose([5, 5, 5, 1], [2, 0, 1, 3], 2)).tolist(), [1, 2])
    r = core.results([1, 0, 1, 0], [10.0, 99.0, 30.0, 5.0], [0.9, 0.2, 0.1, 0.3], [0, 1, 2, 3])
    case("with 1 check, it finds 1 of 2 frauds and 10 of the 40 in fraud value",
         [r["checks"], r["frauds_found"], r["fraud_caught"], r["precision"], r["fraud_value_caught"]], [1, 1, 0.5, 1.0, 0.25])

    blank = {c: 0.0 for c in core.COLUMNS}
    demo = pd.DataFrame([{**blank, "Time": t, "Amount": a, "Class": c}
                         for t, a, c in [(1, 5.0, 0), (1, 5.0, 0), (2, 5.0, 0), (1, 5.0, 1)]])
    kept = core.remove_duplicates(demo)
    case("only an exact copy is removed, not a row with a different Time or Class",
         kept[["Time", "Class"]].astype(int).values.tolist(), [[1, 0], [2, 0], [1, 1]])
    case("time split", core.period([0, 57_599, 57_600, 86_399, 86_400]).tolist(), ["early", "early", "late", "late", "second"])
    case("hourly blocks on the second day", core.hour_block([86_400, 89_999, 90_000, 172_799]).tolist(), [0, 0, 1, 23])
    amounts = pd.DataFrame([{**blank, "Amount": a} for a in (0.0, float(np.e - 1))])
    case("inputs use log(1 + Amount)", [round(v, 10) for v in core.build_inputs(amounts).log_amount.tolist()], [0.0, 1.0])
    case("the models see only V1 to V28 and log_amount", list(core.build_inputs(amounts).columns),
         [f"V{i}" for i in range(1, 29)] + ["log_amount"])
    train = pd.DataFrame([{**blank, "Time": 1, "V1": 1.0, "Amount": 5.0}] * 2)
    test = pd.DataFrame([{**blank, "Time": 90_000, "V1": 1.0, "Amount": 5.0}, {**blank, "V1": 1.0, "Amount": 6.0},
                         {**blank, "V1": 2.0, "Amount": 5.0}])
    case("repeated inputs: V1 to V28 and Amount must all match; Time doesn't matter",
         core.repeated_inputs(test, train).tolist(), [True, False, False])
    case("number of different options for each model",
         {m: len({json.dumps(o) for o in options}) for m, (_, options) in core.METHODS.items()},
         {"B2": 8, "B2+": 16, "candidate": 8})
    case("B2+ includes every B2 option", all(o in core.LOGISTIC_PLUS_OPTIONS for o in core.LOGISTIC_OPTIONS), True)
    return rows


def check_fast_resampling(trials=200):
    """Compare the fast method with copying the picked blocks and choosing the transactions again."""
    rng, largest, compared = np.random.default_rng(core.SEED), 0.0, 0
    for _ in range(trials):
        n, blocks = int(rng.integers(1200, 2400)), int(rng.integers(3, 8))
        y = (rng.random(n) < 0.02).astype(int)
        block = rng.integers(0, blocks, n)
        score = np.round(rng.random(n) + 0.3 * y, 1)  # rounded, so there are lots of ties
        tie = core.tie_breaker(n)
        times = np.bincount(rng.integers(0, blocks, blocks), minlength=blocks)
        order = core.ranking(score, tie)
        fast = core.caught_in_resample(y[order], block[order], times)
        rows = np.repeat(np.arange(n), times[block])
        if y[rows].sum() == 0:
            assert np.isnan(fast)
            continue
        picked = core.choose(score[rows], tie[rows], core.n_checks(len(rows)))
        direct = float(y[rows][picked].sum() / y[rows].sum())
        largest, compared = max(largest, abs(fast - direct)), compared + 1
    return {"comparisons": compared, "largest_difference": largest}


def check_download(path):
    digest = hashlib.md5()
    with open(path, "rb") as f:
        while part := f.read(1 << 20):
            digest.update(part)
    got = base64.b64encode(digest.digest()).decode()
    size = path.stat().st_size
    return {"size": size, "expected_size": SIZE, "md5": got, "expected_md5": MD5,
            "matches": bool(size == SIZE and got == MD5)}


def check_listing(df):
    """Compare the file with its public listing. Stops at missing columns, because the other checks need them."""
    if list(df.columns) != core.COLUMNS:
        return [f"unexpected columns: {list(df.columns)}"]
    rules = {
        f"there are {ROWS:,} rows": len(df) == ROWS,
        "no values are missing": not df.isna().any().any(),
        "Class is only 0 or 1": set(df.Class.unique()) <= {0, 1},
        f"there are {FRAUDS} frauds": int(df.Class.sum()) == FRAUDS,
        "no amount is negative": bool((df.Amount >= 0).all()),
        "times are in order": bool(df.Time.is_monotonic_increasing),
        "all times are within two days": bool(df.Time.min() >= 0 and df.Time.max() < 2 * core.DAY),
    }
    return [f"not true: {name}" for name, ok in rules.items() if not ok]


def run_checks():
    """Return (report, first-day data, chosen options). Only the report is printed and saved."""
    failures = []
    examples = check_examples()
    failures += [f"example: {e['example']}" for e in examples if not e["matches"]]
    fast = check_fast_resampling()
    if fast["comparisons"] < 100 or fast["largest_difference"] > 1e-12:
        failures.append("the fast resampling method doesn't match the direct one")
    path = download(URL, raw_dir("ulb_fraud") / "creditcard.csv", timeout=600)
    file_check = check_download(path)
    rep = {"failures": failures, "examples": examples, "fast_resampling": fast, "download": file_check}
    if not file_check["matches"]:
        failures.append("the file's size or MD5 code is wrong, so it wasn't opened and the remaining checks didn't run")
        return rep, None, None

    df = pd.read_csv(path)
    problems = check_listing(df)
    rep["data_matches_listing"] = {"rows": len(df), "problems": problems}
    if problems:
        failures.append("the data doesn't match its listing, so the remaining checks didn't run: ask Akshay what to do")
        return rep, None, None
    before = len(df)
    df = core.remove_duplicates(df)
    when = core.period(df.Time)
    second_day_frauds = int(df.Class.to_numpy()[when == "second"].sum())
    rep["duplicate_rows_removed"] = before - len(df)
    rep["second_day_frauds"] = {"count": second_day_frauds, "needed": MIN_TEST_FRAUDS}
    if second_day_frauds < MIN_TEST_FRAUDS:
        failures.append("there aren't enough second-day frauds, so the second day can't be scored")
    first = df[when != "second"].reset_index(drop=True)
    del df, when  # from here on, the checks have only the first day

    changed = first.assign(Time=-1.0, Class=1 - first.Class)
    same = bool(core.build_inputs(first).equals(core.build_inputs(changed)))
    rep["inputs_dont_change_with_time_or_class"] = same
    if not same:
        failures.append("the inputs use Time or Class")

    part = core.period(first.Time)
    x, y = core.build_inputs(first), first.Class.to_numpy()
    early, late = part == "early", part == "late"
    rep["first_day"] = {name: {"transactions": int(rows.sum()), "frauds": int(y[rows].sum())}
                        for name, rows in (("first_16_hours", early), ("last_8_hours", late))}
    if not (y[early].sum() and y[late].sum()):
        failures.append("one part of the first day has no frauds, so the remaining checks didn't run")
        return rep, None, None

    shuffled = np.random.default_rng(core.SEED).permutation(y)
    model = core.make_lightgbm(core.LIGHTGBM_OPTIONS[0]).fit(x[early], shuffled[early])
    rep["shuffled_labels_auc"] = float(roc_auc_score(shuffled[late], core.fraud_scores(model, x[late])))
    if not 0.40 <= rep["shuffled_labels_auc"] <= 0.60:
        failures.append("the model found a pattern in shuffled labels, which could mean there's a mistake")

    chosen, tables = {}, {}
    for method in core.METHODS:
        chosen[method], tables[method] = core.choose_option(method, x[early], y[early], x[late], y[late])
    rep["first_day_results"] = {
        "B1_average_precision_last_8_hours": float(average_precision_score(y[late], first.Amount.to_numpy()[late])),
        "options": tables, "chosen": chosen,
        "B2+_chose_its_lowest_C": chosen["B2+"]["C"] == min(o["C"] for o in core.LOGISTIC_PLUS_OPTIONS),
        "note": "Last 8 hours of the first day only, so this isn't a test result. The chosen options' results are also "
                "slightly optimistic, because they were picked using these same scores."}
    return rep, first, chosen


checks, first, chosen = run_checks()
if CHECK:
    save_json(checks, OUT / "check_results.json")
print(json.dumps(checks, indent=1))
if checks["failures"]:
    sys.exit("CHECKS FAILED. Stopping:\n- " + "\n- ".join(checks["failures"]))
print("All checks passed.", flush=True)
if CHECK:
    sys.exit(0)

# ---------------- the scored run ----------------
df = core.remove_duplicates(pd.read_csv(raw_dir("ulb_fraud") / "creditcard.csv"))
second = df[core.period(df.Time) == "second"].reset_index(drop=True)
x_first, y_first = core.build_inputs(first), first.Class.to_numpy()
x_second, y = core.build_inputs(second), second.Class.to_numpy()
amount = second.Amount.to_numpy()
scores = {"B1": amount}
for method, (make, _) in core.METHODS.items():
    scores[method] = core.fraud_scores(make(chosen[method]).fit(x_first, y_first), x_second)
tie = core.tie_breaker(len(second))
main = {k: core.results(y, amount, s, tie) for k, s in scores.items()}
samples, n_blocks = core.bootstrap(y, core.hour_block(second.Time), scores, tie)
for k in scores:
    main[k]["fraud_caught_ci90"] = core.interval(samples[k])
best_simple = max(("B1", "B2"), key=lambda k: main[k]["fraud_caught"])
gap = main["candidate"]["fraud_caught"] - main[best_simple]["fraud_caught"]
gap_ci = core.interval(samples["candidate"] - samples[best_simple])
low = main["candidate"]["fraud_caught_ci90"][0]
tests = {
    "1_better_than_simpler_methods": {"best_simple_method": best_simple, "difference": float(gap), "ci90": gap_ci,
                                      "meets_bar": bool(gap >= 0.05 and gap_ci[0] > 0)},
    "2_good_enough": {"fraud_caught": main["candidate"]["fraud_caught"], "ci90": main["candidate"]["fraud_caught_ci90"],
                      "meets_bar": bool(main["candidate"]["fraud_caught"] >= 0.75 and low >= 0.70)}}
outcome = "passed" if all(t["meets_bar"] for t in tests.values()) else "failed"

# Added after the first-day results were seen (see PRD.md). This can't turn a fail into a pass.
gap_plus = main["candidate"]["fraud_caught"] - main["B2+"]["fraud_caught"]
gap_plus_ci = core.interval(samples["candidate"] - samples["B2+"])
extra_rule = {"candidate_minus_B2+": float(gap_plus), "ci90": gap_plus_ci,
              "meets_bar": bool(gap_plus >= 0.05 and gap_plus_ci[0] > 0),
              "B2+_chose_its_lowest_C": checks["first_day_results"]["B2+_chose_its_lowest_C"]}
recommend_pilot = bool(outcome == "passed" and extra_rule["meets_bar"])

repeat = core.repeated_inputs(second, first)
keep = ~repeat
no_repeats = {k: core.results(y[keep], amount[keep], s[keep], tie[keep])["fraud_caught"] for k, s in scores.items()}
res = {"outcome_of_tests_1_and_2": outcome, "tests": tests, "extra_pilot_rule_vs_B2+": extra_rule,
       "recommend_pilot": recommend_pilot, "options_chosen_on_first_day": chosen, "second_day_results": main,
       "hour_blocks": n_blocks, "resamples_without_fraud": int(np.isnan(samples["candidate"]).sum()),
       "without_repeated_inputs": {"transactions_removed": int(repeat.sum()), "frauds_removed": int(y[repeat].sum()),
                                   "fraud_caught": no_repeats}}
save_json(res, OUT / "metrics.json")
cache = REPO / "data" / "interim" / "18-fraud-review"  # scores for individual transactions stay out of Git
cache.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"y": y, **scores}).to_parquet(cache / "second_day_scores.parquet")

plt = style()
fig, ax = plt.subplots(figsize=(7, 3.6))
order = list(NAMES)
vals = np.array([main[k]["fraud_caught"] for k in order]) * 100
ci = np.array([main[k]["fraud_caught_ci90"] for k in order]) * 100
ax.barh([NAMES[k] for k in order], vals, color=[COLOURS[k] for k in order], height=0.55)
ax.hlines(range(len(order)), ci[:, 0], ci[:, 1], color=INK_2, lw=1.5)
for i, v in enumerate(vals):
    ax.text(max(v, ci[i, 1]) + 1, i, f"{v:.1f}%", va="center", fontsize=9, color=INK_2)
ax.axvline(75, color=INK_2, lw=1, ls="--")
ax.invert_yaxis()
ax.set_xlim(0, 105)
ax.set_xlabel("Second-day fraud cases caught (%), checking 0.25% of transactions\n"
              "Lines: 90% intervals. Dashed line: 75%, part of the candidate's pass mark")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "figures" / "fraud_caught.png")

fig, ax = plt.subplots(figsize=(6.6, 4))
limit = int(len(y) * 0.01)
share = np.arange(1, limit + 1) / len(y) * 100
for k in order:
    found = np.cumsum(y[core.ranking(scores[k], tie)])[:limit] / y.sum() * 100
    ax.plot(share, found, color=COLOURS[k], label=NAMES[k])
ax.axvline(0.25, color=INK_2, lw=1, ls="--", label="Planned number of checks (0.25%)")
ax.set_xlim(0, 1)
ax.set_ylim(0, 100)
ax.set_xlabel("Transactions checked (%)")
ax.set_ylabel("Second-day fraud cases caught (%)")
ax.legend(loc="center right", fontsize=8)
fig.savefig(OUT / "figures" / "caught_by_checks.png")
print(json.dumps(json.loads((OUT / "metrics.json").read_text(encoding="utf-8")), indent=1))
