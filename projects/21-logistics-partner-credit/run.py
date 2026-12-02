"""Can loan records show which logistics businesses are likely to repay? See PRD.md.

python -P projects/21-logistics-partner-credit/run.py --check
    Reads the SBA's 7(a) FY2010-FY2019 CSV, which was downloaded through the browser into data/raw/sba_foia/. Nothing is
    downloaded here, and the borrower name and address columns are never read. Every check result is printed and saved
    to results/check_results.json, including failures. If every check passes, it chooses the settings using FY2010-FY2013
    loans only and saves results/plan.json. It doesn't score the FY2014-FY2015 loans or count their charge-offs.

python -P projects/21-logistics-partner-credit/run.py
    The scored run. Commit results/plan.json first. It repeats the checks, makes sure the plan is committed and unchanged
    and that the file matches it, then scores the FY2014-FY2015 loans once. To redraw the charts without scoring again,
    run charts.py.
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import charts
import checks
import core
from common.casebook import REPO, project_dir, raw_dir, results_dir, save_json

if sys.argv[1:] not in ([], ["--check"]):  # so that a typo can't start the scored run
    sys.exit(f"Not recognised: {sys.argv[1:]}. Use --check, or nothing for the scored run.")
CHECK = sys.argv[1:] == ["--check"]
OUT = results_dir(project_dir(__file__))
PLAN = OUT / "plan.json"
FOLDER = raw_dir("sba_foia")
results, failed = [], []


def report(name, passed, detail):
    results.append({"check": name, "passed": bool(passed), "detail": detail})
    if not passed:
        failed.append(name)
    print(f"{'PASS' if passed else 'FAIL'}  {name}\n      {json.dumps(detail, default=str)[:1500]}", flush=True)


def save_checks():
    save_json({"all_passed": not failed, "failed": failed, "results": results},
              OUT / ("check_results.json" if CHECK else "scored_run_checks.json"))


def stop_if_any_failed():
    if failed:
        save_checks()
        sys.exit(f"\nStopped, because these checks failed: {failed}. Nothing was scored. Ask Akshay what to do.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def plain(name):
    return name.replace("﻿", "").strip().lower()


# ---------------- checks that don't need the file ----------------
found = checks.examples()
wrong = [e["example"] for e in found if not e["matches"]]
report("1. Examples worked out by hand", not wrong, {"correct": len(found) - len(wrong), "of": len(found), "failed": wrong})
report("5. Made-up data", (made := checks.made_up())["passed"], made)
stop_if_any_failed()

# ---------------- the file ----------------
files = sorted(FOLDER.glob("*.csv"))
report("2. Exactly one CSV file in data/raw/sba_foia", len(files) == 1, {"files": [f.name for f in files]})
stop_if_any_failed()
path = files[0]
file_info = {"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path)}
header = list(pd.read_csv(path, nrows=0, encoding="utf-8", encoding_errors="replace").columns)
by_plain = {plain(c): c for c in header}
wanted = {plain(c): c for c in core.DICTIONARY_7A}
report("2. The file's columns match the dictionary's 7(a) fields (ignoring case and spaces)", set(by_plain) == set(wanted),
       {**file_info, "columns": len(header), "missing": sorted(wanted[c] for c in set(wanted) - set(by_plain)),
        "extra": sorted(by_plain[c] for c in set(by_plain) - set(wanted))})
stop_if_any_failed()

names = {by_plain[plain(c)]: c for c in core.NEEDED}
loans = pd.read_csv(path, usecols=list(names), dtype=str, encoding="utf-8", encoding_errors="replace",
                    keep_default_na=False, na_values=[""]).rename(columns=names)
as_of = sorted(loans.AsOfDate.dropna().unique().tolist())
fy = pd.to_numeric(loans.ApprovalFY, errors="coerce")
by_year = {int(y): int(n) for y, n in fy.value_counts().sort_index().items() if not np.isnan(y)}
report("2. One AsOfDate, and approval years cover FY2010-FY2019", len(as_of) == 1 and set(range(2010, 2020)) <= set(by_year),
       {"as_of": as_of[:5], "loans_by_year": by_year, "programs": loans.Program.value_counts(dropna=False).to_dict()})
stop_if_any_failed()

keep = core.in_population(loans.ApprovalFY, loans.NaicsCode, loans.LoanStatus)
pop = loans[keep].reset_index(drop=True)
del loans
part = core.part_of(pop.ApprovalFY)
approval = core.parse_dates(pop.ApprovalDate)
charge_off = core.parse_dates(pop.ChargeOffDate)
status = core.status_text(pop.LoanStatus)
known = part != "test"  # the test loans' outcomes aren't looked at until the scored run
report("2. Loans in each part", True, {
    name: int((part == name).sum()) for name in core.PARTS} | {
    "loans_in_population_by_year": {int(k): int(v) for k, v in pd.to_numeric(pop.ApprovalFY).value_counts().sort_index().items()},
    "statuses_in_train_and_choose": status[known].value_counts().to_dict()})

y = np.zeros(len(pop), dtype=int)
y[known] = core.charged_off_in_window(approval[known], charge_off[known])
has_date = charge_off.notna().to_numpy() & known
unreadable = int((pop.ChargeOffDate.notna().to_numpy() & charge_off.isna().to_numpy() & known).sum())
before = int((has_date & (charge_off < approval).to_numpy()).sum())
chgoff_share = float((status[has_date] == "CHGOFF").mean()) if has_date.any() else 0.0
counts = {name: {"loans": int((part == name).sum()), "charged_off_in_48_months": int(y[part == name].sum())}
          for name in ("train", "choose")}
report("3. The outcome makes sense in FY2010-FY2013 loans",
       approval.notna().all() and unreadable == 0 and before == 0 and chgoff_share >= 0.99
       and counts["train"]["charged_off_in_48_months"] >= core.MIN_TRAIN_BAD
       and counts["choose"]["charged_off_in_48_months"] >= core.MIN_CHOOSE_BAD,
       {"unreadable_approval_dates": int(approval.isna().sum()), "unreadable_charge_off_dates": unreadable,
        "charge_offs_before_approval": before, "share_with_a_charge_off_date_marked_CHGOFF": round(chgoff_share, 4),
        **counts, "needed": {"train": core.MIN_TRAIN_BAD, "choose": core.MIN_CHOOSE_BAD}})
stop_if_any_failed()

x_all = core.build_inputs(pop)
train, choose, fit, test = (part == "train"), (part == "choose"), known, (part == "test")
shares = core.missing_shares(x_all[train])
inputs = core.kept_inputs(shares)
score_inputs = [c for c in core.SCORECARD if c in inputs]
report("2. Inputs and how often each is missing in training loans",
       "interest_rate" in inputs and len(score_inputs) >= 3,
       {"missing_share": {k: round(v, 4) for k, v in shares.items()}, "dropped": [c for c in shares if c not in inputs],
        "franchise_share_in_training": round(float((x_all.franchise[train] == "Y").mean()), 4)})
stop_if_any_failed()
x = x_all[inputs]
categories = {c: sorted(x.loc[fit, c].unique()) for c in inputs if c in core.CATEGORICAL}

single = {}
years = pd.to_numeric(pop.ApprovalFY).to_numpy()
for c in inputs:
    scores = np.zeros(len(pop))
    for year in core.PARTS["train"]:
        learn, held = train & (years != year), train & (years == year)
        model = core.make_lightgbm(100).fit(core.lightgbm_frame(x.loc[learn, [c]], categories), y[learn])
        scores[held] = model.predict_proba(core.lightgbm_frame(x.loc[held, [c]], categories))[:, 1]
    single[c] = round(core.auc(y[train], scores[train]), 4)
report("4. No single input gives the outcome away (training loans, each year held out in turn)",
       max(single.values()) <= core.MAX_SINGLE_AUC, {"auc_by_input": single, "limit": core.MAX_SINGLE_AUC})
stop_if_any_failed()

# ---------------- choosing settings, on FY2013 ----------------
rate_fill = float(x.interest_rate[train].median())
b1_choose = core.auc(y[choose], core.interest_rate_scores(x.interest_rate[choose], rate_fill))
c_table = []
for C in core.C_OPTIONS:
    scorecard = core.make_scorecard(C, score_inputs).fit(x.loc[train, score_inputs], y[train])
    c_table.append((C, core.auc(y[choose], scorecard.predict_proba(x.loc[choose, score_inputs])[:, 1])))
tree_table = []
for trees in core.TREE_OPTIONS:
    model = core.make_lightgbm(trees).fit(core.lightgbm_frame(x[train], categories), y[train])
    tree_table.append((trees, core.auc(y[choose], model.predict_proba(core.lightgbm_frame(x[choose], categories))[:, 1])))
C, trees = core.choose_option(c_table), core.choose_option(tree_table)
model_choose_auc = dict(tree_table)[trees]
report("4. The model's FY2013 AUC isn't suspiciously high", model_choose_auc <= core.MAX_CHOOSE_AUC,
       {"auc": round(model_choose_auc, 4), "limit": core.MAX_CHOOSE_AUC})
report("Choosing settings: both best settings are inside their ranges",
       core.inside_range(C, core.C_OPTIONS) and core.inside_range(trees, core.TREE_OPTIONS),
       {"B1_interest_rate_auc": round(b1_choose, 4), "B2_auc_by_C": {str(c): round(a, 4) for c, a in c_table},
        "model_auc_by_trees": {str(t): round(a, 4) for t, a in tree_table}, "chosen": {"C": C, "trees": trees}})
stop_if_any_failed()

choices = {"C": C, "trees": trees, "inputs": inputs, "scorecard_inputs": score_inputs, "file": file_info,
           "as_of": as_of[0], "loans": {name: int((part == name).sum()) for name in core.PARTS},
           "choose_results": {"B1": b1_choose, "B2": dict((str(c), a) for c, a in c_table),
                              "model": dict((str(t), a) for t, a in tree_table)}}
if CHECK:
    save_checks()
    save_json(choices, PLAN)
    print(f"\nEvery check passed. Saved {PLAN.name} (SHA-256 {sha256(PLAN)}). No test loan was scored, and their "
          "charge-offs weren't counted. Commit the plan before the scored run.")
    sys.exit(0)


# ---------------- scored run ----------------
def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)


if not PLAN.exists():
    sys.exit("There's no plan. Run --check first.")
plan = json.loads(PLAN.read_text(encoding="utf-8"))
committed = git("ls-files", "--error-unmatch", str(PLAN)).returncode == 0
changes = git("status", "--porcelain", "--", str(PLAN))
report("6. The plan is committed and unchanged", committed and changes.returncode == 0 and not changes.stdout.strip(),
       {"committed": committed, "sha256": sha256(PLAN)})
same = {k: plan[k] == choices[k] for k in ("C", "trees", "inputs", "scorecard_inputs", "file", "as_of", "loans")}
report("6. The file and the choices match the plan", all(same.values()), same)
stop_if_any_failed()
save_checks()

y_test_all = core.charged_off_in_window(approval[test], charge_off[test])
y[test] = y_test_all
y_test = y[test]
n_test, bad_test = int(test.sum()), int(y_test.sum())
print(f"\nEvery check passed. Scoring FY2014-FY2015 loans for the first time: {n_test} loans.", flush=True)
if not core.enough_to_test(n_test, bad_test):
    save_json({"result": "not enough to test", "test_loans": n_test, "charged_off_in_48_months": bad_test}, OUT / "metrics.json")
    sys.exit("Not enough to test. No test passes.")

fill = float(x.interest_rate[fit].median())
scorecard = core.make_scorecard(C, score_inputs).fit(x.loc[fit, score_inputs], y[fit])
model = core.make_lightgbm(trees).fit(core.lightgbm_frame(x[fit], categories), y[fit])
scores = {"B1": core.interest_rate_scores(x.interest_rate[test], fill),
          "B2": scorecard.predict_proba(x.loc[test, score_inputs])[:, 1],
          "model": model.predict_proba(core.lightgbm_frame(x[test], categories))[:, 1]}
aucs = {m: core.auc(y_test, s) for m, s in scores.items()}
caught = {m: core.caught_share(y_test, s) for m, s in scores.items()}
better_auc = "B1" if aucs["B1"] >= aucs["B2"] - core.EPS else "B2"
better_caught = "B1" if caught["B1"] >= caught["B2"] - core.EPS else "B2"
both = lambda rows: 0 < y_test[rows].sum() < len(rows)
gain_auc = aucs["model"] - aucs[better_auc]
ci_auc, redrawn_auc = core.interval(lambda r: core.auc(y_test[r], scores["model"][r]) - core.auc(y_test[r], scores[better_auc][r]),
                                    n_test, valid=both)
gain_caught = caught["model"] - caught[better_caught]
ci_caught, redrawn_caught = core.interval(
    lambda r: core.caught_share(y_test[r], scores["model"][r]) - core.caught_share(y_test[r], scores[better_caught][r]),
    n_test, valid=both)
ratio = float(scores["model"].sum() / bad_test)
tests = {
    "test_1": {"better_simple_method": better_auc, "gain": gain_auc, "ci90": ci_auc, "passed": core.test_1(gain_auc, ci_auc[0])},
    "test_2": {"better_simple_method": better_caught, "gain": gain_caught, "ci90": ci_caught,
               "passed": core.test_2(gain_caught, ci_caught[0])},
    "test_3": {"predicted": float(scores["model"].sum()), "actual": bad_test, "ratio": ratio, "passed": core.test_3(ratio)}}

dollars = pd.to_numeric(pop.GrossChargeOffAmount, errors="coerce").fillna(0).to_numpy()[test]
subsector = core.naics_text(pop.NaicsCode).str[:3].to_numpy()
rates = lambda rows, key: {str(k): {"loans": int(len(g)), "charge_off_rate": float(g.mean())}
                           for k, g in pd.Series(y[rows]).groupby(key[rows])}
importance = pd.Series(model.booster_.feature_importance("gain"), index=inputs)
metrics = {
    "tests": tests,
    "methods": {m: {"auc": aucs[m], "average_precision": float(average_precision_score(y_test, s)),
                    "caught": {f"{int(share * 100)}%": core.caught_share(y_test, s, share) for share in (0.1, 0.2, 0.3)},
                    "dollars_caught": {f"{int(share * 100)}%": core.dollars_caught(y_test, s, dollars, share)
                                       for share in (0.1, 0.2, 0.3)}} for m, s in scores.items()},
    "counts": {"test_loans": n_test, "test_charged_off_in_48_months": bad_test,
               "train_and_choose_loans": int(fit.sum()), "train_and_choose_charged_off": int(y[fit].sum())},
    "charge_off_rate_by_year": rates(np.ones(len(pop), dtype=bool), years),
    "charge_off_rate_by_subsector": {"FY2010-FY2013": rates(fit, subsector), "FY2014-FY2015": rates(test, subsector)},
    "model_by_tenth": core.by_tenth(y_test, scores["model"]),
    "importance_share": (importance / importance.sum()).sort_values(ascending=False).round(4).to_dict(),
    "charge_offs_before_approval_in_test": int((test & charge_off.notna().to_numpy() & (charge_off < approval).to_numpy()).sum()),
    "settings": {"C": C, "trees": trees, "inputs": inputs, "scorecard_inputs": score_inputs},
    "resamples_drawn_again": {"test_1": redrawn_auc, "test_2": redrawn_caught},
}
save_json(metrics, OUT / "metrics.json")
print("\n" + json.dumps(tests, indent=2))
charts.draw(OUT)
print("\nSaved metrics.json and the charts.")
