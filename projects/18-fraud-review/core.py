"""Split, inputs, methods and measures, as fixed in PRD.md. This file doesn't read files or use the internet."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DAY, EARLY_END, HOUR = 86_400, 57_600, 3_600  # seconds
V = [f"V{i}" for i in range(1, 29)]
COLUMNS = ["Time", *V, "Amount", "Class"]
INPUTS = [*V, "log_amount"]  # the only columns the models see

LOGISTIC_OPTIONS = [{"C": c, "balanced": b} for c in (0.01, 0.1, 1.0, 10.0) for b in (False, True)]
# B2+ was added after the first-day results were seen. See "Tougher comparison" in PRD.md. No more values will be added.
LOGISTIC_PLUS_OPTIONS = [{"C": c, "balanced": b} for c in (0.0001, 0.0003, 0.001, 0.003) for b in (False, True)
                         ] + LOGISTIC_OPTIONS
LIGHTGBM_OPTIONS = [{"trees": t, "leaves": n, "min_rows_per_leaf": m}
                    for t in (200, 500) for n in (7, 31) for m in (20, 100)]


# ---------------- data ----------------
def remove_duplicates(df):
    """Remove rows where every column matches an earlier row, including Time and Class."""
    return df.drop_duplicates(subset=COLUMNS, keep="first").reset_index(drop=True)


def period(time):
    """'early' (first 16 hours), 'late' (next 8 hours) or 'second' (second day)."""
    time = np.asarray(time)
    return np.where(time >= DAY, "second", np.where(time >= EARLY_END, "late", "early"))


def hour_block(time):
    """Which hour of the second day a transaction is in, starting at 0."""
    return ((np.asarray(time) - DAY) // HOUR).astype(int)


def build_inputs(df):
    """V1 to V28 and log(1 + Amount). Each row is calculated on its own. Time and Class aren't used."""
    x = df[V].astype(float).copy()
    x["log_amount"] = np.log1p(df.Amount.to_numpy(dtype=float))
    return x[INPUTS]


def repeated_inputs(test, train):
    """True for test rows whose V1 to V28 and Amount all match a training row."""
    cols = [*V, "Amount"]
    joined = test[cols].merge(train[cols].drop_duplicates(), on=cols, how="left", indicator=True)
    assert len(joined) == len(test)
    return (joined["_merge"] == "both").to_numpy()


# ---------------- choosing transactions and measuring results ----------------
def n_checks(n):
    """0.25% of n transactions (1 in 400), rounded up. Whole-number maths avoids rounding mistakes."""
    return -(-int(n) // 400)


def tie_breaker(n):
    """One random order, used for every method."""
    return np.random.default_rng(SEED).permutation(n)


def ranking(score, tie):
    """Row positions from the highest score to the lowest. Ties use the shared random order."""
    return np.lexsort((np.asarray(tie), -np.asarray(score, dtype=float)))


def choose(score, tie, k):
    """True for the k transactions to check."""
    picked = np.zeros(len(score), dtype=bool)
    picked[ranking(score, tie)[:k]] = True
    return picked


def results(y, amount, score, tie):
    """Everything reported for one method on one set of transactions."""
    y, amount = np.asarray(y), np.asarray(amount, dtype=float)
    k = n_checks(len(y))
    picked = choose(score, tie, k)
    fraud_value = float(amount[y == 1].sum())
    return {"transactions": len(y), "checks": k, "frauds": int(y.sum()), "frauds_found": int(y[picked].sum()),
            "fraud_caught": float(y[picked].sum() / y.sum()), "precision": float(y[picked].mean()),
            "highest_possible_precision": float(min(1.0, y.sum() / k)),
            "fraud_value_caught": float(amount[picked & (y == 1)].sum() / fraud_value) if fraud_value else None,
            "average_precision": float(average_precision_score(y, score))}


def caught_in_resample(y_ranked, block_ranked, times_picked):
    """Fraud caught in one resample of whole blocks, with the top 0.25% chosen again.

    y_ranked and block_ranked are in ranking() order. times_picked says how often each block was picked. This gives
    the same answer as copying the picked blocks and choosing again, but is much faster. Copies of a transaction
    have the same score and tie-break, so they sit next to each other in the ranking.
    """
    copies = times_picked[block_ranked]
    frauds = int((copies * y_ranked).sum())
    if frauds == 0:
        return np.nan
    k = n_checks(int(copies.sum()))
    before = np.cumsum(copies) - copies
    checked = np.clip(k - before, 0, copies)
    return float((checked * y_ranked).sum() / frauds)


def bootstrap(y, block, scores, tie, reps=2000):
    """{method: fraud caught in each resample}. Every method uses the same resamples."""
    y, block = np.asarray(y), np.asarray(block)
    names, codes = np.unique(block, return_inverse=True)
    rng = np.random.default_rng(SEED)
    picks = [np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)) for _ in range(reps)]
    out = {}
    for name, score in scores.items():
        order = ranking(score, tie)
        y_ranked, block_ranked = y[order], codes[order]
        out[name] = np.array([caught_in_resample(y_ranked, block_ranked, p) for p in picks])
    return out, len(names)


def interval(values):
    """90% interval, leaving out any resample that had no frauds."""
    lo, hi = np.nanquantile(values, [0.05, 0.95])
    return [float(lo), float(hi)]


# ---------------- methods ----------------
def make_logistic(o):
    return make_pipeline(StandardScaler(), LogisticRegression(
        C=o["C"], class_weight="balanced" if o["balanced"] else None, max_iter=5000))


def make_lightgbm(o):
    return LGBMClassifier(
        n_estimators=o["trees"], num_leaves=o["leaves"], min_child_samples=o["min_rows_per_leaf"], learning_rate=0.05,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=1, verbose=-1)


METHODS = {"B2": (make_logistic, LOGISTIC_OPTIONS), "B2+": (make_logistic, LOGISTIC_PLUS_OPTIONS),
           "candidate": (make_lightgbm, LIGHTGBM_OPTIONS)}


def fraud_scores(model, x):
    return model.predict_proba(x)[:, 1]


def choose_option(method, x_early, y_early, x_late, y_late):
    """Train each option on the first 16 hours and compare average precision on the next 8. Ties go to the first."""
    make, options = METHODS[method]
    table = []
    for o in options:
        model = make(o).fit(x_early, y_early)
        ap = float(average_precision_score(y_late, fraud_scores(model, x_late)))
        table.append({**o, "average_precision_last_8_hours": ap})
    best = max(range(len(table)), key=lambda i: (table[i]["average_precision_last_8_hours"], -i))
    return options[best], table
