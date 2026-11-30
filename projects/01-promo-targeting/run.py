"""Promo targeting on the Hillstrom e-mail test: A/B readout, uplift policy, held-out gate.

Run from the repo root:  python -P projects/01-promo-targeting/run.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats

from common.casebook import (INK_2, SERIES, bootstrap_ci, download, project_dir, raw_dir,
                             results_dir, save_json, style)

URL = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
P = project_dir(__file__)
OUT = results_dir(P)
ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
COST = 0.10
SEED = 42

df = pd.read_csv(download(URL, raw_dir("hillstrom") / "hillstrom.csv"))
df["arm"] = df["segment"].map({a: i for i, a in enumerate(ARMS)})
X = pd.get_dummies(df[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]],
                   columns=["zip_code", "channel"], dtype=float)
T = df["arm"].to_numpy()
Y = df["spend"].to_numpy()
n = len(df)

# ---------- 1. readout ----------
counts = np.bincount(T, minlength=3)
srm_p = stats.chisquare(counts).pvalue
readout = {}
for metric in ["visit", "conversion", "spend"]:
    y = df[metric].to_numpy(dtype=float)
    c = y[T == 0]
    readout[metric] = {"control_mean": c.mean()}
    for k in (1, 2):
        t = y[T == k]
        diff = t.mean() - c.mean()
        se = np.sqrt(t.var(ddof=1) / len(t) + c.var(ddof=1) / len(c))
        readout[metric][ARMS[k]] = {
            "mean": t.mean(), "diff": diff, "ci95": [diff - 1.96 * se, diff + 1.96 * se],
            "rel": diff / c.mean(), "p": 2 * stats.norm.sf(abs(diff / se)),
        }

# ---------- 2. split + T-learner ----------
rng = np.random.default_rng(SEED)
test = np.zeros(n, bool)
for k in range(3):  # stratified 50/50 by arm
    idx = np.flatnonzero(T == k)
    test[rng.choice(idx, len(idx) // 2, replace=False)] = True
tr, te = ~test, test

models = []
for k in range(3):
    m = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                      random_state=SEED, verbose=-1)
    m.fit(X[tr & (T == k)], Y[tr & (T == k)])
    models.append(m)
mu = np.column_stack([m.predict(X) for m in models])  # predicted spend under each arm


def choose(mu_rows, cost):
    net = mu_rows - np.array([0, cost, cost])
    return net.argmax(1)


def policy_value(pi, idx, cost):
    """IPW estimate of mean spend minus send cost under policy pi, on rows idx (propensity 1/3)."""
    hit = (T[idx] == pi[idx])
    return np.mean(hit * Y[idx] * 3.0) - cost * np.mean(pi[idx] != 0)


te_idx = np.flatnonzero(te)
results = {}
for cost in (0.0, COST, 0.25):
    pis = {
        "Nobody": np.zeros(n, int),
        "Everyone: men's e-mail": np.ones(n, int),
        "Everyone: women's e-mail": np.full(n, 2),
        "Targeted (uplift model)": choose(mu, cost),
    }
    base = policy_value(pis["Nobody"], te_idx, cost)
    vals = {k: policy_value(v, te_idx, cost) - base for k, v in pis.items()}
    blankets = {k: v for k, v in vals.items() if k.startswith("Everyone")}
    best_blanket = max(blankets, key=blankets.get)
    tgt, bb = pis["Targeted (uplift model)"], pis[best_blanket]

    def diff_stat(ix, tgt=tgt, bb=bb, cost=cost):
        rows = te_idx[ix]
        return policy_value(tgt, rows, cost) - policy_value(bb, rows, cost)

    lo, hi = bootstrap_ci(diff_stat, len(te_idx), reps=2000)
    results[f"cost_{cost:.2f}"] = {
        "incremental_value_per_customer": vals,
        "best_blanket": best_blanket,
        "targeted_minus_best_blanket": vals["Targeted (uplift model)"] - vals[best_blanket],
        "ci90": [lo, hi],
        "targeted_share_by_arm": {ARMS[k]: float(np.mean(tgt[te_idx] == k)) for k in range(3)},
        "gate_passed": bool(lo > 0),
    }

# ---------- 3. uplift ranking curve (held-out) ----------
best_email = np.where(mu[:, 1] >= mu[:, 2], 1, 2)
score = np.maximum(mu[:, 1], mu[:, 2]) - mu[:, 0]
order = te_idx[np.argsort(-score[te_idx])]
fracs = np.linspace(0.05, 1.0, 20)
curve = []
for f in fracs:
    k = int(round(f * len(order)))
    pi = np.zeros(n, int)
    pi[order[:k]] = best_email[order[:k]]
    curve.append((policy_value(pi, te_idx, 0.0) - policy_value(np.zeros(n, int), te_idx, 0.0)))
rand_curve = [f * results["cost_0.00"]["incremental_value_per_customer"]["Everyone: men's e-mail"] for f in fracs]

# ---------- 4. who responds (held-out, descriptive) ----------
seg_rows = []
for col in ["channel", "zip_code", "newbie", "history_segment"]:
    for v, g in df[te].groupby(col):
        c = g.loc[g.arm == 0, "spend"].mean()
        seg_rows.append({"feature": col, "value": str(v), "n": len(g),
                         "mens_lift": g.loc[g.arm == 1, "spend"].mean() - c,
                         "womens_lift": g.loc[g.arm == 2, "spend"].mean() - c})
seg = pd.DataFrame(seg_rows)
seg.to_csv(OUT / "segment_lifts_heldout.csv", index=False)

# ---------- figures ----------
plt = style()
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, metric, scale, unit in zip(axes, ["visit", "conversion", "spend"], [100, 100, 1], ["pts", "pts", "$"]):
    for j, k in enumerate((1, 2)):
        r = readout[metric][ARMS[k]]
        lo, hi = (np.array(r["ci95"]) * scale)
        ax.errorbar(j, r["diff"] * scale, yerr=[[r["diff"] * scale - lo], [hi - r["diff"] * scale]],
                    fmt="o", ms=8, color=SERIES[j], capsize=4, lw=2)
        ax.annotate(f'{r["diff"] * scale:+.2f}', (j, r["diff"] * scale), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK_2)
    ax.axhline(0, color=INK_2, lw=0.8)
    ax.set_xticks([0, 1], ["Men's e-mail", "Women's e-mail"])
    ax.set_xlim(-0.5, 1.7)
    ax.set_title(f"{metric.capitalize()} vs no e-mail ({unit})")
fig.suptitle("Both e-mails lift visits and spend; the men's e-mail lifts more (95% CI)", x=0.01, ha="left",
             fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "figures" / "readout.png")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(fracs * 100, curve, color=SERIES[0], marker="o", ms=4, label="Targeted by uplift model")
ax.plot(fracs * 100, rand_curve, color=INK_2, ls="--", lw=1.5, label="Random order (men's e-mail)")
ax.set_xlabel("% of held-out customers e-mailed (highest predicted uplift first)")
ax.set_ylabel("Incremental spend per customer ($)")
ax.set_title("Held-out uplift curve, before send cost")
ax.legend(loc="lower right")
fig.savefig(OUT / "figures" / "uplift_curve.png")

summary = {
    "n": n, "arm_counts": dict(zip(ARMS, counts.tolist())), "srm_p": srm_p,
    "readout": readout, "policy": results, "cost_assumption": COST,
    "uplift_curve": {"pct_emailed": (fracs * 100).tolist(), "incremental_spend": curve},
}
save_json(summary, OUT / "metrics.json")

print(f"SRM p={srm_p:.3f} counts={counts}")
for m in readout:
    print(m, {a: (round(readout[m][a]['diff'], 4), round(readout[m][a]['p'], 4)) for a in ARMS[1:]})
for c, r in results.items():
    print(c, {k: round(v, 4) for k, v in r["incremental_value_per_customer"].items()},
          "best", r["best_blanket"], "diff", round(r["targeted_minus_best_blanket"], 4),
          "ci90", [round(x, 4) for x in r["ci90"]], "gate", r["gate_passed"], r["targeted_share_by_arm"])
print(seg.round(3).to_string())
