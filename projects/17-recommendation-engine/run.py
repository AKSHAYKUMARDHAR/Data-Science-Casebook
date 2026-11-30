"""Top-10 recommendations on MovieLens 1M with a global time split: popularity vs item-kNN vs EASE.

python -P projects/17-recommendation-engine/run.py
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common.casebook import INK_2, SERIES, download, project_dir, raw_dir, results_dir, save_json, style

URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
P = project_dir(__file__)
OUT = results_dir(P)
SEED = 42
K = 10
D = raw_dir("movielens")
if not (D / "ml-1m" / "ratings.dat").exists():
    with zipfile.ZipFile(download(URL, D / "ml-1m.zip")) as z:
        z.extractall(D)
r = pd.read_csv(D / "ml-1m" / "ratings.dat", sep="::", engine="python", names=["u", "i", "r", "t"])
movies = pd.read_csv(D / "ml-1m" / "movies.dat", sep="::", engine="python", names=["i", "title", "genres"], encoding="latin-1")
T_TEST = r.t.quantile(0.8)
T_VAL = r[r.t < T_TEST].t.quantile(0.9)
uids = {u: k for k, u in enumerate(sorted(r.u.unique()))}
iids = {i: k for k, i in enumerate(sorted(r.i.unique()))}
r["uu"], r["ii"] = r.u.map(uids), r.i.map(iids)
NU, NI = len(uids), len(iids)


def matrix(frame):
    return sp.csr_matrix((np.ones(len(frame)), (frame.uu, frame.ii)), shape=(NU, NI))


def setup(t_cut, t_end):
    train = r[r.t < t_cut]
    test = r[(r.t >= t_cut) & (r.t < t_end)]
    n_train = train.groupby("uu").size()
    pos = test[test.r >= 4]
    users = np.array(sorted(set(pos.uu) & set(n_train[n_train >= 5].index)))
    truth = pos[pos.uu.isin(users)].groupby("uu").ii.apply(set)
    return train, users, truth


def pop_scores(train, t_cut, users):
    recent = train[train.t >= t_cut - 90 * 86400]
    s = np.bincount(recent.ii, minlength=NI).astype(float) + 1e-6 * np.bincount(train.ii, minlength=NI)
    return np.tile(s, (len(users), 1))


def knn_scores(X, users, topk=100):
    Xc = X.tocsc()
    norms = np.sqrt(np.asarray(Xc.multiply(Xc).sum(0))).ravel() + 1e-9
    S = (X.T @ X).toarray() / np.outer(norms, norms)
    np.fill_diagonal(S, 0)
    if topk:
        idx = np.argpartition(-S, topk, axis=1)[:, topk:]
        np.put_along_axis(S, idx, 0, axis=1)
    return X[users] @ S.T


def ease_scores(X, users, lam):
    G = (X.T @ X).toarray().astype(np.float64)
    G[np.diag_indices(NI)] += lam
    Pm = np.linalg.inv(G)
    B = -Pm / np.diag(Pm)
    np.fill_diagonal(B, 0)
    return X[users] @ B


def metrics(scores, X, users, truth):
    scores = np.asarray(scores, dtype=float)
    seen = X[users].toarray() > 0
    scores[seen] = -np.inf
    top = np.argpartition(-scores, K, axis=1)[:, :K]
    order = np.take_along_axis(scores, top, 1).argsort(1)[:, ::-1]
    top = np.take_along_axis(top, order, 1)
    disc = 1 / np.log2(np.arange(2, K + 2))
    nd, rc = [], []
    for row, u in zip(top, users):
        t = truth[u]
        hits = np.array([i in t for i in row], dtype=float)
        nd.append((hits * disc).sum() / disc[:min(len(t), K)].sum())
        rc.append(hits.sum() / min(len(t), K))
    return np.array(nd), np.array(rc), top


# ---- validation: pick candidate + hyper-parameters ----
vtrain, vusers, vtruth = setup(T_VAL, T_TEST)
Xv = matrix(vtrain)
val = {"popularity": metrics(pop_scores(vtrain, T_VAL, vusers), Xv, vusers, vtruth)[0].mean()}
for k in (50, 200):
    val[f"itemknn_k{k}"] = metrics(knn_scores(Xv, vusers, k), Xv, vusers, vtruth)[0].mean()
for lam in (200, 500, 1500):
    val[f"ease_l{lam}"] = metrics(ease_scores(Xv, vusers, lam), Xv, vusers, vtruth)[0].mean()
best = max([k for k in val if k != "popularity"], key=val.get)
print("validation NDCG@10:", {k: round(v, 4) for k, v in val.items()}, "->", best, flush=True)

# ---- test ----
train, users, truth = setup(T_TEST, np.inf)
X = matrix(train)
cands = {"popularity": pop_scores(train, T_TEST, users)}
kk = [k for k in val if k.startswith("itemknn")]
cands["itemknn"] = knn_scores(X, users, int(max(kk, key=val.get).split("k")[-1]))
cands["ease"] = ease_scores(X, users, int(max([k for k in val if k.startswith("ease")], key=val.get).split("l")[-1]))
chosen = "ease" if best.startswith("ease") else "itemknn"
res = {"ratings": len(r), "users": NU, "movies": NI, "test_users": len(users),
       "split_dates": {"validation_from": str(pd.to_datetime(T_VAL, unit="s").date()),
                       "test_from": str(pd.to_datetime(T_TEST, unit="s").date())},
       "validation_ndcg@10": val, "chosen": chosen, "test": {}}
per_user = {}
tops = {}
for name, s in cands.items():
    nd, rc, top = metrics(s, X, users, truth)
    per_user[name] = nd
    tops[name] = top
    res["test"][name] = {"ndcg@10": nd.mean(), "recall@10": rc.mean(),
                         "catalogue_coverage": len(np.unique(top)) / NI}
n_train = train.groupby("uu").size().reindex(users).to_numpy()
cold = n_train < 50
for name in cands:
    res["test"][name]["ndcg@10_users_lt50_ratings"] = per_user[name][cold].mean()
    res["test"][name]["ndcg@10_users_ge50_ratings"] = per_user[name][~cold].mean()
rng = np.random.default_rng(SEED)
d = per_user[chosen] - per_user["popularity"]
base = per_user["popularity"].mean()
boots = [d[ix].mean() / per_user["popularity"][ix].mean() for ix in (rng.integers(0, len(d), len(d)) for _ in range(2000))]
lo, hi = np.quantile(boots, [0.05, 0.95])
lift = res["test"][chosen]["ndcg@10"] / base - 1
res["gate"] = {"relative_lift": lift, "ci90": [lo, hi], "passed": bool(lift >= 0.20 and lo > 0)}
res["share_cold_users"] = float(cold.mean())
save_json(res, OUT / "metrics.json")

plt = style()
fig, ax = plt.subplots(figsize=(6.8, 3.8))
names = ["popularity", "itemknn", "ease"]
lab = {"popularity": "Popular now", "itemknn": "Item-kNN", "ease": "EASE"}
x = np.arange(2)
for j, n in enumerate(names):
    v = [res["test"][n]["ndcg@10_users_lt50_ratings"], res["test"][n]["ndcg@10_users_ge50_ratings"]]
    ax.bar(x + (j - 1) * 0.26, v, 0.24, color=SERIES[j], label=lab[n])
ax.set_xticks(x, [f"< 50 past ratings ({cold.mean():.0%} of users)", "≥ 50 past ratings"])
ax.set_ylabel("NDCG@10 (test period)")
ax.set_title("Test NDCG@10 by how much history a user has")
ax.legend()
ax.grid(axis="x", visible=False)
fig.savefig(OUT / "figures" / "ndcg_by_history.png")
print({k: v for k, v in res.items() if k not in ("validation_ndcg@10",)})
