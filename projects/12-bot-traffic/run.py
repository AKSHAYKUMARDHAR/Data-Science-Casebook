"""Behavioural bot detection on a year of real Apache logs (secrepo.com), weakly supervised.

python -P projects/12-bot-traffic/run.py
"""
import gzip
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

from common.casebook import INK_2, SERIES, download, project_dir, raw_dir, results_dir, save_json, style

P = project_dir(__file__)
OUT = results_dir(P)
SEED = 42
D = raw_dir("weblogs")
DAYS = pd.date_range("2025-11-25", "2026-11-22", freq="D")
LINE = re.compile(r'^(\S+) \S+ \S+ \[([^\]]+)\] "(\S+)? ?(\S+)? ?[^"]*" (\d{3}) (\S+) "([^"]*)" "([^"]*)"')
BOT_UA = re.compile(r"bot|crawl|spider|slurp|curl|wget|python|go-http|java/|okhttp|scrapy|httpclient|libwww|"
                    r"headless|phantom|axios|node-fetch|aiohttp|httpx|zgrab|masscan|nmap|nikto|sqlmap|scan|"
                    r"gptbot|claude|ccbot|bytespider|ahrefs|semrush|mj12|dotbot|petal|facebookexternalhit|"
                    r"feedfetcher|monitor|uptime|check_http|postman|fasthttp|^-$|^$", re.I)
PROBE = re.compile(r"wp-login|wp-admin|wp-content|wp-includes|xmlrpc|\.env|\.git/|phpmyadmin|pma/|\.php|cgi-bin|"
                   r"/vendor/|boaform|hnap1|/actuator|/solr|/jenkins|/manager/html|/console|setup\.cgi|"
                   r"\.aws/|config\.json|/owa/|/autodiscover|/druid|/telescope|/server-status|\.\./|%2e%2e|/shell|"
                   r"/admin|/login\.action|/remote/|/sdk|/geoserver|/mgmt|/api/v1/pods", re.I)
ASSET = re.compile(r"\.(css|js|png|jpe?g|gif|svg|ico|woff2?|ttf|webp)(\?|$)", re.I)

rows, missing_days = [], []
for day in DAYS:
    f = D / f"access.log.{day:%Y-%m-%d}.gz"
    try:
        download(f"https://www.secrepo.com/self.logs/{f.name}", f)
    except Exception as e:  # noqa: BLE001
        missing_days.append(f"{day:%Y-%m-%d}")
        print("skip", f.name)
        continue
    with gzip.open(f, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = LINE.match(line)
            if m:
                rows.append(m.groups())
log = pd.DataFrame(rows, columns=["ip", "ts", "method", "path", "status", "bytes", "ref", "ua"])
log["ts"] = pd.to_datetime(log.ts, format="%d/%b/%Y:%H:%M:%S %z", errors="coerce", utc=True).dt.tz_localize(None)
log = log.dropna(subset=["ts"])
log["status"] = log.status.astype(int)
log["bytes"] = pd.to_numeric(log.bytes, errors="coerce").fillna(0)
log["path"] = log.path.fillna("")
log = log.sort_values(["ip", "ua", "ts"]).reset_index(drop=True)
new = (log.ip != log.ip.shift()) | (log.ua != log.ua.shift()) | ((log.ts - log.ts.shift()).dt.total_seconds() > 1800)
log["sid"] = new.cumsum()
log["is_asset"] = log.path.str.contains(ASSET)
log["is_probe"] = log.path.str.contains(PROBE)
log["is_page"] = ~log.is_asset & (log.method == "GET")
print(f"{len(log):,} requests, {log.sid.nunique():,} sessions", flush=True)



def session_features(frame):
    """One row per session. Same feature definitions whether given all requests or a subset."""
    f = frame.assign(
        _2=frame.status.between(200, 299), _3=frame.status.between(300, 399), _404=frame.status.eq(404),
        _4o=frame.status.between(400, 499) & ~frame.status.isin([404, 429]), _429=frame.status.eq(429),
        _5=frame.status.ge(500), _ref=~frame.ref.isin(["-", ""]), _head=frame.method.eq("HEAD"),
        _post=frame.method.eq("POST"), _rob=frame.path.str.startswith("/robots.txt"))
    f["dt"] = f.groupby("sid").ts.diff().dt.total_seconds()
    g = f.groupby("sid")
    out = g.agg(start=("ts", "min"), end=("ts", "max"), ua=("ua", "first"), n=("ts", "size"), dt_mean=("dt", "mean"),
                dt_std=("dt", "std"), dt_min=("dt", "min"), s2xx=("_2", "mean"), s3xx=("_3", "mean"),
                s404=("_404", "mean"), s4xx_other=("_4o", "mean"), s429=("_429", "mean"), s5xx=("_5", "mean"),
                npath=("path", "nunique"), ref_share=("_ref", "mean"), head_share=("_head", "mean"),
                post_share=("_post", "mean"), robots=("_rob", "max"), bytes_per_req=("bytes", "mean"),
                asset_share=("is_asset", "mean"), pages=("is_page", "sum"), probes=("is_probe", "sum"))
    out["robots"] = out.robots.astype(int)
    out["dur_s"] = (out.end - out.start).dt.total_seconds()
    out["path_div"] = out.npath / out.n
    out["hour"] = out.start.dt.hour
    out["rate_per_min"] = out.n / (out.dur_s / 60).clip(lower=1)
    return out


S = session_features(log)
declared = S.ua.str.contains(BOT_UA)
S["label"] = np.where(declared | (S.probes > 0), 1, np.where((S.asset_share > 0) & (S.pages > 0), 0, -1))
S["label_kind"] = np.where(declared, "declared bot", np.where(S.probes > 0, "scanner (browser UA)",
                           np.where(S.label == 0, "human-like", "unknown")))
FEATS = ["n", "dur_s", "dt_mean", "dt_std", "dt_min", "s2xx", "s3xx", "s404", "s4xx_other", "s429", "s5xx",
         "path_div", "ref_share", "head_share", "post_share", "robots", "bytes_per_req", "hour", "rate_per_min"]
CUT = pd.Timestamp("2026-08-01")
tr = S[(S.start < CUT) & (S.label >= 0)]
te = S[(S.start >= CUT) & (S.label >= 0)]
unk = S[(S.start >= CUT) & (S.label < 0)]
print(S.label_kind.value_counts().to_dict(), f"train {len(tr)} test {len(te)} unknown-test {len(unk)}", flush=True)

m = LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8,
                   subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
m.fit(tr[FEATS].fillna(-1), tr.label)
p_tr = m.predict_proba(tr[FEATS].fillna(-1))[:, 1]
thr = float(np.quantile(p_tr[tr.label.to_numpy() == 0], 0.99))
p_te = m.predict_proba(te[FEATS].fillna(-1))[:, 1]

# rate rule: flag if n >= X or rate >= Y, pick (X, Y) on training humans at <= 1% FPR maximising train bot recall
h_tr = tr[tr.label == 0]
best = None
for X in np.unique(np.quantile(h_tr.n, np.linspace(0.9, 1.0, 21))):
    for Y in np.unique(np.quantile(h_tr.rate_per_min, np.linspace(0.9, 1.0, 21))):
        flag = (tr.n >= X) | (tr.rate_per_min >= Y)
        fpr = flag[tr.label == 0].mean()
        rec = flag[tr.label == 1].mean()
        if fpr <= 0.01 and (best is None or rec > best[2]):
            best = (X, Y, rec)
X_, Y_, _ = best
rule_te = ((te.n >= X_) | (te.rate_per_min >= Y_)).to_numpy()
mod_te = p_te >= thr
y = te.label.to_numpy()
res = {"requests": len(log), "sessions": int(S.shape[0]), "label_counts": S.label_kind.value_counts().to_dict(),
       "train_sessions": len(tr), "test_sessions": len(te), "unknown_test_sessions": len(unk),
       "rule": {"min_requests": float(X_), "min_rate_per_min": float(Y_)},
       "test": {"auc_model": roc_auc_score(y, p_te),
                "model": {"bot_recall": float(mod_te[y == 1].mean()), "human_fpr": float(mod_te[y == 0].mean())},
                "rate_rule": {"bot_recall": float(rule_te[y == 1].mean()), "human_fpr": float(rule_te[y == 0].mean())}}}
rng = np.random.default_rng(SEED)
diffs = []
for _ in range(2000):
    ix = rng.integers(0, len(y), len(y))
    yy = y[ix]
    diffs.append(mod_te[ix][yy == 1].mean() - rule_te[ix][yy == 1].mean())
lo, hi = np.quantile(diffs, [0.05, 0.95])
gap = res["test"]["model"]["bot_recall"] - res["test"]["rate_rule"]["bot_recall"]
res["gate"] = {"recall_gap": gap, "ci90": [lo, hi], "human_fpr_ok": res["test"]["model"]["human_fpr"] <= 0.02,
               "passed": bool(gap >= 0.20 and lo > 0 and res["test"]["model"]["human_fpr"] <= 0.02)}
# by bot kind
te_k = te.assign(flag=mod_te, rule=rule_te)
res["test"]["recall_by_kind"] = te_k[te_k.label == 1].groupby("label_kind")[["flag", "rule"]].mean().round(3).to_dict(orient="index")
# disguised bots in the unknown pool + traffic share
p_unk = m.predict_proba(unk[FEATS].fillna(-1))[:, 1]
unk = unk.assign(flag=p_unk >= thr)
allt = S[S.start >= CUT].copy()
allt["flag"] = False
allt.loc[te.index, "flag"] = mod_te
allt.loc[unk.index, "flag"] = unk.flag
allt["bot"] = allt.label_kind.isin(["declared bot", "scanner (browser UA)"]) | allt.flag
req = log[log.ts >= CUT].groupby("sid").agg(nreq=("ts", "size"), nbytes=("bytes", "sum"))
allt = allt.join(req)
res["unknown_flagged_share"] = float(unk.flag.mean())
res["traffic_share_test_period"] = {
    "sessions_automated_or_flagged": float(allt.bot.mean()),
    "requests_automated_or_flagged": float(allt.loc[allt.bot, "nreq"].sum() / allt.nreq.sum()),
    "bytes_automated_or_flagged": float(allt.loc[allt.bot, "nbytes"].sum() / allt.nbytes.sum()),
    "requests_from_unknown_pool_flagged": float(allt.loc[allt.label_kind.eq("unknown") & allt.flag, "nreq"].sum() / allt.nreq.sum())}
imp = pd.Series(m.booster_.feature_importance("gain"), index=FEATS)
res["feature_gain_share"] = (imp / imp.sum()).sort_values(ascending=False).round(4).to_dict()
ua_fam = log[log.ts >= CUT].ua.str.extract(r"(GPTBot|ClaudeBot|Claude-User|CCBot|Bytespider|Googlebot|bingbot|AhrefsBot|"
                                           r"SemrushBot|PetalBot|Amazonbot|meta-externalagent|PerplexityBot|YandexBot|"
                                           r"DotBot|MJ12bot|curl|python-requests|Go-http-client|Wget)", flags=re.I)[0]
res["top_declared_agents_test_requests"] = ua_fam.str.lower().value_counts().head(12).to_dict()

# ---------- validity check (added after run 1 scored AUC 0.998; reported, not gated) ----------
# "Human-like" is DEFINED by loading assets, so n >= 2 always and referrers are common. Can simple proxies
# rebuild that definition?
diag = {"one_request_session_share": S.groupby("label_kind").n.apply(lambda x: float((x == 1).mean())).to_dict()}
auc1 = {}
for f in ["n", "ref_share", "bytes_per_req", "dt_min", "rate_per_min"]:
    v = roc_auc_score(y, te[f].fillna(-1))
    auc1[f] = float(max(v, 1 - v))
diag["single_feature_auc_test"] = auc1
triv = ~((te.n >= 2) & (te.ref_share > 0)).to_numpy()  # "bot unless 2+ requests with a referrer"
diag["one_line_rule_2plus_requests_with_referrer"] = {"bot_recall": float(triv[y == 1].mean()),
                                                       "human_fpr": float(triv[y == 0].mean())}
# Stricter (not fully non-circular) retest: features from NON-ASSET requests only, sessions with >= 3 of them in every class,
# threshold set out-of-sample on Jun-Jul 2026.
S2 = session_features(log[~log.is_asset])
S2 = S2[S2.n >= 3].join(S[["label", "label_kind"]])
VAL = pd.Timestamp("2026-06-01")
tr2 = S2[(S2.start < VAL) & (S2.label >= 0)]
va2 = S2[(S2.start >= VAL) & (S2.start < CUT) & (S2.label >= 0)]
te2 = S2[(S2.start >= CUT) & (S2.label >= 0)]
un2 = S2[(S2.start >= CUT) & (S2.label < 0)]
m2 = LGBMClassifier(**m.get_params()).fit(tr2[FEATS].fillna(-1), tr2.label)
pv = m2.predict_proba(va2[FEATS].fillna(-1))[:, 1]
thr2 = float(np.quantile(pv[va2.label.to_numpy() == 0], 0.99))
p2 = m2.predict_proba(te2[FEATS].fillna(-1))[:, 1]
y2 = te2.label.to_numpy()
f2 = p2 >= thr2
diag["stricter_retest"] = {
    "humans": {"train": int((tr2.label == 0).sum()), "valid": int((va2.label == 0).sum()), "test": int((y2 == 0).sum())},
    "bots": {"train": int((tr2.label == 1).sum()), "valid": int((va2.label == 1).sum()), "test": int((y2 == 1).sum())},
    "auc": float(roc_auc_score(y2, p2)), "bot_recall": float(f2[y2 == 1].mean()), "human_fpr": float(f2[y2 == 0].mean()),
    "recall_by_kind": te2.assign(flag=f2)[te2.label == 1].groupby("label_kind").flag.mean().round(3).to_dict(),
    "unknown_sessions": len(un2),
    "unknown_flagged_share": float((m2.predict_proba(un2[FEATS].fillna(-1))[:, 1] >= thr2).mean())}
res["validity_check"] = diag
res["test"]["human_sessions"] = int((y == 0).sum())
res["test"]["human_sessions_flagged"] = int(mod_te[y == 0].sum())
pt = log[(log.ts >= CUT) & log.is_probe]
res["probe_requests_test"] = {"requests": len(pt), "status_share": pt.status.value_counts(normalize=True).head(5).round(3).to_dict()}
dec_ids = S.index[(S.label_kind == "declared bot") & (S.start >= CUT)]
res["declared_empty_user_agent_request_share"] = float(log[log.sid.isin(dec_ids)].ua.isin(["-", ""]).mean())
res["missing_days"] = missing_days
# what the labels alone support: traffic from self-declared bots and exploit-path scanners
lab = S[S.start >= CUT].join(req)
res["labelled_traffic_share_test_period"] = {
    k: {"sessions": float((lab.label_kind == k).mean()), "requests": float(lab.loc[lab.label_kind == k, "nreq"].sum() / lab.nreq.sum()),
        "bytes": float(lab.loc[lab.label_kind == k, "nbytes"].sum() / lab.nbytes.sum())} for k in lab.label_kind.unique()}
save_json(res, OUT / "metrics.json")

plt = style()
# Run 1 charted model vs rule recall (99% vs 0.2%). That comparison is not meaningful (see validity_check), so the
# figure shows what the labels themselves support.
kinds = ["declared bot", "unknown", "scanner (browser UA)", "human-like"]
names = ["Declares automation", "Unknown (everything else)", "Exploit-path scanner", "Loads page + assets"]
share = res["labelled_traffic_share_test_period"]
fig, ax = plt.subplots(figsize=(7.4, 3.9))
yy_ = np.arange(len(kinds))
for j, (col, lab_) in enumerate([("requests", "Share of requests"), ("bytes", "Share of bytes")]):
    vals = [share[k][col] * 100 for k in kinds]
    ax.barh(yy_ + (j - 0.5) * 0.38, vals, 0.34, color=SERIES[j], label=lab_)
    for yv, v in zip(yy_ + (j - 0.5) * 0.38, vals):
        ax.text(v + 1, yv, f"{v:.1f}%", va="center", fontsize=9, color=INK_2)
ax.set_yticks(yy_, names)
ax.invert_yaxis()
ax.set_xlim(0, 75)
ax.set_xlabel("% of traffic, 1 Aug - 22 Nov 2026")
ax.set_title("What the labels alone show")
ax.legend(loc="lower right")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "figures" / "traffic_mix.png")
print({k: res[k] for k in ['requests', 'sessions', 'test', 'gate', 'unknown_flagged_share']})
import json
print(json.dumps({k: res[k] for k in ['validity_check', 'labelled_traffic_share_test_period', 'missing_days']}, indent=1))
print(list(res["feature_gain_share"].items())[:8])
