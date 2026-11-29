"""Can we trust scores from public scam-message datasets? See PRD.md. This checks the data. It isn't a scam detector.

python -P projects/22-scam-benchmark-audit/run.py --check
    Downloads two ZIP files (about 0.4 MB in total) if they aren't already here. Runs every check, prints all the
    results (including failures) and saves them to results/check_results.json. It doesn't answer any of the
    three questions on the real data, or show how many messages are copies.

python -P projects/22-scam-benchmark-audit/run.py
    Repeats those checks first and stops if any fail. Then it runs the full analysis.

The ZIP files are read in memory. Nothing in them is run or saved as separate files. No messages, words or
examples from the datasets are printed, or saved in results/.
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import core
from common.casebook import INK_2, REPO, SERIES, download, project_dir, raw_dir, results_dir, save_json, style

CHECK = "--check" in sys.argv
OUT = results_dir(project_dir(__file__))
D = raw_dir("sms_audit")
LIMIT = 20_000_000  # bytes, for each file once it's uncompressed
MENDELEY = {"url": "https://data.mendeley.com/public-files/datasets/f45bkkt8pr/files/edb361de-918d-469f-9106-e84823830665/file_downloaded",
            "size": 244_698, "sha256": "9bbf3188fdad81495d8e82825648b9b63b53fc86841a3d26c02629990b233cc3",
            "labels": {"ham": 4844, "spam": 489, "smishing": 638}}
UCI = {"url": "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip", "size_seen_earlier": 203_415,
       "labels": {"ham": 4827, "spam": 747}}


# ---------------- reading the files ----------------
def read_one_file(path, is_wanted):
    """Read the one matching file from a ZIP into memory, without extracting it to disk."""
    with zipfile.ZipFile(path) as z:
        found = [i for i in z.infolist() if not i.is_dir() and not i.filename.startswith("__MACOSX") and is_wanted(i.filename)]
        if len(found) != 1:
            raise ValueError(f"expected 1 data file, found {len(found)}")
        if found[0].file_size > LIMIT:
            raise ValueError("the data file is larger than the limit")
        with z.open(found[0]) as f:
            raw = f.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("the data file is larger than the limit")
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):  # latin-1 can read any bytes, so this always returns
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue


def read_mendeley(path):
    text, encoding = read_one_file(path, lambda n: n.lower().endswith(".csv"))
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    if not {"LABEL", "TEXT"} <= set(df.columns):
        raise ValueError("the LABEL or TEXT column is missing")
    return pd.DataFrame({"label": df.LABEL.map(clean_label), "text": df.TEXT}), encoding


def read_uci(path):
    text, encoding = read_one_file(path, lambda n: PurePosixPath(n).name == "SMSSpamCollection")
    lines = [line for line in text.replace("\r\n", "\n").split("\n") if line]
    parts = [line.split("\t", 1) for line in lines]
    if any(len(p) != 2 for p in parts):
        raise ValueError("at least one row doesn't have a label and a message")
    return pd.DataFrame({"label": [clean_label(p[0]) for p in parts], "text": [p[1] for p in parts]}), encoding


def clean_label(label):
    return label.strip().lower()


def label_problems(df, expected):
    """Never shows an unexpected label, because it could be message text if the file was read incorrectly."""
    counts = {k: int((df.label == k).sum()) for k in expected}
    other = int((~df.label.isin(list(expected))).sum())
    if counts == expected and other == 0:
        return []
    return [f"expected {expected}, got {counts}, plus {other} rows with a different label (not shown)"]


# ---------------- checks (nothing is hidden: failures are recorded, printed and saved) ----------------
def check_examples():
    rows = []

    def case(name, got, want):
        rows.append({"example": name, "result": got, "expected": want, "matches": bool(got == want)})

    case("simplified text", core.simplify("Call 0800-123 NOW!  www.x.com/a?b=1 me@x.co"), "call 0 0 now link email")
    case("links without www are found too", core.simplify("See bit.ly/Ab12 today"), "see link today")
    case("accented letters are kept", core.simplify("Olá, você!"), "olá você")
    case("links between pairs carry over", core.join_pairs(5, [(0, 1), (1, 2)]).tolist(), [0, 0, 0, 1, 2])
    groups = core.near_copy_groups(["Win 500 now, call 0900", "WIN 900 NOW!! call 0800", "see you at lunch tomorrow", "", "!!"])
    case("exact copies share a group, and blank texts don't", np.unique(groups, return_inverse=True)[1].tolist(),
         [0, 0, 1, 2, 3])
    f = core.formatting("HI you, 50!")
    case("formatting numbers for 'HI you, 50!'",
         [round(f[k], 4) for k in ("characters", "words", "exclamation", "comma", "digit_share", "punctuation_share",
                                   "space_share", "capital_share", "caps_word_share", "starts_with_capital",
                                   "ends_with_punctuation")],
         [round(float(v), 4) for v in (np.log(12), np.log(4), np.log(2), np.log(2), 2 / 11, 2 / 11, 2 / 11, 2 / 5, 1 / 3, 1, 1)])
    case("formatting handles a blank message", sum(core.formatting("").values()), 0.0)
    case("number of formatting inputs", len(core.formatting("a")), 19)
    case("labels are trimmed and made lower case", clean_label(" Smishing "), "smishing")
    exact, any_copy, labels = core.match_to_other(
        ["Win 500 now", "hello friend how are you", "free entry 55", ""],
        ["WIN 900 NOW!", "Free entry 66", "free entry 77", ""], ["spam", "spam", "ham", "ham"])
    case("UCI matches: spam, none, both, and a blank message that doesn't match",
         [exact.tolist(), any_copy.tolist(), labels],
         [[True, False, True, False], [True, False, True, False], ["spam", "none", "both", "none"]])
    y, words, style_only = np.array([1, 0, 0, 0]), [np.array([4, 3, 2, 1])], [np.array([3, 4, 2, 1])]
    case("style share: AP 0.5 against 1.0, with chance at 0.25, gives one third",
         round(core.style_share(y, words, style_only), 6), round(1 / 3, 6))
    case("answer rule 1", [core.answer_1(0.05, [0.01, 0.09]), core.answer_1(0.05, [-0.01, 0.09]),
                           core.answer_1(0.01, [0.005, 0.015]), core.answer_1(0.015, [0.005, 0.025])],
         ["Near-copies raised the score", "Unclear", "Little effect", "Unclear"])
    case("answer rule 2", [core.answer_2(0.5, [0.5, 0.9]), core.answer_2(0.5, [0.1, 0.49]), core.answer_2(0.5, [0.4, 0.6]),
                           core.answer_2(0.09, None)],
         ["Style alone gives at least half of the gain", "Less than half", "Unclear", "Unclear"])
    case("answer rule 3", [core.answer_3(80, 30), core.answer_3(79, 30)],
         ["Label and source are strongly linked", "Not shown by this check"])
    return rows


def made_up_words(rng, n, length=6):
    letters = list("abcdefghijklmnopqrstuvwxyz")
    return ["".join(rng.choice(letters, length)) for _ in range(n)]


def check_planted_copies():
    """Labels are random for each template but the same for its copies, so only copies can raise the score."""
    rng = np.random.default_rng(42)
    text, y = [], []
    for _ in range(120):
        template, label = " ".join(made_up_words(rng, 6)), int(rng.random() < 0.3)
        for _ in range(5):
            text.append(f"{template} {int(rng.integers(1000, 9999))}")
            y.append(label)
    x, y = np.array(text, dtype=object), np.array(y)
    groups = core.near_copy_groups(text)
    ap = {k: float(average_precision_score(y, core.scores_for_seed(k, core.make_words_model, x, y, groups, 0)))
          for k in ("random", "together")}
    base = core.chance(y)
    return {"groups_found": len(set(groups)), "groups_expected": 120, "chance_ap": base, "random_split_ap": ap["random"],
            "copies_together_ap": ap["together"],
            "as_expected": bool(len(set(groups)) == 120 and ap["random"] > 0.90 and ap["together"] <= base + 0.20)}


def check_planted_style():
    """Only capital letters show the label. The words model ignores capitals, so it shouldn't find it."""
    rng = np.random.default_rng(43)
    vocabulary = made_up_words(rng, 200)
    y = (rng.random(600) < 0.3).astype(int)
    text = [" ".join(rng.choice(vocabulary, 8)) for _ in y]
    text = [t.upper() if label else t for t, label in zip(text, y)]
    groups = core.near_copy_groups(text)
    words = core.scores_for_seed("together", core.make_words_model, np.array(text, dtype=object), y, groups, 0)
    styled = core.scores_for_seed("together", core.make_formatting_model, core.formatting_matrix(text), y, groups, 0)
    base = core.chance(y)
    ap_words, ap_style = float(average_precision_score(y, words)), float(average_precision_score(y, styled))
    return {"chance_ap": base, "formatting_model_ap": ap_style, "words_model_ap": ap_words,
            "as_expected": bool(ap_style > 0.95 and ap_words <= base + 0.20)}


def check_weighted_ap(trials=100):
    rng, worst = np.random.default_rng(44), 0.0
    for _ in range(trials):
        n = int(rng.integers(20, 80))
        y = (rng.random(n) < 0.4).astype(int)
        y[:2] = [0, 1]
        p = np.round(rng.random(n), 1)  # rounded, so there are lots of ties
        w = rng.integers(0, 4, n)
        w[1] = max(w[1], 1)  # keeps at least one positive
        weighted = core.mean_ap(y, [p], w)
        direct = core.mean_ap(np.repeat(y, w), [np.repeat(p, w)])
        worst = max(worst, abs(weighted - direct))
    return {"examples": trials, "largest_difference": worst}


def run_checks():
    """Return (report, Mendeley messages, UCI messages). Only the report is printed and saved."""
    failures = []
    examples = check_examples()
    failures += [f"example: {e['example']}" for e in examples if not e["matches"]]
    copies, styles, weighted = check_planted_copies(), check_planted_style(), check_weighted_ap()
    if not copies["as_expected"]:
        failures.append("the code didn't find the near-copy problem in the made-up data")
    if not styles["as_expected"]:
        failures.append("the code didn't find the style problem in the made-up data")
    if weighted["largest_difference"] > 1e-9:
        failures.append("weighted AP doesn't match copying the rows")
    rep = {"failures": failures, "examples": examples, "planted_near_copies": copies, "planted_style": styles,
           "weighted_ap": weighted}

    m_path = download(MENDELEY["url"], D / "mendeley_Dataset_5971.zip")
    u_path = download(UCI["url"], D / "uci_sms_spam_collection.zip")
    sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("mendeley", m_path), ("uci", u_path))}
    m_ok = m_path.stat().st_size == MENDELEY["size"] and sha["mendeley"] == MENDELEY["sha256"]
    rep["downloads"] = {
        "mendeley": {"size": m_path.stat().st_size, "sha256": sha["mendeley"], "matches_listing": bool(m_ok)},
        "uci": {"size": u_path.stat().st_size, "sha256": sha["uci"],
                "same_size_as_25_november": u_path.stat().st_size == UCI["size_seen_earlier"],
                "note": "I didn't find a published code for this file, so the SHA-256 is recorded, not compared."}}
    if not m_ok:
        failures.append("Mendeley's size or SHA-256 code doesn't match its listing, so neither ZIP file was opened")
        return rep, None, None

    data, problems = {}, {}
    for name, read, path, expected in (("mendeley", read_mendeley, m_path, MENDELEY["labels"]),
                                       ("uci", read_uci, u_path, UCI["labels"])):
        try:
            df, encoding = read(path)
            data[name] = df
            problems[name] = {"messages": len(df), "text_encoding": encoding, "problems": label_problems(df, expected)}
        except ValueError as e:  # these are my own messages, except pandas errors, which could include message text
            known = type(e) is ValueError and str(e).startswith(("expected 1", "the data file", "the LABEL", "at least one"))
            problems[name] = {"problems": [str(e) if known else f"couldn't read the file ({type(e).__name__})"]}
        except Exception as e:  # noqa: BLE001  (only the error type is shown, in case the error includes message text)
            problems[name] = {"problems": [f"couldn't read the file ({type(e).__name__})"]}
    rep["data_matches_listings"] = problems
    if any(p["problems"] for p in problems.values()):
        failures.append("the data doesn't match its listing, so the remaining checks didn't run: ask Akshay what to do")
        return rep, None, None

    m = data["mendeley"]
    x = m.text.to_numpy(dtype=object)
    y = np.random.default_rng(42).permutation((m.label == "smishing").to_numpy().astype(int))
    groups = core.near_copy_groups(m.text.tolist())
    auc = float(roc_auc_score(y, core.scores_for_seed("together", core.make_words_model, x, y, groups, 0)))
    rep["shuffled_labels_auc"] = auc
    if not 0.45 <= auc <= 0.55:
        failures.append("the model found a pattern in shuffled labels, which could mean there's a mistake")
    return rep, m, data["uci"]


checks, mendeley, uci = run_checks()
if CHECK:
    save_json(checks, OUT / "check_results.json")
print(json.dumps(checks, indent=1))
if checks["failures"]:
    sys.exit("CHECKS FAILED. Stopping:\n- " + "\n- ".join(checks["failures"]))
print("All checks passed.", flush=True)
if CHECK:
    sys.exit(0)


# ---------------- the full analysis ----------------
def analyse(texts, y, groups, intervals):
    """Scores for one task. Intervals are only calculated for the main task."""
    x, numbers = np.array(texts, dtype=object), core.formatting_matrix(texts)
    s = {"words_random": core.all_scores("random", core.make_words_model, x, y, groups),
         "words_together": core.all_scores("together", core.make_words_model, x, y, groups),
         "formatting_together": core.all_scores("together", core.make_formatting_model, numbers, y, groups)}
    out = {"messages": len(y), "smishing": int(y.sum()), "chance_ap": core.chance(y),
           "average_precision": {k: core.mean_ap(y, v) for k, v in s.items()},
           "f1_at_0.5": {k: core.mean_f1(y, v) for k, v in s.items()}}
    if intervals:
        diff = core.copy_effect(y, s["words_random"], s["words_together"])
        diff_ci = core.bootstrap(groups, lambda w: core.copy_effect(y, s["words_random"], s["words_together"], w))
        gain = out["average_precision"]["words_together"] - out["chance_ap"]
        share = core.style_share(y, s["words_together"], s["formatting_together"]) if gain >= 0.10 else None
        share_ci = core.bootstrap(groups, lambda w: core.style_share(
            y, s["words_together"], s["formatting_together"], w)) if gain >= 0.10 else None
        out["question_1"] = {"difference_random_minus_together": diff, "ci90": diff_ci, "answer": core.answer_1(diff, diff_ci)}
        out["question_2"] = {"words_ap_above_chance": gain, "share_of_gain_from_style": share, "ci90": share_ci,
                             "answer": core.answer_2(gain, share_ci)}
    return out, s


texts, labels = mendeley.text.tolist(), mendeley.label.to_numpy()
y = (labels == "smishing").astype(int)
groups = core.near_copy_groups(texts)
main, scores = analyse(texts, y, groups, intervals=True)

sizes = np.bincount(groups)
labels_per_group = pd.Series(labels).groupby(groups).nunique()
simple = pd.Series([core.simplify(t) for t in texts])
nonblank = simple[simple != ""]
copies = {"messages": len(texts), "blank_after_simplifying": int((simple == "").sum()),
          "messages_with_an_exact_copy": int(nonblank.duplicated(keep=False).sum()),
          "extra_exact_copies": int(nonblank.duplicated().sum()), "groups": len(sizes),
          "groups_with_more_than_one_message": int((sizes > 1).sum()),
          "messages_in_those_groups": int(sizes[sizes > 1].sum()), "largest_group": int(sizes.max()),
          "groups_with_more_than_one_label": int((labels_per_group > 1).sum())}

x = np.array(texts, dtype=object)
other_cutoffs = {}
for cut in core.OTHER_CUTOFFS:  # reported, but doesn't affect the answer
    g = core.near_copy_groups(texts, cut)
    together = core.all_scores("together", core.make_words_model, x, y, g)
    other_cutoffs[f"{cut:.2f}"] = {"groups": len(set(g)), "difference": core.copy_effect(y, scores["words_random"], together)}

keep = labels != "ham"
kept_texts = [t for t, k in zip(texts, keep) if k]
smishing_vs_spam, _ = analyse(kept_texts, y[keep], groups[keep], intervals=False)  # reported, but doesn't affect answers

exact, any_copy, uci_label = core.match_to_other(texts, uci.text.tolist(), uci.label.tolist())
match = pd.DataFrame({"label": labels, "exact": exact, "copy": exact | any_copy, "uci": uci_label})
overlap = {}
for lab in ("ham", "spam", "smishing"):
    d = match[match["label"] == lab]
    overlap[lab] = {"messages": len(d), "exact_copy_percent": float(100 * d["exact"].mean()),
                    "any_copy_percent": float(100 * d["copy"].mean()),
                    "uci_labels_of_matches": {k: int((d["uci"] == k).sum()) for k in ("ham", "spam", "both")}}
gap = overlap["ham"]["any_copy_percent"] - overlap["smishing"]["any_copy_percent"]
res = {"not_a_scam_detector": "Mendeley's labels depend on each message's source, so no result here shows that a model detects scams.",
       "main_task_smishing_vs_everything_else": main, "near_copies": copies, "other_similarity_cutoffs": other_cutoffs,
       "smishing_vs_spam_descriptive": smishing_vs_spam,
       "question_3": {"overlap_with_uci": overlap, "ham_minus_smishing_points": gap,
                      "answer": core.answer_3(overlap["ham"]["any_copy_percent"], overlap["smishing"]["any_copy_percent"])}}
save_json(res, OUT / "metrics.json")
cache = REPO / "data" / "interim" / "22-scam-benchmark-audit"  # results for individual messages stay out of Git
cache.mkdir(parents=True, exist_ok=True)
pd.DataFrame({"label": labels, "group": groups, "uci": uci_label,
              **{k: v.mean(0) for k, v in scores.items()}}).to_parquet(cache / "per_message.parquet")

plt = style()
fig, ax = plt.subplots(figsize=(7.2, 3.2))
ap = main["average_precision"]
bars = [("Words model, random split", ap["words_random"], SERIES[0]),
        ("Words model, copies together", ap["words_together"], SERIES[0]),
        ("Formatting only, copies together", ap["formatting_together"], SERIES[1])]
ax.barh([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars], height=0.55)
for i, b in enumerate(bars):
    ax.text(b[1] + 0.01, i, f"{b[1]:.3f}", va="center", fontsize=9, color=INK_2)
ax.axvline(main["chance_ap"], color=INK_2, lw=1, ls="--")
ax.invert_yaxis()
ax.set_xlim(0, 1.12)
ax.set_xlabel(f"Average precision (higher is better). Dashed line: chance ({main['chance_ap']:.3f})\n"
              "These scores don't show that a model detects scams")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "figures" / "scores.png")

fig, ax = plt.subplots(figsize=(6.4, 2.9))
order = ["ham", "spam", "smishing"]
shares = [overlap[k]["any_copy_percent"] for k in order]
ax.barh(["Ham (normal)", "Spam", "Smishing"], shares, color=SERIES[0], height=0.55)
for i, v in enumerate(shares):
    ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9, color=INK_2)
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xlabel("Mendeley messages with an exact copy or near-copy in UCI (%)")
ax.grid(axis="y", visible=False)
fig.savefig(OUT / "figures" / "uci_overlap.png")
print(json.dumps(json.loads((OUT / "metrics.json").read_text(encoding="utf-8")), indent=1))
