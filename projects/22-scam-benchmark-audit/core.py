"""Text matching, models, scoring and answer rules, as fixed in PRD.md. This file doesn't read files or use the internet."""
import re
import string

import numpy as np
from lightgbm import LGBMClassifier
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline

SEEDS, CUTOFF, OTHER_CUTOFFS, RESAMPLES = range(10), 0.80, (0.70, 0.90), 1000


# ---------------- near-copies ----------------
def simplify(text):
    t = text.lower()
    t = re.sub(r"\S+@\S+\.\S+", " email ", t)
    t = re.sub(r"https?://\S+|www\.\S+|\b[a-z0-9-]+(?:\.[a-z0-9-]+)+/\S*", " link ", t)
    t = re.sub(r"\d+", "0", t)
    t = re.sub(r"[\W_]+", " ", t)  # keeps letters (in any alphabet) and the 0s
    return t.strip()


def similar_pairs(rows, columns, cutoff, fit_on):
    """Yield (row, column) positions where the simplified texts are at least this similar. Blank texts never match."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit(fit_on)
    a, b = vec.transform(rows), vec.transform(columns).T.tocsc()
    for start in range(0, a.shape[0], 500):
        block = (a[start:start + 500] @ b).toarray()
        for r, c in zip(*np.nonzero(block >= cutoff - 1e-9)):
            yield start + int(r), int(c)


def join_pairs(n, pairs):
    """Group number for each of n messages. Links carry over."""
    pairs = list(pairs)
    r = np.array([p[0] for p in pairs], dtype=int)
    c = np.array([p[1] for p in pairs], dtype=int)
    links = coo_matrix((np.ones(len(pairs)), (r, c)), shape=(n, n))
    return connected_components(links, directed=False)[1]


def near_copy_groups(texts, cutoff=CUTOFF):
    simple = [simplify(t) for t in texts]
    return join_pairs(len(simple), similar_pairs(simple, simple, cutoff, simple))


def match_to_other(texts, other_texts, other_labels, cutoff=CUTOFF):
    """For each text: does the other dataset have an exact copy, or any copy, and which labels do the matches have?"""
    simple, other = [simplify(t) for t in texts], [simplify(t) for t in other_texts]
    known = {s for s in other if s}
    exact = np.array([s in known for s in simple])
    found = [set() for _ in simple]
    for r, c in similar_pairs(simple, other, cutoff, simple + other):
        found[r].add(other_labels[c])
    labels = ["none" if not f else next(iter(f)) if len(f) == 1 else "both" for f in found]
    return exact, np.array([bool(f) for f in found]), labels


# ---------------- models ----------------
def formatting(text):
    """Numbers that describe style. No words are used."""
    n, words = len(text), text.split()
    letters = [ch for ch in text if ch.isalpha()]
    lettered = [[ch for ch in w if ch.isalpha()] for w in words]
    caps_words = sum(len(w) >= 2 and all(ch.isupper() for ch in w) for w in lettered)
    bare = text.strip()

    def share(count, total):
        return count / total if total else 0.0

    out = {"characters": np.log1p(n), "words": np.log1p(len(words))}
    for name, mark in (("exclamation", "!"), ("question", "?"), ("full_stop", "."), ("comma", ","), ("slash", "/"),
                       ("hyphen", "-"), ("line_breaks", "\n")):
        out[name] = np.log1p(text.count(mark))
    out["quotes"] = np.log1p(sum(text.count(q) for q in "\"“”"))
    out["double_spaces"] = np.log1p(len(re.findall(r" {2,}", text)))
    out["digit_share"] = share(sum(ch.isdigit() for ch in text), n)
    out["punctuation_share"] = share(sum(ch in string.punctuation for ch in text), n)
    out["space_share"] = share(sum(ch.isspace() for ch in text), n)
    out["non_ascii_share"] = share(sum(ord(ch) > 127 for ch in text), n)
    out["capital_share"] = share(sum(ch.isupper() for ch in letters), len(letters))
    out["caps_word_share"] = share(caps_words, len(words))
    out["starts_with_capital"] = float(bool(bare) and bare[0].isupper())
    out["ends_with_punctuation"] = float(bool(bare) and bare[-1] in string.punctuation)
    return {k: float(v) for k, v in out.items()}


def formatting_matrix(texts):
    return np.array([list(formatting(t).values()) for t in texts])


def make_words_model():
    return make_pipeline(TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))


def make_formatting_model():
    return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                          class_weight="balanced", random_state=42, n_jobs=1, verbose=-1)


# ---------------- cross-validation and scores ----------------
def splits(kind, y, groups, seed):
    blank = np.zeros(len(y))
    if kind == "random":
        return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(blank, y))
    out = list(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(blank, y, groups))
    for fit, held in out:
        assert set(groups[fit]).isdisjoint(groups[held]), "a near-copy group is in both training and test"
    return out


def scores_for_seed(kind, make_model, x, y, groups, seed):
    """Score each message with a model that wasn't trained on it. Text features use only the training folds."""
    p = np.full(len(y), np.nan)
    for fit, held in splits(kind, y, groups, seed):
        p[held] = make_model().fit(x[fit], y[fit]).predict_proba(x[held])[:, 1]
    assert not np.isnan(p).any()
    return p


def all_scores(kind, make_model, x, y, groups):
    return np.array([scores_for_seed(kind, make_model, x, y, groups, s) for s in SEEDS])


def mean_ap(y, scores, weight=None):
    return float(np.mean([average_precision_score(y, p, sample_weight=weight) for p in scores]))


def mean_f1(y, scores):
    return float(np.mean([f1_score(y, (p >= 0.5).astype(int)) for p in scores]))


def chance(y, weight=None):
    """The average precision from ranking messages at random: the share that are smishing."""
    return float(np.average(y, weights=weight))


def bootstrap(groups, measure):
    """90% interval for measure(weights), resampling whole near-copy groups. Models aren't trained again."""
    _, codes = np.unique(groups, return_inverse=True)
    n, rng = codes.max() + 1, np.random.default_rng(42)
    values = [measure(np.bincount(rng.integers(0, n, n), minlength=n)[codes]) for _ in range(RESAMPLES)]
    return [float(v) for v in np.quantile(values, [0.05, 0.95])]


def copy_effect(y, random_scores, together_scores, weight=None):
    return mean_ap(y, random_scores, weight) - mean_ap(y, together_scores, weight)


def style_share(y, words_scores, formatting_scores, weight=None):
    """The formatting model's AP above chance, divided by the words model's AP above chance."""
    base = chance(y, weight)
    return (mean_ap(y, formatting_scores, weight) - base) / (mean_ap(y, words_scores, weight) - base)


# ---------------- the answer rules from PRD.md ----------------
def answer_1(difference, interval):
    if difference >= 0.02 and interval[0] > 0:
        return "Near-copies raised the score"
    return "Little effect" if interval[1] < 0.02 else "Unclear"


def answer_2(words_gain, interval):
    """interval is None if the words model's AP is less than 0.10 above chance."""
    if words_gain < 0.10 or interval is None:
        return "Unclear"
    if interval[0] >= 0.50:
        return "Style alone gives at least half of the gain"
    return "Less than half" if interval[1] < 0.50 else "Unclear"


def answer_3(ham_percent, smishing_percent):
    if ham_percent - smishing_percent >= 50:
        return "Label and source are strongly linked"
    return "Not shown by this check"
