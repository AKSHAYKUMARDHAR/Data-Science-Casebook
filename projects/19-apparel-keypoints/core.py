"""Key point names and order, the simple methods, scoring and the tests. See PRD.md.

This file doesn't read files or use the internet. Each item (one photo) is a dict with:
kind, place, path, points (n, 2), labelled and visible (n), box (x, y, width, height), hull (corners of the outline's
convex hull) and outline (the labelled outline, resized to 64x64 within its box).
"""
import numpy as np
from sklearn.metrics import roc_auc_score

WIDTH, HEIGHT = 512, 256
NAMES = {
    "towel": ["corner0", "corner1", "corner2", "corner3"],
    "shorts": ["waist_left", "waist_right", "pipe_right_outer", "pipe_right_inner", "crotch", "pipe_left_inner",
               "pipe_left_outer"],
    "tshirt": ["shoulder_left", "neck_left", "neck_right", "shoulder_right", "sleeve_right_top", "sleeve_right_bottom",
               "armpit_right", "waist_right", "waist_left", "armpit_left", "sleeve_left_bottom", "sleeve_left_top"],
}
KINDS = list(NAMES)
START = {"towel": 0, "shorts": 4, "tshirt": 11}  # each type's first heatmap
HEATMAPS = 23
MEASUREMENTS = {
    "towel": [("corner0", "corner1"), ("corner1", "corner2"), ("corner2", "corner3"), ("corner3", "corner0")],
    "shorts": [("waist_left", "waist_right"), ("waist_left", "pipe_left_outer"), ("waist_right", "pipe_right_outer"),
               ("pipe_left_outer", "pipe_left_inner"), ("pipe_right_outer", "pipe_right_inner")],
    "tshirt": [("shoulder_left", "shoulder_right"), ("armpit_left", "armpit_right"), ("waist_left", "waist_right"),
               ("armpit_left", "waist_left"), ("armpit_right", "waist_right"),
               ("sleeve_left_top", "sleeve_left_bottom"), ("sleeve_right_top", "sleeve_right_bottom")],
}
PAIRS = {k: [(NAMES[k].index(a), NAMES[k].index(b)) for a, b in pairs] for k, pairs in MEASUREMENTS.items()}
HIT, CLOSE, ATTENTION, MIN_DISTANCE = 0.05, 0.05, 0.10, 10.0
# 160, 240 and 320 were added after 120, then the highest option, was best (see the PRD note of 30 November 2026).
EPOCH_OPTIONS = [10, 20, 40, 60, 80, 120, 160, 240, 320]
MIN_GAIN, MIN_WINS = 0.10, 7
MIN_CLOSE, MIN_PLACE_CLOSE, MIN_PLACES = 0.80, 0.70, 6
MIN_AUC, MIN_AUC_LOW, MIN_EACH = 0.70, 0.60, 20
MIN_VISIBLE, MIN_MEASUREMENTS = 100, 50
EPS = 1e-9  # so that rounding errors don't decide ties or limits


# ---------------- names and order ----------------
def swap_sides(kind):
    names = NAMES[kind]
    return [names.index(n.replace("left", "#").replace("right", "left").replace("#", "right")) for n in names]


def valid_namings(kind):
    """Every valid order for the points. The first one leaves them unchanged."""
    if kind == "towel":
        return [[(start + step * i) % 4 for i in range(4)] for start in range(4) for step in (1, -1)]
    return [list(range(len(NAMES[kind]))), swap_sides(kind)]


def order_rule(kind, points, box):
    """The order to put the points in. A separately written version of the authors' rule (see PRD.md)."""
    x, y, width, height = box

    def distance(i, corner):
        return float(np.hypot(points[i][0] - corner[0], points[i][1] - corner[1]))

    if kind == "towel":
        start = min(range(4), key=lambda i: distance(i, (x, y)))
        top_right = (x + width, y)
        step = -1 if distance((start - 1) % 4, top_right) <= distance((start + 1) % 4, top_right) else 1
        return [(start + step * i) % 4 for i in range(4)]
    corner = (x, y + height) if kind == "tshirt" else (x, y)
    left, right = NAMES[kind].index("waist_left"), NAMES[kind].index("waist_right")
    return swap_sides(kind) if distance(left, corner) > distance(right, corner) else list(range(len(NAMES[kind])))


def best_naming(kind, predicted, labelled, visible):
    """The predicted points, using the valid naming with the lowest average distance from the visible labels."""
    options = [predicted[order] for order in valid_namings(kind)]
    distances = [np.linalg.norm((o - labelled)[visible], axis=1).mean() for o in options]
    return options[int(np.argmin(distances))]


# ---------------- simple methods ----------------
def within_box(points, box):
    return (points - box[:2]) / box[2:]


def in_photo(points, box):
    return points * box[2:] + box[:2]


def average_shapes(train):
    """Each key point's average position within the box, using visible points."""
    shapes = {}
    for kind in KINDS:
        items = [i for i in train if i["kind"] == kind]
        if not items:
            continue
        positions = np.array([within_box(i["points"], i["box"]) for i in items])
        visible = np.array([i["visible"] for i in items])
        counts = visible.sum(axis=0)
        if (counts == 0).any():
            raise ValueError("a key point is never visible in the training photos")
        shapes[kind] = (positions * visible[:, :, None]).sum(axis=0) / counts[:, None]
    return shapes


class ClosestOutline:
    """Copies the key points from the training item with the closest outline, including mirrored versions."""

    def __init__(self, train):
        shapes, self.saved = average_shapes(train), {}
        for kind in shapes:
            outlines, positions = [], []
            for item in sorted((i for i in train if i["kind"] == kind), key=lambda i: i["path"]):
                # Points without a label use the average shape.
                p = np.where(item["labelled"][:, None], within_box(item["points"], item["box"]), shapes[kind])
                for flip_x, flip_y in ((False, False), (True, False), (False, True), (True, True)):
                    o, q = item["outline"], p.copy()
                    if flip_x:
                        o, q[:, 0] = o[:, ::-1], 1 - q[:, 0]
                    if flip_y:
                        o, q[:, 1] = o[::-1], 1 - q[:, 1]
                    outlines.append(o.ravel())
                    positions.append(q)
            self.saved[kind] = np.array(outlines, dtype=np.int32), positions

    def predict(self, item):
        outlines, positions = self.saved[item["kind"]]
        outline = item["outline"].ravel().astype(np.int32)
        both = outlines @ outline
        either = outlines.sum(axis=1) + outline.sum() - both
        return in_photo(positions[int(np.argmax(both / either))], item["box"])  # ties keep the first one


# ---------------- scoring ----------------
def score_photo(item, predicted, exact_names=False):
    """Hits and measurement errors for one photo, using only visible points."""
    visible, points, kind = item["visible"], item["points"], item["kind"]
    if not visible.any():
        return {"hits": 0, "visible": 0, "errors": [], "too_short": 0}
    p = predicted if exact_names else best_naming(kind, predicted, points, visible)
    distance = np.linalg.norm(p - points, axis=1)[visible]
    diagonal = float(np.hypot(*item["box"][2:]))
    errors, too_short = [], 0
    for a, b in PAIRS[kind]:
        if visible[a] and visible[b]:
            real = float(np.linalg.norm(points[a] - points[b]))
            if real < MIN_DISTANCE - EPS:
                too_short += 1
            else:
                errors.append(abs(float(np.linalg.norm(p[a] - p[b])) - real) / real)
    return {"hits": int((distance <= HIT * diagonal + EPS).sum()), "visible": int(visible.sum()),
            "errors": errors, "too_short": too_short}


def make_table(items, predictions, exact_names=False):
    """One row per photo. Photos with no visible points don't count towards any result."""
    rows = [score_photo(i, p, exact_names) for i, p in zip(items, predictions, strict=True)]
    return {"kind": np.array([KINDS.index(i["kind"]) for i in items]),
            "place": np.array([i["place"] for i in items]),
            "hits": np.array([r["hits"] for r in rows]),
            "visible": np.array([r["visible"] for r in rows]),
            "measured": np.array([len(r["errors"]) for r in rows]),
            "close": np.array([sum(e <= CLOSE + EPS for e in r["errors"]) for r in rows]),
            "within_10": np.array([sum(e <= ATTENTION + EPS for e in r["errors"]) for r in rows]),
            "attention": np.array([any(e > ATTENTION + EPS for e in r["errors"]) for r in rows]),
            "too_short": np.array([r["too_short"] for r in rows]),
            "errors": [r["errors"] for r in rows]}


def by_kind(table, top, bottom, rows):
    """top / bottom for each type of clothes. Types with no results are left out."""
    out = {}
    for k, kind in enumerate(KINDS):
        r = rows[table["kind"][rows] == k]
        if table[bottom][r].sum() > 0:
            out[kind] = float(table[top][r].sum() / table[bottom][r].sum())
    return out


def average(table, top, bottom, rows=None, need_all=True):
    """The average over types of clothes. Not a number if a type is missing and need_all is true, or if all are."""
    rows = np.arange(len(table["kind"])) if rows is None else rows
    values = by_kind(table, top, bottom, rows)
    if not values or (need_all and len(values) < len(KINDS)):
        return float("nan")
    return float(np.mean(list(values.values())))


def hit_rate(table, rows=None, need_all=True):
    return average(table, "hits", "visible", rows, need_all)


def close_rate(table, rows=None, need_all=True):
    return average(table, "close", "measured", rows, need_all)


def in_each_place(rate, table):
    return {int(p): rate(table, np.flatnonzero(table["place"] == p), need_all=False) for p in np.unique(table["place"])}


def attention_counts(table):
    """For each type, how many photos with a measurement need attention and how many don't. Also whether that's enough."""
    out = {}
    for k, kind in enumerate(KINDS):
        a = table["attention"][(table["kind"] == k) & (table["measured"] > 0)]
        out[kind] = {"need_attention": int(a.sum()), "do_not": int((~a).sum())}
    return out, bool(all(min(c.values()) >= MIN_EACH for c in out.values()))


def attention_auc(table, confidence, rows=None):
    """How well low confidence finds photos that need attention. The average over types, or not a number."""
    rows = np.arange(len(table["kind"])) if rows is None else rows
    values = []
    for k in range(len(KINDS)):
        r = rows[(table["kind"][rows] == k) & (table["measured"][rows] > 0)]
        if len(set(table["attention"][r].tolist())) < 2:
            return float("nan")
        values.append(roc_auc_score(table["attention"][r], -confidence[r]))
    return float(np.mean(values))


def interval(value, places, reps=2000, seed=42):
    """90% interval from resampling whole places. Draws again if the result isn't a number. Also counts redraws."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(places == p) for p in np.unique(places)]
    results, redrawn = [], 0
    while len(results) < reps:
        result = value(np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))]))
        if np.isnan(result):
            redrawn += 1
            if redrawn > 10 * reps:
                raise ValueError("too many resamples couldn't be calculated")
        else:
            results.append(result)
    return [float(q) for q in np.quantile(results, [0.05, 0.95])], redrawn


# ---------------- choices and tests ----------------
def place_folds(places):
    """Three folds with two places held out in each: 1st and 4th, 2nd and 5th, then 3rd and 6th."""
    p = sorted(set(places))
    if len(p) != 6:
        raise ValueError("there should be six training places")
    return [(p[i], p[i + 3]) for i in range(3)]


def training_groups(train):
    """Visible points of each type in every group that's trained on or scored before the test. Also whether each
    group has at least one of every type."""
    groups = {}
    if len({i["place"] for i in train}) == 6:
        for held in place_folds([i["place"] for i in train]):
            groups[f"places {held[0]} and {held[1]} held out"] = [i for i in train if i["place"] in held]
            groups[f"other places when {held[0]} and {held[1]} are held out"] = [i for i in train if i["place"] not in held]
    groups["authors' training photos"] = [i for i in train if i["split"] == "train"]
    groups["authors' validation photos"] = [i for i in train if i["split"] == "val"]
    counts = {name: {k: sum(int(i["visible"].sum()) for i in items if i["kind"] == k) for k in KINDS}
              for name, items in groups.items()}
    return counts, bool(len(groups) == 8 and all(min(c.values()) > 0 for c in counts.values()))


def best_epochs(rates):
    """The highest hit rate. rates is in order from the fewest epochs, so ties keep the smaller number."""
    best = None
    for epochs, rate in rates.items():
        if best is None or rate > rates[best] + EPS:
            best = epochs
    return best


def inside_range(epochs):
    return epochs not in (EPOCH_OPTIONS[0], EPOCH_OPTIONS[-1])


def better_simple(rates):
    """The simple method with the higher overall hit rate. The average shape if they tie."""
    return "closest_outline" if rates["closest_outline"] > rates["average_shape"] + EPS else "average_shape"


def wins(model, simple):
    """The number of places where the model's hit rate is higher. Places with no results don't count."""
    return sum(bool(model[p] > simple[p] + EPS) for p in model)


def test_1(gain, places_won):
    """Is the model better?"""
    return bool(gain >= MIN_GAIN - EPS and places_won >= MIN_WINS)


def test_2(overall, places):
    """Are its measurements close enough?"""
    return bool(overall >= MIN_CLOSE - EPS and sum(bool(v >= MIN_PLACE_CLOSE - EPS) for v in places.values()) >= MIN_PLACES)


def test_3(enough, auc, low):
    """Does its confidence show which photos to check?"""
    return bool(enough and auc >= MIN_AUC - EPS and low > MIN_AUC_LOW + EPS)
