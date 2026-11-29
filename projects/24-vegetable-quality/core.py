"""Preparing views, the two methods, choosing settings and cut-offs, and the tests. See PRD.md.

This file doesn't read the dataset. It only downloads MobileNet's weights, the first time they're needed.
"""
import math

import numpy as np
import torch
import torchvision
from lightgbm import LGBMClassifier
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SIDE, GREY, INSET, MIN_PIXELS = 224, 128, 5, 200
TREE_OPTIONS = [12, 25, 50, 100, 200, 400, 800]
C_OPTIONS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100]
MAX_ITER = 20000
CATCH_TARGET = 0.90
MIN_VIEWS, MIN_VIDEOS = 100, 8
MIN_GAIN = 0.03
MIN_CATCH, MIN_CATCH_LOW, MAX_FALSE, MAX_FALSE_HIGH = 0.80, 0.70, 0.30, 0.40
MAX_BYTES, MAX_MS = 10_000_000, 50.0
EPS = 1e-9  # so that rounding errors don't decide ties or limits


# ---------------- preparing a view ----------------
def cut_out(photo, points):
    """A 224x224 image of one sweetpotato, with everything outside its outline grey, and which pixels are inside."""
    x0, y0 = np.floor(points.min(axis=0)).astype(int)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int) + 1
    box = (int(x0), int(y0), int(min(x1, photo.width)), int(min(y1, photo.height)))
    size = (box[2] - box[0], box[3] - box[1])
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([(float(x) - box[0], float(y) - box[1]) for x, y in points], fill=255, outline=255)

    side = max(size)
    place = ((side - size[0]) // 2, (side - size[1]) // 2)
    square, square_mask = Image.new("RGB", (side, side), (GREY,) * 3), Image.new("L", (side, side), 0)
    square.paste(photo.crop(box), place, mask)
    square_mask.paste(mask, place)
    view = square.resize((SIDE, SIDE), Image.Resampling.BILINEAR)
    inside = square_mask.resize((SIDE, SIDE), Image.Resampling.NEAREST)
    return np.asarray(view, dtype=np.uint8), np.asarray(inside) > 0


# ---------------- simple measurements ----------------
def shape_numbers(points):
    """Length / width of the smallest rectangle around the outline (at any angle), and area / convex hull area."""
    hull = ConvexHull(points)
    corners = points[hull.vertices]
    edges = np.roll(corners, -1, axis=0) - corners
    best = None
    for angle in np.arctan2(edges[:, 1], edges[:, 0]):
        c, s = math.cos(angle), math.sin(angle)
        turned = corners @ np.array([[c, -s], [s, c]])
        sides = turned.max(axis=0) - turned.min(axis=0)
        if best is None or sides.prod() < best.prod():
            best = sides
    x, y = points[:, 0], points[:, 1]
    area = abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2
    return [float(best.max() / best.min()), float(area / hull.volume)]  # in 2D, scipy calls the area "volume"


def to_lab(view):
    """sRGB (0 to 255) to CIELAB, using D65."""
    c = view.astype(float) / 255
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = linear @ np.array([[0.4124564, 0.2126729, 0.0193339],
                             [0.3575761, 0.7151522, 0.1191920],
                             [0.1804375, 0.0721750, 0.9503041]]) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def well_inside(mask):
    """Pixels at least 5 pixels inside the outline, or all pixels inside it if fewer than 200 would be left."""
    distance = ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]  # the image's edge counts as outside
    inner = distance > INSET
    return inner if inner.sum() >= MIN_PIXELS else mask


def colour_numbers(lab, inside):
    out = []
    for channel in range(3):
        v = lab[..., channel][inside]
        out += [v.mean(), v.std(), *np.percentile(v, [5, 95])]
    return [float(x) for x in out]


def texture_numbers(light, inside):
    gy, gx = np.gradient(light)
    gradient = np.hypot(gx, gy)[inside]
    laplacian = ndimage.laplace(light)[inside]
    mean = ndimage.uniform_filter(light, 9)
    spread = np.sqrt(np.maximum(ndimage.uniform_filter(light ** 2, 9) - mean ** 2, 0))[inside]
    v = light[inside]
    middle = np.median(v)
    out = [gradient.mean(), gradient.std(), np.percentile(gradient, 95), laplacian.std(),
           spread.mean(), np.percentile(spread, 95), (v <= middle - 15).mean(), (v >= middle + 15).mean()]
    return [float(x) for x in out]


def measurements(view, mask, points):
    """The 22 measurements: 2 for shape, 12 for colour and 8 for texture."""
    lab, inside = to_lab(view), well_inside(mask)
    return shape_numbers(points) + colour_numbers(lab, inside) + texture_numbers(lab[..., 0], inside)


# ---------------- image model ----------------
class ImageNumbers:
    """MobileNetV3-Small without its final classifier. Turns each prepared view into 576 numbers."""

    def __init__(self):
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        net = torchvision.models.mobilenet_v3_small()
        net.load_state_dict(weights.get_state_dict(progress=False, check_hash=True, weights_only=True))
        self.net = torch.nn.Sequential(net.features, net.avgpool, torch.nn.Flatten()).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __call__(self, views):
        x = torch.from_numpy(np.array(views)).permute(0, 3, 1, 2).float() / 255
        with torch.inference_mode():
            return self.net((x - self.mean) / self.std).numpy().astype(float)


class MeasurementModel:
    def __init__(self, trees):
        self.model = LGBMClassifier(n_estimators=trees, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                                    class_weight="balanced", random_state=42, n_jobs=1, verbose=-1)

    def fit(self, x, y):
        self.model.fit(x, y)
        return self

    def score(self, x):
        return self.model.predict_proba(x)[:, 1]


class ImageModel:
    """Scaling, then logistic regression. Stops with an error if the fit doesn't finish."""

    def __init__(self, C):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=MAX_ITER))

    def fit(self, x, y):
        self.model.fit(x, y)
        if self.model[-1].n_iter_.max() >= MAX_ITER:
            raise RuntimeError("the image model didn't finish fitting")
        return self

    def score(self, x):
        return self.model.predict_proba(x)[:, 1]


# ---------------- choosing settings and cut-offs ----------------
def make_folds(y, groups):
    """Five folds. Each group (a video, or a frame) stays in one fold, and every fold has both labels."""
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y, groups))
    for fit, held in folds:
        if not set(groups[fit].tolist()).isdisjoint(groups[held].tolist()):
            raise ValueError("a group is in both training and test")
        if len(set(y[held].tolist())) < 2 or len(set(y[fit].tolist())) < 2:
            raise ValueError("a fold has only one label")
    return folds


def cross_validate(make_model, x, y, folds):
    """Average AUC over the folds, and each view's score from a model that wasn't trained on it."""
    scores = np.full(len(y), np.nan)
    for fit, held in folds:
        scores[held] = make_model().fit(x[fit], y[fit]).score(x[held])
    return float(np.mean([roc_auc_score(y[held], scores[held]) for _, held in folds])), scores


def best_setting(aucs):
    """The highest AUC. aucs is in order from the smallest option, so ties keep the smaller one."""
    best = None
    for option, auc in aucs.items():
        if best is None or auc > aucs[best] + EPS:
            best = option
    return best


def inside_range(best, options):
    return best not in (options[0], options[-1])


def choose_cutoff(y, scores):
    """The highest cut-off that still catches at least 90% of defective views. Scores at or above it are flagged."""
    defective = np.sort(scores[y == 1])[::-1]
    return float(defective[math.ceil(CATCH_TARGET * len(defective) - EPS) - 1])


def caught(y, scores, cutoff):
    return float((scores[y == 1] >= cutoff).mean())


def wrongly_flagged(y, scores, cutoff):
    return float((scores[y == 0] >= cutoff).mean())


def enough(y, videos):
    """The numbers of good and defective views, and videos with each. Also whether there are enough."""
    counts = {"good_views": int((y == 0).sum()), "defective_views": int((y == 1).sum()),
              "videos_with_good_views": len(set(videos[y == 0].tolist())),
              "videos_with_defective_views": len(set(videos[y == 1].tolist()))}
    ok = (min(counts["good_views"], counts["defective_views"]) >= MIN_VIEWS
          and min(counts["videos_with_good_views"], counts["videos_with_defective_views"]) >= MIN_VIDEOS)
    return counts, bool(ok)


# ---------------- scores and tests ----------------
def score_all(y, scores, cutoffs):
    """AUC, catch rate and false-flag rate for each method, plus the image model's AUC gain."""
    out = {}
    for name, s in scores.items():
        out[name, "auc"] = float(roc_auc_score(y, s))
        out[name, "caught"] = caught(y, s, cutoffs[name])
        out[name, "wrongly_flagged"] = wrongly_flagged(y, s, cutoffs[name])
    out["gain", "auc"] = out["image", "auc"] - out["measurements", "auc"]
    return out


def compare(y, videos, scores, cutoffs, reps=2000, seed=42):
    """Every score, with a 90% interval from resampling whole videos. Resamples with one label are drawn again."""
    rng = np.random.default_rng(seed)
    rows = [np.flatnonzero(videos == v) for v in np.unique(videos)]
    samples, redrawn = [], 0
    while len(samples) < reps:
        r = np.concatenate([rows[i] for i in rng.integers(0, len(rows), len(rows))])
        if len(set(y[r].tolist())) < 2:
            redrawn += 1
            continue
        samples.append(score_all(y[r], {name: s[r] for name, s in scores.items()}, cutoffs))
    out = {}
    for (name, what), value in score_all(y, scores, cutoffs).items():
        low, high = np.quantile([s[name, what] for s in samples], [0.05, 0.95])
        out.setdefault(name, {})[what] = {"value": value, "ci90": [float(low), float(high)]}
    return out, redrawn


def test_1(gain, low):
    """Is the image model better?"""
    return bool(gain >= MIN_GAIN - EPS and low > EPS)


def method_to_test(test_1_passed):
    """Tests 2 and 3 use this method. It depends only on test 1."""
    return "image" if test_1_passed else "measurements"


def test_2(catch, catch_low, false, false_high):
    """Is it good enough?"""
    return bool(catch >= MIN_CATCH - EPS and catch_low >= MIN_CATCH_LOW - EPS
                and false <= MAX_FALSE + EPS and false_high <= MAX_FALSE_HIGH + EPS)


def test_3(size_bytes, median_ms):
    """Is it small and fast enough?"""
    return bool(size_bytes <= MAX_BYTES and median_ms <= MAX_MS)
