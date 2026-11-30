"""Checks on made-up data (1 to 4 in PRD.md). No real photos or labels are used here."""
import io
import json
import math
import stat
import zipfile

import numpy as np
import torch
from PIL import Image, ImageDraw

import core
import data
import model

# Made-up shapes, with the centre at (0, 0). The points are in the same order as core.NAMES.
SHAPES = {
    "towel": [(-1, -.7), (1, -.7), (1, .7), (-1, .7)],
    "shorts": [(-.8, -1), (.8, -1), (1, 1), (.2, 1), (0, .1), (-.2, 1), (-1, 1)],
    "tshirt": [(-.5, -1), (-.2, -1), (.2, -1), (.5, -1), (1, -.5), (.85, -.2), (.5, -.3), (.5, 1), (-.5, 1), (-.5, -.3),
               (-.85, -.2), (-1, -.5)],
}


def make_item(kind, points, visible=None, box=None, outline=None, place=1, path="a", labelled=None):
    points = np.array(points, dtype=float)
    visible = np.ones(len(points), dtype=bool) if visible is None else np.array(visible)
    low, high = points.min(axis=0), points.max(axis=0)
    return {"kind": kind, "points": points, "visible": visible, "labelled": visible.copy() if labelled is None else np.array(labelled),
            "box": np.concatenate([low, high - low]) if box is None else np.array(box, dtype=float), "hull": points.copy(),
            "outline": np.ones((64, 64), dtype=bool) if outline is None else outline, "place": place, "path": path}


# ---------------- 1. examples worked out by hand ----------------
def order_examples():
    box = (0, 0, 10, 10)
    corners = np.array([(0, 0), (10, 0), (10, 10), (0, 10)], dtype=float)  # clockwise from the top left
    anticlockwise, clockwise = corners[[2, 1, 0, 3]], corners[[2, 3, 0, 1]]
    shirt, shorts = np.full((12, 2), 5.0), np.full((7, 2), 5.0)
    shirt[core.NAMES["tshirt"].index("waist_left")], shirt[core.NAMES["tshirt"].index("waist_right")] = (0, 10), (10, 10)
    shorts[core.NAMES["shorts"].index("waist_left")], shorts[core.NAMES["shorts"].index("waist_right")] = (10, 0), (0, 0)
    towel_names = core.valid_namings("towel")
    square = make_item("towel", corners)
    reversed_points = corners[[3, 2, 1, 0]]
    return {
        "towel order starts at the top left, then goes to the top right":
            np.array_equal(anticlockwise[core.order_rule("towel", anticlockwise, box)], corners)
            and np.array_equal(clockwise[core.order_rule("towel", clockwise, box)], corners),
        "T-shirt order uses the bottom left":
            core.order_rule("tshirt", shirt, box) == list(range(12))
            and core.order_rule("tshirt", shirt[core.swap_sides("tshirt")], box) == core.swap_sides("tshirt"),
        "shorts order uses the top left":
            core.order_rule("shorts", shorts, box) == core.swap_sides("shorts")
            and core.order_rule("shorts", shorts[core.swap_sides("shorts")], box) == list(range(7)),
        "towels have 8 valid namings, and neighbours stay neighbours":
            len({tuple(n) for n in towel_names}) == 8 and towel_names[0] == [0, 1, 2, 3]
            and all((n[i] - n[i - 1]) % 4 in (1, 3) for n in towel_names for i in range(4)),
        "left and right swap, but the crotch doesn't move":
            core.swap_sides("shorts")[4] == 4 and core.swap_sides("shorts")[0] == 1 and core.swap_sides("tshirt")[0] == 3
            and all([core.swap_sides(k)[i] for i in core.swap_sides(k)] == list(range(len(core.NAMES[k]))) for k in ("shorts", "tshirt")),
        "each heatmap belongs to one key point":
            [core.START[k] for k in core.KINDS] == [0, 4, 11] and sum(len(n) for n in core.NAMES.values()) == core.HEATMAPS,
        "there are 4, 5 and 7 measurements": [len(core.PAIRS[k]) for k in core.KINDS] == [4, 5, 7],
        "a valid name swap isn't a mistake": core.score_photo(square, reversed_points)["hits"] == 4,
        "names can be made to match exactly": core.score_photo(square, reversed_points, exact_names=True)["hits"] == 0,
    }


def score_examples():
    flat = np.array([(0, 0), (100, 0), (100, 50), (0, 50)], dtype=float)
    item = make_item("towel", flat)
    five, twelve = flat.copy(), flat.copy()
    five[1], twelve[1] = (105, 0), (112, 0)
    hidden = make_item("towel", flat, visible=[True, False, True, True])
    thin, limit = flat * [1, 0.18], flat * [1, 0.2]  # 9 and 10 pixels high
    near, far = np.array([(0, 0), (30, 0), (30, 40), (0, 40)], dtype=float), None
    far = near + [2.6, 0]
    table = core.make_table([item, item], [five, twelve])
    none_visible = make_item("towel", flat, visible=[False] * 4)
    few = {"kind": np.array([0, 0, 1]), "hits": np.array([1, 1, 1]), "visible": np.array([2, 2, 4])}

    # 20 photos of each type need attention. They have lower confidence.
    kinds, need = np.repeat([0, 1, 2], 40), np.tile([True] * 20 + [False] * 20, 3)
    attention = {"kind": kinds, "measured": np.ones(120, dtype=int), "attention": need}
    confidence = np.where(need, 0.2, 0.8)
    one_fewer = {**attention, "measured": np.where(np.arange(120) == 0, 0, 1)}
    missing = {"kind": np.array([0, 0]), "measured": np.array([1, 1]), "attention": np.array([True, False])}
    places = np.arange(120) % 8
    values = iter([float("nan")] + [0.5] * 100)
    return {
        "a point exactly 5% of the diagonal away is a hit": core.score_photo(make_item("towel", near), near + [2.5, 0])["hits"] == 4,
        "a point further away is a miss": core.score_photo(make_item("towel", near), far)["hits"] == 0,
        "a measurement exactly 5% off is close": table["close"].tolist() == [4, 3],
        "a measurement 12% off needs attention": table["attention"].tolist() == [False, True] and table["within_10"].tolist() == [4, 3],
        "hidden points and their measurements aren't scored":
            core.score_photo(hidden, flat)["visible"] == 3 and len(core.score_photo(hidden, flat)["errors"]) == 2,
        "distances under 10 pixels are left out":
            core.score_photo(make_item("towel", thin), thin)["too_short"] == 2
            and core.score_photo(make_item("towel", limit), limit)["too_short"] == 0,
        "a photo with no visible points isn't scored": core.score_photo(none_visible, flat) == {"hits": 0, "visible": 0, "errors": [], "too_short": 0},
        "each type counts equally, and missing types are handled":
            abs(core.hit_rate(few, need_all=False) - (0.5 + 0.25) / 2) < 1e-9 and np.isnan(core.hit_rate(few)),
        "low confidence that finds every photo needing attention has an AUC of 1": core.attention_auc(attention, confidence) == 1.0,
        "the AUC can't be calculated if a type is missing": np.isnan(core.attention_auc(missing, np.array([0.1, 0.9]))),
        "20 photos of each kind are enough, but 19 aren't": core.attention_counts(attention)[1] and not core.attention_counts(one_fewer)[1],
        "an interval draws again when a result can't be calculated":
            core.interval(lambda rows: next(values), places, reps=100) == ([0.5, 0.5], 1),
    }


def method_examples():
    left = np.array([(0, 0), (10, 0), (10, 10), (0, 10)], dtype=float)
    shifted = left + [2, 0]
    shapes = core.average_shapes([make_item("towel", left, box=(0, 0, 10, 10)), make_item("towel", shifted, box=(0, 0, 10, 10))])
    hidden = core.average_shapes([make_item("towel", left, box=(0, 0, 10, 10)),
                                  make_item("towel", shifted, box=(0, 0, 10, 10), visible=[False, True, True, True])])

    corner = np.zeros((64, 64), dtype=bool)
    corner[:, :20] = corner[50:, :] = True
    inner = np.array([(1, 2), (9, 2), (9, 8), (1, 8)], dtype=float)
    closest = core.ClosestOutline([make_item("towel", left, box=(0, 0, 10, 10), path="b"),
                                   make_item("towel", inner, box=(0, 0, 10, 10), outline=corner, path="a")])
    test_item = make_item("towel", left, box=(100, 100, 20, 20), outline=corner[:, ::-1])
    mirrored = np.array([(118, 104), (102, 104), (102, 116), (118, 116)], dtype=float)
    unlabelled = core.ClosestOutline([make_item("towel", left * 0.5, box=(0, 0, 10, 10), visible=[True] * 4, labelled=[False] * 4, path="a")])

    target = model.draw_targets(np.array([[101.0, 41.0]]), "cpu").numpy()[0]
    point, peak = model.find_point(target)
    edge_point, _ = model.find_point(model.draw_targets(np.array([[1.0, 1.0]]), "cpu").numpy()[0])
    empty_point, _ = model.find_point(np.zeros((128, 256)))
    return {
        "the average shape is an average of positions in the box": np.allclose(shapes["towel"][:, 0], [0.1, 1.1, 1.1, 0.1]),
        "hidden points aren't used in the average shape": np.allclose(hidden["towel"][:, 0], [0.0, 1.1, 1.1, 0.1]),
        "the closest outline can be mirrored": np.allclose(closest.predict(test_item), mirrored),
        "points without a label use the average shape":
            np.allclose(unlabelled.predict(make_item("towel", left, box=(0, 0, 10, 10))), left * 0.5),
        "a heatmap's peak is turned back into a photo position":
            target.shape == (128, 256) and target[20, 50] == 1.0 and np.allclose(point, [101, 41], atol=1e-4) and peak == 1.0,
        "peaks at the edge and empty heatmaps work": (edge_point >= 0).all() and (edge_point <= 5).all() and np.allclose(empty_point, [1, 1]),
        "training places are paired: 1 and 4, 2 and 5, 3 and 6": core.place_folds([6, 5, 4, 3, 2, 1, 1]) == [(1, 4), (2, 5), (3, 6)],
    }


def rule_examples():
    simple = dict.fromkeys(range(8), 0.5)
    seven = {p: 0.6 if p < 7 else 0.4 for p in range(8)}
    six, five = ({p: 0.7 if p < n else 0.5 for p in range(8)} for n in (6, 5))

    def photo(kind, place, split, visible=True):
        return {**make_item(kind, SHAPES[kind], visible=[visible] * len(SHAPES[kind]), place=place), "split": split}

    # Two of each type in each place: one from the authors' training photos, and one from their validation photos.
    full = [photo(kind, place, split) for kind in core.KINDS for place in range(1, 7) for split in ("train", "val")]
    full_counts, full_ok = core.training_groups(full)

    def groups_ok(keep):
        return core.training_groups([i for i in full if keep(i)])[1]

    hidden_shorts = [photo(i["kind"], i["place"], i["split"], i["kind"] != "shorts" or i["place"] not in (1, 4)) for i in full]
    return {
        "all six place groups and both of the authors' groups are checked":
            full_ok and len(full_counts) == 8 and full_counts["places 1 and 4 held out"] == {"towel": 16, "shorts": 28, "tshirt": 48}
            and full_counts["authors' validation photos"] == {"towel": 24, "shorts": 42, "tshirt": 72},
        "a type can be missing from one place, but not from both held-out places":
            groups_ok(lambda i: i["kind"] != "shorts" or i["place"] != 1)
            and not groups_ok(lambda i: i["kind"] != "shorts" or i["place"] not in (1, 4)),
        "a type can't be missing from all the other places": not groups_ok(lambda i: i["kind"] != "shorts" or i["place"] in (1, 4)),
        "a type can't be missing from the authors' training or validation photos":
            not groups_ok(lambda i: i["kind"] != "shorts" or i["split"] != "val")
            and not groups_ok(lambda i: i["kind"] != "shorts" or i["split"] != "train"),
        "hidden points don't count, and there must be six places":
            not core.training_groups(hidden_shorts)[1] and not groups_ok(lambda i: i["place"] != 6),
        "ties between numbers of epochs keep the smaller one": core.best_epochs({10: 0.5, 20: 0.7, 40: 0.7}) == 20,
        "the nine options are right, and only 10 and 320 epochs are at the ends of the range":
            core.EPOCH_OPTIONS == [10, 20, 40, 60, 80, 120, 160, 240, 320]
            and [e for e in core.EPOCH_OPTIONS if not core.inside_range(e)] == [10, 320],
        "the average shape is used if the simple methods tie":
            core.better_simple({"average_shape": 0.5, "closest_outline": 0.5}) == "average_shape"
            and core.better_simple({"average_shape": 0.5, "closest_outline": 0.6}) == "closest_outline",
        "wins are counted by place, but ties and missing results don't count":
            core.wins(seven, simple) == 7 and core.wins({1: 0.5, 2: float("nan")}, {1: 0.5, 2: 0.4}) == 0,
        "test 1 passes at exactly 10 points and 7 places": core.test_1(0.10, 7),
        "test 1 fails if either is too low": not core.test_1(0.099, 8) and not core.test_1(0.3, 6),
        "test 2 passes at exactly 80% and 6 places with 70%": core.test_2(0.80, six),
        "test 2 fails if either is too low":
            not core.test_2(0.799, six) and not core.test_2(0.9, five) and not core.test_2(0.9, {**six, 0: float("nan")}),
        "test 3 passes at 0.70 if the interval is above 0.60": core.test_3(True, 0.70, 0.601),
        "test 3 fails if the AUC, interval or number of photos is too low":
            not core.test_3(True, 0.699, 0.65) and not core.test_3(True, 0.8, 0.60) and not core.test_3(False, 0.9, 0.8),
    }


def encode_counts(counts):
    """COCO's compressed run lengths, written for this check only."""
    text = ""
    for i, value in enumerate(counts):
        x = value - counts[i - 2] if i > 2 else value
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = x != -1 if c & 0x10 else x != 0
            text += chr((c | 0x20 if more else c) + 48)
    return text


def outline_examples():
    mask = np.zeros((256, 512), dtype=bool)
    mask[10:20, 5:25] = True
    flat = mask.ravel(order="F")
    counts = [int(c) for c in np.diff(np.concatenate([[0], np.flatnonzero(np.diff(flat.astype(int))) + 1, [len(flat)]]))]
    box, hull, outline = data.outline_details(mask)

    def fails(segmentation):
        try:
            data.read_mask(segmentation, 512, 256)
        except ValueError:
            return True
        return False

    polygon = [[5, 10, 24, 10, 24, 19, 5, 19]]
    return {
        "run lengths are read, compressed or not":
            np.array_equal(data.read_mask({"size": [256, 512], "counts": counts}, 512, 256), mask)
            and np.array_equal(data.read_mask({"size": [256, 512], "counts": encode_counts(counts)}, 512, 256), mask),
        "run lengths survive being compressed": data.decode_counts(encode_counts([5, 100, 3, 70000, 1, 2])) == [5, 100, 3, 70000, 1, 2],
        "polygon outlines are read": np.array_equal(data.read_mask(polygon, 512, 256), mask),
        "outlines that don't fit the photo are rejected":
            fails({"size": [256, 512], "counts": counts[:-1]}) and fails({"size": [512, 256], "counts": counts}),
        "the box and shape come from the outline":
            box.tolist() == [5, 10, 20, 10] and outline.all() and outline.shape == (64, 64)
            and {tuple(p) for p in hull.tolist()} == {(5, 10), (25, 10), (25, 20), (5, 20)},
    }


def small_zip(leave_out=(), bad_photo=None):
    """A made-up dataset: one label file and one photo for each group. The shorts are in a ZIP inside the main one."""
    outer_bytes, inner_bytes = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(outer_bytes, "w") as outer, zipfile.ZipFile(inner_bytes, "w") as inner:
        for name in ("towels", "shorts", "tshirts"):
            for split in ("train", "val", "test"):
                z = inner if name == "shorts" else outer
                base, photo = f"{name}-{split}_resized_512x256", f"{split}/location_1/{name}/{split}.png"
                listed = bad_photo if bad_photo and (name, split) == ("towels", "train") else photo
                if f"{name}-{split}.json" not in leave_out:
                    z.writestr(f"{base}/{name}-{split}.json", json.dumps({"images": [{"file_name": listed}]}))
                if photo not in leave_out:
                    z.writestr(f"{base}/{photo}", b"made-up photo")
        outer.writestr("README.txt", "not needed")
        inner.close()
        outer.writestr("shorts.zip", inner_bytes.getvalue())
    outer_bytes.seek(0)
    return outer_bytes


def zip_examples():
    good, problems = data.open_zips(small_zip())
    wanted, chosen_problems = data.choose_files(good)

    def problem_with(**changes):
        return data.choose_files(data.open_zips(small_zip(**changes))[0])[1]

    def bad_entry(name, mode=0, flags=0):
        entry = zipfile.ZipInfo(name)
        entry.external_attr, entry.flag_bits = mode << 16, flags
        return data.entry_problems([entry])

    unsafe = ["../a.png", "/a.png", "C:/a.png", "a\\b.png", "a//b.png", "./a.png", "NUL.png", "a./b.png", "a /b.png", ""]
    return {
        "only the label files and the photos they name are chosen, including from a ZIP inside":
            not problems and not chosen_problems and len(good) == 2 and len(wanted) == 18
            and "shorts-val/labels.json" in wanted and "towel-test/test/location_1/towels/test.png" in wanted,
        "unsafe paths are rejected": data.is_safe("a/location_1/b.png") and not any(data.is_safe(p) for p in unsafe),
        "links, encrypted files and unsafe entries are found":
            bool(bad_entry("a.png", stat.S_IFLNK | 0o777)) and bool(bad_entry("a.png", flags=1)) and bool(bad_entry("../a.png"))
            and not bad_entry("a.png", stat.S_IFREG | 0o644) and bool(data.entry_problems([zipfile.ZipInfo("a"), zipfile.ZipInfo("A")])),
        "a missing photo or label file is found":
            any("isn't in the ZIP" in p for p in problem_with(leave_out=("train/location_1/towels/train.png",)))
            and any("exactly one label file" in p for p in problem_with(leave_out=("shorts-test.json",))),
        "a label file can't name a photo outside its folder": any("unsafe path" in p for p in problem_with(bad_photo="../../secret.png")),
        "the place is read from the photo's path":
            data.PLACE.search("test/location_12/tshirt/a.png").group(1) == "12" and data.PLACE.search("test/kitchen/a.png") is None,
    }


# ---------------- 2. random changes ----------------
def random_changes():
    """Each made-up photo has one bright square. Its position must move with the matching point."""
    rng = np.random.default_rng(42)
    worst, compared, outside, wrong_order, total = 0.0, 0, 0, 0, 0
    for n in range(300):
        kind = core.KINDS[n % 3]
        turn, size = rng.uniform(-math.pi, math.pi), rng.uniform(30, 60)
        c, s = math.cos(turn), math.sin(turn)
        points = np.array(SHAPES[kind]) @ np.array([[c, s], [-s, c]]) * size + [rng.uniform(150, 360), rng.uniform(100, 156)]
        points = np.floor(points) + 0.5  # the centre of a pixel
        visible = rng.random(len(points)) < 0.8
        visible[0] = True
        A, b, moved, moved_visible = model.random_change(rng, kind, points, visible, points)
        total += 1
        outside += not ((moved[moved_visible] >= 0) & (moved[moved_visible] < model.SIZE)).all()
        edge = np.clip(points @ A.T + b, 0, model.SIZE)
        box = np.concatenate([edge.min(axis=0), edge.max(axis=0) - edge.min(axis=0)])
        wrong_order += core.order_rule(kind, moved, box) != list(range(len(points)))

        expected = A @ points[0] + b
        if (expected > 8).all() and (expected < model.SIZE - 8).all():
            photo = torch.zeros((1, 1, core.HEIGHT, core.WIDTH))
            x, y = np.floor(points[0]).astype(int)
            photo[0, 0, y - 2:y + 3, x - 2:x + 3] = 1.0
            changed = model.change_photos(photo, [(A, b)])[0, 0].numpy()
            rows, cols = np.indices(changed.shape)
            found = np.array([((cols + 0.5) * changed).sum(), ((rows + 0.5) * changed).sum()]) / changed.sum()
            worst = max(worst, float(np.linalg.norm(found - expected)))
            compared += 1
    return {"changes": total, "positions_compared": compared, "largest_difference_in_pixels": round(worst, 4),
            "changes_with_a_visible_point_outside": int(outside), "changes_in_the_wrong_order": int(wrong_order)}


# ---------------- 3 and 4. made-up towels ----------------
def made_up_towels(rng, n):
    """Towels that stand out from their background, turned by up to 5 degrees."""
    items, photos = [], np.empty((n, 3, core.HEIGHT, core.WIDTH), dtype=np.uint8)
    for i in range(n):
        dark, light = rng.integers(0, 80, 3), rng.integers(160, 236, 3)
        background, colour = (dark, light) if rng.random() < 0.5 else (light, dark)
        half = np.array([rng.uniform(60, 120), rng.uniform(40, 75)])
        turn = math.radians(rng.uniform(-5, 5))
        c, s = math.cos(turn), math.sin(turn)
        corners = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * half @ np.array([[c, s], [-s, c]])
        reach = np.abs(corners).max(axis=0) + 5
        corners = corners + rng.uniform(reach, model.SIZE - reach)
        image = Image.new("RGB", (core.WIDTH, core.HEIGHT), tuple(int(v) for v in background))
        ImageDraw.Draw(image).polygon([tuple(map(float, p)) for p in corners], fill=tuple(int(v) for v in colour))
        noisy = np.asarray(image).astype(int) + rng.integers(-15, 16, (core.HEIGHT, core.WIDTH, 3))
        photos[i] = np.clip(noisy, 0, 255).astype(np.uint8).transpose(2, 0, 1)
        item = make_item("towel", corners, path=str(i))
        item["points"] = corners[core.order_rule("towel", corners, item["box"])]
        items.append(item)
    return items, torch.from_numpy(photos)


def learn_made_up_towels(shuffle):
    rng = np.random.default_rng(42)
    train, train_photos = made_up_towels(rng, 300)
    new, new_photos = made_up_towels(rng, 100)
    if shuffle:
        train = [train[i] for i in rng.permutation(len(train))]  # the photos stay in the same order
    net, _ = model.train(train, train_photos, epochs=15)
    return core.hit_rate(core.make_table(new, model.predict(net, new, new_photos)[0]), need_all=False)


def run_all(report):
    examples = {**order_examples(), **score_examples(), **method_examples(), **rule_examples(), **outline_examples(), **zip_examples()}
    failed = [name for name, ok in examples.items() if not ok]
    report("1. Examples worked out by hand", not failed,
           {"correct": len(examples) - len(failed), "of": len(examples), "failed": failed})

    r = random_changes()
    report("2. Random changes",
           r["positions_compared"] >= 100 and r["largest_difference_in_pixels"] <= 1.5
           and r["changes_with_a_visible_point_outside"] == r["changes_in_the_wrong_order"] == 0, r)

    rate = learn_made_up_towels(shuffle=False)
    report("3. Made-up towels it can learn", rate >= 0.90, {"hit_rate": rate})

    rate = learn_made_up_towels(shuffle=True)
    report("4. Made-up towels with shuffled labels", rate <= 0.20, {"hit_rate": rate})
