"""Checks on made-up data (1 to 3 in PRD.md). No real photos are used here."""
import math

import numpy as np
from PIL import Image, ImageDraw

import archive
import core


# ---------------- 1. examples worked out by hand ----------------
def example_entries():
    """An archive list with the right number of photos and label files. Each one is 10 bytes."""
    entries = [("SP_MVDataset/Subset A/Videos/Batch_01.avi", 5_000_000, True, False)]
    for group, info in archive.GROUPS.items():
        for i in range(info["photos"]):
            video, frame = i % info["videos"] + 1, i // info["videos"] + 1
            for folder, kind in (("Images", "png"), ("Labels", "json")):
                entries.append((f"SP_MVDataset/Subset {group}/{folder}/Batch_{video:02}_Frame_{frame:03}.{kind}", 10, True, False))
    return entries


def archive_examples():
    entries = example_entries()
    wanted, problems = archive.choose_files(entries)
    first = entries[1]

    def found_problem(new_entries, text):
        return any(text in p for p in archive.choose_files(new_entries)[1])

    safe = "SP_MVDataset/Subset A/Images/Batch_01_Frame_001.png"
    unsafe = ["../" + safe, "/" + safe, "C:/" + safe, "a\\" + safe, "a//" + safe, "./" + safe, "NUL/" + safe, "a./" + safe, "a /" + safe, ""]
    return {
        "grades are read from labels":
            [archive.parse_grade(x) for x in ("Grade 1", "grade_2", "3", "Grade 4", "good", "12", 2)] == [1, 2, 3, None, None, None, 2],
        "file names give the group, type, video and frame":
            archive.parse_name("SP_MVDataset/Subset A/Images/Batch_01_Frame_002.png") == ("A", "photo", 1, 2)
            and archive.parse_name("Subset_B/Labels/Batch_20_Frame_039.json") == ("B", "label", 20, 39),
        "other files aren't taken out":
            archive.parse_name("SP_MVDataset/Subset A/Videos/Batch_01.avi") is None
            and archive.parse_name("Subset A/Images/Batch_01_Frame_001.json") is None
            and archive.parse_name("Subset A/Sweetpotato Sampling Datasheet.docx") is None,
        "a normal path is safe": archive.is_safe(safe),
        "unsafe paths are rejected": not any(archive.is_safe(p) for p in unsafe),
        "only photos and label files are chosen": len(wanted) == 2 * 1400 and not problems and sum(wanted.values()) == 28_000,
        "a missing file is found": found_problem(entries[:1] + entries[2:], "expected 1168"),
        "a repeated file is found": found_problem(entries + [first], "more than once"),
        "a link is found": found_problem([(n, s, n != first[0], n == first[0]) for n, s, _, _ in entries], "regular file"),
        "an unsafe photo path is found": found_problem([("../" + first[0], *first[1:])] + entries[2:], "unsafe path"),
        "more than 10 GB is found": found_problem([(n, 4_000_000, f, l) for n, _, f, l in entries], "10 GB"),
        "an exact copy in two videos is found":
            archive.copies_between_videos({"x": {("A", 1)}, "y": {("A", 1)}}, {"x": {("B", 1)}}) == 1
            and archive.copies_between_videos({"x": {("A", 1)}}, {"y": {("B", 1)}}) == 0,
    }


def outline_examples():
    square = [[10, 10], [50, 10], [50, 50], [10, 50]]
    label = {"shapes": [
        {"label": "Grade 1", "points": square, "shape_type": "polygon"},
        {"label": "Grade 2", "points": [[-5, 10], [50, 10], [50, 50], [10, 50]], "shape_type": "polygon"},
        {"label": "Grade 3", "points": square[:2], "shape_type": "polygon"},
        {"label": "Grade 3", "points": square, "shape_type": "circle"},
        {"label": "Grade 1", "points": [[0, 0], [9, 0], [9, 9], [0, 9]], "shape_type": "polygon"},
        {"label": "mystery", "points": square, "shape_type": "polygon"}]}
    used, counts, unknown = archive.read_outlines(label, 100, 60)
    return {
        "usable outlines are kept, with their grades": [g for _, g in used] == [1, 2],
        "points outside the photo are moved to its edge": counts["points_moved"] == 1 and used[1][0][0].tolist() == [0, 10],
        "unusable outlines are left out": counts["outlines"] == 6 and counts["left_out"] == 3,
        "unknown grades are reported": counts["unknown_grades"] == 1 and unknown == {"mystery"},
    }


def view_examples():
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, (200, 300, 3), dtype=np.uint8)
    points = np.array([[100.0, 60.0], [200.0, 60.0], [200.0, 110.0], [100.0, 110.0]])
    view, mask = core.cut_out(Image.fromarray(pixels), points)
    changed = np.zeros_like(pixels)
    changed[60:111, 100:201] = pixels[60:111, 100:201]
    changed_view, changed_mask = core.cut_out(Image.fromarray(changed), points)

    angle = math.radians(30)
    turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    rectangle = np.array([[0.0, 0.0], [40.0, 0.0], [40.0, 20.0], [0.0, 20.0]]) @ turn
    l_shape = np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 2.0], [2.0, 2.0], [2.0, 4.0], [0.0, 4.0]])
    colours = core.to_lab(np.array([[[255, 255, 255], [255, 0, 0], [0, 0, 0]]], dtype=np.uint8))[0]

    flat = np.full((20, 100), 60.0)
    spot = flat.copy()
    spot[5:15, 20:40] = 30.0
    everywhere = np.ones((20, 100), dtype=bool)
    flat_lab = np.stack([flat, flat * 0 + 5, flat * 0 - 7], axis=-1)
    big, small = np.zeros((224, 224), dtype=bool), np.zeros((224, 224), dtype=bool)
    big[50:150, 50:150] = True
    small[50:70, 50:70] = True
    return {
        "a view is 224x224, with grey outside the outline":
            view.shape == (224, 224, 3) and (view[0] == 128).all() and (view[-1] == 128).all(),
        "the mask covers the outline": abs(mask.mean() - 51 / 101) < 0.01,
        "changing only the background doesn't change the view or the measurements":
            np.array_equal(view, changed_view) and np.array_equal(mask, changed_mask)
            and core.measurements(view, mask, points) == core.measurements(changed_view, changed_mask, points),
        "there are 22 measurements": len(core.measurements(view, mask, points)) == 22,
        "shape of a turned 40x20 rectangle": np.allclose(core.shape_numbers(rectangle), [2.0, 1.0]),
        "area divided by convex hull area for an L shape": abs(core.shape_numbers(l_shape)[1] - 12 / 14) < 1e-9,
        "colours for white, red and black":
            np.allclose(colours, [[100, 0, 0], [53.24, 80.09, 67.20], [0, 0, 0]], atol=0.05),
        "colour numbers for a flat colour":
            np.allclose(core.colour_numbers(flat_lab, everywhere), [60, 0, 60, 60, 5, 0, 5, 5, -7, 0, -7, -7]),
        "a flat surface has no texture": np.allclose(core.texture_numbers(flat, everywhere), 0, atol=1e-4),
        "dark spots are measured": abs(core.texture_numbers(spot, everywhere)[6] - 0.1) < 1e-9
            and core.texture_numbers(spot, everywhere)[7] == 0.0,
        "light spots are measured": abs(core.texture_numbers(90 - spot, everywhere)[7] - 0.1) < 1e-9,
        "pixels near the outline aren't measured": int(core.well_inside(big).sum()) == 90 * 90,
        "if too few pixels are left, all pixels inside are measured": int(core.well_inside(small).sum()) == 400,
    }


def rule_examples():
    ten = np.array([1] * 10 + [0] * 4)
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.95, 0.1, 0.06, 0.01])
    cutoff = core.choose_cutoff(ten, scores)

    def counts(good, defective, good_videos, defective_videos):
        y = np.array([0] * good + [1] * defective)
        videos = np.concatenate([np.arange(good) % good_videos, 100 + np.arange(defective) % defective_videos])
        return core.enough(y, videos)[1]

    # One video has only good views and the other only defective ones, so some resamples have just one label.
    y, videos = np.array([0, 0, 1, 1]), np.array([1, 1, 2, 2])
    perfect = np.array([0.1, 0.2, 0.8, 0.9])
    result, redrawn = core.compare(y, videos, {"image": perfect, "measurements": 1 - perfect},
                                   {"image": 0.5, "measurements": 0.5}, reps=50)
    return {
        "the cut-off is the highest one that catches 90%": cutoff == 0.1 and core.caught(ten, scores, cutoff) == 0.9,
        "90% is rounded up": core.choose_cutoff(np.ones(11, dtype=int), np.arange(11) / 10) == 0.1,
        "scores at or above the cut-off are flagged": core.wrongly_flagged(ten, scores, cutoff) == 0.5,
        "ties between settings keep the smaller one": core.best_setting({1: 0.7, 2: 0.8, 3: 0.8}) == 2,
        "a setting at either end is spotted":
            core.inside_range(2, [1, 2, 3]) and not core.inside_range(1, [1, 2, 3]) and not core.inside_range(3, [1, 2, 3]),
        "enough data: 100 views of each kind, and 8 videos with each": counts(100, 100, 8, 8),
        "not enough data":
            not counts(99, 100, 8, 8) and not counts(100, 99, 8, 8) and not counts(100, 100, 7, 8) and not counts(100, 100, 8, 7),
        "scores and their interval":
            result["image"]["auc"] == {"value": 1.0, "ci90": [1.0, 1.0]} and result["gain"]["auc"]["value"] == 1.0
            and result["image"]["caught"]["value"] == 1.0 and result["image"]["wrongly_flagged"]["value"] == 0.0,
        "resamples with one label are drawn again": redrawn > 0,
        "test 1 passes at exactly 0.03": core.test_1(0.03, 0.001),
        "test 1 fails if the gain is too small or its interval includes zero": not core.test_1(0.029, 0.01) and not core.test_1(0.1, 0.0),
        "the image model is used only if test 1 passes":
            core.method_to_test(True) == "image" and core.method_to_test(False) == "measurements",
        "test 2 passes at its exact limits": core.test_2(0.80, 0.70, 0.30, 0.40),
        "test 2 fails if any limit is missed":
            not core.test_2(0.79, 0.75, 0.2, 0.3) and not core.test_2(0.9, 0.69, 0.2, 0.3)
            and not core.test_2(0.9, 0.8, 0.31, 0.35) and not core.test_2(0.9, 0.8, 0.2, 0.41),
        "test 3 passes at its exact limits": core.test_3(10_000_000, 50.0),
        "test 3 fails if either limit is missed": not core.test_3(10_000_001, 10.0) and not core.test_3(1000, 50.1),
    }


# ---------------- 2. planted repeats ----------------
def planted_repeats():
    """100 made-up videos, each with its own pattern, a random label and 10 nearly identical frames."""
    rng = np.random.default_rng(42)
    videos, frames = np.repeat(np.arange(100), 10), np.arange(1000)
    y = rng.permutation([0] * 50 + [1] * 50)[videos]
    x = rng.normal(size=(100, 200))[videos] + rng.normal(scale=0.05, size=(1000, 200))
    return {name: core.cross_validate(lambda: core.ImageModel(1), x, y, core.make_folds(y, groups))[0]
            for name, groups in (("random_frames", frames), ("separate_videos", videos))}


# ---------------- 3. planted damage ----------------
def made_up_view(rng, shade, defective):
    """An oval sweetpotato on a random background. Only defective ones have dark spots."""
    size = (320, 240)
    photo = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    centre, radius = (160, 120), (int(rng.integers(90, 130)), int(rng.integers(45, 65)))
    turns = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    points = np.stack([centre[0] + radius[0] * np.cos(turns), centre[1] + radius[1] * np.sin(turns)], axis=1)
    draw = ImageDraw.Draw(photo)
    draw.polygon([tuple(map(float, p)) for p in points], fill=tuple(int(c) for c in shade))
    if defective:
        for _ in range(int(rng.integers(6, 11))):
            turn, distance, r = rng.uniform(0, 2 * math.pi), rng.uniform(0, 0.7), int(rng.integers(5, 10))
            x, y = centre[0] + distance * radius[0] * math.cos(turn), centre[1] + distance * radius[1] * math.sin(turn)
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(45, 25, 20))
    noisy = np.clip(np.asarray(photo).astype(int) + rng.integers(-8, 9, (size[1], size[0], 3)), 0, 255)
    return Image.fromarray(noisy.astype(np.uint8)), points


def planted_damage(image_numbers):
    """15 made-up videos with 16 views each. Each video has a slightly different colour and brightness."""
    rng = np.random.default_rng(42)
    views, rows, y, videos = [], [], [], []
    for video in range(15):
        shade = np.clip(np.array([175, 105, 70]) * rng.uniform(0.85, 1.15) + rng.integers(-10, 11, 3), 0, 255)
        for i in range(16):
            photo, points = made_up_view(rng, shade, defective=i % 2 == 1)
            view, mask = core.cut_out(photo, points)
            views.append(view)
            rows.append(core.measurements(view, mask, points))
            y.append(i % 2)
            videos.append(video)
    y, videos = np.array(y), np.array(videos)
    folds = core.make_folds(y, videos)
    numbers = np.concatenate([image_numbers(views[i:i + 64]) for i in range(0, len(views), 64)])
    return {"image": core.cross_validate(lambda: core.ImageModel(0.01), numbers, y, folds)[0],
            "measurements": core.cross_validate(lambda: core.MeasurementModel(100), np.array(rows), y, folds)[0]}


def run_all(report, image_numbers):
    examples = {**archive_examples(), **outline_examples(), **view_examples(), **rule_examples()}
    failed = [name for name, ok in examples.items() if not ok]
    report("1. Examples worked out by hand", not failed,
           {"correct": len(examples) - len(failed), "of": len(examples), "failed": failed})

    repeats = planted_repeats()
    report("2. Planted repeats", repeats["random_frames"] > 0.90 and 0.25 <= repeats["separate_videos"] <= 0.75, {"auc": repeats})

    damage = planted_damage(image_numbers)
    report("3. Planted damage", damage["image"] > 0.90 and damage["measurements"] > 0.90, {"auc": damage})
