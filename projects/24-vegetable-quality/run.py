"""Can a small model spot damaged sweetpotatoes from a source it hasn't seen? See PRD.md.

First, install py7zr in data/tools/py7zr. The command is in extract-requirements.txt (step 1 in PRD.md).

python -P projects/24-vegetable-quality/run.py --check
    Downloads the dataset (6.8 GB) and MobileNet's weights (about 10 MB) if they aren't already here. Takes out
    only the photos and label files. Runs every check, prints all the results (including failures) and saves
    them to results/check_results.json. It doesn't calculate measurements or score anything for grocery-store
    photos.

python -P projects/24-vegetable-quality/run.py
    The scored run. Repeats every check and stops if any fail, without downloading or taking out files again.
    Then it scores the grocery-store photos once. To redraw the charts without scoring again, run charts.py.

Nothing in the dataset is run.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.casebook import REPO, download, project_dir, raw_dir, results_dir, save_json

os.environ["TORCH_HOME"] = str(REPO / "data" / "torch_cache")  # keeps the weights off C:

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import archive
import charts
import checks
import core

if sys.argv[1:] not in ([], ["--check"]):  # so that a typo can't start the scored run
    sys.exit(f"Not recognised: {sys.argv[1:]}. Use --check, or nothing for the scored run.")
CHECK = sys.argv[1:] == ["--check"]
OUT = results_dir(project_dir(__file__))
SAVED_CHECKS = OUT / ("check_results.json" if CHECK else "scored_run_checks.json")
RAW = raw_dir("sweetpotato")
ARCHIVE, FOLDER = RAW / "SP_MVDataset.7z", RAW / "extracted"
INTERIM = REPO / "data" / "interim" / "24-vegetable-quality"
TRAIN, TEST = "B", "A"
METHODS = {"measurements": (core.MeasurementModel, core.TREE_OPTIONS), "image": (core.ImageModel, core.C_OPTIONS)}

results = []


def report(name, passed, detail):
    print(f"{'PASS' if passed else 'FAIL'}  {name}\n      {json.dumps(detail, default=str)}", flush=True)
    results.append({"check": name, "passed": bool(passed), "detail": detail})


def stop_if_any_failed():
    """Save every result so far, including failures, and stop if any check failed."""
    failed = [r["check"] for r in results if not r["passed"]]
    save_json({"all_passed": not failed, "failed": failed, "results": results}, SAVED_CHECKS)
    if failed:
        print(f"\nSTOPPED: {len(failed)} check(s) failed. The grocery-store photos weren't scored: {failed}")
        sys.exit(1)


# ---------------- the dataset ----------------
def check_archive():
    """Check 4. Returns the photos and label files, with their sizes."""
    if not CHECK and not (ARCHIVE.exists() and FOLDER.exists()):
        sys.exit("The dataset isn't here. Run --check first.")
    if CHECK and not ARCHIVE.exists():
        print("\nDownloading the dataset (6.8 GB). This may take a while.", flush=True)
    path = download(archive.URL, ARCHIVE, timeout=600)
    size = path.stat().st_size
    code = archive.md5(path) if size == archive.SIZE else "not checked, because the size is wrong"
    matches = size == archive.SIZE and code == archive.MD5
    report("4. The archive's size and MD5 code", matches, {"bytes": size, "md5": code})
    stop_if_any_failed()

    wanted, problems = archive.list_archive(path)
    report("4. The archive's file list", not problems,
           {"photos_and_label_files": len(wanted), "bytes": sum(wanted.values()), "problems": problems})
    stop_if_any_failed()

    if FOLDER.exists():
        problems = archive.check_folder(FOLDER, wanted)
    else:
        print("\nTaking out the photos and label files. This may take a while.", flush=True)
        problems = archive.extract(path, wanted, FOLDER)
    report("4. The extracted files", not problems, {"problems": problems})
    stop_if_any_failed()
    return wanted


def check_photos(wanted):
    """Check 5. Returns the views in each group."""
    views, hashes, outlines = {}, [], 0
    for group, info in archive.GROUPS.items():
        views[group], found, problems, group_hashes = archive.read_group(FOLDER, wanted, group)
        hashes.append(group_hashes)
        outlines += found["outlines"]
        report(f"5. {info['name']}: photos and labels", not problems, {**found, "problems": problems})
    copies = archive.copies_between_videos(*hashes)
    report("5. No exact copies between videos or groups", copies == 0, {"copied_photos": copies})
    print(f"INFO  5. Outlines in both groups: {outlines:,} (the dataset says 3,700)")
    results.append({"check": "5. Number of outlines (information only)", "passed": True, "information_only": True,
                    "detail": {"outlines": outlines, "dataset_says": 3700}})
    stop_if_any_failed()
    return views


def labels(views):
    """1 for defective (Grade 2 or 3) and 0 for good (Grade 1). Also each view's video and frame."""
    y = np.array([int(v["grade"] >= 2) for v in views])
    videos = np.array([v["video"] for v in views])
    frames = np.array([f"{v['video']}-{v['frame']}" for v in views])
    return y, videos, frames


def open_photo(path):
    with Image.open(path) as photo:
        return photo.convert("RGB")


def prepare(views):
    """The measurements and the image model's 576 numbers for each view."""
    measured, numbers, batch, photo, opened = [], [], [], None, None
    for i, v in enumerate(views, 1):
        if v["photo"] != opened:
            photo, opened = open_photo(v["photo"]), v["photo"]
        view, mask = core.cut_out(photo, v["points"])
        measured.append(core.measurements(view, mask, v["points"]))
        batch.append(view)
        if len(batch) == 64 or i == len(views):
            numbers.append(image_numbers(batch))
            batch = []
    return {"measurements": np.array(measured), "image": np.concatenate(numbers)}


# ---------------- checks ----------------
image_numbers = core.ImageNumbers()
checks.run_all(report, image_numbers)
stop_if_any_failed()
wanted = check_archive()
views = check_photos(wanted)

y, videos, frames = labels(views[TRAIN])
y_test, videos_test, _ = labels(views[TEST])
for group, (labels_, videos_) in {TRAIN: (y, videos), TEST: (y_test, videos_test)}.items():
    counts, ok = core.enough(labels_, videos_)
    report(f"8. Enough data: {archive.GROUPS[group]['name']}", ok, counts)
stop_if_any_failed()

print("\nPreparing the research-station views. This may take a few minutes.", flush=True)
x = prepare(views[TRAIN])
shuffled = np.random.default_rng(0).permutation(y)
shuffled_folds = core.make_folds(shuffled, videos)
aucs = {name: core.cross_validate(lambda m=model, s=setting: m(s), x[name], shuffled, shuffled_folds)[0]
        for name, model, setting in (("measurements", core.MeasurementModel, 100), ("image", core.ImageModel, 0.01))}
report("6. Shuffled labels", all(0.45 <= a <= 0.55 for a in aucs.values()), {"auc": aucs})

folds = core.make_folds(y, videos)
chosen, video_auc, cutoffs, on_training_group = {}, {}, {}, {}
for name, (model, options) in METHODS.items():
    tried = {o: core.cross_validate(lambda m=model, s=o: m(s), x[name], y, folds) for o in options}
    chosen[name] = core.best_setting({o: auc for o, (auc, _) in tried.items()})
    video_auc[name], held_out = tried[chosen[name]]
    cutoffs[name] = core.choose_cutoff(y, held_out)
    on_training_group[name] = {"caught": core.caught(y, held_out, cutoffs[name]),
                               "wrongly_flagged": core.wrongly_flagged(y, held_out, cutoffs[name])}
    report(f"7. Settings for the {name} method", core.inside_range(chosen[name], options),
           {"best": chosen[name], "research_station_auc": {str(o): round(auc, 4) for o, (auc, _) in tried.items()}})
stop_if_any_failed()

if CHECK:
    print("\nEvery check passed. The grocery-store photos haven't been scored.")
    sys.exit(0)

# ---------------- scored run ----------------
print("\nEvery check passed. Scoring the grocery-store photos for the first time.", flush=True)
models = {name: model(chosen[name]).fit(x[name], y) for name, (model, _) in METHODS.items()}
x_test = prepare(views[TEST])
scores = {name: models[name].score(x_test[name]) for name in METHODS}
compared, redrawn = core.compare(y_test, videos_test, scores, cutoffs)

frame_folds = core.make_folds(y, frames)
frame_auc = {name: core.cross_validate(lambda m=model, s=chosen[name]: m(s), x[name], y, frame_folds)[0]
             for name, (model, _) in METHODS.items()}


# ---------------- file size and speed ----------------
def saved_bytes(name):
    """The total size of everything needed to score a view with this method."""
    folder = INTERIM / name
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    if name == "image":
        torch.save(image_numbers.net.state_dict(), folder / "mobilenet.pt")
        scaler, regression = models[name].model[0], models[name].model[1]
        np.savez(folder / "classifier.npz", mean=scaler.mean_, scale=scaler.scale_, coef=regression.coef_, intercept=regression.intercept_)
    else:
        models[name].model.booster_.save_model(str(folder / "lightgbm.txt"))
    save_json({"cutoff": cutoffs[name]}, folder / "cutoff.json")
    return sum(f.stat().st_size for f in folder.iterdir())


def score_one(name, photo, points):
    view, mask = core.cut_out(photo, points)
    if name == "image":
        return models[name].score(image_numbers([view]))
    return models[name].score(np.array([core.measurements(view, mask, points)]))


def median_ms(name, views_to_time, warm_up=20):
    """Median time per view on one CPU thread. The photo is already loaded."""
    photos = {}
    for v in views_to_time:
        photos.setdefault(v["photo"], None)
    for path in photos:
        photos[path] = open_photo(path)
    times = []
    with threadpool_limits(1):
        for i in range(warm_up):
            v = views_to_time[i % len(views_to_time)]
            score_one(name, photos[v["photo"]], v["points"])
        for v in views_to_time:
            photo = photos[v["photo"]]
            start = time.perf_counter()
            score_one(name, photo, v["points"])
            times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


torch.set_num_threads(1)
timed = views[TEST][:200]
speed = {name: {"bytes": saved_bytes(name), "median_ms": median_ms(name, timed), "views_timed": len(timed)} for name in METHODS}

# ---------------- results ----------------
gain = compared["gain"]["auc"]
first = core.test_1(gain["value"], gain["ci90"][0])
tested = core.method_to_test(first)


def second_and_third(name):
    c, f = compared[name]["caught"], compared[name]["wrongly_flagged"]
    return {"test_2": core.test_2(c["value"], c["ci90"][0], f["value"], f["ci90"][1]),
            "test_3": core.test_3(speed[name]["bytes"], speed[name]["median_ms"])}


grades = np.array([v["grade"] for v in views[TEST]])
by_grade = {name: {f"grade_{g}": float((scores[name][grades == g] >= cutoffs[name]).mean()) for g in (2, 3) if (grades == g).sum() >= 30}
            for name in METHODS}
save_json({"tests": {"test_1": {"auc_gain": gain, "passed": first}, "method_used_for_tests_2_and_3": tested,
                     "test_2": {**{k: compared[tested][k] for k in ("caught", "wrongly_flagged")}, "passed": second_and_third(tested)["test_2"]},
                     "test_3": {**speed[tested], "passed": second_and_third(tested)["test_3"]}},
           "tests_2_and_3_for_each_method": {name: second_and_third(name) for name in METHODS},
           "grocery_store": {name: compared[name] for name in METHODS},
           "grocery_store_average_precision": {name: float(average_precision_score(y_test, s)) for name, s in scores.items()},
           "grocery_store_caught_by_grade": by_grade,
           "views_by_grade": {archive.GROUPS[g]["name"]: {str(k): sum(v["grade"] == k for v in views[g]) for k in (1, 2, 3)} for g in views},
           "auc_by_split": {name: {"random_frames": frame_auc[name], "separate_videos": video_auc[name],
                                   "new_source": compared[name]["auc"]["value"]} for name in METHODS},
           "research_station_at_the_cutoff": on_training_group,
           "settings": chosen, "cutoffs": cutoffs, "size_and_speed": speed, "resamples_drawn_again": redrawn},
          OUT / "metrics.json")

flagged = scores[tested] >= cutoffs[tested]
rng = np.random.default_rng(42)
examples = {}
for kind, rows in (("Defects caught", flagged & (y_test == 1)), ("Defects missed", ~flagged & (y_test == 1)),
                   ("Good, not flagged", ~flagged & (y_test == 0)), ("Good, but flagged", flagged & (y_test == 0))):
    rows = np.flatnonzero(rows)
    for i in sorted(rng.choice(rows, min(3, len(rows)), replace=False).tolist()):
        v = views[TEST][i]
        examples.setdefault(kind, []).append((core.cut_out(open_photo(v["photo"]), v["points"])[0], v["grade"]))
charts.save_examples(examples, INTERIM)

print("\n" + json.dumps(json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))["tests"], indent=2))
charts.draw(OUT, INTERIM)
print("\nSaved metrics.json, two charts and the example photos.")
