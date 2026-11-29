"""Can a small model find and measure key points on clothes it hasn't seen, in places it hasn't seen? See PRD.md.

python -P projects/19-apparel-keypoints/run.py --check
    Runs the checks on made-up data, which include training two small test models. If they pass, it downloads the
    dataset (309 MB) and ResNet-18's weights if they aren't already here, takes out only the photos and label files it
    needs, and checks them. Every check result is printed and saved to results/check_results.json, including
    failures.
    If every check passes, it uses the training photos to choose the number of epochs and train the final models.
    Their fingerprints are saved in results/plan.json, and their weights stay in data/interim/. It doesn't make or
    score any predictions for the test photos. Training needs an NVIDIA graphics card.

python -P projects/19-apparel-keypoints/run.py
    The scored run. Commit results/plan.json first. It repeats the checks, but doesn't download or extract anything
    or train the final models again. It makes sure that the plan is committed and unchanged, and that the saved
    models match it. Then it scores the test photos once. To redraw the charts without scoring again, run charts.py.

Nothing in the dataset is run.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.casebook import REPO, download, project_dir, raw_dir, results_dir, save_json

os.environ["TORCH_HOME"] = str(REPO / "data" / "torch_cache")  # keeps the weights off C:

import numpy as np
import torch

import charts
import checks
import core
import data
import model

if sys.argv[1:] not in ([], ["--check"]):  # so that a typo can't start the scored run
    sys.exit(f"Not recognised: {sys.argv[1:]}. Use --check, or nothing for the scored run.")
CHECK = sys.argv[1:] == ["--check"]
OUT = results_dir(project_dir(__file__))
PLAN = OUT / "plan.json"
SAVED_CHECKS = OUT / ("check_results.json" if CHECK else "scored_run_checks.json")
RAW = raw_dir("artf")
ZIP, FOLDER = RAW / "aRTFClothes-resized-paper-splits.zip", RAW / "extracted"
INTERIM = REPO / "data" / "interim" / "19-apparel-keypoints"
MODELS = {"final": INTERIM / "final.pt", "random_split": INTERIM / "random_split.pt"}

if not torch.cuda.is_available():
    sys.exit("This project needs an NVIDIA graphics card that PyTorch can use. Nothing was run.")

results = []


def report(name, passed, detail):
    print(f"{'PASS' if passed else 'FAIL'}  {name}\n      {json.dumps(detail, default=str)}", flush=True)
    results.append({"check": name, "passed": bool(passed), "detail": detail})


def stop_if_any_failed():
    """Save every result so far, including failures, and stop if any check failed."""
    failed = [r["check"] for r in results if not r["passed"]]
    save_json({"all_passed": not failed, "failed": failed, "results": results}, SAVED_CHECKS)
    if failed:
        print(f"\nSTOPPED: {len(failed)} check(s) failed. The test photos weren't scored: {failed}")
        sys.exit(1)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------- the dataset ----------------
def check_zip():
    """Check 5."""
    if not CHECK and not (ZIP.exists() and FOLDER.exists()):
        sys.exit("The dataset isn't here. Run --check first.")
    path = download(data.URL, ZIP, timeout=600)
    size = path.stat().st_size
    code = data.md5(path) if size == data.SIZE else "not checked, because the size is wrong"
    report("5. The ZIP file's size and MD5 code", size == data.SIZE and code == data.MD5, {"bytes": size, "md5": code})
    stop_if_any_failed()
    zips, problems = data.open_zips(path)
    report("5. The ZIP file's paths", not problems, {"zip_files": len(zips), "problems": problems})
    stop_if_any_failed()
    wanted, problems = data.choose_files(zips)
    report("5. The files to take out", not problems,
           {"files": len(wanted), "bytes": sum(e.file_size for _, e in wanted.values()), "problems": problems})
    stop_if_any_failed()
    problems = data.check_folder(FOLDER, wanted) if FOLDER.exists() else data.extract(zips, wanted, FOLDER)
    report("5. The extracted files", not problems, {"problems": problems})
    stop_if_any_failed()


def check_photos():
    """Checks 6 and 7. Returns the training items, with their points put in order, and the test items."""
    items, hashes, paths, places = ({"train": [], "test": []}, *({"train": set(), "test": set()} for _ in range(3)))
    for (kind, part), expected in data.EXPECTED.items():
        total, left_out, unreadable, wrong_size, no_place = 0, 0, 0, 0, 0
        for split in ("train", "val") if part == "train" else ("test",):
            found, counts, h, p, names = data.read_group(FOLDER, kind, split)
            items[part] += found
            hashes[part] |= h
            places[part] |= p
            paths[part] |= names
            total += counts["photos"]
            left_out += counts["left_out"]
            unreadable += counts["unreadable"]
            wrong_size += counts["wrong_size"]
            no_place += counts["no_place"]
        ok = total == expected and left_out <= 0.01 * expected and unreadable == wrong_size == no_place == 0
        report(f"6. {kind} {part}: photos and labels", ok,
               {"photos": total, "expected": expected, "left_out": left_out, "unreadable": unreadable,
                "wrong_size": wrong_size, "no_place_in_path": no_place})
    for part, expected in data.PLACES.items():
        report(f"6. {part}: places", len(places[part]) == expected, {"places": len(places[part]), "expected": expected})
    copies, same_paths = len(hashes["train"] & hashes["test"]), len(paths["train"] & paths["test"])
    report("6. No photos in both training and test", copies == same_paths == 0, {"exact_copies": copies, "same_paths": same_paths})

    same = 0
    for item in items["train"]:
        order = core.order_rule(item["kind"], item["points"], item["box"])
        same += order == list(range(len(order)))
        for key in ("points", "visible", "labelled"):
            item[key] = item[key][order]
    share = same / len(items["train"]) if items["train"] else 0.0
    report("6. The ordering rule gives the same order as the label files", share >= 0.90,
           {"training_photos": len(items["train"]), "same_order_percent": round(100 * share, 2)})

    for kind, part in data.EXPECTED:
        group = [i for i in items[part] if i["kind"] == kind]
        visible = sum(int(i["visible"].sum()) for i in group)
        usable = sum(len(core.score_photo(i, i["points"])["errors"]) for i in group)  # compares labels with themselves
        report(f"7. {kind} {part}: visible points and measurements",
               visible >= core.MIN_VISIBLE and usable >= core.MIN_MEASUREMENTS, {"visible_points": visible, "usable_measurements": usable})

    photos_in_place = {kind: {str(p): sum(i["kind"] == kind and i["place"] == p for i in items["train"])
                              for p in sorted(places["train"])} for kind in core.KINDS}
    visible_points, ok = core.training_groups(items["train"])
    report("7. Every training and held-out group has all three types of clothes", ok,
           {"training_photos_in_each_place": photos_in_place, "visible_points": visible_points})
    stop_if_any_failed()
    return items["train"], items["test"]


def load(items):
    return torch.from_numpy(data.load_photos(items))


def hit_rate_of(net, items, photos):
    rate = core.hit_rate(core.make_table(items, model.predict(net, items, photos)[0]))
    if np.isnan(rate):
        raise ValueError("a type of clothes has no visible points")
    return rate


def pick(items, photos, keep):
    """The items that match, and their photos."""
    rows = [n for n, item in enumerate(items) if keep(item)]
    return [items[n] for n in rows], photos[rows]


# ---------------- checks, then training ----------------
checks.run_all(report)
stop_if_any_failed()
check_zip()
train, test = check_photos()

if CHECK:
    print("\nEvery check passed. Choosing the number of epochs, using only the training photos. This may take a while.",
          flush=True)
    photos, began = load(train), time.time()
    rates = []
    for held_out in core.place_folds([i["place"] for i in train]):
        fit, fit_photos = pick(train, photos, lambda i, h=held_out: i["place"] not in h)
        held, held_photos = pick(train, photos, lambda i, h=held_out: i["place"] in h)
        _, fold = model.train(fit, fit_photos, max(core.EPOCH_OPTIONS), check_at=core.EPOCH_OPTIONS,
                              check=lambda net, i=held, p=held_photos: hit_rate_of(net, i, p))
        rates.append(fold)
        print(f"  places {held_out} held out: {len(fit)} training and {len(held)} held-out photos. "
              f"{time.time() - began:.0f} seconds so far", flush=True)
    averages = {e: float(np.mean([fold[e] for fold in rates])) for e in core.EPOCH_OPTIONS}
    epochs = core.best_epochs(averages)
    report("Choosing the number of epochs", core.inside_range(epochs),
           {"best": epochs, "hit_rate_on_held_out_places": {str(e): round(r, 4) for e, r in averages.items()}})
    stop_if_any_failed()

    INTERIM.mkdir(parents=True, exist_ok=True)
    print(f"\nTraining the final model on all {len(train)} training photos for {epochs} epochs.", flush=True)
    final, _ = model.train(train, photos, epochs)
    torch.save(final.state_dict(), MODELS["final"])
    fit, fit_photos = pick(train, photos, lambda i: i["split"] == "train")
    validation, validation_photos = pick(train, photos, lambda i: i["split"] == "val")
    print(f"Training the random-split model on the authors' {len(fit)} training photos.", flush=True)
    random_split, _ = model.train(fit, fit_photos, epochs)
    torch.save(random_split.state_dict(), MODELS["random_split"])
    save_json({"epochs": epochs,
               "training_photos": len(train),
               "hit_rate_on_held_out_places": {str(e): r for e, r in averages.items()},
               "random_split": {"training_photos": len(fit), "validation_photos": len(validation),
                                "hit_rate": hit_rate_of(random_split, validation, validation_photos)},
               "dataset_md5": data.MD5,
               "model_sha256": {name: sha256(path) for name, path in MODELS.items()}}, PLAN)
    print(f"\nFinished in {time.time() - began:.0f} seconds. No predictions were made for the test photos.\n"
          f"Saved {PLAN.name} (SHA-256 {sha256(PLAN)}). Commit it before the scored run.")
    sys.exit(0)


# ---------------- scored run ----------------
def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=False)


if not PLAN.exists() or not all(path.exists() for path in MODELS.values()):
    sys.exit("The plan or a saved model is missing. Run --check first.")
plan = json.loads(PLAN.read_text(encoding="utf-8"))
committed = git("ls-files", "--error-unmatch", str(PLAN)).returncode == 0
status = git("status", "--porcelain", "--", str(PLAN))
unchanged = status.returncode == 0 and not status.stdout.strip()
report("8. The plan is committed and unchanged", committed and unchanged,
       {"committed": committed, "unchanged": unchanged, "sha256": sha256(PLAN)})
codes = {name: sha256(path) for name, path in MODELS.items()}
report("8. The plan matches the saved models and dataset",
       codes == plan["model_sha256"] and plan["dataset_md5"] == data.MD5 and plan["training_photos"] == len(train)
       and core.inside_range(plan["epochs"]) and plan["epochs"] in core.EPOCH_OPTIONS,
       {"model_sha256": codes, "training_photos": len(train), "epochs": plan["epochs"]})
stop_if_any_failed()

print("\nEvery check passed. Scoring the test photos for the first time.", flush=True)
net = model.Net(imagenet=False).to(model.DEVICE)
net.load_state_dict(torch.load(MODELS["final"], map_location=model.DEVICE, weights_only=True))
by_model, confidence = model.predict(net, test, load(test))
shapes, closest = core.average_shapes(train), core.ClosestOutline(train)
predictions = {"model": by_model,
               "average_shape": [core.in_photo(shapes[i["kind"]], i["box"]) for i in test],
               "closest_outline": [closest.predict(i) for i in test]}
tables = {name: core.make_table(test, p) for name, p in predictions.items()}
places = tables["model"]["place"]
hit = {name: core.hit_rate(t) for name, t in tables.items()}
simple = core.better_simple(hit)
hit_by_place = {name: core.in_each_place(core.hit_rate, t) for name, t in tables.items()}
close_by_place = core.in_each_place(core.close_rate, tables["model"])
gain, places_won = hit["model"] - hit[simple], core.wins(hit_by_place["model"], hit_by_place[simple])
close = core.close_rate(tables["model"])
redrawn = {}


def with_interval(name, value, function):
    ci, redrawn[name] = core.interval(function, places)
    return {"value": value, "ci90": ci}


counts, enough = core.attention_counts(tables["model"])
if enough:
    auc = with_interval("auc", core.attention_auc(tables["model"], confidence),
                        lambda rows: core.attention_auc(tables["model"], confidence, rows))
    third = {"auc": auc, "passed": core.test_3(True, auc["value"], auc["ci90"][0])}
else:
    third = {"auc": "not enough to test", "passed": False}
tests = {
    "test_1": {"better_simple_method": simple, "places_won": places_won, "passed": core.test_1(gain, places_won),
               "gain": with_interval("gain", gain, lambda rows: core.hit_rate(tables["model"], rows) - core.hit_rate(tables[simple], rows))},
    "test_2": {"within_5_percent": with_interval("close", close, lambda rows: core.close_rate(tables["model"], rows)),
               "places_with_at_least_70_percent": sum(bool(v >= core.MIN_PLACE_CLOSE - core.EPS) for v in close_by_place.values()),
               "passed": core.test_2(close, close_by_place)},
    "test_3": {**third, "photos": counts}}


def summary(name):
    """This method's results overall and for each type of clothes."""
    t, rows = tables[name], np.arange(len(test))
    errors = {kind: [e for n in np.flatnonzero(t["kind"] == k) for e in t["errors"][n]] for k, kind in enumerate(core.KINDS)}
    return {"hit_rate": with_interval(f"{name}_hit_rate", hit[name], lambda r: core.hit_rate(t, r)),
            "hit_rate_with_exact_names": core.hit_rate(core.make_table(test, predictions[name], exact_names=True)),
            "within_5_percent": core.close_rate(t), "within_10_percent": core.average(t, "within_10", "measured"),
            "by_type": {"hit_rate": core.by_kind(t, "hits", "visible", rows),
                        "within_5_percent": core.by_kind(t, "close", "measured", rows),
                        "within_10_percent": core.by_kind(t, "within_10", "measured", rows),
                        "median_error": {kind: float(np.median(e)) for kind, e in errors.items() if e}}}


save_json({"tests": tests,
           "methods": {name: summary(name) for name in tables},
           "by_place": {"hit_rate": hit_by_place, "model_within_5_percent": close_by_place},
           "hit_rate_by_split": {"random_split": plan["random_split"]["hit_rate"],
                                 "held_out_places": plan["hit_rate_on_held_out_places"][str(plan["epochs"])],
                                 "test": hit["model"]},
           "counts": {"test_photos": len(test), "photos_without_visible_points": int((tables["model"]["visible"] == 0).sum()),
                      "visible_points": int(tables["model"]["visible"].sum()),
                      "measurements": int(tables["model"]["measured"].sum()),
                      "distances_under_10_pixels": int(tables["model"]["too_short"].sum())},
           "epochs": plan["epochs"], "resamples_drawn_again": redrawn}, OUT / "metrics.json")

rng = np.random.default_rng(42)
examples = []
for kind in core.KINDS:
    rows = [n for n, i in enumerate(test) if i["kind"] == kind and i["visible"].any()]
    for n in sorted(rng.choice(rows, 2, replace=False).tolist()):
        item = test[n]
        points = core.best_naming(kind, by_model[n], item["points"], item["visible"])
        examples.append((kind, data.load_photos([item])[0].transpose(1, 2, 0), item["points"], item["visible"], points))
charts.save_examples(examples, INTERIM)
print("\n" + json.dumps(tests, indent=2))
charts.draw(OUT, INTERIM)
print("\nSaved metrics.json, three charts and the example photos. Check the example photos for personal details "
      "before using them.")
