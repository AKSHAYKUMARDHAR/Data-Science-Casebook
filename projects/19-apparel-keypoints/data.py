"""Checks the ZIP file, takes out only the photos and label files, and reads them. See PRD.md.

Paths are checked before anything is taken out, and the extracted files are checked again afterwards. Nothing in the
ZIP file is run.
"""
import hashlib
import io
import json
import os
import posixpath
import re
import stat
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import ConvexHull, QhullError

import core

URL = "https://zenodo.org/api/records/10875542/files/aRTFClothes-resized-paper-splits.zip/content"
SIZE, MD5 = 309_381_398, "1b342fb06d3112f193b935c8b0d7d768"
MAX_BYTES, MAX_INNER, MAX_LABELS = 2_000_000_000, 1_000_000_000, 100_000_000
LABEL_NAME = re.compile(r"(?:^|/)(towels|shorts|tshirts)-(train|val|test)\.json$")
KIND = {"towels": "towel", "shorts": "shorts", "tshirts": "tshirt"}
PLACE = re.compile(r"(?:^|/)location_(\d+)/")
# The authors' table lists 112 shorts training photos, but the ZIP has 104 (see the PRD note of 30 November 2026).
EXPECTED = {("towel", "train"): 210, ("shorts", "train"): 104, ("tshirt", "train"): 210,
            ("towel", "test"): 400, ("shorts", "test"): 180, ("tshirt", "test"): 400}
PLACES = {"train": 6, "test": 8}
RESERVED = {"con", "prn", "aux", "nul", *(f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10))}


# ---------------- the ZIP file ----------------
def is_safe(name):
    """A relative path that stays inside the target folder and is safe on Windows."""
    if not name or name.startswith("/") or any(ch in name for ch in '\\:*?"<>|') or any(ord(ch) < 32 for ch in name):
        return False
    return all(part not in ("", ".", "..") and part == part.rstrip(" .") and part.split(".")[0].strip().lower() not in RESERVED
               for part in name.split("/"))


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def entry_problems(entries):
    """Problems with any path, link or encrypted file in one ZIP file."""
    problems, seen = set(), set()
    for e in entries:
        name = e.filename.rstrip("/") if e.is_dir() else e.filename
        if not is_safe(name):
            problems.add("a path isn't safe")
        if stat.S_ISLNK(e.external_attr >> 16):
            problems.add("there's a link")
        if e.flag_bits & 1:
            problems.add("a file is encrypted")
        if name.lower() in seen:
            problems.add("a path is listed more than once")
        seen.add(name.lower())
    return problems


def open_zips(path):
    """The ZIP file and any ZIPs directly inside it, plus any problems. ZIPs inside those aren't opened."""
    outer = zipfile.ZipFile(path)
    problems, zips = entry_problems(outer.infolist()), [outer]
    inner = [e for e in outer.infolist() if e.filename.lower().endswith(".zip") and not e.filename.startswith("__MACOSX/")]
    if sum(e.file_size for e in inner) > MAX_INNER:
        problems.add("the ZIPs inside are too large")
    if not problems:
        for e in inner:
            z = zipfile.ZipFile(io.BytesIO(outer.read(e)))
            problems |= entry_problems(z.infolist())
            zips.append(z)
    return zips, sorted(problems)


def choose_files(zips):
    """The nine label files and the photos they name: {new path: (ZIP number, entry)}. Also any problems."""
    wanted, found, problems = {}, Counter(), set()
    for number, z in enumerate(zips):
        entries = {e.filename: e for e in z.infolist() if not e.is_dir() and not e.filename.startswith("__MACOSX/")}
        for name, entry in entries.items():
            m = LABEL_NAME.search(name)
            if not m:
                continue
            group = f"{KIND[m.group(1)]}-{m.group(2)}"
            found[group] += 1
            if entry.file_size > MAX_LABELS:
                problems.add("a label file is too large")
                continue
            wanted[f"{group}/labels.json"] = (number, entry)
            for image in json.loads(z.read(entry))["images"]:
                photo = image["file_name"]
                source = posixpath.join(posixpath.dirname(name), photo)
                if not is_safe(photo) or PurePosixPath(photo).suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    problems.add("a label file names a photo with an unsafe path or an unexpected type")
                elif source not in entries:
                    problems.add("a photo named in a label file isn't in the ZIP")
                elif f"{group}/{photo}" in wanted:
                    problems.add("a photo is listed more than once")
                else:
                    wanted[f"{group}/{photo}"] = (number, entries[source])
    groups = {f"{kind}-{split}" for kind in core.KINDS for split in ("train", "val", "test")}
    if set(found) != groups or any(n != 1 for n in found.values()):
        problems.add("there isn't exactly one label file for each type of clothes and split")
    if len({n.lower() for n in wanted}) != len(wanted):
        problems.add("two chosen files would have the same path on Windows")
    if sum(e.file_size for _, e in wanted.values()) > MAX_BYTES:
        problems.add("the photos and label files total more than 2 GB")
    return wanted, sorted(problems)


def check_folder(folder, wanted):
    """Problems with the extracted files: anything missing or unexpected, links, or contents that don't match the ZIP."""
    problems, found = set(), {}
    for base, dirs, names in os.walk(folder, followlinks=False):
        for n in dirs + names:
            p = Path(base) / n
            if p.is_symlink() or p.is_junction():
                problems.add("the folder contains a link")
        for n in names:
            found[(Path(base) / n).relative_to(folder).as_posix()] = Path(base) / n
    if problems:
        return sorted(problems)
    if set(found) != set(wanted):
        problems.add(f"{len(set(wanted) - set(found))} files are missing and {len(set(found) - set(wanted))} are unexpected")
    for name in set(found) & set(wanted):
        content, entry = found[name].read_bytes(), wanted[name][1]
        if len(content) != entry.file_size or zlib.crc32(content) != entry.CRC:
            problems.add("a file's contents don't match the ZIP")
    return sorted(problems)


def extract(zips, wanted, folder):
    """Take the chosen files out into a new folder. It only gets its final name if every check passes."""
    unfinished = folder.with_name(folder.name + "_unfinished")
    if unfinished.exists():
        return ["an earlier extraction didn't finish. Nothing was deleted or extracted"]
    for name, (number, entry) in wanted.items():
        target = unfinished / PurePosixPath(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(zips[number].read(entry))
    problems = check_folder(unfinished, wanted)
    if not problems:
        unfinished.rename(folder)
    return problems


# ---------------- outlines ----------------
def decode_counts(text):
    """COCO's compressed run lengths."""
    counts, position = [], 0
    while position < len(text):
        value, shift, more = 0, 0, True
        while more:
            c = ord(text[position]) - 48
            value |= (c & 0x1F) << (5 * shift)
            more = bool(c & 0x20)
            position += 1
            shift += 1
            if not more and c & 0x10:
                value |= -1 << (5 * shift)
        if len(counts) > 2:
            value += counts[-2]
        counts.append(value)
    return counts


def read_mask(segmentation, width, height):
    """A COCO outline (polygons or run lengths) as a True/False array of (row, column)."""
    if isinstance(segmentation, dict):
        if list(segmentation["size"]) != [height, width]:
            raise ValueError("the outline is the wrong size")
        counts = segmentation["counts"]
        counts = decode_counts(counts) if isinstance(counts, str) else counts
        if min(counts) < 0 or sum(counts) != width * height:
            raise ValueError("the run lengths don't fit the photo")
        flat = np.repeat(np.arange(len(counts)) % 2 == 1, counts)
        return flat.reshape((height, width), order="F")
    image = Image.new("L", (width, height), 0)
    for polygon in segmentation:
        ImageDraw.Draw(image).polygon([tuple(map(float, p)) for p in np.reshape(polygon, (-1, 2))], fill=1, outline=1)
    return np.asarray(image) > 0


def outline_details(mask):
    """The box around the outline, the corners of its convex hull, and the outline resized to 64x64 within its box."""
    rows, cols = np.nonzero(mask)
    x0, x1, y0, y1 = cols.min(), cols.max() + 1, rows.min(), rows.max() + 1
    corners = np.concatenate([np.stack([cols + dx, rows + dy], axis=1) for dx in (0, 1) for dy in (0, 1)]).astype(float)
    hull = corners[ConvexHull(corners).vertices]
    small = Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8)).resize((64, 64), Image.Resampling.NEAREST)
    return np.array([x0, y0, x1 - x0, y1 - y0], dtype=float), hull, np.asarray(small) > 0


# ---------------- photos and labels ----------------
def read_item(kind, annotation, category):
    """One labelled item, or None if its labels can't be used."""
    names = core.NAMES[kind]
    keypoints = annotation.get("keypoints")
    if category.get("keypoints") != names or keypoints is None or len(keypoints) != 3 * len(names):
        return None
    k = np.array(keypoints, dtype=float).reshape(-1, 3)
    if not np.isfinite(k).all() or not set(k[:, 2].tolist()) <= {0.0, 1.0, 2.0}:
        return None
    points, visible = k[:, :2], k[:, 2] == 2
    if ((points[visible] < -1) | (points[visible] > model_size() + 1)).any():
        return None
    mask = read_mask(annotation["segmentation"], core.WIDTH, core.HEIGHT)
    if mask.sum() < 100:
        return None
    box, hull, outline = outline_details(mask)
    return {"kind": kind, "points": points, "labelled": k[:, 2] > 0, "visible": visible, "box": box, "hull": hull,
            "outline": outline}


def model_size():
    return np.array([core.WIDTH, core.HEIGHT], dtype=float)


def read_group(folder, kind, split):
    """The usable items in one group, plus what was found. Training labels are put in order later."""
    base = folder / f"{kind}-{split}"
    labels = json.loads((base / "labels.json").read_text(encoding="utf-8"))
    categories = {c["id"]: c for c in labels["categories"]}
    annotations = {}
    for a in labels["annotations"]:
        annotations.setdefault(a["image_id"], []).append(a)
    items, counts, hashes, places, paths = [], Counter(), set(), set(), set()
    for image in sorted(labels["images"], key=lambda i: i["file_name"]):
        counts["photos"] += 1
        path = image["file_name"]
        paths.add(path)
        place = PLACE.search(path)
        if place is None:
            counts["no_place"] += 1
        else:
            places.add(int(place.group(1)))
        photo = base / PurePosixPath(path)
        hashes.add(hashlib.sha256(photo.read_bytes()).hexdigest())
        try:
            with Image.open(photo) as opened:
                opened.load()
                size = opened.size
        except (OSError, ValueError):
            counts["unreadable"] += 1
            continue
        if size != (core.WIDTH, core.HEIGHT) or (image.get("width"), image.get("height")) != size:
            counts["wrong_size"] += 1
            continue
        found = annotations.get(image["id"], [])
        try:
            item = read_item(kind, found[0], categories[found[0]["category_id"]]) if len(found) == 1 else None
        except (KeyError, TypeError, ValueError, IndexError, QhullError):
            item = None
        if item is None:
            counts["left_out"] += 1
        elif place is not None:
            items.append({**item, "split": split, "place": int(place.group(1)), "path": f"{kind}-{split}/{path}", "photo": photo})
    return items, counts, hashes, places, paths


def load_photos(items):
    """The photos as a uint8 array: photo, colour, row, column."""
    photos = np.empty((len(items), 3, core.HEIGHT, core.WIDTH), dtype=np.uint8)
    for n, item in enumerate(items):
        with Image.open(item["photo"]) as photo:
            photos[n] = np.asarray(photo.convert("RGB")).transpose(2, 0, 1)
    return photos
