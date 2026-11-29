"""Checks the archive, takes out only the photos and label files, and reads them. See PRD.md.

py7zr must be in data/tools/py7zr (step 1 in PRD.md). Paths are checked here before anything is taken out, and the
extracted files are checked again afterwards. Nothing in the archive is run.
"""
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

from common.casebook import REPO

URL = "https://zenodo.org/api/records/18100484/files/SP_MVDataset.7z/content"
SIZE, MD5 = 6_842_948_428, "1e25f38e293b9b08c0f66b26aaabe960"
MAX_BYTES = 10_000_000_000
TOOLS = REPO / "data" / "tools" / "py7zr"
GROUPS = {"B": {"name": "research station", "photos": 1168, "videos": 20, "size": (1280, 720)},
          "A": {"name": "grocery store", "photos": 232, "videos": 19, "size": (1920, 1080)}}
NAME = re.compile(r"(?:^|/)Subset[ _]([AB])/(Images|Labels)/Batch_(\d+)_Frame_(\d+)\.(png|json)$")
RESERVED = {"con", "prn", "aux", "nul", *(f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10))}


# ---------------- names ----------------
def parse_name(name):
    """(group, "photo" or "label", video, frame), or None if it isn't a photo or label file."""
    m = NAME.search(name)
    if not m:
        return None
    group, folder, video, frame, kind = m.groups()
    if (folder, kind) not in (("Images", "png"), ("Labels", "json")):
        return None
    return group, "photo" if kind == "png" else "label", int(video), int(frame)


def is_safe(name):
    """A relative path that stays inside the target folder and is safe on Windows."""
    if not name or name.startswith("/") or any(ch in name for ch in '\\:*?"<>|') or any(ord(ch) < 32 for ch in name):
        return False
    return all(part not in ("", ".", "..") and part == part.rstrip(" .") and part.split(".")[0].strip().lower() not in RESERVED
               for part in name.split("/"))


def parse_grade(label):
    """1, 2 or 3 from labels such as "Grade 1", "grade_2" or "3". None for anything else."""
    m = re.fullmatch(r"(?:grade)?[\s_-]*([123])", str(label).strip().lower())
    return int(m.group(1)) if m else None


# ---------------- the archive ----------------
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 22):
            h.update(block)
    return h.hexdigest()


def open_archive(path):
    if str(TOOLS) not in sys.path:
        sys.path.append(str(TOOLS))  # last, so it can't replace any main packages
    import py7zr
    return py7zr.SevenZipFile(path, mode="r", max_extract_size=MAX_BYTES)


def choose_files(entries):
    """Pick the photos and label files from (name, size, is a regular file, is a link). Returns their sizes and any problems."""
    wanted, problems = {}, []
    counts, seen, keys = Counter(), set(), set()
    for name, size, is_file, is_link in entries:
        key = parse_name(name)
        if key is None:
            continue
        if not is_file or is_link:
            problems.append("a photo or label file isn't a regular file")
        elif not is_safe(name):
            problems.append("a photo or label file has an unsafe path")
        elif name.lower() in seen or key in keys:
            problems.append("a photo or label file is listed more than once")
        else:
            wanted[name] = int(size)
            counts[key[0], key[1]] += 1
        seen.add(name.lower())
        keys.add(key)
    for group, info in GROUPS.items():
        for kind in ("photo", "label"):
            if counts[group, kind] != info["photos"]:
                problems.append(f"{info['name']}: {counts[group, kind]} {kind} files, expected {info['photos']}")
    if sum(wanted.values()) > MAX_BYTES:
        problems.append("the photos and label files total more than 10 GB")
    return wanted, sorted(set(problems))


def list_archive(path):
    with open_archive(path) as z:
        return choose_files([(i.filename, i.uncompressed, i.is_file, i.is_symlink) for i in z.list()])


def check_folder(folder, wanted):
    """Problems with the extracted files. There should be none."""
    problems, found = [], {}
    for base, dirs, names in os.walk(folder, followlinks=False):
        for n in dirs + names:
            p = Path(base) / n
            if p.is_symlink() or p.is_junction():
                problems.append("the folder contains a link")
        for n in names:
            p = Path(base) / n
            found[p.relative_to(folder).as_posix()] = p.lstat().st_size
    if set(found) != set(wanted):
        problems.append(f"{len(set(wanted) - set(found))} files are missing and {len(set(found) - set(wanted))} are unexpected")
    if any(found[n] != wanted[n] for n in set(found) & set(wanted)):
        problems.append("a file's size doesn't match the archive's list")
    return sorted(set(problems))


def extract(path, wanted, folder):
    """Take the chosen files out into a new folder. It only gets its final name if every check passes."""
    unfinished = folder.with_name(folder.name + "_unfinished")
    if unfinished.exists():
        return ["an earlier extraction didn't finish. Nothing was deleted or extracted"]
    unfinished.mkdir(parents=True)
    with open_archive(path) as z:
        z.extract(path=unfinished, targets=list(wanted))
    problems = check_folder(unfinished, wanted)
    if not problems:
        unfinished.rename(folder)
    return problems


# ---------------- photos and labels ----------------
def polygon_area(points):
    x, y = points[:, 0], points[:, 1]
    return abs(float(x @ np.roll(y, -1) - y @ np.roll(x, -1))) / 2


def read_outlines(label, width, height):
    """Usable outlines from one label file: [(points, grade)]. Also counts problems, moved points and unknown labels."""
    used, counts, unknown = [], Counter(), set()
    for shape in label["shapes"]:
        counts["outlines"] += 1
        grade = parse_grade(shape["label"])
        if grade is None:
            counts["unknown_grades"] += 1
            unknown.add(str(shape["label"])[:40])
            continue
        points = np.array(shape["points"], dtype=float)
        if shape.get("shape_type", "polygon") != "polygon" or points.ndim != 2 or points.shape[1:] != (2,) or len(points) < 3:
            counts["left_out"] += 1
            continue
        inside = np.clip(points, 0, [width - 1, height - 1])
        counts["points_moved"] += int((inside != points).any(axis=1).sum())
        if not np.isfinite(inside).all() or polygon_area(inside) < 100:
            counts["left_out"] += 1
            continue
        used.append((inside, grade))
    return used, counts, unknown


def read_group(folder, wanted, group):
    """Every view in one group, in order of file name and then order in the file. Also what was found, and any problems."""
    info, problems = GROUPS[group], []
    files = {}
    for name in wanted:
        g, kind, video, frame = parse_name(name)
        if g == group:
            files.setdefault((video, frame), {})[kind] = folder / PurePosixPath(name)
    if any(set(f) != {"photo", "label"} for f in files.values()):
        problems.append("a photo doesn't have exactly one label file")
    videos = {video for video, _ in files}
    if len(videos) != info["videos"]:
        problems.append(f"{len(videos)} videos, expected {info['videos']}")

    views, counts, unknown, hashes = [], Counter(), set(), {}
    pairs = [(key, f) for key, f in files.items() if set(f) == {"photo", "label"}]
    for (video, frame), f in sorted(pairs, key=lambda item: item[1]["photo"].name):
        try:
            with Image.open(f["photo"]) as photo:
                photo.load()
                size = photo.size
            label = json.loads(f["label"].read_text(encoding="utf-8-sig"))
            label_size = (label["imageWidth"], label["imageHeight"])
            outlines, c, u = read_outlines(label, *size)
        except (OSError, ValueError, KeyError, TypeError):
            counts["unreadable"] += 1
            continue
        counts["wrong_size"] += size != info["size"] or label_size != size
        counts.update(c)
        unknown |= u
        hashes.setdefault(hashlib.sha256(f["photo"].read_bytes()).hexdigest(), set()).add((group, video))
        views += [{"group": group, "video": video, "frame": frame, "photo": f["photo"], "points": p, "grade": g}
                  for p, g in outlines]
    for what in ("unreadable", "wrong_size", "unknown_grades"):
        if counts[what]:
            problems.append(f"{what}: {counts[what]}")
    if not counts["outlines"] or counts["left_out"] > 0.01 * counts["outlines"]:
        problems.append("there are no outlines, or more than 1% were left out")
    found = {"photos": len(files), "videos": len(videos), "outlines": counts["outlines"], "left_out": counts["left_out"],
             "points_moved_to_the_edge": counts["points_moved"], "unknown_grade_labels": sorted(unknown)[:10],
             "views_by_grade": {str(g): sum(v["grade"] == g for v in views) for g in (1, 2, 3)}}
    return views, found, problems, hashes


def copies_between_videos(*hashes):
    """How many different photos are exact copies in more than one video or group."""
    combined = {}
    for group_hashes in hashes:
        for code, videos in group_hashes.items():
            combined.setdefault(code, set()).update(videos)
    return sum(len(videos) > 1 for videos in combined.values())
