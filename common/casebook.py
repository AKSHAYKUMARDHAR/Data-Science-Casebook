"""Shared helpers for every project in the casebook: paths, cached downloads,
results files and one chart style.

Downloaded data is treated as untrusted input: each dataset gets its own folder
under data/raw/<name>/, no code lives there, and nothing from it is imported.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
os.environ.setdefault("HF_HOME", str(REPO / "data" / "hf_cache"))  # C: is nearly full

UA = {"User-Agent": "casebook-research-client/1.0"}

# Reference palette (dataviz skill, light mode). Categorical order is fixed.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GOOD, BAD = "#008300", "#e34948"


def raw_dir(name: str) -> Path:
    d = RAW / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def download(url: str, dest: Path, *, retries: int = 3, timeout: int = 120) -> Path:
    """Download url to dest unless it is already there. Streams to a .part file."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=UA, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            tmp.replace(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            if attempt == retries:
                raise
            print(f"download retry {attempt} for {url}: {e}")
            time.sleep(3 * attempt)
    return dest


def project_dir(file: str) -> Path:
    return Path(file).resolve().parent


def results_dir(pdir: Path) -> Path:
    d = pdir / "results"
    (d / "figures").mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_jsonable) + "\n", encoding="utf-8")


def _jsonable(x):
    try:
        import numpy as np

        if isinstance(x, np.integer):
            return int(x)
        if isinstance(x, np.floating):
            return float(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
    except ImportError:
        pass
    return str(x)


def style():
    """Matplotlib defaults: thin marks, recessive grid, text in ink not series colour."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "font.family": "DejaVu Sans",
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    })
    return plt


def bootstrap_ci(values_fn, n: int, *, reps: int = 2000, seed: int = 7, alpha: float = 0.10):
    """Percentile bootstrap. values_fn(idx) -> statistic for a resample of row indices."""
    import numpy as np

    rng = np.random.default_rng(seed)
    stats = np.array([values_fn(rng.integers(0, n, n)) for _ in range(reps)])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
