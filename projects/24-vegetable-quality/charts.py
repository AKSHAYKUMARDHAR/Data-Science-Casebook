"""Draws the charts and example photos from saved results. It doesn't score anything.

python -P projects/24-vegetable-quality/charts.py

It needs results/metrics.json. The example photos also need data/interim/24-vegetable-quality/examples.npz, which the
scored run saves. If that file isn't there, examples.png isn't changed.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.casebook import BAD, INK_2, REPO, SERIES, SURFACE, project_dir, results_dir, style

LABELS = {"measurements": "Simple measurements", "image": "Small image model"}
SPLITS = {"random_frames": "Random frames\n(same sweetpotatoes\ncan be in both)", "separate_videos": "Separate videos\n(research station)",
          "new_source": "New source\n(grocery store)"}
CREDIT = ("Photos: Zhang, Lu and Xu (2025), doi.org/10.5281/zenodo.18100484, CC BY 4.0 (creativecommons.org/licenses/by/4.0). "
          "Cropped and resized, with most of the background removed. Thin strips of background are still visible inside some outlines.")


def save_examples(examples, folder):
    """examples is {title: [(view, grade), ...]}."""
    folder.mkdir(parents=True, exist_ok=True)
    flat = [(title, grade, view) for title, items in examples.items() for view, grade in items]
    np.savez_compressed(folder / "examples.npz", titles=np.array([t for t, _, _ in flat]),
                        grades=np.array([g for _, g, _ in flat]), views=np.array([v for _, _, v in flat], dtype=np.uint8))


def draw_examples(plt, out, folder):
    path = folder / "examples.npz"
    if not path.exists():
        return
    with np.load(path, allow_pickle=False) as saved:
        titles, grades, views = saved["titles"].tolist(), saved["grades"].tolist(), saved["views"]
    if not titles:
        return
    kinds = list(dict.fromkeys(titles))
    fig, axes = plt.subplots(len(kinds), 3, figsize=(6.6, 2.6 * len(kinds)), squeeze=False)
    fig.subplots_adjust(hspace=0.42, bottom=0.07)
    for ax in axes.flat:
        ax.axis("off")
    for row, kind in enumerate(kinds):
        axes[row, 0].set_title(kind, fontsize=10)
        for col, i in enumerate([i for i, t in enumerate(titles) if t == kind]):
            axes[row, col].imshow(views[i])
            axes[row, col].text(0.5, -0.06, f"Grade {grades[i]}", transform=axes[row, col].transAxes, ha="center",
                                va="top", fontsize=8, color=INK_2)
    fig.text(0.5, 0.035, CREDIT, ha="center", va="top", fontsize=7, color=INK_2, wrap=True)
    fig.savefig(out / "figures" / "examples.png")
    plt.close(fig)


def draw(out, folder):
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    plt = style()

    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    x = np.arange(len(SPLITS))
    for shift, name, colour in ((-0.19, "measurements", "#a9a8a2"), (0.19, "image", SERIES[0])):
        values = [m["auc_by_split"][name][k] for k in SPLITS]
        ax.bar(x + shift, values, 0.34, color=colour, label=LABELS[name])
        for xi, v in zip(x + shift, values):
            ax.text(xi, v + 0.008, f"{v:.3f}", ha="center", fontsize=9, color=INK_2)
    ax.axhline(0.5, color=INK_2, lw=1, ls="--")
    ax.text(0.5, 0.515, "Chance", ha="center", fontsize=8, color=INK_2)  # in the gap between the first two groups
    ax.set_xticks(x, list(SPLITS.values()))
    ax.grid(axis="x", visible=False)
    ax.set(ylim=(0, 1.08), title="How the test data affects the score", ylabel="AUC")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    fig.savefig(out / "figures" / "auc.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    y = np.arange(len(LABELS))
    for ax, what, limit, title, rule in ((axes[0], "caught", 80, "Defective views caught", "at least 80%"),
                                         (axes[1], "wrongly_flagged", 30, "Good views wrongly flagged", "at most 30%")):
        values = [100 * m["grocery_store"][k][what]["value"] for k in LABELS]
        low, high = ([100 * m["grocery_store"][k][what]["ci90"][i] for k in LABELS] for i in (0, 1))
        ax.barh(y, values, 0.5, color=["#a9a8a2", SERIES[0]])
        ax.hlines(y, low, high, color=INK_2, lw=1.5)
        for yi, v, h in zip(y, values, high):
            ax.text(max(v, h) + 2, yi, f"{v:.0f}%", va="center", fontsize=9, color=INK_2, zorder=5,
                    bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 1.5})
        ax.axvline(limit, color=BAD, lw=1, ls="--")
        ax.grid(axis="y", visible=False)
        ax.set(xlim=(0, 118), title=title, xlabel=f"% (test 2 needs {rule}; lines show 90% intervals)")
        ax.xaxis.label.set_size(8)
    axes[0].set_yticks(y, list(LABELS.values()))
    axes[0].invert_yaxis()
    fig.savefig(out / "figures" / "flags.png")
    plt.close(fig)

    draw_examples(plt, out, folder)


if __name__ == "__main__":
    draw(results_dir(project_dir(__file__)), REPO / "data" / "interim" / "24-vegetable-quality")
