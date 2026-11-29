"""Draws the charts and example photos from saved results. It doesn't score anything.

python -P projects/19-apparel-keypoints/charts.py

It needs results/metrics.json. The example photos also need data/interim/19-apparel-keypoints/examples.npz, which the
scored run saves. If that file isn't there, examples.png isn't changed.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.casebook import BAD, INK_2, REPO, SERIES, project_dir, results_dir, style

# Example photos with personal details are left out and not replaced (see PRD.md). They're numbered from 0.
LEFT_OUT = ()
GREY = "#a9a8a2"
METHODS = {"average_shape": "Average shape", "closest_outline": "Closest outline", "model": "Small model"}
KINDS = {"towel": "Towels", "shorts": "Shorts", "tshirt": "T-shirts"}
SPLITS = {"random_split": "Random split\n(same items and\nplaces can be in both)", "held_out_places": "Held-out\ntraining places",
          "test": "Test photos\n(new items and places)"}
CREDIT = ("Photos: Lips, De Gusseme and wyffels (2024), doi.org/10.5281/zenodo.10875542, CC BY 4.0 "
          "(creativecommons.org/licenses/by/4.0). Labelled and predicted points were added.")


def save_examples(examples, folder):
    """examples is [(kind, photo, labelled points, visible, predicted points), ...]."""
    folder.mkdir(parents=True, exist_ok=True)
    most = max(len(points) for _, _, points, _, _ in examples)

    def pad(values, fill):
        return np.array([np.concatenate([v, np.full((most - len(v), *v.shape[1:]), fill)]) for v in values])

    np.savez_compressed(folder / "examples.npz", kinds=np.array([e[0] for e in examples]),
                        photos=np.array([e[1] for e in examples], dtype=np.uint8), labelled=pad([e[2] for e in examples], np.nan),
                        visible=pad([e[3] for e in examples], False), predicted=pad([e[4] for e in examples], np.nan))


def draw_examples(plt, out, folder):
    path = folder / "examples.npz"
    if not path.exists():
        return
    with np.load(path, allow_pickle=False) as saved:
        e = {k: saved[k] for k in ("kinds", "photos", "labelled", "visible", "predicted")}
    shown = [n for n in range(len(e["kinds"])) if n not in LEFT_OUT]
    if not shown:
        return
    rows = (len(shown) + 1) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(9.2, 2.65 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, n in zip(axes.flat, shown):
        seen = e["visible"][n].astype(bool)
        labelled, predicted = e["labelled"][n][seen], e["predicted"][n][seen]
        ax.imshow(e["photos"][n], extent=(0, 512, 256, 0))
        for a, b in zip(labelled, predicted):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="white", lw=1)
        ax.scatter(*labelled.T, s=42, facecolors="none", edgecolors="white", linewidths=1.6, label="Labelled")
        ax.scatter(*predicted.T, s=16, color=SERIES[1], edgecolors="white", linewidths=0.5, label="Predicted")
        ax.set(xlim=(0, 512), ylim=(256, 0))
        ax.set_title(KINDS[str(e["kinds"][n])], fontsize=10)
    handles, names = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.02), labelcolor=INK_2, facecolor=GREY,
               frameon=True)
    fig.text(0.5, 0.005, CREDIT, ha="center", va="top", fontsize=7, color=INK_2, wrap=True)
    fig.subplots_adjust(hspace=0.16, wspace=0.04, bottom=0.1)
    fig.savefig(out / "figures" / "examples.png")
    plt.close(fig)


def draw(out, folder):
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    plt = style()

    fig, ax = plt.subplots(figsize=(7.6, 3.0))
    y = np.arange(len(METHODS))
    values = np.array([100 * m["methods"][k]["hit_rate"]["value"] for k in METHODS])
    low, high = (np.array([100 * m["methods"][k]["hit_rate"]["ci90"][i] for k in METHODS]) for i in (0, 1))
    ax.barh(y, values, 0.5, color=[GREY, GREY, SERIES[0]])
    ax.hlines(y, low, high, color=INK_2, lw=1.5)
    for yi, v, h in zip(y, values, high):
        ax.text(max(v, h) + 1.5, yi, f"{v:.1f}%", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, list(METHODS.values()))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlim=(0, 112), title="Key points found in the test photos",
           xlabel="Hit rate (%): visible points within 5% of the item's box diagonal.\nLines show rough 90% intervals. "
                  "The simple methods also get the labelled box or outline.")
    ax.xaxis.label.set_size(8)
    fig.savefig(out / "figures" / "hits.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(SPLITS))
    values = [100 * m["hit_rate_by_split"][k] for k in SPLITS]
    ax.bar(x, values, 0.5, color=[GREY, GREY, SERIES[0]])
    for xi, v in zip(x, values):
        ax.text(xi, v + 1.5, f"{v:.1f}%", ha="center", fontsize=9, color=INK_2)
    ax.set_xticks(x, list(SPLITS.values()))
    ax.grid(axis="x", visible=False)
    ax.set(ylim=(0, 108), title="The model's hit rate on different photos",
           ylabel="Hit rate (%)", xlabel="The models have different numbers of training photos.")
    ax.xaxis.label.set_size(8)
    fig.savefig(out / "figures" / "splits.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    x = np.arange(len(KINDS))
    for shift, name, colour in ((-0.26, "average_shape", GREY), (0, "closest_outline", SERIES[3]), (0.26, "model", SERIES[0])):
        values = [100 * m["methods"][name]["by_type"]["within_5_percent"].get(k, np.nan) for k in KINDS]
        ax.bar(x + shift, values, 0.24, color=colour, label=METHODS[name])
        for xi, v in zip(x + shift, values):
            if not np.isnan(v):
                ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=8, color=INK_2)
    ax.axhline(80, color=BAD, lw=1, ls="--")
    ax.text(-0.48, 81.5, "Test 2 needs an average of 80%", fontsize=8, color=BAD)
    ax.set_xticks(x, list(KINDS.values()))
    ax.grid(axis="x", visible=False)
    ax.set(xlim=(-0.5, 2.5), ylim=(0, 108), title="Measurements within 5% of the labelled distance", ylabel="Share of measurements (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.savefig(out / "figures" / "measurements.png")
    plt.close(fig)

    draw_examples(plt, out, folder)


if __name__ == "__main__":
    draw(results_dir(project_dir(__file__)), REPO / "data" / "interim" / "19-apparel-keypoints")
