"""Draws both charts from results/metrics.json. It doesn't read any trip data or score anything.

python -P projects/23-shuttle-network/charts.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from common.casebook import BAD, INK_2, SERIES, project_dir, results_dir, style

LABELS = {"direct": "Direct (two-zone lines)", "greedy": "Greedy", "optimised": "Optimised"}
GREY = "#a9a8a2"


def draw(out):
    networks = json.loads((out / "metrics.json").read_text(encoding="utf-8"))["main"]["networks"]
    plt = style()

    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    y = np.arange(len(LABELS))
    for shift, key, colour, label in ((-0.19, "planned_reach", GREY, "Planned (March–April)"), (0.19, "may_reach", SERIES[0], "May")):
        values = [networks[k][key] for k in LABELS]
        ax.barh(y + shift, values, 0.34, color=colour, label=label)
        for yi, v in zip(y + shift, values):
            ax.text(v, yi, f" {v:,.0f}", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, list(LABELS.values()))
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.12)
    ax.set(title="Trips each network could reach, with the same budget",
           xlabel="Reachable trips per weekday morning (an upper limit)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.savefig(out / "figures" / "reach.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for k, colour in zip(LABELS, SERIES):
        curve = networks[k]["how_full_by_conversion"]
        ax.plot([100 * float(rate) for rate in curve], [100 * v for v in curve.values()], color=colour, label=LABELS[k])
    ax.axhline(50, color=INK_2, lw=1, ls="--")
    ax.axvline(10, color=BAD, lw=1, ls="--")
    ax.text(99, 51.5, "Half full", ha="right", fontsize=9, color=INK_2)
    ax.text(11.5, 95, "Test 3's limit: 10%", fontsize=9, color=BAD, va="center")
    ax.set(xlim=(0, 100), ylim=(0, 100), title="How full the shuttles would be in May",
           xlabel="Reachable trips that switch to the shuttle (%)", ylabel="Seats filled on trips out (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.savefig(out / "figures" / "conversion.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(results_dir(project_dir(__file__)))
