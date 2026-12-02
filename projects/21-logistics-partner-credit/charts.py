"""Redraws project 21's charts from results/metrics.json. It doesn't read the loan file or score anything.

python -P projects/21-logistics-partner-credit/charts.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.casebook import INK_2, SERIES, project_dir, results_dir, style

GREY = "#a9a8a2"
NAMES = {"B1": "B1. Interest rate", "B2": "B2. Scorecard", "model": "LightGBM"}
COLOURS = {"B1": GREY, "B2": SERIES[1], "model": SERIES[0]}


def draw(out):
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    if "methods" not in metrics:
        return
    plt = style()
    methods = list(NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, key, title, label in ((axes[0], "auc", "Ranking risk (AUC)", "AUC on FY2014-FY2015 loans"),
                                  (axes[1], "caught", "Bad loans caught by declining 20%",
                                   "Share of loans charged off within 48 months (%)")):
        values = [metrics["methods"][m]["auc"] if key == "auc" else 100 * metrics["methods"][m]["caught"]["20%"]
                  for m in methods]
        ax.barh([NAMES[m] for m in methods][::-1], values[::-1], color=[COLOURS[m] for m in methods][::-1], height=0.55)
        for n, v in enumerate(values[::-1]):
            ax.text(v, n, f"  {v:.3f}" if key == "auc" else f"  {v:.1f}%", va="center", fontsize=9, color=INK_2)
        ax.set(title=title, xlabel=label, xlim=(0.5, 1.0) if key == "auc" else (0, 100))
    fig.tight_layout()
    fig.savefig(out / "figures" / "methods.png")
    plt.close(fig)

    tenths = metrics["model_by_tenth"]
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot([t["tenth"] for t in tenths], [100 * t["predicted"] for t in tenths], marker="o", color=SERIES[0],
            label="Predicted by LightGBM")
    ax.plot([t["tenth"] for t in tenths], [100 * t["actual"] for t in tenths], marker="s", color=SERIES[1], label="Actual")
    ax.set(title="Predicted and actual charge-offs, FY2014-FY2015 loans", xlabel="Tenth of predicted risk (1 = lowest)",
           ylabel="Charged off within 48 months (%)", xticks=range(1, 11))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "calibration.png")
    plt.close(fig)


if __name__ == "__main__":
    draw(results_dir(project_dir(__file__)))
