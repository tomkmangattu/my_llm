"""Plot the training log of the Wikipedia model.

Usage (from the repo root):
    uv run python wiki_notebooks/plot_training_log.py

Or in a notebook cell inside wiki_notebooks/:
    %run plot_training_log.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
LOG_PATH = HERE.parent / "data" / "wiki_model_log.json"
OUT_PATH = HERE / "loss_curve.png"

TRAIN, VAL = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

log = json.load(open(LOG_PATH))
steps = [r["step"] for r in log]
train = [r["train"] for r in log]
val = [r["val"] for r in log]
lr = [r["lr"] for r in log]

best = min(log, key=lambda r: r["val"])

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax, ax_lr) = plt.subplots(
    2, 1, figsize=(10, 7), sharex=True,
    gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12},
)

# --- loss panel ---
ax.plot(steps, train, color=TRAIN, lw=2, solid_capstyle="round", label="Train loss")
ax.plot(steps, val, color=VAL, lw=2, solid_capstyle="round", label="Validation loss")
ax.grid(axis="y", color=GRID, lw=1)
ax.set_ylabel("Cross-entropy loss")
ax.set_ylim(3, 11.5)

# direct labels at the line ends, in text color
end = steps[-1]
ax.annotate(f"Train {train[-1]:.2f}", (end, train[-1]), xytext=(8, -10),
            textcoords="offset points", color=TEXT, va="center")
ax.annotate(f"Val {val[-1]:.2f}", (end, val[-1]), xytext=(8, 8),
            textcoords="offset points", color=TEXT, va="center")

# start and best-val callouts
ax.annotate(f"Random weights: {val[0]:.2f}", (0, val[0]), xytext=(14, 0),
            textcoords="offset points", color=TEXT, va="center")
ax.scatter([best["step"]], [best["val"]], s=60, color=VAL,
           edgecolor="white", linewidth=2, zorder=3)
ax.annotate(f"Best val {best['val']:.3f}\n(step {best['step']:,})",
            (best["step"], best["val"]), xytext=(-20, 40),
            textcoords="offset points", ha="right", color=TEXT,
            arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 1})

ax.legend(frameon=False, loc="upper right", labelcolor=TEXT)
ax.set_title("GPT (76.8M params) pretrained on Wikipedia",
             loc="left", color=TEXT, fontsize=14, pad=12)

# --- learning-rate panel (own axis, not a second y-scale) ---
ax_lr.plot(steps, lr, color=MUTED, lw=2)
ax_lr.grid(axis="y", color=GRID, lw=1)
ax_lr.set_ylabel("Learning rate")
ax_lr.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0e}"))
ax_lr.set_xlabel("Training step")
ax_lr.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v/1000)}k"))
ax_lr.set_xlim(0, end * 1.1)

fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight", facecolor="white")
print(f"Saved {OUT_PATH}")
print(f"Best val loss {best['val']:.3f} at step {best['step']}")
plt.show()
