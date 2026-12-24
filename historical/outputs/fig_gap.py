"""Figure 3 of the concise draft: redrawn from the stored curve (stage1a/review_2026-11/gap_response_curve.json),
which gap_response_curve.py computed from the frozen USDC/WETH 0.05% fit. Same numbers as figure2_gap_response.pdf; labels and style only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
H = Path(__file__).parent
d = json.loads((H / "../../../stage1a/review_2026-11/gap_response_curve.json").read_text())
C1, C2, INK, MUTE, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False})
x = np.array(d["grid_sd"]); w = np.array(d["weak"]); s = np.array(d["strong"]); pw, ps = d["pi"][1 - d["strong_idx"]], d["pi"][d["strong_idx"]]
avg = pw * w + ps * s
f, ax = plt.subplots(figsize=(5.6, 3.0))
for k in d["knots_sd"]:
    ax.axvline(k, color=GRID, lw=1.0, zorder=0)
ax.axhline(0, color=MUTE, lw=.7)
ax.plot(x, s, color=C1, lw=2, label=f"class A ({ps:.0%} of addresses)")
ax.plot(x, w, color=C2, lw=2, label=f"class B ({pw:.0%})")
ax.plot(x, avg, color=MUTE, lw=1.3, ls="--", label="class average")
ax.set_xlabel("scaled price gap, training standard deviations from the median")
ax.set_ylabel("gap response (log odds per SD)")
ax.legend(loc="lower right", fontsize=8, ncol=3, bbox_to_anchor=(1, 1.0))
f.savefig(H / "fig_gap_response.pdf", bbox_inches="tight"); f.savefig(H / "fig_gap_response.png", dpi=170, bbox_inches="tight")
