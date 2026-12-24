"""Figure 1 of the concise draft, from derived/eda_motivation.json (training rows define groups and bins; validation rows are shown)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
H = Path(__file__).parent; d = json.loads((H / "../derived/eda_motivation.json").read_text())
C1, C2, INK, MUTE, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9.5, "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6, "legend.frameon": False})
f, ax = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw=dict(wspace=.26)); x = d["gap_decile_median"]; v = d["validation"]; vo = d["validation_origins"]
ax[0].axhline(.5, color=MUTE, lw=.7); ax[0].axvline(0, color=MUTE, lw=.7)
ax[0].plot(x, v["marked"]["buy_share"], color=C1, marker="o", ms=4, lw=2, label=f"gap-closing (n = {vo['marked']})")
ax[0].plot(x, v["other"]["buy_share"], color=C2, marker="s", ms=4, lw=2, label=f"other (n = {vo['other']})")
ax[0].set_ylim(0, 1); ax[0].set_xlabel("scaled price gap (pool above exchange: positive)"); ax[0].set_ylabel("share of swaps that buy ETH"); ax[0].set_title("(a) Direction against the price gap"); ax[0].legend(loc="upper right", fontsize=8)
e = np.array(d["closing_share_hist"]["edges"]); c = np.array(d["closing_share_hist"]["counts"]); col = [C1 if lo >= .8 - 1e-9 else C2 for lo in e[:-1]]
ax[1].bar((e[:-1] + e[1:]) / 2, c, width=.046, color=col); ax[1].axvline(.8, color=INK, lw=1, ls="--"); ax[1].text(.79, max(c) * .97, "rule threshold 0.8", ha="right", va="top", fontsize=8, color=INK)
ax[1].set_xlabel("share of large-gap swaps that close the gap"); ax[1].set_ylabel("addresses"); ax[1].set_title("(b) Past gap-closing share by address"); ax[1].set_xlim(0, 1)
f.savefig(H / "fig_eda_motivation.pdf", bbox_inches="tight"); f.savefig(H / "fig_eda_motivation.png", dpi=170, bbox_inches="tight")
