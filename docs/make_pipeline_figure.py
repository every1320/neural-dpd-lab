"""Draw the method pipeline diagram used in the report (figures/pipeline.png)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
fig, ax = plt.subplots(figsize=(10, 3.6), dpi=160)
ax.set_xlim(0, 100)
ax.set_ylim(0, 36)
ax.axis("off")


def box(x, y, w, h, title, sub, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="#555555", lw=0.8))
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=9.5, weight="bold", color="#191919")
    ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=7.5, color="#333333")


def arrow(x0, y0, x1, y1, label=""):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#555555"))
    if label:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.4, label, ha="center", fontsize=7, color="#555555")


box(1, 12, 16, 12, "Measured PA I/Q", "OpenDPD APA_200MHz\n3.5 GHz GaN Doherty", "#eef4fc")
box(22, 22, 17, 11, "Train twin", "DGRU-24, 2.9 k params\nNMSE -37.7 dB", "#eef4fc")
box(44, 22, 18, 11, "Neural DPD", "GRU/DGRU trained through\nfrozen twin + DAC clip", "#e8f7f2")
box(44, 3, 18, 11, "GMP DPD (baseline)", "least squares,\nindirect learning x3", "#fdeee6")
box(67, 12, 15, 12, "Scoring PA", "eval twin (GRU-40) or\nexact physics model", "#f3f3f3")
box(86, 12, 13, 12, "Metrics", "ACLR, EVM,\nPout, FLOPs", "#f3f3f3")
arrow(17, 21, 22, 27.5, "learn")
arrow(39, 27.5, 44, 27.5)
arrow(17, 15, 44, 8.5, "fit")
arrow(62, 27.5, 67, 20)
arrow(62, 8.5, 67, 16)
arrow(82, 18, 86, 18)
ax.text(74.5, 30, "never the model a\nDPD was trained through", ha="center", fontsize=7, color="#555555", style="italic")
fig.savefig(os.path.join(ROOT, "figures", "pipeline.png"), bbox_inches="tight")
print("ok")
