"""χ² against the coefficient B of (1+z), minimized over the other parameters. Λcos is the half-line B < 0, flat ΛCDM is
B = 0. Reads records/sign_by_data.json; writes figures/fig_sign.pdf.

usage: python make_figure_sign.py [preview.png]
"""
import json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
from scipy.interpolate import CubicSpline
H = pathlib.Path(__file__).resolve().parent
P = json.loads((H / "records" / "sign_by_data.json").read_text())["profile"]
INK = "#222222"
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False, "font.size": 10, "axes.linewidth": 0.7, "axes.edgecolor": INK,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "pdf.fonttype": 42})

fig, a = plt.subplots(figsize=(4.9, 3.7))
a.axvspan(-1, 0, color="#efefef", lw=0)
a.axvline(0, color=INK, lw=0.9)
for k, c, ls, lab in (("SN+BAO", "#2a78d6", "-", "supernovae and BAO"),
    ("full file", "#7a7a7a", (0, (5, 2)), r"the same, with $z \leq 0.01$"),
    ("SN+BAO+CMB", "#eb6834", "-", "supernovae, BAO and CMB"),
    ("BAO+CMB", "#1f8a5b", (0, (1, 1.2)), "BAO and CMB")):
    p = P[k]
    x = np.linspace(p["B"][0], p["B"][-1], 400)
    a.plot(x, CubicSpline(p["B"], p["rise"])(x), color=c, ls=ls, lw=1.6, label=lab)
    a.plot(0, p["at_zero"], "o", ms=5, color=c, mec="white", mew=0.8, zorder=5, clip_on=False)

a.set_xlim(-0.24, 0.60)
a.set_ylim(0, 15)
a.set_xlabel(r"$B$, the coefficient of $(1+z)$")
a.set_ylabel(r"$\chi^2$ above its minimum")
w = dict(transform=a.get_xaxis_transform(), va="bottom", fontsize=9, color=INK)
a.text(-0.012, 1.015, r"$\Lambda$cos", ha="right", **w)
a.text(0.012, 1.015, r"excluded by $\Lambda$cos", ha="left", **w)
a.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.47, -0.17), ncol=2,
    handlelength=2.4, columnspacing=1.6)

(H / "figures").mkdir(exist_ok=True)
fig.tight_layout(pad=0.4)
fig.savefig(H / "figures" / "fig_sign.pdf", metadata={"CreationDate": None})
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=150)
