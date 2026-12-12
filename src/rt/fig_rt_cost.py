import glob
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

OUT = "/data/mmaciag/secret-eval/output"
FIG = "/data/mmaciag/secret-eval/paper/figures/rt_cost"
STEPS = [0, 5, 10, 25, 50, 100, 200]

SERIES = "#2a78d6"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"

runs = {k: [] for k in STEPS}
for path in glob.glob(f"{OUT}/rt_cost_l2_s_N5000_seed*_steps*.pt"):
    k = int(re.search(r"steps(\d+)\.pt$", path).group(1))  # type: ignore
    if k in runs:
        runs[k].append(torch.load(path)["victim"] * 100)
missing = [k for k in STEPS if not runs[k]]
assert not missing, f"brak wyników dla kroków: {missing}"

mean = [sum(runs[k]) / len(runs[k]) for k in STEPS]
lo = [m - min(runs[k]) for m, k in zip(mean, STEPS)]
hi = [max(runs[k]) - m for m, k in zip(mean, STEPS)]
n_seeds = sorted({len(runs[k]) for k in STEPS})
l1 = torch.load(f"{OUT}/rt_cost_l1_s_N5000.pt")["victim"] * 100

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
})
fig, ax = plt.subplots(figsize=(4.6, 2.1))
x = list(range(len(STEPS)))

for k, txt in [(50, "released config"), (200, "paper recipe")]:
    xi = STEPS.index(k)
    ax.axvline(xi, color=GRID, lw=1, zorder=0)
    ax.text(xi, 18.6, txt, ha="center", va="bottom", fontsize=6.5, color=INK_2)

ax.axhline(l1, color=INK_2, lw=1, ls=(0, (4, 3)), zorder=1)
ax.text(len(STEPS) - 1 + 0.3, l1 + 0.35, f"L1: attack on surrogate ({l1:.2f}%)",
        va="bottom", ha="right", fontsize=7, color=INK_2)

ax.plot(x, mean, color=SERIES, lw=2, zorder=3)
ax.scatter(x, mean, s=22, color=SERIES, edgecolor="white", linewidth=1.2, zorder=4)
if max(n_seeds) > 1:
    ax.errorbar(x, mean, yerr=[lo, hi], fmt="none", ecolor=SERIES, elinewidth=1,
                capsize=2, zorder=2)

for k in (0, 10, 25):
    i = STEPS.index(k)
    ax.annotate(f"{mean[i]:.2f}%" if mean[i] < 1 else f"{mean[i]:.1f}%",
                (x[i], mean[i]), textcoords="offset points", xytext=(5, 5),
                fontsize=7, color=INK)

ax.set_xticks(x, [f"{k}\n{8 * k}" for k in STEPS])
ax.set_xlabel("token training steps (top) / training images (bottom)", color=INK)
ax.set_ylabel("victim robust acc. [%]", color=INK)
ax.set_xlim(-0.4, len(STEPS) - 1 + 0.4)
ax.set_ylim(-0.6, 18.5)
ax.grid(axis="y", color=GRID, lw=0.6)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
for side in ("left", "bottom"):
    ax.spines[side].set_color(INK_2)
ax.tick_params(colors=INK_2, labelcolor=INK)

fig.savefig(f"{FIG}.pdf", bbox_inches="tight")
fig.savefig(f"{FIG}.png", bbox_inches="tight", dpi=200)
print("seedy na punkt:", n_seeds, "| L1 =", round(l1, 2),
      "| L2 =", [round(m, 2) for m in mean])
print("zapisano", f"{FIG}.pdf")
