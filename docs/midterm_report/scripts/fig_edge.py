"""Edge-feasibility figure from measured laptop runs (RTX 4060, same pan map / Thermal-UAV sets as the text).
(a) per-candidate time by engine (20-frame stress subset, 80 candidates, medians)
(b) early-exit sweep on Thermal-UAV thermal_quick (466 frames)
(c) end-to-end seconds per image on the pan map (377 dev frames)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6})

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [1.35, 1, 1]})

# (a) per-candidate time, ms (medians); "other" = render + heads + rest of the candidate
eng = ["PyTorch", "TRT fp32\n(shipped)", "TRT fp32\nno TF32", "TRT fp16"]
tot = [201, 136, 153, 81]
bb = [61, 43, 48, 14]; co = [39, 20, 25, 10]; fi = [57, 29, 33, 14]
oth = [t - a - b - c for t, a, b, c in zip(tot, bb, co, fi)]
a = ax[0]; y = range(len(eng))[::-1]
left = [0] * 4
for vals, col, lab in [(bb, S1, "backbone"), (co, S2, "coarse attn."), (fi, S3, "fine"), (oth, "#b9b8b2", "other")]:
    a.barh(list(y), vals, left=left, color=col, height=0.62, edgecolor=SURF, linewidth=1.2, label=lab)
    left = [l + v for l, v in zip(left, vals)]
for yy, t in zip(y, tot):
    a.text(t + 4, yy, f"{t} ms", va="center", color=INK, fontsize=7)
a.set_yticks(list(y)); a.set_yticklabels(eng)
a.set_xlim(0, 240); a.set_xlabel("time per candidate (ms, median)", labelpad=2)
a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=6.3, frameon=False, ncol=4, handlelength=1.0, columnspacing=0.8)
a.set_title("(a) XoFTR engine, per candidate", loc="left", fontsize=8, color=INK)

# (b) early exit on Thermal-UAV quick: verify seconds per frame (mean)
N = ["off", "30", "50", "80"]; v = [0.697, 0.160, 0.183, 0.246]; sc = [50.55, 50.55, 50.68, 50.55]; cand = [10.0, 2.2, 2.5, 3.6]
b = ax[1]
cols = [S1 if n == "30" else "#9ec1ec" for n in N]
b.bar(N, v, color=cols, width=0.62, edgecolor=SURF, linewidth=1.2)
for i, (vv, s, c) in enumerate(zip(v, sc, cand)):
    b.text(i, vv + 0.02, f"{vv:.2f} s", ha="center", va="bottom", fontsize=6.5, color=INK)
    b.text(i, vv + 0.10, f"{s:.2f}", ha="center", va="bottom", fontsize=6.0, color=INK2)
b.text(3.45, 0.93, "grey: score/60", ha="right", fontsize=6.0, color=INK2)
b.set_xticks(range(4)); b.set_xticklabels([f"{n}\n({c:.1f})" for n, c in zip(N, cand)], fontsize=6.5)
b.set_ylim(0, 1.0); b.set_ylabel("verify time per frame (s, mean)"); b.set_xlabel("early exit N (candidates checked)", labelpad=2)
b.set_title("(b) early exit (Thermal-UAV, 466)", loc="left", fontsize=8, color=INK)

# (c) pan end-to-end, seconds per image
lab = ["PyTorch", "TRT\nfp32", "TRT\nfp16", "final"]
mean = [4.32, 3.55, 2.74, 2.58]; p90 = [7.18, 5.80, 4.23, 3.64]; score = [50.58, 50.90, 50.67, 50.01]; wrong = [2, 1, 1, 0]
c = ax[2]
c.bar(lab, mean, color=S1, width=0.62, edgecolor=SURF, linewidth=1.2, label="mean")
c.scatter(lab, p90, marker="D", s=14, color=INK, zorder=3, label="p90")
for i, (m, s, w) in enumerate(zip(mean, score, wrong)):
    c.text(i, p90[i] + 0.35, f"{s:.2f}\n{w} wrong", ha="center", va="bottom", fontsize=6.0, color=INK2)
c.set_ylim(0, 10.5); c.set_yticks([0, 2, 4, 6, 8, 10]); c.set_ylabel("seconds per image"); c.tick_params(axis="x", labelsize=6.8)
c.text(3.45, 10.2, "grey: score/60, wrong", ha="right", fontsize=6.0, color=INK2)
c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2, fontsize=6.3, frameon=False, handlelength=1.0)
c.set_title("(c) pan map, end to end", loc="left", fontsize=8, color=INK)

for x in ax:
    x.spines[["top", "right"]].set_visible(False)
    x.grid(axis="x" if x is ax[0] else "y", color=GRID, linewidth=0.5); x.set_axisbelow(True)
fig.tight_layout(w_pad=1.2)
fig.savefig("/home/claude/report/figures/fig_edge.png", dpi=300)
