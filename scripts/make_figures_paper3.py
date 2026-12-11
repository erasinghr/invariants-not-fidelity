"""Figures for Paper 3 (Figs. 1-4).

Usage: python scripts/make_figures_paper3.py [OUTDIR] [REPORTS_DIR] [HAI_DIR]   (defaults: figures reports reports/hai_p3)
  REPORTS_DIR holds p3add_benign_only.json (cps-factory/reports);
  HAI_DIR holds hai_p3_summary.json and hai_p3_matched_fa.json.
Writes fig1_testbed.png, fig2_protocol.png, fig3_heatmap.png, fig4_hai.png at 400 dpi.

Fig. 1 and Fig. 2 are diagrams. Fig. 3 copies the supervised arms' rates from the Phase 3
records and checks the two benign-only columns against p3add_benign_only.json. Fig. 4 is
computed from the HAI result files.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle, FancyBboxPatch, Polygon, FancyArrowPatch
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
REP = sys.argv[2] if len(sys.argv) > 2 else "reports"
HAI = sys.argv[3] if len(sys.argv) > 3 else os.path.join("reports", "hai_p3")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "pdf.fonttype": 42, "ps.fonttype": 42})
INK, MUTED, GREY = "#1f1f1f", "#5c5c5c", "#7a7a7a"

# ---------------- Fig. 1: testbed ----------------
WATER, ALARM = "#d6e6f5", "#c0392b"
fig, ax = plt.subplots(figsize=(5.5, 3.3))
ax.set_xlim(0, 112); ax.set_ylim(-8, 72); ax.axis("off")
H = 60.0
def tank(x0, level, name):
    ax.add_patch(Rectangle((x0, 0), 14, H, fill=False, lw=1.2, ec=INK, zorder=3))
    ax.add_patch(Rectangle((x0, 0), 14, level, fc=WATER, ec="none", zorder=1))
    ax.plot([x0, x0 + 14], [55, 55], ls="--", lw=0.8, color=ALARM, zorder=2)
    ax.text(x0 + 7, -3.2, name, ha="center", va="top", fontsize=8)
tank(22, 29.3, "Tank 1 (level $h_1$)"); tank(62, 29.0, "Tank 2 (level $h_2$)")
for y in (25, 35):
    ax.plot([22, 36], [y, y], ls=":", lw=0.9, color=INK, zorder=2)
ax.text(37.0, 35, "pump off at 350 mm", va="center", fontsize=7)
ax.text(37.0, 25, "pump on at 250 mm", va="center", fontsize=7)
ax.text(37.0, 55, "high-high 550 mm", va="center", fontsize=7, color=ALARM)
ax.add_patch(FancyBboxPatch((2, 58.5), 11, 6, boxstyle="round,pad=0.4", fc="white", ec=INK, lw=1.0))
ax.text(7.5, 61.5, "pump", ha="center", va="center", fontsize=8)
ax.plot([13.4, 29, 29], [61.5, 61.5, 57], color=INK, lw=1.4)
ax.text(18.5, 62.6, "$q_{in}$", ha="center", va="bottom", fontsize=8)
ax.plot([36, 49], [3, 3], color=INK, lw=1.4); ax.plot([55, 69, 69], [3, 3, 0.0], color=INK, lw=1.4)
ax.add_patch(Polygon([[49, 0.8], [49, 5.2], [55, 0.8], [55, 5.2]], closed=True, fc="white", ec=INK, lw=1.0))
ax.text(52, 6.5, "V12  $q_{12}$", ha="center", va="bottom", fontsize=8)
ax.plot([76, 88], [3, 3], color=INK, lw=1.4)
ax.text(88.5, 3, "$q_{out}$ to sump", va="center", fontsize=8)
ax.add_patch(FancyBboxPatch((88, 34), 20, 16, boxstyle="round,pad=0.4", fc="white", ec=INK, lw=1.0))
ax.text(98, 45.5, "PLC", ha="center", va="center", fontsize=9)
ax.text(98, 40.5, "100 ms scan", ha="center", va="center", fontsize=7)
ax.text(98, 36.6, "Modbus/TCP", ha="center", va="center", fontsize=7)
ax.text(98, 30.5, "registers at 1 Hz:\n$h_1$, $h_2$ (mm)\n$q_{in}$, $q_{12}$, $q_{out}$ (cL/min)\npump coil",
        ha="center", va="top", fontsize=7, color=GREY, linespacing=1.25)
ax.plot([98, 98, 7.5], [50.6, 69, 69], ls="--", lw=0.8, color=GREY)
ax.annotate("", xy=(7.5, 65.1), xytext=(7.5, 69.05), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=GREY, ls="--"))
ax.text(55, 69.8, "pump command", ha="center", va="bottom", fontsize=7, color=GREY)
fig.savefig(os.path.join(OUT, "fig1_testbed.png")); plt.close(fig)

# ---------------- Fig. 2: protocol ----------------
ACC, ACCL, GRY = "#1b64be", "#e8f1fc", "#efefef"
fig = plt.figure(figsize=(6.05, 3.7))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
def box(x, y, ww, hh, title, body, tag):
    post = tag.startswith("post hoc")
    ax.add_patch(FancyBboxPatch((x, y), ww, hh, boxstyle="round,pad=0,rounding_size=1.0",
                                fc=GRY if post else ACCL, ec=MUTED if post else ACC, lw=0.9))
    ax.text(x + 1.1, y + hh - 1.3, title, ha="left", va="top", fontsize=7.5, fontweight="bold", color=INK, linespacing=1.1)
    ax.text(x + 1.1, y + hh - (8.4 if "\n" in title else 5.4), body, ha="left", va="top", fontsize=7, color=INK, linespacing=1.3)
    ax.text(x + ww - 1.1, y + 1.0, tag, ha="right", va="bottom", fontsize=7, style="italic", color=MUTED)
stages = [
 ("1  Realism", "Two-sample test,\ngeneric and physics-\naware classifiers;\nreal-vs-real control", "pre-specified"),
 ("2  Leave-one-\n    attack-out", "7 folds, 7 arms,\n5 seeds; headroom,\noracle, extra-real,\nnegative control", "pre-specified"),
 ("3  Signature-\n    level gaps", "D1: fab_clean, freeze\nD2: step, ramp,\nscale, freeze;\ninvariant-guided arms", "post hoc"),
 ("4  Prospective\n    test", "SWaT, WADI, HAI\nlists; mechanical\nselection rule;\nmodels frozen first", "prospective")]
w, h, y0, gap = 23.0, 23.5, 28.5, 2.33
xs = [0.8 + i * (w + gap) for i in range(4)]
for (t, b, tag), x in zip(stages, xs):
    box(x, y0, w, h, t, b, tag)
for x in xs[:-1]:
    ax.add_patch(FancyArrowPatch((x + w + 0.15, y0 + h / 2), (x + w + gap - 0.15, y0 + h / 2), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK))
ax.text(50, 58.6, "Stages 1–4 in simulation: gradient boosting on 17 physics features, threshold for 1 false-alarm\n"
        "episode per 24 h on 100 null days; metric = share of runs detected before harm",
        ha="center", va="center", fontsize=7, color=INK, linespacing=1.3)
w2, h2, y2 = 48.35, 17.0, 0.8
box(xs[0], y2, w2, h2, "5  Benign-only baselines",
    "Isolation Forest and Mahalanobis detector fitted to\nbenign windows only, same features and threshold\nrule; scored on the runs of stages 2–4", "post hoc")
box(xs[2], y2, w2, h2, "6  Real-data test on HAI 21.03",
    "Leave-one-loop-out over six control loops, 28 attacks;\nmodel-free residual features; threshold on train2,\nfalse alarms on train3 and test benign periods", "fixed before any HAI output")
for xa in (xs[1] + w / 2, xs[3] + w / 2):
    ax.add_patch(FancyArrowPatch((xa, y0 - 0.3), (xa, y2 + h2 + 0.3), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK))
ax.text(50, (y0 + y2 + h2) / 2, "added after all simulation results", ha="center", va="center", fontsize=7, color=MUTED, style="italic")
fig.savefig(os.path.join(OUT, "fig2_protocol.png")); plt.close(fig)

# ---------------- Fig. 3: heatmap ----------------
rows = ["D1 fab_clean", "D1 freeze", "D2 step", "D2 ramp", "D2 scale", "D2 freeze",
        "Z1 SWaT attack 1", "Z2 WADI attack 2", "Z3 HAI AP17", "Z1b control-law variant"]
cols = ["none", "naive", "reproduced (TabDDPM)", "interpolated (VAE)", "invariant", "invariant_onesided",
        "invariant_clean (post hoc)", "oracle", "Isolation Forest", "Mahalanobis"]
V = np.array([
 [0.062, 0.028, 0.072, 1.000, 1.000, 0.747, 1.000, 1.000, 1.000, 1.000],
 [0.656, 1.000, 0.681, 0.594, 1.000, 1.000, 1.000, 1.000, 0.975, 1.000],
 [0.094, 1.000, 0.875, 0.281, 1.000, 1.000, 1.000, 1.000, 0.637, 1.000],
 [0.000, 0.691, 0.859, 0.062, 1.000, 1.000, 1.000, 1.000, 0.572, 1.000],
 [0.000, 1.000, 1.000, 0.969, 1.000, 1.000, 1.000, 1.000, 0.787, 1.000],
 [0.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 0.975, 1.000],
 [0.000, 0.000, 0.000, 1.000, 0.019, 0.000, 1.000, 1.000, 0.000, 1.000],
 [1.000, 1.000, 0.525, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000],
 [0.969, 1.000, 0.619, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000],
 [0.031, 0.000, 0.000, 0.006, 0.000, 0.000, 0.000, 1.000, 0.000, 0.094]])
B = json.load(open(os.path.join(REP, "p3add_benign_only.json")))["detectors"]
fam = ["fab_clean", "freeze", "step", "ramp", "scale", "freeze", "z1_swat", "z2_wadi", "z3_hai", "z1b_swat_hist"]
for j, det in ((8, "iforest"), (9, "mahal")):
    rep = [B[det]["families"][f]["detected_rate" if f == "z2_wadi" else "before_harm_rate"] for f in fam]
    assert np.allclose(V[:, j], rep, atol=6e-4), (det, rep)
cmap = LinearSegmentedColormap.from_list("seq_blue", ["#f5f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
def fmt(v):
    return "0" if v == 0 else "1" if v == 1 else f"{v:.3f}".rstrip("0").lstrip("0")
fig, ax = plt.subplots(figsize=(5.75, 4.9))
im = ax.imshow(V, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i in range(V.shape[0]):
    for j in range(V.shape[1]):
        ax.text(j, i, fmt(V[i, j]), ha="center", va="center", fontsize=7, color="#ffffff" if V[i, j] > 0.55 else INK)
ax.set_xticks(np.arange(-.5, V.shape[1], 1), minor=True); ax.set_yticks(np.arange(-.5, V.shape[0], 1), minor=True)
ax.grid(which="minor", color="#ffffff", linewidth=1.4); ax.tick_params(which="minor", length=0)
ax.axhline(5.5, color=INK, linewidth=1.1); ax.axvline(7.5, color=INK, linewidth=1.1)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, fontsize=7, rotation=45, ha="left", rotation_mode="anchor")
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7.5)
ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.text(8.5, 9.75, "benign data only", ha="center", va="top", fontsize=7, color=MUTED)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Share of runs detected before harm", fontsize=7.5)
cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, length=0)
fig.savefig(os.path.join(OUT, "fig3_heatmap.png")); plt.close(fig)

# ---------------- Fig. 4: HAI operating points ----------------
S = json.load(open(os.path.join(HAI, "hai_p3_summary.json")))
M = json.load(open(os.path.join(HAI, "hai_p3_matched_fa.json")))
LOOPS = ["P1-PC", "P1-FC", "P1-LC", "P2-SC", "P2-TC", "P3-LC"]
DT = S["days_testbenign"]
fa_day = {a: float(np.mean([S["fa"][f"{a}|{L}"][1] for L in LOOPS]) / DT) for a in ["none", "naive", "invariant"]}
fa_day.update({a: float(np.mean(S["fa_benign_only"][a][1]) / DT) for a in ["iforest", "mahal"]})
det_t2, det_m, fa_m = S["pooled"], M["pooled"], M["cap"] / M["days"]
names = {"none": "none", "naive": "naive", "invariant": "invariant", "iforest": "Isolation Forest", "mahal": "Mahalanobis"}
colors = {"invariant": "#1b64be", "mahal": "#c2410c", "iforest": "#0f766e", "none": "#4d4d4d", "naive": "#8c8c8c"}
fig, ax = plt.subplots(figsize=(4.6, 3.3))
ax.axvline(1.0, ls="--", lw=0.8, color=GREY, zorder=1)
ax.text(1.06, 0.02, "budget:\n1 per day", fontsize=7, color=MUTED, va="bottom", ha="left")
for a in ["none", "naive", "invariant", "iforest", "mahal"]:
    c = colors[a]
    ax.scatter([fa_day[a]], [det_t2[a]], s=34, color=c, zorder=3, edgecolor="white", linewidth=0.6)
    if a in det_m:
        ax.plot([fa_day[a], fa_m], [det_t2[a], det_m[a]], color=c, lw=0.9, zorder=2)
        ax.scatter([fa_m], [det_m[a]], s=34, facecolor="white", edgecolor=c, linewidth=1.3, zorder=4)
offs = {"none": (fa_day["none"] * 1.08, det_t2["none"] - 0.035, "left"),
        "naive": (fa_day["naive"], det_t2["naive"] + 0.045, "center"),
        "invariant": (fa_day["invariant"] * 0.88, det_t2["invariant"], "right"),
        "iforest": (fa_day["iforest"] * 0.88, det_t2["iforest"], "right"),
        "mahal": (fa_day["mahal"] * 0.88, det_t2["mahal"] + 0.03, "right")}
for a, (x, y, ha) in offs.items():
    ax.text(x, y, names[a], fontsize=7.5, color=colors[a], ha=ha, va="center")
ax.set_xscale("log"); ax.set_xlim(0.06, 7); ax.set_ylim(-0.05, 1.05)
ax.set_xticks([0.1, 0.3, 1, 3]); ax.set_xticklabels(["0.1", "0.3", "1", "3"])
ax.set_xlabel("False-alarm episodes per day, test benign periods")
ax.set_ylabel("Share of 28 unseen-loop attacks detected")
hd = [Line2D([], [], ls="none", marker="o", ms=5.5, color="#4d4d4d", label="threshold set on train2"),
      Line2D([], [], ls="none", marker="o", ms=5.5, mfc="white", mec="#4d4d4d", mew=1.2, label="matched false alarms (post hoc)")]
ax.legend(handles=hd, loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
fig.savefig(os.path.join(OUT, "fig4_hai.png")); plt.close(fig)
print("figures written to", OUT)
