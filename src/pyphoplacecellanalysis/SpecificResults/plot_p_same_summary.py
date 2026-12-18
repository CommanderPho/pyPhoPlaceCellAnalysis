#!/usr/bin/env python3
"""Laps vs PBEs: how P(current track) changes across the track change (delta).

Reads the CSV your exporter already writes
(*_pre_post_delta_P_Short_hist_and_stats*.csv, filtered or UNFILTERED) and makes
one 3-panel figure:

  a  Change in P_same (post - pre) per session, laps vs PBEs.
  b  Where the lost P_same goes: change in the fraction of bins that are
     confidently current-track (>0.9), ambiguous (0.1-0.9) or confidently
     other-track (>0.9), laps vs PBEs, with the PBE-minus-lap p value.
  c  PBE change vs lap change per session, with a least-squares fit.

P_same = mean P_Long before delta, mean P_Short after delta.
p values: exact two-sided paired sign-flip test across sessions
(Monte Carlo with 100k draws above 20 sessions).

Usage:
    python plot_p_same_summary.py EXPORT.csv
    python plot_p_same_summary.py EXPORT.csv --out fig_p_same.png

Writes the PNG and, beside it, <name>_per_session.csv with every plotted value.
Needs numpy, pandas, matplotlib.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CLASSES = [("frac_matching_gt_0.9", "Confident\ncurrent track"),
           ("frac_mid_0.1_0.9", "Ambiguous"),
           ("frac_opposite_gt_0.9", "Confident\nother track")]
C_LAP, C_PBE, C_PBE_TEXT = "#4D4D4D", "#C8650B", "#A65408"
MARKERS = ["o", "^", "s", "D", "v", "P", "X"]


def signflip_p(x, n_mc=100_000, seed=0):
    """Two-sided paired sign-flip p value for mean(x) != 0."""
    x = np.asarray(x, float)
    n = len(x)
    if n <= 20:  # exact: all 2**n sign patterns, identity included
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_mc, n))
    null = np.abs((signs * x).mean(axis=1))
    return float(np.mean(null >= abs(x.mean()) - 1e-12))


def session_table(csv_path):
    d = pd.read_csv(csv_path)
    d = d[d.row_type == "session"].copy()
    pre = d.period == "pre-delta"
    d["P_same"] = np.where(pre, 1 - d.mean_P_Short, d.mean_P_Short)
    d["per"] = np.where(pre, "pre", "post")
    vals = ["P_same"] + [c for c, _ in CLASSES]
    w = d.pivot_table(index=["animal", "session"], columns=["event_type", "per"], values=vals)
    out = pd.DataFrame(index=w.index)
    for v in vals:
        for ev in ["laps", "pbes"]:
            out[f"{v}__{ev}_pre"] = w[(v, ev, "pre")]
            out[f"{v}__{ev}_post"] = w[(v, ev, "post")]
            out[f"d_{v}__{ev}"] = out[f"{v}__{ev}_post"] - out[f"{v}__{ev}_pre"]
        out[f"d_{v}__pbes_minus_laps"] = out[f"d_{v}__pbes"] - out[f"d_{v}__laps"]
    n_all = len(out)
    out = out.dropna()
    if len(out) < n_all:
        print(f"note: dropped {n_all - len(out)} session(s) missing laps or PBEs in a period")
    return out


def make_figure(csv_path, out_path="p_same_laps_vs_pbes.png"):
    out_path = Path(out_path)
    t = session_table(csv_path)
    n = len(t)
    an = t.index.get_level_values("animal")
    animals = sorted(an.unique())
    mk = {a: MARKERS[i % len(MARKERS)] for i, a in enumerate(animals)}

    dlap = t["d_P_same__laps"].to_numpy()
    dpbe = t["d_P_same__pbes"].to_numpy()
    inter = dpbe - dlap
    p_lap, p_pbe, p_int = signflip_p(dlap), signflip_p(dpbe), signflip_p(inter)
    p_cls = {c: signflip_p(t[f"d_{c}__pbes_minus_laps"]) for c, _ in CLASSES}
    slope, icpt = np.polyfit(dlap, dpbe, 1)
    r = np.corrcoef(dlap, dpbe)[0, 1]

    print(f"{csv_path}: {n} sessions, {len(animals)} animals")
    print(f"  P_same laps {t['P_same__laps_pre'].mean():.3f} -> {t['P_same__laps_post'].mean():.3f}  "
          f"change {dlap.mean():+.3f} (p={p_lap:.4f})")
    print(f"  P_same PBEs {t['P_same__pbes_pre'].mean():.3f} -> {t['P_same__pbes_post'].mean():.3f}  "
          f"change {dpbe.mean():+.3f} (p={p_pbe:.4f})")
    print(f"  PBE change minus lap change {inter.mean():+.3f} (p={p_int:.4f})")
    for c, lab in CLASSES:
        print(f"  {lab.replace(chr(10), ' '):24s} laps {t[f'd_{c}__laps'].mean():+.3f}  "
              f"PBEs {t[f'd_{c}__pbes'].mean():+.3f}  PBE minus lap p={p_cls[c]:.4f}")
    print(f"  PBE change vs lap change: r={r:.2f}, slope {slope:.2f}, intercept {icpt:+.3f}")
    print("  per animal (PBE change minus lap change):",
          t["d_P_same__pbes_minus_laps"].groupby(level="animal").mean().round(3).to_dict())

    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.75, 1.15], wspace=0.55)
    axA, axB, axC = (fig.add_subplot(gs[0, i]) for i in range(3))
    rng = np.random.default_rng(3)

    # a: change in P_same, laps vs PBEs
    jit = rng.uniform(-0.06, 0.06, n)
    for i in range(n):
        axA.plot([jit[i], 1 + jit[i]], [dlap[i], dpbe[i]], color="#BDBDBD", lw=0.6, zorder=1)
        axA.scatter(jit[i], dlap[i], marker=mk[an[i]], s=16, color=C_LAP, lw=0, zorder=2)
        axA.scatter(1 + jit[i], dpbe[i], marker=mk[an[i]], s=16, color=C_PBE, lw=0, zorder=2)
    for xpos, v in [(0, dlap.mean()), (1, dpbe.mean())]:
        axA.plot([xpos - 0.22, xpos + 0.22], [v, v], color="black", lw=1.8, zorder=3)
    axA.axhline(0, color="#9E9E9E", lw=0.6, ls="--", zorder=0)
    axA.set_xticks([0, 1])
    axA.set_xticklabels(["Laps", "PBEs"])
    axA.set_xlim(-0.45, 1.45)
    axA.margins(y=0.06)
    axA.set_ylabel("Change in P(current track)\n(post − pre)")
    word = "more" if inter.mean() < 0 else "less"
    axA.set_title(f"PBEs drop {abs(inter.mean()):.2f} {word},\np = {p_int:.3f}")

    # b: where the lost P_same goes
    allv = np.concatenate([t[f"d_{c}__{ev}"].to_numpy() for c, _ in CLASSES for ev in ["laps", "pbes"]])
    m = np.nanmax(np.abs(allv))
    top, bot = m + 0.19, -(m + 0.13)
    jb = np.random.default_rng(5).uniform(-0.05, 0.05, n)
    for j, (c, _) in enumerate(CLASSES):
        for off, ev, col in [(-0.19, "laps", C_LAP), (0.19, "pbes", C_PBE)]:
            v = t[f"d_{c}__{ev}"].to_numpy()
            axB.scatter(j + off + jb, v, s=9, color=col, alpha=0.55, lw=0, zorder=2)
            axB.plot([j + off - 0.13, j + off + 0.13], [v.mean()] * 2, color=col, lw=2.2, zorder=3)
        axB.text(j, top - 0.10, f"p = {p_cls[c]:.3f}", ha="center", va="bottom", fontsize=7)
    axB.text(-0.05, bot + 0.04, "Laps", color=C_LAP, ha="right", va="bottom", fontsize=7)
    axB.text(0.05, bot + 0.04, "PBEs", color=C_PBE_TEXT, ha="left", va="bottom", fontsize=7)
    axB.axhline(0, color="#9E9E9E", lw=0.6, ls="--", zorder=0)
    axB.set_xticks(range(len(CLASSES)))
    axB.set_xticklabels([lab for _, lab in CLASSES])
    axB.set_xlim(-0.55, 2.55)
    axB.set_ylim(bot, top)
    axB.set_ylabel("Change in fraction of bins\n(post − pre)")
    axB.set_title("Laps turn ambiguous;\nPBEs turn to the other track")

    # c: PBE change vs lap change
    lo = min(dlap.min(), dpbe.min(), 0) - 0.08
    hi = max(dlap.max(), dpbe.max(), 0) + 0.06
    axC.plot([lo, hi], [lo, hi], color="#9E9E9E", lw=0.8, ls=":", zorder=0)
    axC.axhline(0, color="#9E9E9E", lw=0.6, ls="--", zorder=0)
    axC.axvline(0, color="#9E9E9E", lw=0.6, ls="--", zorder=0)
    xs = np.linspace(dlap.min(), dlap.max(), 10)
    axC.plot(xs, icpt + slope * xs, color=C_PBE, lw=1.2, zorder=1)
    for i in range(n):
        axC.scatter(dlap[i], dpbe[i], marker=mk[an[i]], s=18, color="#333333", lw=0, zorder=2)
    axC.set_xlim(lo, hi)
    axC.set_ylim(lo, hi + 0.35 * (hi - lo))  # headroom keeps the legend off the data
    axC.set_xlabel("Lap change (post − pre)")
    axC.set_ylabel("PBE change (post − pre)")
    axC.set_title(f"PBE drop doesn't track\nlap drop (r = {r:.2f})")
    axC.legend(handles=[Line2D([], [], marker=mk[a], ls="", color="#333333", markersize=4, label=a)
                        for a in animals]
                       + [Line2D([], [], color=C_PBE, lw=1.2, label="fit"),
                          Line2D([], [], color="#9E9E9E", lw=0.8, ls=":", label="equal drop")],
               loc="upper left", handletextpad=0.3, handlelength=1.4, borderaxespad=0.1,
               labelspacing=0.3)

    for ax, letter, dx in [(axA, "a", -0.42), (axB, "b", -0.26), (axC, "c", -0.36)]:
        ax.text(dx, 1.16, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
                ha="left", va="bottom")

    fig.savefig(out_path)
    plt.close(fig)
    table_path = out_path.with_name(out_path.stem + "_per_session.csv")
    t.reset_index().to_csv(table_path, index=False)
    print(f"wrote {out_path} and {table_path}")
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", help="exporter CSV (*_pre_post_delta_P_Short_hist_and_stats*.csv)")
    ap.add_argument("--out", default="p_same_laps_vs_pbes.png", help="output PNG path")
    args = ap.parse_args()
    make_figure(args.csv, args.out)
