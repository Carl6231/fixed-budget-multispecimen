#!/usr/bin/env python3
"""Build Track B supplementary figures S1 and S2 from the local study files.

Run with PYTHONDONTWRITEBYTECODE=1 python -W error positioning/plot_supp_s1_s2.py.
All drawing coordinates outside data axes are in points from the top left.
"""
import sys

sys.dont_write_bytecode = True

import json
import os
from fractions import Fraction as F
from itertools import permutations
from math import comb
from pathlib import Path
from unittest.mock import patch

POS = Path(__file__).resolve().parent
ROOT = POS.parent
THEORY = ROOT / "theory"
NAMES = ("FigureS1_TrackB_Theory_DeepDive", "FigureS2_TrackB_FourCI_and_Zurich_Sensitivity")
FORMATS = {"pdf": {"CreationDate": None, "ModDate": None}, "svg": {"Date": None}, "png": {}}


def restrict_writes(event, args):
    """Keep the CLI inside its six-file output contract, including library caches."""
    if event == "open":
        path, _, flags = args
        if flags & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR):
            if not isinstance(path, int) and Path(path).resolve() not in OUTPUTS:
                raise PermissionError(f"Unexpected write to {path}")


if __name__ == "__main__":
    OUTPUTS = {POS / f"{name}.{ext}" for name in NAMES for ext in FORMATS}
    sys.addaudithook(restrict_writes)

# Use the existing directory for config discovery and read the user's font index.
# Otherwise a read-only home causes Matplotlib to create a temporary cache.
os.environ["MPLCONFIGDIR"] = str(POS)
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
with patch.object(mpl, "get_cachedir", return_value=str(Path.home() / ".matplotlib")):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Text
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

NAVY, BLUE, ORANGE, RED = "#004488", "#0072B2", "#D55E00", "#CC3311"
PINK, TEAL, AMBER = "#AA3377", "#009E73", "#E69F00"
INK, SLATE, GRID = "#111827", "#555555", "#CBD5E1"
PALE, MINT, WARM = "#EFF6FD", "#EAF8F4", "#FFF3E5"
SIZE = (15.5, 11.2)
W, H = (72 * i for i in SIZE)
DPI = 300
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    "legend.fontsize": 8.0, "legend.fancybox": False, "legend.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#475569",
    "axes.linewidth": 0.8, "xtick.color": "#1E293B", "ytick.color": "#1E293B",
    "text.color": INK, "axes.labelcolor": INK, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "TrackB-S1-S2", "savefig.dpi": DPI,
    "figure.dpi": DPI, "savefig.bbox": None, "figure.facecolor": "white",
})


def page():
    fig = Figure(figsize=SIZE, dpi=DPI)
    FigureCanvasAgg(fig)
    return fig


def axes(fig, x, y, w, h):
    ax = fig.add_axes((x/W, 1-(y+h)/H, w/W, h/H))
    ax.tick_params(length=2.6, width=.65, pad=3)
    return ax


def label(fig, x, y, s, size=8.5, color=INK, bold=False, ha="left", **kwargs):
    return fig.text(x/W, 1-y/H, s, fontsize=size, color=color, ha=ha, va="center",
                    weight="bold" if bold else "normal", **kwargs)


def heading(fig, x, y, letter, title):
    label(fig, x, y, letter, 14, bold=True)
    label(fig, x+24, y, title, 10.7, bold=True)


def key(fig, x, y, handles, columns=None, **kw):
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(x/W, 1-y/H),
               ncols=columns or len(handles), columnspacing=1.5, borderpad=.38,
               borderaxespad=0, handletextpad=.6, framealpha=1, **kw)


def grid(ax, axis="y"):
    ax.grid(axis=axis, ls="--", lw=.55, color=GRID, alpha=.82)


def qa(fig, name):
    """Inspect the entire artist tree, including child axes, offset text and legends."""
    assert isinstance(fig.canvas, FigureCanvasAgg) and fig.dpi == DPI
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.get_window_extent(renderer)
    boxes, clips, overlaps = [], [], []
    for artist in fig.findobj(match=Text):
        s = artist.get_text().strip()
        if not artist.get_visible() or not s:
            continue
        box = artist.get_window_extent(renderer)
        if artist.get_bbox_patch() is not None:
            box = box.union([box, artist.get_bbox_patch().get_window_extent(renderer)])
        assert artist.get_fontsize() >= 7.5, (s, artist.get_fontsize())
        assert np.isfinite(box.extents).all() and box.width > 0 and box.height > 0, s
        if not (canvas.contains(box.x0, box.y0) and canvas.contains(box.x1, box.y1)):
            clips.append((s, box.bounds))
        for other, old in boxes:
            if box.overlaps(old):
                overlaps.append((s, other, round(min(box.x1, old.x1)-max(box.x0, old.x0), 2),
                                 round(min(box.y1, old.y1)-max(box.y0, old.y0), 2)))
        boxes.append((s, box))
    print(f"{name} | Agg {DPI} dpi | {len(boxes)} text boxes | "
          f"{len(overlaps)} overlaps | {len(clips)} canvas clippings")
    if clips or overlaps:
        raise AssertionError(f"{name}: {clips[:8]=}, {overlaps[:12]=}")
    assert boxes and fig.canvas.get_width_height() == (4650, 3360)


GAUSS, LOG = "Gaussian_L2", "LogNormal_MARE_CV0p267"
SCENARIOS = [
    ("high_icc_kappa1p5", "High ICC", "High 1.5", TEAL, "o", 100),
    ("high_icc_kappa2", "High ICC", "High 2", ORANGE, "s", 100),
    ("cptac_random", "CPTAC random", "CPTAC", NAVY, "D", 100),
    ("mod_icc_kappa2p4", "Moderate ICC", "Mod.", BLUE, "^", 10),
    ("low_icc_kappa2p4", "Low ICC", "Low", PINK, "v", 3),
    ("high_penalty_reversal", "High penalty", "Reversal", RED, "P", 1.2),
]
SIZES = [8, 12, 24, 50]
REPS = [1, 5, 25, 100, np.inf]


def partition_data():
    p = pd.read_csv(THEORY / "shared_partition_vs_indep.csv", float_precision="round_trip")
    g = p.model.eq(GAUSS)
    assert g.sum() == 120 and p.model.eq(LOG).sum() == 48
    assert p.p_all_indep_theory.notna().equals(g)
    assert not p.duplicated(["model", "scenario", "n_groups", "R_replicates"]).any()
    # No theoretical independent probability was supplied for log-normal MARE.
    p["reference"] = p.p_all_indep_theory.where(g, p.p_all_indep_emp)
    assert p.reference.between(0, 1).all() and p.p_all_shared_uncond.between(0, 1).all()
    p["gap"] = 100 * (p.p_all_shared_uncond - p.reference)
    return p


def pass_panel(fig, p):
    heading(fig, 14, 21, "A", "All-group pass probability across sampling replicates")
    gauss = p[p.model == GAUSS]
    focus = gauss[gauss.n_groups == 24]
    label(fig, 24, 44, "Gaussian L2  ·  n = 24  ·  Pass (%)", 8.6, bold=True)
    key(fig, 380, 44, [Line2D([], [], color=SLATE, lw=2.2, label="Shared (color = scenario)"),
                        Line2D([], [], color=INK, ls="--", lw=1.2, label="Independent theory")])
    for i, (sc, name, _, color, marker, top) in enumerate(SCENARIOS):
        sub = focus[focus.scenario == sc].sort_values("R_replicates")
        assert sub.R_replicates.tolist() == REPS
        x, y = 45 + 174*(i % 3), 73 + 93*(i // 3)
        label(fig, x+68, y-10, f"{name}   κ = {sub.kappa.iloc[0]:g}", 8.7, INK, True, "center")
        ax = axes(fig, x, y, 136, 61)
        ax.plot(range(5), 100*sub.p_all_shared_uncond, color=color, marker=marker,
                ms=5.4, mec="white", mew=.5, lw=2.3)
        ax.plot(range(5), 100*sub.p_all_indep_theory, color=INK, ls=(0, (4, 2.5)), lw=1.1)
        ax.set(xticks=range(5), xticklabels=["1", "5", "25", "100", "∞"],
               xlim=(-.18, 4.18), ylim=(-.045*top, top*1.06), yticks=[0, top/2, top])
        ax.set_yticklabels([f"{t:g}" for t in (0, top/2, top)])
        grid(ax)
    label(fig, 287, 253, "Sampling replicates (R)", 8.1, SLATE, True, "center")
    label(fig, 25, 270, "Failure as R grows", 8.4, bold=True)
    label(fig, 119, 270, "κ < 2   Exponential (Cramér)", 8.3, "#007654", True)
    label(fig, 258, 270, "κ = 2   Algebraic R⁻¹ᐟ²", 8.3, ORANGE, True)
    label(fig, 373, 270, "κ > 2   Positive failure floor", 8.3, RED, True)

    # Each column is one R value. Keep the four observed log-normal R values.
    label(fig, 25, 290, "Shared pass (%)", 8.6, bold=True)
    cmap = LinearSegmentedColormap.from_list("pass", ["#F0F5FA", "#60B5DD", NAVY])
    scale = axes(fig, 119, 286.5, 91, 7)
    scale.pcolormesh(np.linspace(0, 1, 128)[None, :], cmap=cmap, rasterized=False)
    scale.set(xticks=[], yticks=[])
    scale.spines[:].set_visible(False)
    label(fig, 114, 290, "0", 7.7, ha="right")
    label(fig, 215, 290, "100", 7.7)
    label(fig, 257, 290, f"Gaussian L2  ({len(gauss)})", 8.4, NAVY, True)
    label(fig, 536, 290, f"Log-normal MARE  ({len(p)-len(gauss)})", 8.4, PINK, True, "right")

    left, drawn = 45, 0
    for model, indices, reps in [(GAUSS, range(6), REPS), (LOG, [1, 2, 5], [1, 25, 100, np.inf])]:
        for i in indices:
            sc, _, short, *_ = SCENARIOS[i]
            rows = p[(p.model == model) & (p.scenario == sc)]
            z = rows.pivot(index="n_groups", columns="R_replicates",
                           values="p_all_shared_uncond").loc[SIZES, reps].to_numpy()
            assert np.isfinite(z).all()
            drawn += z.size
            width = len(reps)*10.8
            label(fig, left+width/2, 306, short, 7.7, INK, True, "center")
            ax = axes(fig, left, 313, width, 37)
            ax.pcolormesh(z, vmin=0, vmax=1, cmap=cmap, lw=.35, edgecolors="white")
            ax.set(ylim=(4, 0), yticks=np.arange(4)+.5 if i == 0 else [], xticks=[])
            if i == 0:
                ax.set_yticklabels(SIZES)
                ax.set_ylabel("n", labelpad=2)
            ax.tick_params(length=0, labelsize=7.6)
            ax.spines[:].set_visible(False)
            left += width+3.5
        left += 6
    assert drawn == len(p) == 168
    label(fig, 25, 362, "R runs left to right within each block. Gaussian  1, 5, 25, 100, ∞     ·     MARE  1, 25, 100, ∞  (CV = 0.267)", 8, SLATE)
    gmax, fmax = gauss.gap.abs().max(), focus.gap.abs().max()
    label(fig, 25, 379, f"Max |shared − theory|     {fmax:.2f} pp at n = 24     ·     {gmax:.2f} pp across all Gaussian settings", 8.5, NAVY, True)
    print(f"S1A | {len(focus)} Gaussian curve pairs of probabilities, {drawn} tiles | "
          f"max absolute gaps at n=24 / all Gaussian: {fmax:.4f} / {gmax:.4f} pp")


def role_values(check):
    """TB3 JSON stores a check summary. Reconstruct roles exactly in units of s.

    The zero-noise inputs are the three check_nonexch_6role calls in
    theory/run_track_b_theory.py (TB3), with p and the covariances divided by s.
    """
    assert check["passed"] and "5s/144" in check["note"]
    cases = [(F("5.66029"), (1, 1, 1)), (F(3), (1, 0, 0)),
             (F(1, 4), (F(-1, 2), 0, F(-1, 4)))]
    roles = list(permutations(range(3)))
    results = []
    for p, (r12, r13, r23) in cases:
        corr = [[1, r12, r13], [r12, 1, r23], [r13, r23, 1]]
        assert np.linalg.eigvalsh(np.asarray(corr, float)).min() >= -1e-14
        d = p + 1
        swap, gain = [], []
        for a, b, c in roles:
            ab, ac, bc = p + corr[a][b], p + corr[a][c], p + corr[b][c]
            swap.append(bc - ab/2)
            residual = d - ab**2/d
            gain.append((bc - ab*ac/d)**2 / residual if residual else F(0))
        pooled_cov = p + F(r12 + r13 + r23, 3)
        swap.append(sum(swap)/6)
        gain.append(sum(gain)/6)
        assert swap[-1] == pooled_cov/2
        results.append((swap, gain))
    assert results[0][0][-1] > 0 and not any(results[0][1])
    assert results[1][0][-1] == F(5, 3) and results[1][1][-1] == F(7, 12)
    swap, gain = results[-1]
    assert swap[-1] == pooled_cov == 0 and all(i > 0 for i in gain)
    assert sorted(swap) == sorted(-v for v in swap)
    assert gain[-1] == F(5, 144)
    return roles, results


def roles_panel(fig, check):
    heading(fig, 566, 21, "B", "Swap penalties and incremental information by ordered role")
    roles, results = role_values(check)
    label(fig, 580, 44, "Role abc uses sources a and b to predict c. Bars show six roles and their mean in units of s.", 8.7)
    triples = ["(1, 1, 1)", "(1, 0, 0)", "(−1/2, 0, −1/4)"]
    names = ["A   Redundant", "B   Asymmetric", "C   Positive definite"]
    ratios = ["5.66029", "3", "1/4"]
    ticks = [([0, 1, 2, 3], [0, .5, 1, 1.5]), ([0, 1, 2], [0, .5, 1, 1.5]),
             ([-.4, -.2, 0, .2, .4], [0, .02, .04, .06])]
    limits = [((-.12, 3.8), (-.08, 2)), ((-.10, 2.9), (-.08, 2)),
              ((-.44, .44), (-.0025, .062))]
    label(fig, 578, 151, r"Swap penalty   $\delta_{\mathrm{2nd}}/s$", 9, ha="center", rotation=90)
    label(fig, 578, 274, r"Information   $I_{b\mid a;c}/s$", 9, ha="center", rotation=90)
    for i, pair in enumerate(results):
        x = 612 + i*174
        label(fig, x+69, 64, names[i], 9.3, INK, True, "center")
        label(fig, x+69, 80, f"ρ = {triples[i]}     p/s = {ratios[i]}", 8, SLATE, ha="center")
        for j, vals in enumerate(pair):
            y = 110 + 123*j
            color = BLUE if j == 0 else TEAL
            avg = f"{float(vals[-1]):.6f}" if i == j == 0 else str(vals[-1])
            label(fig, x+69, y-11, f"Mean = {avg}", 8.6, NAVY, True, "center")
            ax = axes(fig, x, y, 138, 83)
            ax.axvspan(5.5, 6.5, color=PALE, lw=0)
            ax.axhline(0, lw=.8, color=SLATE)
            colors = [color if v >= 0 else ORANGE for v in vals[:-1]] + [NAVY]
            ax.bar(range(7), np.array(vals, float), color=colors, width=.7, zorder=3)
            for k, val in enumerate(vals):
                if val == 0:
                    ax.plot(k, 0, "o", ms=4, color=colors[k], mfc="white", mew=1.15, zorder=4)
            ax.set(xlim=(-.55, 6.55), ylim=limits[i][j], yticks=ticks[i][j], xticks=range(7))
            ax.set_xticklabels(["".join(str(k+1) for k in abc) for abc in roles] + ["Avg"])
            ax.get_xticklabels()[-1].set_fontweight("bold")
            ax.tick_params(axis="x", labelsize=7.6, length=0, pad=4)
            ax.tick_params(axis="y", labelsize=7.8)
            grid(ax)
    label(fig, 580, 345, "ρ lists the correlations for pairs 12, 13 and 23. Open circles mark exact zeros.", 8.2, SLATE)
    label(fig, 580, 362, "In C, the six penalties cancel in pairs (±1/8, ±3/8, ±1/4). All six information gains are positive.", 8.4)
    label(fig, 580, 379, r"Case C     Role-specific mean $I_{b\mid a;c}=5s/144$     ·     Role-pooled $I_{2\mid 1}=0$", 9, NAVY, True)
    print(f"S1B | 3 cases × 2 measures × 7 bars | C: δ/s = {results[2][0][-1]}, "
          f"mean I/s = {results[2][1][-1]}, pooled I/s = 0")


def failure_distribution(check):
    # TB2 uses the triples (-1,0,1) and 0 < ΔW < 1/6. Only identical triples fail.
    slides = (-1, 0, 1)
    counts = [sum(a == b == c for a, b, c in zip(slides, p, q))
              for p in permutations(slides) for q in permutations(slides)]
    mass = [F(counts.count(k), len(counts)) for k in range(4)]
    f = F(sum(counts), 3*len(counts))
    independent = [comb(3, k)*f**k*(1-f)**(3-k) for k in range(4)]
    var = [sum((k-3*f)**2*t for k, t in enumerate(m)) for m in (mass, independent)]
    assert check["passed"] and len(counts) == 36 and f == F(1, 9)
    assert var == [F(7, 18), F(8, 27)] and mass[0] == F(13, 18)
    assert all(str(v) in check["note"] for v in [*var, mass[0], f])
    return counts, mass, independent, var


def partition_panel(fig, p, check):
    heading(fig, 14, 414, "C", "Complete partitions in a fixed cohort and unconditional simulations")
    counts, shared, indep, var = failure_distribution(check)
    label(fig, 128, 441, "Exact enumeration   ·   n = 3", 9.3, INK, True, "center")
    label(fig, 128, 459, "Each patient contributes slides (−1, 0, 1).", 8.3, SLATE, ha="center")
    label(fig, 128, 475, f"3! × 3! = {len(counts)} matchings   ·   Per-group failure prob. = 1/9", 8.1, SLATE, ha="center")
    ax = axes(fig, 53, 514, 170, 128)
    for mass, dx, name, color in [(shared, -.2, "Shared", NAVY), (indep, .2, "Independent", ORANGE)]:
        ax.bar(np.arange(4)+dx, np.array(mass, float)*100, .38, label=name, color=color, zorder=3)
    grid(ax)
    ax.set(xticks=range(4), yticks=[0, 20, 40, 60, 80], ylim=(0, 83),
           ylabel="Probability (%)", xlabel=r"Failed groups  $N_{\mathrm{fail}}$")
    ax.legend(loc="center", bbox_to_anchor=(.45, 1.16), ncols=2, columnspacing=1.3,
              handlelength=1.45, framealpha=1)
    label(fig, 128, 687, "Shared counts in order    " + "  /  ".join(str(counts.count(i)) for i in range(4)),
          8.2, NAVY, True, "center")
    for x, text in zip((72, 149, 211), ("Quantity", "Shared", "Independent")):
        label(fig, x, 711, text, 8.3, INK, True, "center")
    for i, (desc, a, b) in enumerate([
            (r"$\mathrm{Var}(N_{\mathrm{fail}})$", str(var[0]), str(var[1])),
            ("Decimal", f"{float(var[0]):.4f}", f"{float(var[1]):.4f}"),
            ("P(all three)", str(shared[0]), "(8/9)³"),
            ("Percent", f"{float(shared[0]):.1%}", f"{float(indep[0]):.1%}")]):
        for x, text, color in zip((72, 149, 211), (desc, a, b), (INK, NAVY, ORANGE)):
            label(fig, x, 731+16*i, text, 8.5, color, i % 2 == 0, "center")

    label(fig, 399, 441, "Signed differences   ·   all 168 settings", 9.3, INK, True, "center")
    label(fig, 399, 459, "The independent reference is theoretical for Gaussian L2", 8.3, SLATE, ha="center")
    label(fig, 399, 475, "and empirical for log-normal MARE.", 8.3, SLATE, ha="center")
    ax = axes(fig, 299, 514, 228, 128)
    grid(ax)
    ax.axvline(0, color=SLATE, ls="--", lw=.9)
    groups = [(GAUSS, NAVY, "Gaussian L2"), (LOG, PINK, "MARE")]
    for i, (model, color, name) in enumerate(groups):
        g = np.sort(p.loc[p.model == model, "gap"])
        y = 100*np.arange(1, len(g)+1)/len(g)
        ax.step(np.r_[-1.7, g, 5.65], np.r_[0, y, 100], where="post", color=color,
                lw=1.6, ls=["-", "--"][i], label=f"{name}  ({len(g)})")
        ax.scatter(g, y, s=6, marker=["o", "^"][i], color=color, zorder=3)
        stats = [name, sum(g < 0), sum(g == 0), sum(g > 0), f"{np.median(g):+.3f}", f"{max(abs(g)):.3f}"]
        for x, head, entry in zip([296, 350, 380, 408, 454, 510],
                                  ["Model", "< 0", "= 0", "> 0", "Median", "Max |gap|"], stats):
            if i == 0:
                label(fig, x, 711, head, 8.1, INK, True, "center")
            label(fig, x, 731+20*i, str(entry).replace("-", "−"), 8.4, color, i == 0, "center")
        print(f"S1C | {model} | {len(g)} {['theory', 'empirical'][i]} comparisons | "
              f"range {min(g):+.4f} to {max(g):+.4f} pp")
    ax.set(xlim=(-1.7, 5.65), ylim=(-3, 104), yticks=[0, 25, 50, 75, 100],
           xticks=range(-1, 6), ylabel="Cumulative share (%)", xlabel="Shared − independent (pp)")
    ax.legend(loc="center", bbox_to_anchor=(.45, 1.16), ncols=2, columnspacing=1.4, framealpha=1)
    label(fig, 399, 687, "Positive values favor shared partitions.", 8.2, NAVY, True, "center")
    label(fig, 399, 779, "Counts use the probabilities at CSV precision.", 8.1, SLATE, ha="center")
    print(f"S1C | {len(counts)} matchings | variances {var[0]}, {var[1]} | "
          f"all-pass {float(shared[0]):.4%}, {float(indep[0]):.4%}")


METHODS = ["jackknife_t", "paired_t", "boot_percentile", "boot_bca"]
METHOD_COLORS = [NAVY, ORANGE, TEAL, PINK]
ESTIMANDS = ["raw_split_gain", "price_wrong_s2", "lopo_I21", "lopo_D_blup"]
ICCS = [.85, .58, .25]
NS = [8, 12, 16, 24, 50]


def coverage_panel(fig, c):
    heading(fig, 566, 414, "D", "Coverage gaps and standardized bias across sample sizes")
    label(fig, 579, 438, "Coverage gap = finite-n expectation coverage − oracle coverage (pp)", 8.6, bold=True)
    label(fig, 1099, 438, "Bias / empirical SD", 8.5, INK, True, "right")
    c["gap"] = 100*(c.cov_expected_finite_n_95 - c.cov_oracle_95)
    c["bias"] = c.bias_vs_oracle/c.empirical_sd
    idx = pd.MultiIndex.from_product([ICCS, ESTIMANDS, NS, METHODS])
    mat = c.set_index(["icc", "estimand", "n_patients", "ci_method"]).loc[idx]
    gaps = mat.gap.to_numpy().reshape(12, 5, 4)
    bias = mat.bias.to_numpy().reshape(12, 5, 4)
    assert gaps.size == len(c) == 240 and np.isfinite(gaps).all()
    assert np.isfinite(bias).all() and (np.ptp(bias, axis=2) == 0).all()
    assert c.n_trials.eq(2000).all()
    # Give each side of zero its own saturation limit. The label gives the magnitude.
    cmap = LinearSegmentedColormap.from_list("signed", [ORANGE, "#FFF1D5", "#FAFCFF", "#A0CFEF", NAVY])
    y, height = 466, 204
    label(fig, 576, 456, "ICC", 7.9, SLATE, True)
    label(fig, 601, 456, "Target", 7.9, SLATE, True)
    for i in range(12):
        yc = y + height*(i+.5)/12
        label(fig, 576, yc, f"{ICCS[i//4]:.2f}", 7.8, SLATE)
        label(fig, 601, yc, ["Raw D", "Price P₂", "LOPO I₂₁", "LOPO D"][i % 4], 7.8, INK, i % 4 == 2)
    for j, title in enumerate(["Jackknife t", "Paired t", "Percentile", "BCa", "Bias / SD"]):
        is_bias = j == 4
        x, width = (992, 109) if is_bias else (642 + 87*j, 85)
        label(fig, x+width/2, 456, title, 8.4, (METHOD_COLORS+[INK])[j], True, "center")
        ax = axes(fig, x, y, width, height)
        values = bias[:, :, 0] if is_bias else gaps[:, :, j]
        norm = TwoSlopeNorm(0, -.06, .45) if is_bias else TwoSlopeNorm(0, -6.5, 1.5)
        ax.pcolormesh(values, cmap=cmap, norm=norm, edgecolors="white", lw=.4)
        ax.set(ylim=(12, 0), xticks=np.arange(5)+.5, xticklabels=NS, yticks=[])
        ax.tick_params(length=0, labelsize=7.7, pad=4)
        ax.spines[:].set_visible(False)
        for k in (4, 8):
            ax.axhline(k, color="#64748B", lw=.9)
        for (r, col), v in np.ndenumerate(values):
            if is_bias:
                s = f"{v:.2f}".replace("-0.00", "0.00").replace("0.", ".")
            else:
                # Half away from zero, including the 0.05 pp Monte Carlo steps.
                rounded = np.sign(v)*np.floor(abs(v)*10 + .50000001)/10
                s = f"{rounded:.1f}" if rounded else "0"
            # Use the narrower face from the page palette in the 17 pt cells.
            ax.text(col+.5, r+.5, s.replace("-", "−"), ha="center", va="center",
                    family=["Arial", "Helvetica"], fontsize=7.5,
                    color="white" if norm(v) < .075 or norm(v) > .84 else INK)
    label(fig, 815, 694, "Cohort size n  (2,000 trials per setting)", 8.0, SLATE, ha="center")
    # Explicit quantitative color scales for coverage gap (pp) and standardized bias (Bias / SD)
    label(fig, 578, 712, "Gap (pp)", 7.8, INK, True)
    label(fig, 636, 712, "−6.5", 7.6, SLATE, ha="right")
    g_sc = axes(fig, 640, 708.5, 116, 7)
    g_vals = np.linspace(-6.5, 1.5, 160)[None, :]
    g_sc.pcolormesh(g_vals, cmap=cmap, norm=TwoSlopeNorm(0, -6.5, 1.5), rasterized=False)
    g_sc.set(xticks=[], yticks=[])
    g_sc.spines[:].set_visible(False)
    g_sc.axvline(160 * (0 - (-6.5)) / (1.5 - (-6.5)), color=INK, lw=.7)
    label(fig, 734, 721, "0", 7.5, SLATE, ha="center")
    label(fig, 760, 712, "+1.5", 7.6, SLATE)

    label(fig, 836, 712, "Bias / SD", 7.8, INK, True)
    label(fig, 908, 712, "−0.06", 7.6, SLATE, ha="right")
    b_sc = axes(fig, 912, 708.5, 150, 7)
    b_vals = np.linspace(-0.06, 0.45, 160)[None, :]
    b_sc.pcolormesh(b_vals, cmap=cmap, norm=TwoSlopeNorm(0, -0.06, 0.45), rasterized=False)
    b_sc.set(xticks=[], yticks=[])
    b_sc.spines[:].set_visible(False)
    b_sc.axvline(160 * (0 - (-0.06)) / (0.45 - (-0.06)), color=INK, lw=.7)
    label(fig, 930, 721, "0", 7.5, SLATE, ha="center")
    label(fig, 1066, 712, "+0.45", 7.6, SLATE)

    low = mat.loc[(.25, "lopo_I21", 8, "paired_t")]
    high = mat.loc[(.85, "lopo_I21", 8, "paired_t")]
    end = np.abs(gaps[:, -1, :]).max()
    label(fig, 578, 735, f"LOPO I₂₁ at n = 8     ·     Bias / SD = {low.bias:.3f} at ICC 0.25 and {high.bias:+.3f} at ICC 0.85.".replace("-", "−"),
          8.5, NAVY, True)
    label(fig, 578, 751, f"At ICC 0.25, paired t covers the oracle in {low.cov_oracle_95:.2%} of trials and the finite-n mean in "
          f"{low.cov_expected_finite_n_95:.2%}.", 8.3)
    label(fig, 578, 767, f"The small target shift leaves substantial undercoverage. The paired SE is {low.se_ratio_to_emp_sd:.2f} times the empirical SD.", 8.3)
    label(fig, 578, 783, f"At n = 50 the largest absolute gap across methods, targets and ICCs is {end:.2f} pp.", 8.3)
    print(f"S1D | {gaps.size} coverage gaps, {bias.size//4} distinct bias cells | low ICC n=8 I21: "
          f"bias/SD {low.bias:.5f}, paired t {low.cov_oracle_95:.2%} → "
          f"{low.cov_expected_finite_n_95:.2%} | n=50 max |gap| {end:.2f} pp")


def figure_s1():
    verification = json.loads((THEORY / "track_b_verification.json").read_text(encoding="utf-8"))
    assert verification["all_passed"]
    assert verification["max_error_across_all_identities"] <= verification["tolerance"]
    checks = verification["checks"]
    p = partition_data()
    c = pd.read_csv(THEORY / "ci_coverage_sim.csv", float_precision="round_trip")
    assert len(p) == verification["outputs"]["shared_partition_vs_indep_rows"]
    assert len(c) == verification["outputs"]["ci_coverage_sim_rows"]
    fig = page()
    pass_panel(fig, p)
    roles_panel(fig, checks["TB3_balanced_rotation_nonexch_counterexamples"])
    partition_panel(fig, p, checks["TB2_shared_partition_n3_counterexample"])
    coverage_panel(fig, c)
    return fig


L2 = "L2_RawMSE"
CI_METHODS = ["jack_refit", "paired_t", "boot_pct", "boot_bca"]
CI_MARKERS = ["o", "s", "^", "D"]
# Table 3 and S6C abbreviate some identifiers. Use the full CSV keys throughout.
COHORTS = {
    "CPTAC3_5mm2_random": "CPTAC 5 mm² random",
    "CPTAC3_5mm2_systematic": "CPTAC 5 mm² systematic",
    "CPTAC3_5mm2_nearby": "CPTAC 5 mm² nearby",
    "CPTAC3_2mm2_random": "CPTAC 2 mm² random",
    "CPTAC3_2mm2_nearby": "CPTAC 2 mm² nearby",
    "NeoTRIP_n112_same_tumour_b200": "NeoTRIP tumor",
    "NeoTRIP_n112_same_immune_b200": "NeoTRIP immune",
    "PUCH_invasive_same16_tumour_b200": "PUCH invasive tumor",
    "PUCH_invasive_same16_immune_b200": "PUCH invasive immune",
    "PUCH_tumor_same10_tumour_b200": "PUCH tumor site, tumor",
    "PUCH_tumor_same10_immune_b200": "PUCH tumor site, immune",
    "Zurich_cross51_tumour_b200": "Zürich cross-site tumor",
    "Zurich_cross51_immune_b200": "Zürich cross-site immune",
    "FDZS_TC_same24_tumour_b200": "FDZS TC tumor",
    "FDZS_TC_same24_immune_b200": "FDZS TC immune",
    "FDZS_cross33_tumour_b200": "FDZS cross-site tumor",
    "FDZS_cross33_immune_b200": "FDZS cross-site immune",
    "PUCH_cross16_tumour_b200": "PUCH cross-site tumor",
    "PUCH_cross16_immune_b200": "PUCH cross-site immune",
    "FDZS_grid_all24_both": "FDZS grid, both sites",
    "FDZS_grid_single12_TC": "FDZS grid, single TC",
    "FDZS_grid_single12_IM": "FDZS grid, single IM",
    "FDZS_IM_same_single18_tumour_b200": "FDZS IM single, tumor",
}


def percent_gain(rows):
    cols = ["est"] + [f"{m}_ci_{side}" for m in CI_METHODS for side in ("lo", "hi")]
    assert rows.bca_valid.eq(1).all() and rows.M1_raw_full.gt(0).all()
    scaled = rows[cols].div(rows.M1_raw_full, axis=0)*100
    assert np.isfinite(scaled.to_numpy()).all()
    for m in CI_METHODS:
        assert (scaled[m+"_ci_lo"] <= scaled[m+"_ci_hi"]).all()
    return scaled


def interval_text(row, digits=2):
    return (f"{row.est:+.{digits}f}  [{row.jack_refit_ci_lo:.{digits}f}, "
            f"{row.jack_refit_ci_hi:.{digits}f}]").replace("-", "−")


def forest(fig, top, step, n, limits, ticks, linear_width):
    # Compress the tails without cutting off the PUCH interval or hiding small gains.
    ax = axes(fig, 202, top, 226, step*n)
    ax.set_xscale("asinh", linear_width=linear_width)
    ax.set(xlim=limits, ylim=(n-.5, -.5), yticks=[], xticks=ticks,
           xticklabels=[str(t).replace("-", "−") for t in ticks])
    ax.minorticks_off()
    ax.spines["left"].set_visible(False)
    grid(ax, "x")
    ax.axvline(0, lw=.95, color=SLATE)
    label(fig, 315, top-10, r"$D_{\mathrm{BLUP}}$ (% of raw M1 loss, asinh scale)", 8.2, INK, True, "center")
    label(fig, 490, top-10, "Estimate [refit 95% CI]", 8.1, INK, True, "center")
    return ax


def whiskers(ax, y, data, method, color, marker, size):
    lo, hi = data[method+"_ci_lo"], data[method+"_ci_hi"]
    assert lo.min() > ax.get_xlim()[0] and hi.max() < ax.get_xlim()[1]
    ax.hlines(y, lo, hi, lw=1.15, color=color, zorder=3)
    ax.plot([lo, hi], [y, y], ls="none", marker="|", ms=size, mew=.8, color=color)
    ax.plot(data.est, y, ls="none", marker=marker, ms=size, color=color, zorder=4)


def four_ci_panel(fig, data):
    heading(fig, 14, 21, "A", "Four 95% intervals for calibrated split gain under squared error")
    key(fig, 282, 42, [Line2D([], [], color=c, marker=m, ms=3.6, lw=1.2, label=s)
                       for c, m, s in zip(METHOD_COLORS, CI_MARKERS,
                                          ["Refit jackknife", "Paired t", "Fixed-OOF percentile", "Fixed-OOF BCa"])])
    regimes = {
        "I": ["CPTAC3_5mm2_random", "CPTAC3_5mm2_nearby", "NeoTRIP_n112_same_tumour_b200",
              "NeoTRIP_n112_same_immune_b200", "PUCH_invasive_same16_tumour_b200",
              "PUCH_tumor_same10_immune_b200"],
        "II": ["Zurich_cross51_tumour_b200", "Zurich_cross51_immune_b200",
               "FDZS_TC_same24_tumour_b200", "FDZS_TC_same24_immune_b200"],
        "III": ["FDZS_cross33_tumour_b200", "FDZS_cross33_immune_b200",
                "PUCH_cross16_tumour_b200", "PUCH_cross16_immune_b200"],
        "IV": ["FDZS_grid_single12_TC", "FDZS_IM_same_single18_tumour_b200"],
    }
    ids = [cid for group in regimes.values() for cid in group]
    rows = data.loc[(L2, "D_BLUP")].loc[ids]
    p = percent_gain(rows)
    assert len(p) == p.index.nunique() == 16
    discordant = (p.jack_refit_ci_lo < 0) & (p.jack_refit_ci_hi > 0) & (
        p[["paired_t_ci_lo", "boot_pct_ci_lo", "boot_bca_ci_lo"]] > 0).all(axis=1)
    assert set(p.index[discordant]) == {"CPTAC3_5mm2_nearby", "FDZS_TC_same24_tumour_b200",
                                        "FDZS_TC_same24_immune_b200"}
    puch = "PUCH_tumor_same10_immune_b200"
    cal = data.loc[(L2, "cal_gain_1", puch), "est"]
    assert cal < 0 and p.loc[puch, "paired_t_ci_lo"] < 0
    top, step = 71, 16.5
    label(fig, 14, top-10, "Regime", 8.1, bold=True)
    label(fig, 52, top-10, "Configuration", 8.1, bold=True)
    label(fig, 189, top-10, "n", 8.1, bold=True, ha="center")
    ax = forest(fig, top, step, len(p), (-40, 98), [-30, -10, -5, 0, 5, 10, 20, 40, 80], 5)
    for j, m in enumerate(CI_METHODS):
        whiskers(ax, np.arange(len(p))+(j-1.5)*.21, p, m, METHOD_COLORS[j], CI_MARKERS[j], 2.9)
    i = 0
    for regime, group in regimes.items():
        if i:
            ax.axhline(i-.5, color=GRID, lw=.75)
        for cid in group:
            y = top+(i+.5)*step
            symbol = " †" if discordant[cid] else " ‡" if cid == puch else ""
            color = ORANGE if discordant[cid] else PINK if cid == puch else INK
            if symbol:
                ax.axhspan(i-.5, i+.5, color=WARM if discordant[cid] else PALE, zorder=0)
            label(fig, 30, y, regime, 8.1, NAVY, True, "center")
            label(fig, 52, y, COHORTS[cid]+symbol, 7.8, color, bool(symbol))
            label(fig, 189, y, str(rows.at[cid, "n_patients"]), 8, SLATE, ha="center")
            label(fig, 490, y, interval_text(p.loc[cid]), 7.9, color, bool(symbol), "center")
            i += 1
    low = p.at["CPTAC3_5mm2_nearby", "paired_t_ci_lo"]
    label(fig, 22, 361, f"† Only the refit interval crosses zero. For CPTAC nearby, the paired t lower limit is {low:+.4f}%.",
          8.3, ORANGE, True)
    label(fig, 22, 379, f"‡ PUCH single-source calibration gain = {cal:.1f} pp². Both the refit and paired t intervals for D cross zero.".replace("-", "−"),
          8.3, PINK, True)
    print(f"S2A | {len(p)} configurations × 4 intervals | {discordant.sum()} dagger rows | PUCH C1 {cal:.3f} pp²")


def zurich_panel(fig, data):
    heading(fig, 566, 21, "B", "Zürich cross-site sensitivity to the cell budget (n = 51)")
    label(fig, 578, 42, "Hypergeometric sampling   ·   B ≤ 200 capped or B = 24 uniform   ·   Errors in pp   ·   Gains with refit 95% CIs", 8.5)
    ids = [f"Zurich_cross51_{prefix}{target}_b{b}" for target in ("tumour", "immune")
           for prefix, b in [("", 200), ("uniform_", 24)]]
    arms = ["M0", "M1 raw", "M1 BLUP", "M2 raw", "M2 BLUP"]
    cols = ["M0_LOPO", "M1_raw_full", "M1_blup_full", "M2_raw_split", "M2_blup_split"]
    rmse = ["M0_rmse", "M1_raw_rmse", "M1_blup_rmse", "M2_raw_rmse", "M2_blup_rmse"]
    xarms = np.arange(5)*36 + 702
    top, step = 71, 17
    for x, title in zip([592, 633, 668, *xarms], ["Error", "Readout", "B", *arms]):
        label(fig, x, top-10, title, 7.9, INK, True, "center", family=["Arial", "Helvetica"])
    for x, title, color in [(924, r"$D_{\mathrm{raw}}$", ORANGE), (1043, r"$D_{\mathrm{BLUP}}$", NAVY)]:
        label(fig, x, top-10, title+" [95% CI]", 8.4, color, True, "center")

    bands = axes(fig, 576, top, 526, 8*step)
    bands.set(xlim=(576, 1102), ylim=(8, 0))
    bands.set_axis_off()
    key(fig, 850, 228, [Line2D([], [], color=c, marker=m, ms=4, lw=1.2, label=s)
                        for c, m, s in [(ORANGE, "s", "Raw"), (NAVY, "o", "BLUP")]])
    label(fig, 739, 228, "MSE gain (pp²)", 8.8, bold=True, ha="center")
    label(fig, 1001, 228, "MAE gain (pp)", 8.8, bold=True, ha="center")
    for j, loss in enumerate((L2, "L1_MAE")):
        raw = data.loc[(loss, "raw_split_gain")].loc[ids]
        blup = data.loc[(loss, "D_BLUP")].loc[ids]
        assert blup.n_patients.eq(51).all() and blup.sampler.tolist() == [
            "hypergeometric_b200", "hypergeometric_b24"]*2
        assert blup.unit.eq("pp" if j else "pp2").all()
        assert ((blup.jack_refit_ci_lo < 0) & (blup.jack_refit_ci_hi > 0)).all()
        errors = blup[cols].to_numpy()
        np.testing.assert_allclose(errors[:, 1]-errors[:, 3], raw.est)
        np.testing.assert_allclose(errors[:, 2]-errors[:, 4], blup.est)
        if loss == L2:
            np.testing.assert_allclose(raw.est.iloc[::2], raw.est.iloc[1::2])
            errors = blup[rmse].to_numpy()
            np.testing.assert_allclose(errors**2, blup[cols].to_numpy())
            absorbed = 100*(1-blup.est/raw.est)
            assert absorbed.min() >= 89
            immune = blup.est.iloc[-1]
        assert np.isfinite(errors).all()
        for i, cid in enumerate(ids):
            k = 4*j+i
            y = top+step*(k+.5)
            if k % 4 < 2:
                bands.axhspan(k, k+1, color=PALE, lw=0)
            if k == 4:
                bands.axhline(k, lw=.85, color=GRID)
            target = blup.at[cid, "readout"].split("_")[0].title()
            budget = "24" if i % 2 else "≤200"
            for x, s in zip([592, 633, 668], ["MAE" if j else "RMSE", target, budget]):
                label(fig, x, y, s, 7.9, INK, False, "center")
            for x, v in zip(xarms, errors[i]):
                label(fig, x, y, f"{v:.2f}", 8.2, INK, v == min(errors[i]), "center")
            for x, frame, color in [(924, raw, ORANGE), (1043, blup, NAVY)]:
                label(fig, x, y, interval_text(frame.loc[cid]), 7.9, color, False, "center")
            if not j:
                label(fig, 579, 249+20*(i+.5), f"{target}   {budget}", 8.1)
        ax = axes(fig, 650+249*j, 249, 196, 80)
        ax.set(ylim=(3.5, -.5), yticks=[], xlim=(-2, 4) if j else (-60, 300),
               xticks=range(-2, 5) if j else [-50, 0, 50, 100, 150, 200, 250, 300])
        ax.spines["left"].set_visible(False)
        grid(ax, "x")
        ax.axhline(1.5, color=GRID, lw=.7)
        ax.axvline(0, lw=1, color=SLATE)
        whiskers(ax, np.arange(4)-.15, raw, "jack_refit", ORANGE, "s", 4)
        whiskers(ax, np.arange(4)+.15, blup, "jack_refit", NAVY, "o", 4.4)
    # The change in raw mismatch price and the calibrated split gain are different contrasts.
    price = data.loc[(L2, "price_wrong_s2_raw")].loc[ids, "est"]
    delta = price.iloc[-1]-price.iloc[-2]
    label(fig, 578, 359, f"Raw MSE gains are unchanged. Calibration absorbs {absorbed.min():.1f}–{absorbed.max():.1f}% of those gains. All eight BLUP CIs include zero.",
          8.3, NAVY, True)
    label(fig, 578, 378, (f"Immune, B = 24     ·     BLUP gain {immune:+.2f} pp²     ·     Change in raw source 2 mismatch price {delta:+.2f} pp² vs capped B").replace("-", "−"),
          8.3)
    print(f"S2B | MSE absorption {absorbed.min():.2f}–{absorbed.max():.2f}% | immune B=24 D_BLUP "
          f"{immune:+.4f} pp² | change in raw P2 {delta:+.4f} pp²")


def secondary_panel(fig, data):
    heading(fig, 14, 414, "C", "Calibrated split gain on secondary loss scales (Table S6C)")
    # Keep the 21 rows in table order, including three losses for CPTAC random.
    subset = [
        ("L1_MARE", "CPTAC3_5mm2_random"), ("L2_RelMSE", "CPTAC3_5mm2_random"),
        ("L1_MAE", "CPTAC3_5mm2_random"), ("L1_MARE", "CPTAC3_5mm2_systematic"),
        ("L1_MARE", "CPTAC3_5mm2_nearby"), ("L1_MARE", "CPTAC3_2mm2_random"),
        ("L1_MARE", "CPTAC3_2mm2_nearby"), ("L1_MARE", "FDZS_grid_all24_both"),
        ("L1_MARE", "FDZS_grid_single12_TC"), ("L1_MARE", "FDZS_grid_single12_IM"),
        ("L1_MAE", "NeoTRIP_n112_same_tumour_b200"), ("L1_MAE", "NeoTRIP_n112_same_immune_b200"),
        ("L1_MAE", "PUCH_invasive_same16_tumour_b200"), ("L1_MAE", "PUCH_invasive_same16_immune_b200"),
        ("L1_MAE", "PUCH_tumor_same10_tumour_b200"), ("L1_MAE", "PUCH_cross16_tumour_b200"),
        ("L1_MAE", "PUCH_cross16_immune_b200"), ("L1_MAE", "FDZS_cross33_tumour_b200"),
        ("L1_MAE", "FDZS_cross33_immune_b200"), ("L1_MAE", "Zurich_cross51_tumour_b200"),
        ("L1_MAE", "Zurich_cross51_immune_b200"),
    ]
    gains = data.xs("D_BLUP", level="contrast")
    p = percent_gain(gains.loc[subset])
    base = percent_gain(gains.loc[L2].loc[[cid for _, cid in subset]])
    assert len(p) == p.index.nunique() == 21
    excludes = np.logical_and.reduce([(p[m+"_ci_lo"] > 0) | (p[m+"_ci_hi"] < 0) for m in CI_METHODS])
    flip = p.est.to_numpy()*base.est.to_numpy() < 0
    crosses = (p.jack_refit_ci_lo <= 0) & (p.jack_refit_ci_hi >= 0)
    assert np.array_equal(~excludes, crosses) and crosses[flip].all()
    groups = [(excludes, NAVY, "o", "All four CIs exclude 0"),
              (crosses & ~flip, SLATE, "s", "Refit CI includes 0, sign unchanged"),
              (flip, ORANGE, "D", "Refit CI includes 0, sign flips vs MSE")]
    key(fig, 282, 437, [Line2D([], [], color=c, marker=m, ms=4, lw=1.2, label=f"{s} ({mask.sum()})")
                        for mask, c, m, s in groups])
    top, step = 469, 13.4
    label(fig, 23, top-10, "Configuration", 8.1, bold=True)
    label(fig, 163, top-10, "Loss", 8.1, bold=True, ha="center")
    ax = forest(fig, top, step, len(p), (-6, 48), [-5, -2, 0, 2, 5, 10, 20, 40], 1.5)
    for boundary in (7, 10, 12, 15, 17, 19):
        ax.axhline(boundary-.5, color=GRID, lw=.65)
    for mask, color, marker, _ in groups:
        whiskers(ax, np.flatnonzero(mask), p[mask], "jack_refit", color, marker, 4.3)
    for i, (loss, cid) in enumerate(subset):
        y = top+(i+.5)*step
        if flip[i]:
            ax.axhspan(i-.5, i+.5, color=WARM, zorder=0)
        color = ORANGE if flip[i] else NAVY if excludes[i] else SLATE
        label(fig, 23, y, COHORTS[cid], 8.1, ORANGE if flip[i] else INK, flip[i])
        label(fig, 163, y, loss.replace("_", " "), 8, SLATE, ha="center")
        label(fig, 490, y, interval_text(p.iloc[i]), 7.9, color, excludes[i] or flip[i], "center")
    changes = [f"{base.est.iloc[i]:+.2f}% → {p.est.iloc[i]:+.2f}%".replace("-", "−")
               for i in np.flatnonzero(flip)]
    assert p.index[flip].tolist() == [("L1_MARE", "FDZS_grid_single12_IM"), ("L1_MAE", "PUCH_cross16_immune_b200")]
    label(fig, 23, 782, f"FDZS grid IM (MSE → MARE)  {changes[0]}     ·     PUCH cross-site immune (MSE → MAE)  {changes[1]}",
          8.2, ORANGE, True)
    print(f"S2C | {len(p)} S6C rows | {excludes.sum()} exclude zero by all four methods | "
          f"{crosses.sum()} refit CIs include zero | {flip.sum()} sign changes")


def width_panel(fig, data):
    heading(fig, 566, 414, "D", "95% interval widths across all 69 squared-error configurations")
    methods = [("paired_t", "Paired t", ORANGE, "s"), ("boot_bca", "Fixed-OOF BCa", PINK, "D")]
    key(fig, 842, 437, [Line2D([], [], color=c, marker=m, ms=4, ls="none", label=s,
                               mfc="white" if m == "D" else c)
                       for _, s, c, m in methods] +
                      [Line2D([], [], color=SLATE, lw=1, ls="--", label="Refit jackknife = 1")])
    label(fig, 578, 560, "CI width / refit jackknife width", 8.6, ha="center", rotation=90)
    d = data.loc[(L2, "D_BLUP")]
    assert len(d) == d.index.nunique() == 69
    for j, (contrast, title) in enumerate([
            ("price_wrong_s2_blup", r"Source 2 mismatch price  $P_{2,\mathrm{BLUP}}$"),
            ("D_BLUP", r"Split gain  $D_{\mathrm{BLUP}}$")]):
        rows = data.loc[(L2, contrast)]
        assert rows.index.equals(d.index) and rows.bca_valid.eq(1).all()
        widths = {m: (rows[m+"_ci_hi"]-rows[m+"_ci_lo"]).to_numpy()
                  for m in ("jack_refit", "paired_t", "boot_bca")}
        assert all((np.isfinite(w) & (w > 0)).all() for w in widths.values())
        paired, bca = [widths[m]/widths["jack_refit"] for m, *_ in methods]
        # Sort once per contrast so both points at any x refer to the same configuration.
        order = np.argsort(paired)
        rank = np.arange(1, len(rows)+1)
        left = 616+268*j
        label(fig, left+105, 460, title, 9.2, INK, True, "center")
        ax = axes(fig, left, 476, 210, 169)
        ax.set(xlim=(-.5, 70.5), ylim=(0, 1.4), xticks=[1, 17, 35, 52, 69],
               yticks=[0, .25, .5, .75, 1, 1.25])
        grid(ax)
        ax.axhline(1, color=SLATE, ls="--", lw=1)
        ax.vlines(rank, paired[order], bca[order], color=GRID, lw=.9)
        xs = [left+4, left+67, left+126, left+190]
        for x, title in zip(xs, ["Method", "Median", "IQR", "Below 1"]):
            label(fig, x, 702, title, 8.2, INK, True, "center")
        for i, ((method, name, color, marker), ratio) in enumerate(zip(methods, (paired, bca))):
            assert ratio.max() < ax.get_ylim()[1]
            ax.plot(rank, ratio[order], marker=marker, ms=3.6, color=color, ls="none",
                    mfc="white" if i else color, mew=.85, zorder=3+i)
            q1, median, q3 = np.quantile(ratio, [.25, .5, .75])
            short = (ratio < 1).sum()
            for x, value in zip(xs, [name, f"{median:.3f}", f"{q1:.3f}–{q3:.3f}", f"{short}/{len(rows)}"]):
                label(fig, x, 721+18*i, value, 8.2, color if x == xs[0] else INK, x == xs[1], "center")
            print(f"S2D | {contrast} {method} | median {median:.4f} | narrower {short}/{len(rows)}")
    label(fig, 846, 676, "Configuration rank by paired t width ratio within each contrast", 8.6, ha="center")
    label(fig, 578, 763, "Each vertical pair represents one configuration. A ratio below 1 means a narrower CI than the refit jackknife.", 8.3)
    label(fig, 578, 781, "Configurations can share patients. These observed width ratios do not measure coverage.", 8.3, SLATE)


def figure_s2():
    df = pd.read_csv(ROOT / "empirical" / "lopo_blup_results.csv", float_precision="round_trip")
    data = df[df.model_type == "vc_blup"].set_index(
        ["loss_type", "contrast", "cohort_id"], verify_integrity=True).sort_index()
    fig = page()
    four_ci_panel(fig, data)
    zurich_panel(fig, data)
    secondary_panel(fig, data)
    width_panel(fig, data)
    return fig


if __name__ == "__main__":
    for name, build in zip(NAMES, (figure_s1, figure_s2)):
        figure = build()
        qa(figure, name)
        for ext, metadata in FORMATS.items():
            figure.savefig(POS / f"{name}.{ext}", dpi=DPI, metadata=metadata)
