#!/usr/bin/env python3
"""Track B TOC figure. Run from any directory with the six project CSVs in place."""
import sys

sys.dont_write_bytecode = True

import csv
import os
import re
from itertools import combinations
from math import isclose
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
EMP = HERE.parent / "empirical"
OUT = HERE / "GraphicalAbstract_TrackB"

# Use the installed font index even when the home directory is read-only.
# Otherwise Matplotlib makes a temporary config directory and a second index.
with patch.dict(os.environ, MPLCONFIGDIR=str(HERE), MPLBACKEND="Agg"):
    import matplotlib as mpl
    with patch.object(mpl, "get_cachedir", return_value=str(Path.home() / ".matplotlib")):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.lines import Line2D
        from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon
        from matplotlib.text import Text

DPI = 300
SIZE = (14.0, 7.8)
W, H = (v * 72 for v in SIZE)
TITLE = "Fixed-Budget Multi-Specimen Prediction in Quantitative Pathology"
SUBTITLE = ("A positive patient-mismatch penalty (P₂ > 0) does not guarantee "
            "fixed-budget predictive gain.")
MIN_PT = 9.0

NAVY, BLUE, GOLD, RED = "#173554", "#2677A3", "#BD8322", "#AD2344"
INK, SLATE, GRID = "#162A40", "#485D72", "#CDD9E4"
WHITE, PALE = "#FFFFFF", "#EEF4F9"
GREEN = "#087568"
REGIMES = {
    "I":   ("Sustained gain", "#004488", "#E8F1FA"),
    "II":  ("Calibration-absorbed", "#C65300", "#FFF1E3"),
    "III": ("Cross-site trap", "#BD2345", "#FBE2E8"),
    "IV":  ("M₀ lowest RMSE", "#007D62", "#E1F6EF"),
}
# All seven named strata, in reading order. Values and intervals come from CSVs.
STRATA = (
    ("CPTAC3_5mm2_random", "CPTAC 5 mm² rand.", "I"),
    ("PUCH_invasive_same16_tumour_b200", "PUCH invasive same", "I"),
    ("NeoTRIP_n112_same_tumour_b200", "NeoTRIP tumor", "I"),
    ("Zurich_cross51_tumour_b200", "Zürich cross", "II"),
    ("FDZS_grid_all24_both", "FDZS grid all24", "II"),
    ("PUCH_cross16_tumour_b200", "PUCH cross", "III"),
    ("FDZS_grid_single12_TC", "FDZS grid TC", "IV"),
)


def read_csv(path, **filters):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return [r for r in csv.DictReader(f) if all(r[k] == v for k, v in filters.items())]


def read_results():
    swap, = read_csv(EMP / "fixed_ref_role_swaps.csv", cohort_id=STRATA[0][0], loss_type="L1_MARE")
    err = float(swap["C_split_mismatch_s2"])
    assert isclose(err, float(swap["D2_split_swap_s1"]), abs_tol=1e-10)
    gains = [float(swap[k]) for k in ("gain_D_swap_s1", "gain_C_mismatch_s2")]
    for base, gain in zip(("D1_single_swap_s1", "A_single_true"), gains):
        assert isclose(float(swap[base]) - err, gain)

    part, = read_csv(EMP / "single_vs_double_partitions.csv", area_mm2="5", subset="all8",
                     strategy="random", metric="L1_MARE_pct")
    total, positive = int(part["total_partitions"]), int(part["all_improve_count"])
    assert isclose(positive / total, float(part["all_improve_frac"]))
    assert part["n_patients"] == swap["n_patients"] == "8"
    sim = read_csv(HERE.parent / "theory" / "ci_coverage_sim.csv")
    paired = {int(r["n_patients"]): r for r in sim if r["ci_method"] == "paired_t"
              and r["regime"] == "high_icc_cptac" and r["estimand"] == "price_wrong_s2"}
    coverage = [100 * float(paired[n]["cov_oracle_95"]) for n in sorted(paired)]
    assert sorted(paired) == [8, 12, 16, 24, 50] and coverage == sorted(coverage)
    se = float(paired[8]["se_ratio_to_emp_sd"])
    jk = [float(r["se_ratio_to_emp_sd"]) for r in sim if r["ci_method"] == "jackknife_t"]

    audit, = read_csv(EMP / "puch_discrepancy_audit.csv", cohort_id=STRATA[1][0])
    start = (float(audit["ICC_anova"]), float(audit["pen_roi_pooled"]) / float(audit["sigma_S2_anova"]))
    end = (float(audit["ICC_eq"]), float(audit["pen_eq"]) / float(audit["sigma_S2_eq"]))
    gap = float(audit["gap_gC_total"])
    residual = float(audit["resid_gC_eq"])
    assert isclose(gap, float(audit["obs_gC"]) - float(audit["pred_gC_anova"]))
    assert abs(residual) < 1e-13 and int(audit["min_m_i"]) < int(audit["max_m_i"])

    models = read_csv(EMP / "lopo_blup_results.csv", loss_type="L2_RawMSE", contrast="D_BLUP")
    vc = {r["cohort_id"]: r for r in models if r["model_type"] == "vc_blup"}
    ols = {r["cohort_id"]: r for r in models if r["model_type"] == "ols_lopo"}
    assert vc.keys() == ols.keys() and len(models) == 2 * len(vc) == 138
    wins = sum(float(vc[k]["M2_blup_rmse"]) < float(ols[k]["M2_blup_rmse"]) for k in vc)
    panel = read_csv(HERE / "panel_d_ratio_jackknife.csv")
    rows = []
    for key, label, reg in STRATA:
        p, = [r for r in panel if r["cohort_id"] == key]
        r = vc[key]
        assert p["regime"] == reg and p["n_patients"] == r["n_patients"]
        raw, blup, lo, hi = (float(p[k]) for k in ("G_raw_pct", "G_blup_pct", "G_blup_jlo", "G_blup_jhi"))
        raw_d = float(r["M1_raw_full"]) - float(r["M2_raw_split"])
        d = float(r["M1_blup_full"]) - float(r["M2_blup_split"])
        assert isclose(d, float(r["est"])) and isclose(d, float(p["D_BLUP_mse"]))
        assert abs(raw - 100 * raw_d / float(r["M1_raw_full"])) < 1e-10
        assert abs(blup - 100 * d / float(r["M1_blup_full"])) < 1e-10
        assert lo < blup < hi and ((lo > 0) if reg == "I" else (lo < 0 < hi))
        note = ""
        if reg == "III":
            penalty = float(r["M2_wrong_s2_blup"]) - float(r["M2_blup_split"])
            assert r["unit"] == "pp2" and isclose(penalty, float(p["pws2_blup_mse"]))
            note = f"P₂ = {penalty:+.1f} pp²"
        if reg == "IV":
            assert p["M0_wins"] == "True"
            assert float(r["M0_rmse"]) < min(float(r[k]) for k in ("M1_blup_rmse", "M2_blup_rmse"))
        rows.append((label, reg, raw, blup, lo, hi, note))
        print(f"{reg:>3} {label:20}  raw {raw:+.4f}%  BLUP {blup:+.4f}%  [{lo:+.4f}, {hi:+.4f}]  {note}")
    print(f"Swaps {err:.4f}%: {gains[0]:+.4f}, {gains[1]:+.4f} pp. All 8: {positive}/{total}.")
    print(f"High-ICC coverage {coverage[0]:.1f}–{coverage[-1]:.1f}%, SE/SD(n=8) {se:.4f}. "
          f"Jackknife SE/SD {min(jk):.4f}–{max(jk):.4f}. M2 wins {wins}/{len(vc)}.")
    print(f"PUCH (ICC, eta): {start} -> {end}, residual {gap:.6f} -> {residual:.4g} pp².")
    traps = (err, *gains, 100 * positive / total, coverage[0], coverage[-1], se)
    return traps, (start, end, gap), (wins, len(vc), min(jk), max(jk)), rows


# Layout coordinates are physical points from the upper left. No automatic
# layout, font fitting, jitter or tight crop changes the requested page size.
def text(ax, x, y, s, size=10, color=INK, bold=False, align="center", **kw):
    return ax.text(x, y, s, ha=align, va="center", fontsize=size, color=color,
                   weight="bold" if bold else "normal", linespacing=1.13,
                   zorder=10, clip_on=False, **kw)


def rect(ax, x, y, w, h, fill, radius=0, edge="none", lw=0.7, z=1):
    return ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                       fc=fill, ec=edge, lw=lw, zorder=z, clip_on=False))


def line(ax, x1, y1, x2, y2, color=GRID, lw=0.8, style="-", z=3):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=style, solid_capstyle="round",
            dash_capstyle="butt", zorder=z, clip_on=False)


def dot(ax, x, y, radius, color, edge="none", lw=1, z=5):
    ax.add_patch(Circle((x, y), radius, fc=color, ec=edge, lw=lw, zorder=z, clip_on=False))


def arrow(ax, start, end, color, rad=0, lw=1.6, scale=10, shrink=0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=shrink, shrinkB=shrink, mutation_scale=scale, lw=lw,
                                 color=color, zorder=4, clip_on=False))


def inline(ax, x, y, label, size, bold=False):
    """Set subscripts at 9 pt even in the subtitle and footer."""
    runs = [(token, MIN_PT, 3) if i % 2 else (token, size, 0)
            for i, token in enumerate(re.split(r"_([A-Za-z0-9|]+)", label)) if token]
    renderer = ax.figure.canvas.get_renderer()
    parts = [text(ax, 0, y+shift, value, pt, NAVY, bold, "left")
             for value, pt, shift in runs]
    widths = [part.get_window_extent(renderer).width * 72 / DPI for part in parts]
    x -= (sum(widths) + .5 * (len(parts)-1)) / 2
    for part, width in zip(parts, widths):
        part.set_x(x)
        x += width + .5


def page(ax):
    text(ax, W/2, 21, TITLE, 15.5, NAVY, True)
    inline(ax, W/2, 45, SUBTITLE, 11.5, True)
    for i, (left, right, heading) in enumerate((
        (14, 294, "Dilemma & Evaluation Traps"),
        (318, 607, "Unified Framework"),
        (631, 994, "Five-Cohort Findings (Regimes I–IV)"),
    ), 1):
        rect(ax, left, 65, right-left, 34, PALE, 6)
        dot(ax, left+18, 82, 11, NAVY)
        text(ax, left+18, 82, str(i), 13, WHITE, True)
        text(ax, left+37, 82, heading, 13.5, NAVY, True, "left")
    for x in (306, 619):
        line(ax, x, 69, x, 495)


def slide(ax, x, y, label, color, tint, regions, angle):
    """Schematic tissue on a slide. Each white window costs one quarter of B."""
    rect(ax, x, y, 78, 34, WHITE, 4, color, 0.95, 2)
    rect(ax, x+2, y+2, 20, 30, tint, 2.3, z=2.1)
    text(ax, x+12, y+17, label, 11.5, NAVY, True)
    theta = np.linspace(0, 2*np.pi, 100, endpoint=False)
    r = 1 + .085*np.sin(3*theta+angle) + .05*np.cos(5*theta-angle) + .04*np.sin(9*theta)
    xx = x+49 + 23*r*np.cos(theta)
    yy = y+17 + 13*r*np.sin(theta)
    ax.add_patch(Polygon(np.column_stack([xx, yy]), fc=color, ec="none", zorder=3))
    for k in range(1, 29):
        a = k * 2.4 + angle
        t = np.sqrt(k/30)
        dot(ax, x+49+20*t*np.cos(a), y+17+11*t*np.sin(a), .45+.22*(k % 3), tint, z=3.1)
    for k in range(regions):
        rect(ax, x+37+15*(k%2), y+8+11*(k//2 if regions == 4 else k%2), 8.2, 7.2,
             "none", .45, WHITE, 1.25, 4)


def dilemma(ax, traps):
    err, s1, s2, pct, cov_lo, cov_hi, se = traps
    text(ax, 154, 120, "Fixed Total Budget B", 12.5, NAVY, True)
    text(ax, 99, 148, "M₁(B)", 12, NAVY, True)
    slide(ax, 60, 161, "S₁", BLUE, "#D6EEFA", 4, .3)
    text(ax, 99, 213, "M₂(B/2, B/2)", 12, NAVY, True)
    slide(ax, 14, 226, "S₁", BLUE, "#D6EEFA", 2, .3)
    text(ax, 99, 243, "+", 11, NAVY, True)
    slide(ax, 106, 226, "S₂", GREEN, "#D3F4E9", 2, 2.3)
    arrow(ax, (146, 178), (204, 202), SLATE, -.15)
    arrow(ax, (191, 242), (205, 222), SLATE, .08)
    text(ax, 250, 176, "Held-Out Target", 10.5, NAVY, True)
    slide(ax, 211, 194, "T", GOLD, "#FFF3CC", 0, 4.9)

    line(ax, 14, 278, 294, 278)
    text(ax, 16, 297, "Role-swap flip", 12, NAVY, True, "left")
    text(ax, 292, 297, "CPTAC 5 mm²", 10.5, SLATE, align="right")
    text(ax, 154, 317, f"Both swaps · {err:.1f}% MARE", 10.8, INK)
    zero, scale, y = 139, 3.1, 342
    for gain, name, fill, col in ((s2, "S₂", GREEN, GREEN), (s1, "S₁", "#CD651F", "#A3430A")):
        end = zero + scale*gain
        bar = rect(ax, min(zero, end), y-6, abs(end-zero), 12, fill, 1.2, z=3)
        bar.set_label("Swap gain")
        label = f"{name}  {gain:+.1f} pp".replace("-", "−")
        text(ax, end-11 if gain < 0 else end+11, y, label, 11, col, True,
             "right" if gain < 0 else "left")
    line(ax, zero, y-10, zero, y+10, NAVY, 1.1, z=4)

    for y, headline, detail in (
        (368, f"{pct:.1f}% all-8 improve", "even under mismatched patients"),
        (436, f"{cov_lo:.0f}–{cov_hi:.0f}% coverage", f"Naive paired-t collapses on P₂ ({se:.2f}× SE)"),
    ):
        rect(ax, 14, y, 280, 60, "#F5F7FA", 7)
        text(ax, 154, y+20, headline, 14, RED, True)
        text(ax, 154, y+41, detail, 11, INK)


def framework(ax, phase, methods):
    for y, symbol, name in (
        (124, r"$P_2$", "Mismatch Penalty"),
        (164, r"$I_{2|1}$", "Conditional Value"),
        (213, r"$D_{\mathrm{BLUP}}$", "Fixed-Budget Utility"),
    ):
        last = y == 213
        h = 52 if last else 34
        rect(ax, 318, y-h/2, 289, h, "#EFF5FA", 13)
        text(ax, 359, y, symbol, 15.5, NAVY)
        line(ax, 398, y-10, 398, y+10, "#A3BACC", 1.1)
        text(ax, 412, y-10 if last else y, name, 11.8, NAVY, True, "left")
        if last:
            text(ax, 412, y+10, r"$= D_{\mathrm{raw}} - C_1 + C_2$", 13.5, INK, align="left")

    phase_map(ax, *phase)
    wins, n, low, high = methods
    for x, title, metric in (
        (318, "LOPO VC-BLUP", f"Lower M₂ RMSE: {wins}/{n}"),
        (466, "Refit Jackknife-t", f"SE/SD {low:.2f}–{high:.2f}×"),
    ):
        rect(ax, x, 444, 141, 52, PALE, 7)
        text(ax, x+70.5, 460, title, 11.2, NAVY, True)
        text(ax, x+70.5, 480, metric, 10.5, INK)


def phase_map(ax, start, end, gap):
    # Matched splitting changes sign at eta = 1/2. The dashed curve is
    # the separate mismatched-specimen boundary, not a regime assignment.
    left, right, top, bottom = 352, 605, 268, 370

    def x(icc):
        return left + (right-left)*icc/.8

    def y(eta):
        return top + (bottom-top)*(1-eta)/1.5

    text(ax, 462.5, 254, "Same-site phase map", 12.5, NAVY, True)
    rect(ax, left, top, right-left, y(.5)-top, "#FFF0DE")
    rect(ax, left, y(.5), right-left, bottom-y(.5), "#E2F1FC")
    line(ax, left, y(.5), right, y(.5), "#72889A", 1)
    icc = np.linspace(0, 2/3, 250)
    bc = (1-icc/(1-icc))/2
    ax.plot(x(icc), y(bc), color="#235979", ls=(0, (4, 2.4)), lw=1.5, clip_on=False)
    text(ax, x(.24), y(.095), r"$b_C$", 13.5, NAVY)
    line(ax, left, top, left, bottom, SLATE)
    line(ax, left, bottom, right, bottom, SLATE)
    for tick in (-.5, 0, .5, 1):
        line(ax, left-2.5, y(tick), left, y(tick), SLATE)
        text(ax, left-5, y(tick), f"{tick:g}".replace("-", "−"), 9.3, SLATE, align="right")
    for tick in (0, .2, .4, .6, .8):
        line(ax, x(tick), bottom, x(tick), bottom+2.5, SLATE)
        text(ax, x(tick), bottom+10, f"{tick:g}", 9.3, SLATE)
    text(ax, 328, 286, "η", 12, NAVY, True)
    text(ax, (left+right)/2, bottom+24, "ICC", 10, NAVY, True)
    text(ax, x(.4), y(.75), "Splitting harms (η > 0.5)", 11.3, "#8D4918", True)
    text(ax, x(.275), y(-.24), "Splitting helps (η < 0.5)", 11, "#17537F", True)

    a, b = (x(start[0]), y(start[1])), (x(end[0]), y(end[1]))
    arrow(ax, a, b, RED, -1.17, 1.8, 10, shrink=3.5)
    dot(ax, *a, 3.3, WHITE, RED, 1.5)
    dot(ax, *b, 3.1, RED)
    text(ax, 462.5, 414, f"PUCH equal-patient fix: ICC {start[0]:.2f} → {end[0]:.2f}", 11, RED, True)
    text(ax, 462.5, 428, f"−{abs(gap):.1f} pp² gap fixed", 10.6, INK)


def interval(ax, lo, mid, hi, y, color):
    line(ax, lo, y, hi, y, color, 1.6)
    for v in (lo, hi):
        line(ax, v, y-3.4, v, y+3.4, color, 1.1)
    dot(ax, mid, y, min(3.05, mid-lo-.6, hi-mid-.6), color)


def verdict(ax, rows):
    text(ax, 812.5, 120, "MSE reduction (%)", 12.5, NAVY, True)
    dot(ax, 715, 142, 3, WHITE, SLATE, 1.4)
    text(ax, 726, 142, "Raw", 11, INK, align="left")
    interval(ax, 774, 785, 796, 142, SLATE)
    text(ax, 805, 142, "VC-BLUP (95% CI)", 11, INK, align="left")

    def x(value):
        assert -50 <= value <= 27
        return 737 + (value+50)*2.6

    for tick in (-40, -20, 0, 20):
        text(ax, x(tick), 164, str(tick).replace("-", "−"), 10, SLATE, tick == 0)
    for (reg, (heading, color, tint)), yt in zip(REGIMES.items(), (187, 299, 381, 451)):
        rect(ax, 631, yt-11, 363, 22, tint, 4)
        rect(ax, 631, yt-11, 32, 22, color, 4, z=2)
        text(ax, 647, yt, reg, 11.5, WHITE, True)
        text(ax, 674, yt, heading, 11.5, NAVY, True, "left")

    for (label, reg, raw, gain, lo, hi, note), y in zip(rows, (213, 242, 271, 325, 354, 416, 480), strict=True):
        col = REGIMES[reg][1]
        if reg == "III":
            rect(ax, 631, y-21, 363, 42, "#FFF1F4", 4, z=.5)
        text(ax, 635, y-8 if note else y, label, 10.4, INK, bool(note), "left")
        if note:
            text(ax, 635, y+9, note, 10.5, col, True, "left")
        # Interrupt the reference line behind the CI, especially for FDZS.
        segments = ((y-13, y-.5), (y+9.5, y+13)) if lo < 0 < hi else ((y-13, y+13),)
        for y0, y1 in segments:
            line(ax, x(0), y0, x(0), y1, "#A7B8C8", .7, (0, (3, 2)), z=1)
        line(ax, x(raw), y-4.5, x(gain), y+4.5, "#9BAFBE", 1.2)
        dot(ax, x(raw), y-4.5, 3.1, WHITE, col, 1.5)
        interval(ax, x(lo), x(gain), x(hi), y+4.5, col)
        text(ax, 991, y, f"{gain:+.1f}%".replace("-", "−"), 11.2, col, True, "right")


def reporting(ax):
    rect(ax, 14, 511, W-28, 39, "#E8EFF6", 18)
    steps = ("Held-out target & fixed B", "Separate P₂, I_2|1, D_BLUP",
             "Equal-patient ICC", "LOPO VC-BLUP", "Refit Jackknife-t")
    width = (W-28)/len(steps)
    for i, label in enumerate(steps):
        x = 14 + i*width
        if i:
            line(ax, x, 521, x, 540, "#A9BCCD")
        inline(ax, x+width/2, 530.5, f"{i+1}. {label}", 10.7, True)


def check_layout(fig):
    """Test actual 300-dpi display paths and glyph boxes, including curved arrows."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    assert renderer.dpi == DPI and fig.canvas.get_width_height() == (4200, 2340)
    items = [(t, t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_visible() and t.get_text().strip()]
    faults = []

    def outside(b):
        return b.x0 < -1e-5 or b.y0 < -1e-5 or b.x1 > fig.bbox.x1+1e-5 or b.y1 > fig.bbox.y1+1e-5

    math = mpl.mathtext.MathTextParser("path")
    minimum = min(t.get_fontsize() for t, _ in items)
    for t, box in items:
        if "$" in t.get_text():
            glyphs = math.parse(t.get_text(), prop=t.get_fontproperties()).glyphs
            minimum = min(minimum, min(g[1] for g in glyphs))
            if any(g[1] < MIN_PT for g in glyphs):
                faults.append(f"Undersized math: {t.get_text()}")
        if outside(box):
            faults.append(f"Clipped text: {t.get_text()}")
        if t.get_fontsize() < MIN_PT:
            faults.append(f"Undersized: {t.get_text()}")
    for (a, aa), (b, bb) in combinations(items, 2):
        if aa.overlaps(bb):
            faults.append(f"Overlap: {a.get_text()} / {b.get_text()}")

    # All drawn strokes use Line2D or patch paths. Markers are Circle patches.
    # Ignore interiors of cards, but test their borders and all filled arrows.
    paths = 0
    for ax in fig.axes:
        for obj in (*ax.lines, *ax.patches):
            if not obj.get_visible():
                continue
            path = obj.get_transform().transform_path(obj.get_path())
            stroke = isinstance(obj, Line2D) or obj.get_edgecolor()[3] > 0
            pad = renderer.points_to_pixels(obj.get_linewidth()/2) if stroke else 0
            bounds = path.get_extents().padded(pad)
            if outside(bounds):
                faults.append(f"Clipped graphic: {obj}")
            bar = obj.get_label() == "Swap gain"
            if not stroke and not bar and not isinstance(obj, Circle):
                continue
            paths += 1
            filled = bar or (isinstance(obj, (Circle, FancyArrowPatch)) and obj.get_zorder() < 5)
            for t, box in items:
                if bounds.overlaps(box) and path.intersects_bbox(box.padded(pad+.5), filled=filled):
                    faults.append(f"Stroke over {t.get_text()}: {obj}")
    assert not faults, "\n" + "\n".join(faults)
    n = len(items)
    print(f"Agg {DPI} dpi: {n} texts, {n*(n-1)//2} pairs, {paths} paths, {paths*n} path/text checks. "
          f"Min {minimum:g} pt. "
          "0 overlaps, 0 clips, 0 undersized, 0 stroke/text intersections.")


def main():
    mpl.rcdefaults()
    # Outline SVG glyphs so journal renderers cannot substitute fonts and shift indices.
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "svg.fonttype": "path",
        "svg.hashsalt": "StatisticsInMedicine-TrackB", "path.simplify": False,
        "savefig.dpi": DPI, "savefig.bbox": None,
    })
    traps, phase, methods, rows = read_results()
    fig = Figure(figsize=SIZE, dpi=DPI, facecolor=WHITE)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, W), ylim=(H, 0), xticks=[], yticks=[])
    ax.set_axis_off()
    page(ax)
    dilemma(ax, traps)
    framework(ax, phase, methods)
    verdict(ax, rows)
    reporting(ax)
    check_layout(fig)
    for suffix, meta in ((".pdf", {"CreationDate": None, "ModDate": None}),
                         (".svg", {"Date": None}), (".png", {})):
        fig.savefig(OUT.with_suffix(suffix), dpi=DPI, metadata={"Title": TITLE, **meta})


if __name__ == "__main__":
    main()
