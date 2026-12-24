#!/usr/bin/env python3
"""
Standalone reproducible publication-grade vector figure generator for Track B:
  - Figure2_TrackB_CI_Coverage.{pdf,svg,png}:
      Upgraded 4-panel high-density small-sample 95% CI coverage & SE calibration
      atlas visualizing ALL 240 cells of theory/ci_coverage_sim.csv.
  - Figure5_TrackB_Partitions_and_LitAudit.{pdf,svg,png}:
      New 4-panel synthesis figure visualizing ALL 168 rows of
      shared_partition_vs_indep.csv, ALL 214 rows of phase_diagram.csv,
      ALL 126 rows of empirical/undiluted_single_swaps.csv, and ALL 25 studies of
      positioning/audited_papers.csv (1993-2026).

Strictly read-only outside positioning/.
Designed to execute cleanly under:
  PYTHONDONTWRITEBYTECODE=1 <python> -W error plot_fig2_fig5.py
"""
import sys

sys.dont_write_bytecode = True

from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, ListedColormap
from matplotlib.lines import Line2D

# Paths (read-only outside POS_DIR)
POS_DIR = Path(__file__).resolve().parent
SWARM_DIR = POS_DIR.parent
THY_DIR = SWARM_DIR / "theory"
EMP_DIR = SWARM_DIR / "empirical"

# Shared Visual Design Standard (Okabe-Ito colorblind-safe palette)
C_NAVY = "#004488"       # Primary / jackknife_t / vc_blup / Regime I
C_BLUE = "#0072B2"       # Secondary blue / L2 / theory
C_ORANGE = "#D55E00"     # paired_t / Swap S1 / kappa=2.0 / Regime II
C_CRIMSON = "#CC3311"    # High-contrast failure / conditional reversal
C_MAGENTA = "#AA3377"    # boot_bca / Regime III / MARE
C_TEAL = "#009E73"       # boot_percentile / kappa=1.5 / Swap S2 zero-wall
C_AMBER = "#E69F00"      # Partial / moderate highlight
C_SLATE = "#555555"      # Neutral reference
C_TEXT = "#111827"
C_GRID = "#CBD5E1"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.8,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": C_TEXT,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def fmt_half_up_1(val: float) -> str:
    """Format float to 1 decimal place using half-away-from-zero (matching Table S2)."""
    return str(Decimal(f"{val:.10f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def check_layout_overlaps(fig, name: str, margin_px: float = -0.5) -> None:
    """
    Programmatic visual QA via Agg renderer:
      1. Every visible text artist stays strictly inside the figure canvas.
      2. Zero bounding-box collisions among visible text artists across the figure.
    Raises AssertionError listing offending clippings/overlaps if any exist.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer)

    text_boxes = []
    clippings = []
    for ax_idx, ax in enumerate(fig.axes):
        artists = list(ax.texts) + [ax.title, ax.xaxis.label, ax.yaxis.label]
        leg = ax.get_legend()
        if leg is not None and leg.get_visible():
            artists.extend(leg.get_texts())
        for t in ax.get_xticklabels() + ax.get_yticklabels():
            if t.get_visible() and t.get_text().strip():
                artists.append(t)
        for art in artists:
            if not art.get_visible():
                continue
            txt = art.get_text().strip()
            if not txt:
                continue
            bb = art.get_window_extent(renderer)
            if bb.width <= 0 or bb.height <= 0:
                continue
            if (
                bb.x0 < fig_bbox.x0 - 2
                or bb.y0 < fig_bbox.y0 - 2
                or bb.x1 > fig_bbox.x1 + 2
                or bb.y1 > fig_bbox.y1 + 2
            ):
                clippings.append(
                    f"  CLIP ax({ax_idx}) '{txt.replace(chr(10), ' / ')}': "
                    f"x=[{bb.x0:.1f},{bb.x1:.1f}] y=[{bb.y0:.1f},{bb.y1:.1f}] "
                    f"vs canvas [{fig_bbox.x0:.0f},{fig_bbox.x1:.0f}]x[{fig_bbox.y0:.0f},{fig_bbox.y1:.0f}]"
                )
            text_boxes.append((ax_idx, txt.replace("\n", " / "), bb))

    for art in fig.texts:
        if art.get_visible() and art.get_text().strip():
            bb = art.get_window_extent(renderer)
            if bb.width > 0 and bb.height > 0:
                if (
                    bb.x0 < fig_bbox.x0 - 2
                    or bb.y0 < fig_bbox.y0 - 2
                    or bb.x1 > fig_bbox.x1 + 2
                    or bb.y1 > fig_bbox.y1 + 2
                ):
                    clippings.append(
                        f"  CLIP fig_text '{art.get_text().strip().replace(chr(10), ' / ')}'"
                    )
                text_boxes.append((-1, art.get_text().strip().replace("\n", " / "), bb))

    for leg in fig.legends:
        if leg.get_visible():
            for art in leg.get_texts():
                if art.get_visible() and art.get_text().strip():
                    bb = art.get_window_extent(renderer)
                    if bb.width > 0 and bb.height > 0:
                        text_boxes.append((-2, art.get_text().strip().replace("\n", " / "), bb))

    overlaps = []
    for i in range(len(text_boxes)):
        ax_i, txt_i, bb_i = text_boxes[i]
        for j in range(i + 1, len(text_boxes)):
            ax_j, txt_j, bb_j = text_boxes[j]
            ix0 = max(bb_i.x0, bb_j.x0)
            iy0 = max(bb_i.y0, bb_j.y0)
            ix1 = min(bb_i.x1, bb_j.x1)
            iy1 = min(bb_i.y1, bb_j.y1)
            if (ix1 - ix0) > -margin_px and (iy1 - iy0) > -margin_px:
                inter = (ix1 - ix0) * (iy1 - iy0)
                min_area = min(bb_i.width * bb_i.height, bb_j.width * bb_j.height)
                if inter / max(min_area, 1e-9) > 0.015:
                    overlaps.append(
                        f"  OVERLAP ax({ax_i}) '{txt_i}' <-> ax({ax_j}) '{txt_j}' "
                        f"({inter:.1f} px^2, {100.0 * inter / min_area:.1f}%)"
                    )

    if clippings or overlaps:
        msg = f"[{name}] QA issues: {len(clippings)} clipping(s), {len(overlaps)} overlap(s):\n"
        msg += "\n".join(clippings[:15] + overlaps[:30])
        raise AssertionError(msg)
    print(f"[QA PASS] {name}: {len(text_boxes)} visible text boxes checked — 0 overlaps, 0 canvas clippings.")


def build_figure_2() -> None:
    """
    Generate upgraded Figure2_TrackB_CI_Coverage.{pdf,svg,png} visualizing ALL 240 cells
    of theory/ci_coverage_sim.csv across 4 data-dense panels:
      A: 6-role price_wrong_s2 U-statistic coverage across all 3 ICC regimes (n=8..50)
      B: LOPO calibrated contrasts (D_BLUP & I_{2|1}) across all 3 ICC regimes (n=8..50)
      C: SE / Empirical SD (60 cells) & Normalized CI Width (240 cells) by estimand
      D: Complete 240-cell oracle 95% coverage heatmap (12 regime*estimand x 20 method*n)
    """
    ci = pd.read_csv(THY_DIR / "ci_coverage_sim.csv")
    assert len(ci) == 240, f"Expected 240 rows in ci_coverage_sim.csv, got {len(ci)}"

    n_vals = [8, 12, 16, 24, 50]
    x_pos = np.arange(len(n_vals))
    mc_half = 100.0 * 1.96 * np.sqrt(0.95 * 0.05 / 2000.0)  # +/-0.955 pp

    method_order = ["jackknife_t", "boot_percentile", "boot_bca", "paired_t"]
    method_styles = {
        "jackknife_t": ("Full-refit jackknife-t (Primary)", C_NAVY, "-", "o", 2.0),
        "boot_percentile": ("Zero-leakage boot percentile (Secondary)", C_TEAL, "--", "s", 1.7),
        "boot_bca": ("Zero-leakage boot BCa", C_MAGENTA, "-.", "^", 1.7),
        "paired_t": ("Naive paired-t", C_ORANGE, ":", "D", 1.9),
    }
    regimes = [
        ("high_icc_cptac", "High ICC = 0.85\n(CPTAC)"),
        ("mod_icc_neotrip", "Mod ICC = 0.58\n(NeoTRIP)"),
        ("low_icc_fdzs", "Low ICC = 0.25\n(FDZS)"),
    ]
    est_order = ["raw_split_gain", "price_wrong_s2", "lopo_I21", "lopo_D_blup"]
    est_short = ["Raw split", "price_wrong_s2", r"LOPO $\mathcal{I}_{2|1}$", r"LOPO $D_{\mathrm{BLUP}}$"]

    fig = plt.figure(figsize=(15.2, 11.2), facecolor="white")

    # Separate top and bottom GridSpecs for optimal allocation (wide bottom-right 240-cell heatmap)
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.055, right=0.985, top=0.882, bottom=0.535,
        width_ratios=[1.0, 1.06], wspace=0.14
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig, left=0.055, right=0.942, top=0.440, bottom=0.072,
        width_ratios=[0.74, 1.38], wspace=0.22
    )

    # =========================================================================
    # PANEL A: 6-role price_wrong_s2 across ALL 3 ICC Regimes (1 x 3 facets)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_top[0], wspace=0.10)
    axes_a = [fig.add_subplot(gs_a[0, k]) for k in range(3)]
    for k, (reg_key, reg_lbl) in enumerate(regimes):
        ax = axes_a[k]
        ax.axhspan(95.0 - mc_half, 95.0 + mc_half, color="#DBEAFE", alpha=0.65, zorder=0)
        ax.axhline(95.0, color=C_SLATE, lw=0.9, ls="--", zorder=1)
        sub = ci.query("regime == @reg_key and estimand == 'price_wrong_s2'")
        for m in method_order:
            lbl, col, ls, mkr, lw = method_styles[m]
            ms = sub.query("ci_method == @m").set_index("n_patients").loc[n_vals]
            y = 100.0 * ms["cov_oracle_95"].to_numpy(float)
            ax.plot(
                x_pos, y, color=col, ls=ls, lw=lw, marker=mkr, markersize=5.0,
                markeredgecolor="white", markeredgewidth=0.6, label=lbl, zorder=3
            )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(n) for n in n_vals], fontsize=8.0)
        ax.set_ylim(54, 103.5)
        ax.set_yticks([55, 65, 75, 85, 95])
        ax.grid(True, color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
        ax.set_title(reg_lbl, fontsize=9.0, fontweight="bold", pad=6)
        ax.set_xlabel("Cohort size n", fontsize=8.8)
        if k == 0:
            ax.set_ylabel("Oracle 95% CI coverage (%)", fontsize=9.2)
            # Asymptotic Hoeffding 0.50x SE limit line (67.3% at ICC->1)
            ax.axhline(67.3, color=C_ORANGE, lw=0.85, ls=":", alpha=0.75, zorder=1)
            ax.text(
                0.08, 68.5, "Hoeffding limit\n(0.50× SE → 67.3%)",
                ha="left", va="bottom", fontsize=7.5, color=C_ORANGE, fontweight="bold",
                linespacing=1.08
            )
            ax.text(
                3.95, 59.0, "paired-t:\n62.4% → 67.7%",
                ha="right", va="center", fontsize=7.5, color=C_ORANGE, fontweight="bold",
                linespacing=1.08
            )
            ax.text(
                3.95, 97.4, "JK: 93.4%",
                ha="right", va="bottom", fontsize=7.6, color=C_NAVY, fontweight="bold"
            )
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
            if k == 1:
                ax.text(
                    3.95, 67.8, "paired-t stuck\n74.2% (0.58× SE)",
                    ha="right", va="top", fontsize=7.5, color=C_ORANGE, fontweight="bold",
                    linespacing=1.08
                )
            else:
                ax.text(
                    3.95, 80.5, "paired-t: 90.1%\nJK: 93.7% (n=50)",
                    ha="right", va="top", fontsize=7.5, color=C_SLATE, fontweight="semibold",
                    linespacing=1.10
                )

    fig.text(
        0.042, 0.916, "U-statistic price_wrong_s2: paired-t collapse across ICC regimes",
        fontsize=10.2, fontweight="bold", ha="left", va="bottom", color=C_TEXT
    )

    # =========================================================================
    # PANEL B: LOPO D_BLUP (top) & LOPO I_{2|1} (bottom) across 3 ICC Regimes
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_top[1], wspace=0.10, hspace=0.22)
    b_rows = [
        ("lopo_D_blup", r"LOPO $D_{\mathrm{BLUP}}$"),
        ("lopo_I21", r"LOPO $\mathcal{I}_{2|1}$"),
    ]
    for ri, (est_key, row_lbl) in enumerate(b_rows):
        for ci_idx, (reg_key, reg_lbl) in enumerate(regimes):
            ax = fig.add_subplot(gs_b[ri, ci_idx])
            ax.axhspan(95.0 - mc_half, 95.0 + mc_half, color="#DBEAFE", alpha=0.65, zorder=0)
            ax.axhline(95.0, color=C_SLATE, lw=0.85, ls="--", zorder=1)
            sub = ci.query("regime == @reg_key and estimand == @est_key")
            for m in method_order:
                _, col, ls, mkr, lw = method_styles[m]
                ms = sub.query("ci_method == @m").set_index("n_patients").loc[n_vals]
                y = 100.0 * ms["cov_oracle_95"].to_numpy(float)
                ax.plot(
                    x_pos, y, color=col, ls=ls, lw=lw * 0.9, marker=mkr, markersize=4.4,
                    markeredgecolor="white", markeredgewidth=0.5, zorder=3
                )
            ax.set_xticks(x_pos)
            if ri == 1:
                ax.set_xticklabels([str(n) for n in n_vals], fontsize=8.0)
                ax.set_xlabel("n", fontsize=8.5, labelpad=2)
            else:
                plt.setp(ax.get_xticklabels(), visible=False)
                short_head = reg_lbl.split("\n")[0]
                ax.set_title(short_head, fontsize=8.8, fontweight="bold", pad=5)
            if ri == 0:
                ax.set_ylim(48, 108)
            else:
                ax.set_ylim(48, 102)
            ax.set_yticks([55, 75, 95])
            ax.grid(True, color=C_GRID, ls="--", lw=0.5, alpha=0.55, zorder=0)
            if ci_idx == 0:
                ax.set_ylabel(row_lbl + "\ncov. (%)", fontsize=8.5, labelpad=3)
            else:
                plt.setp(ax.get_yticklabels(), visible=False)

            # Targeted non-overlapping regime callouts in guaranteed empty pockets
            if ri == 0 and ci_idx == 0:
                ax.text(0.15, 62.0, "JK 94.9% (n=16)\n94.7% (n=50)", ha="left", va="center",
                        fontsize=7.3, color=C_NAVY, fontweight="bold", linespacing=1.08)
            elif ri == 0 and ci_idx == 2:
                ax.annotate(
                    "BCa 58.1% (n=8)", xy=(0.04, 58.1), xytext=(1.55, 51.8),
                    ha="left", va="center", fontsize=7.2, color=C_MAGENTA, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color=C_MAGENTA, lw=0.8),
                    zorder=6
                )
                ax.annotate(
                    "n=50: BCa 92.8%, pct 92.3% > JK 90.1%",
                    xy=(4.0, 92.8), xytext=(-0.15, 103.0),
                    ha="left", va="center", fontsize=6.8, color=C_TEXT, fontweight="semibold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", alpha=0.95, lw=0.6),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color=C_SLATE, lw=0.75, connectionstyle="arc3,rad=-0.10"),
                    zorder=6
                )
            elif ri == 1 and ci_idx == 2:
                ax.annotate(
                    "BCa 53.8% (n=8)", xy=(0.04, 53.8), xytext=(1.55, 51.2),
                    ha="left", va="center", fontsize=7.2, color=C_MAGENTA, fontweight="bold",
                    arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color=C_MAGENTA, lw=0.8),
                    zorder=6
                )
                ax.text(0.15, 88.5, "JK 78.3→89.9%", ha="left", va="center",
                        fontsize=7.2, color=C_NAVY, fontweight="bold")

    fig.text(
        0.520, 0.916, "Out-of-fold LOPO contrasts: small-n BCa collapse vs jackknife-t",
        fontsize=10.2, fontweight="bold", ha="left", va="bottom", color=C_TEXT
    )

    # =========================================================================
    # PANEL C: SE/EmpSD (60 cells) + Normalized CI Width (240 cells)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0], height_ratios=[1.05, 1.0], hspace=0.38)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    # C1: SE / Empirical SD across all 60 regime*n*estimand cells (paired_t vs jackknife_t)
    ax_c1.axhspan(0.90, 1.15, color="#DBEAFE", alpha=0.55, zorder=0)
    ax_c1.axhline(1.0, color=C_SLATE, lw=0.95, ls="--", zorder=1)
    rng = np.random.default_rng(20261216)
    reg_markers = {"high_icc_cptac": "o", "mod_icc_neotrip": "s", "low_icc_fdzs": "^"}
    for ei, est in enumerate(est_order):
        for offset, m, col in [(-0.18, "paired_t", C_ORANGE), (+0.18, "jackknife_t", C_NAVY)]:
            sub_m = ci.query("estimand == @est and ci_method == @m")
            for reg_k, mkr in reg_markers.items():
                vals = sub_m.query("regime == @reg_k")["se_ratio_to_emp_sd"].to_numpy(float)
                jit = rng.uniform(-0.045, 0.045, size=len(vals))
                ax_c1.scatter(
                    ei + offset + jit, vals, s=26, facecolor=col, edgecolor="white",
                    lw=0.45, alpha=0.86, marker=mkr, zorder=3
                )
            med = float(sub_m["se_ratio_to_emp_sd"].median())
            ax_c1.plot([ei + offset - 0.10, ei + offset + 0.10], [med, med], color=C_TEXT, lw=1.9, zorder=4)

    jk_min = float(ci.query("ci_method == 'jackknife_t'")["se_ratio_to_emp_sd"].min())
    jk_max = float(ci.query("ci_method == 'jackknife_t'")["se_ratio_to_emp_sd"].max())
    pt_min = float(ci.query("ci_method == 'paired_t'")["se_ratio_to_emp_sd"].min())
    ax_c1.text(
        0.02, 0.96, f"Jackknife-t: {jk_min:.2f}–{jk_max:.2f}× (all 60 cells)",
        transform=ax_c1.transAxes, ha="left", va="top", fontsize=7.5, color=C_NAVY, fontweight="bold"
    )
    ax_c1.text(
        0.02, 0.84, "Band: [0.90, 1.15] target; black bar = median",
        transform=ax_c1.transAxes, ha="left", va="top", fontsize=7.0, color=C_SLATE, style="italic"
    )
    ax_c1.text(
        0.98, 0.03, f"Naive paired-t drops to {pt_min:.2f}×",
        transform=ax_c1.transAxes, ha="right", va="bottom", fontsize=7.5, color=C_ORANGE, fontweight="bold"
    )
    ax_c1.set_xticks(np.arange(len(est_order)))
    ax_c1.set_xticklabels(est_short, fontsize=8.0)
    ax_c1.set_ylim(0.24, 1.48)
    ax_c1.set_yticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    ax_c1.set_ylabel("Mean SE / Emp. SD", fontsize=8.8)
    ax_c1.grid(axis="y", color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
    ax_c1.set_title("SE calibration (60 cells; shape = ICC regime)", loc="left", pad=6, fontsize=9.6)

    # C2: Normalized CI Width = mean_ci_width / (2 * 1.96 * empirical_sd) across ALL 240 cells
    ci["norm_width"] = ci["mean_ci_width"] / (2.0 * 1.96 * ci["empirical_sd"])
    ax_c2.axhline(1.0, color=C_SLATE, lw=0.95, ls="--", zorder=1)
    offsets_4 = {"jackknife_t": -0.27, "boot_percentile": -0.09, "boot_bca": +0.09, "paired_t": +0.27}
    for ei, est in enumerate(est_order):
        for m in method_order:
            _, col, _, mkr, _ = method_styles[m]
            vals = ci.query("estimand == @est and ci_method == @m")["norm_width"].to_numpy(float)
            x0 = ei + offsets_4[m]
            ax_c2.plot([x0, x0], [vals.min(), vals.max()], color=col, lw=1.6, alpha=0.78, zorder=2)
            ax_c2.scatter(np.full_like(vals, x0), vals, s=16, facecolor=col, edgecolor="none", alpha=0.45, marker=mkr, zorder=3)
            ax_c2.scatter(x0, np.median(vals), s=44, facecolor=col, edgecolor="white", lw=0.7, marker=mkr, zorder=4)

    ax_c2.set_xticks(np.arange(len(est_order)))
    ax_c2.set_xticklabels(est_short, fontsize=8.0)
    ax_c2.set_ylim(0.42, 1.82)
    ax_c2.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
    ax_c2.set_ylabel("Norm. CI width\n[W / (3.92 × SD)]", fontsize=8.6)
    ax_c2.grid(axis="y", color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
    ax_c2.set_title("Normalized CI width range across all 240 cells", loc="left", pad=6, fontsize=9.6)
    ax_c2.text(
        0.02, 0.95, "Bars: min–max across 15 (regime × n) cells;\nbold marker = median",
        transform=ax_c2.transAxes, ha="left", va="top", fontsize=7.2, color=C_SLATE, style="italic",
        linespacing=1.08
    )

    # =========================================================================
    # PANEL D: Complete 240-Cell Oracle 95% Coverage Heatmap
    #   Rows (12): 3 ICC regimes x 4 estimands
    #   Cols (20): 4 CI methods x 5 sample sizes (8, 12, 16, 24, 50)
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[1], width_ratios=[1.0, 0.032], wspace=0.025)
    ax_d = fig.add_subplot(gs_d[0])
    ax_dcb = fig.add_subplot(gs_d[1])

    row_keys = [(r, e) for r, _ in regimes for e in est_order]
    col_keys = [(m, n) for m in method_order for n in n_vals]
    mat = np.zeros((len(row_keys), len(col_keys)), dtype=float)
    piv = ci.set_index(["regime", "estimand", "ci_method", "n_patients"])["cov_oracle_95"]
    for r_idx, (rk, ek) in enumerate(row_keys):
        for c_idx, (mk, nk) in enumerate(col_keys):
            mat[r_idx, c_idx] = 100.0 * float(piv.loc[(rk, ek, mk, nk)])

    # Colorblind-safe diverging colormap strictly centered at TwoSlopeNorm midpoint 0.50 (= 95% nominal!)
    cmap_cov = LinearSegmentedColormap.from_list(
        "cov_div",
        [
            (0.00, "#7F1D1D"),  # 52% severe under-coverage
            (0.20, "#CC3311"),  # ~69%
            (0.36, "#F59E0B"),  # ~83%
            (0.45, "#FEF3C7"),  # ~91%
            (0.50, "#F8FAFC"),  # 95.0% nominal white center (exact TwoSlopeNorm midpoint)
            (0.72, "#93C5FD"),  # ~96.8%
            (1.00, "#004488"),  # 99.0% mild over-coverage
        ],
    )
    norm_cov = TwoSlopeNorm(vmin=52.0, vcenter=95.0, vmax=99.0)
    im = ax_d.imshow(mat, aspect="auto", cmap=cmap_cov, norm=norm_cov, interpolation="nearest")

    # Annotate ALL 240 cells with luminance-aware auto-contrast text (100% WCAG legible)
    for r_idx in range(mat.shape[0]):
        for c_idx in range(mat.shape[1]):
            v = mat[r_idx, c_idx]
            rgba = cmap_cov(norm_cov(v))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            txt_col = "white" if lum < 0.52 else "#0F172A"
            wt = "bold" if (v < 80.0 or (94.0 <= v <= 96.0)) else "normal"
            ax_d.text(
                c_idx, r_idx, fmt_half_up_1(v), ha="center", va="center",
                fontsize=7.2, color=txt_col, fontweight=wt
            )

    # Crisp group dividers: horizontal between 3 ICC blocks, vertical between 4 CI methods
    for y_div in [3.5, 7.5]:
        ax_d.axhline(y_div, color="#0F172A", lw=1.8, zorder=5)
    for x_div in [4.5, 9.5, 14.5]:
        ax_d.axvline(x_div, color="#0F172A", lw=1.6, zorder=5)
    # Fine subtle internal gridlines
    for y_g in np.arange(-0.5, 12.5, 1.0):
        ax_d.axhline(y_g, color="white", lw=0.45, alpha=0.85, zorder=2)
    for x_g in np.arange(-0.5, 20.5, 1.0):
        ax_d.axvline(x_g, color="white", lw=0.45, alpha=0.85, zorder=2)

    # Y-axis labels: compact estimand labels + left-side regime braces/tags
    est_row_names = ["Raw split", "price_wrong_s2", r"LOPO $\mathcal{I}_{2|1}$", r"LOPO $D_{\mathrm{BLUP}}$"]
    y_lbls = []
    reg_tags = ["Hi", "Md", "Lo"]
    for r_i in range(3):
        for e_name in est_row_names:
            y_lbls.append(f"[{reg_tags[r_i]}] {e_name}")
    ax_d.set_yticks(np.arange(12))
    ax_d.set_yticklabels(y_lbls, fontsize=7.8)
    ax_d.tick_params(axis="y", length=0, pad=3)

    # X-axis bottom ticks (n values) & top group headers (4 CI methods)
    ax_d.set_xticks(np.arange(20))
    ax_d.set_xticklabels([str(n) for _, n in col_keys], fontsize=7.6)
    ax_d.tick_params(axis="x", length=2, pad=2)
    ax_d.set_xlabel("Cohort size n within each CI method (2,000 Gaussian cohorts per cell; 240/240 cells shown)", fontsize=8.6, labelpad=4)

    method_headers = [
        (2.0, "Full-refit jackknife-t", C_NAVY),
        (7.0, "Zero-leak boot pct", C_TEAL),
        (12.0, "Zero-leak boot BCa", C_MAGENTA),
        (17.0, "Naive paired-t", C_ORANGE),
    ]
    for cx, hdr, hcol in method_headers:
        ax_d.text(
            cx, -0.78, hdr, ha="center", va="bottom", fontsize=8.3,
            fontweight="bold", color=hcol
        )

    ax_d.set_title("Complete 240-cell oracle 95% coverage atlas (%)", loc="left", pad=22, fontsize=10.2)
    # Restore all 4 spines around heatmap for crisp framing
    for sp in ax_d.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.9)

    cbar = fig.colorbar(im, cax=ax_dcb)
    cbar.set_ticks([55, 65, 75, 85, 95, 98])
    cbar.set_label("Oracle 95% CI coverage (%)", fontsize=8.5)
    cbar.ax.tick_params(labelsize=7.8)
    cbar.ax.axhline(95.0, color="#0F172A", lw=1.2)

    # Single shared top legend for Panels A, B, C
    handles, labels = axes_a[0].get_legend_handles_labels()
    # Add ICC shape note cleanly to legend
    shape_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_SLATE, markersize=5.5, label="Panel C shapes: ○ High"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SLATE, markersize=5.5, label="□ Mod"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_SLATE, markersize=5.5, label="△ Low ICC"),
    ]
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.988), ncol=4,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.4,
        columnspacing=1.5, handlelength=2.2
    )
    # Compact legend strip for Panel C shapes just below C1/C2 title? Better: put compact text in C1 title or bottom note
    fig.text(
        0.055, 0.014,
        "Panel C top (SE/SD): shape = ICC (○ High 0.85, □ Mod 0.58, △ Low 0.25); black bar = median. "
        "Panel C bottom (width): color & shape = CI method (top legend). "
        "Panel D: [Hi]/[Md]/[Lo] ICC; bold = nominal [94.0, 96.0]% or <80%.",
        fontsize=7.4, color=C_SLATE, ha="left", va="bottom"
    )

    # Bold 14pt Panel Letters A, B, C, D
    fig.text(0.012, 0.935, "A", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.494, 0.935, "B", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.012, 0.468, "C", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.382, 0.484, "D", fontsize=14, fontweight="bold", va="top", ha="left")

    check_layout_overlaps(fig, "Figure2_TrackB_CI_Coverage")

    for ext in ("pdf", "svg", "png"):
        out_p = POS_DIR / f"Figure2_TrackB_CI_Coverage.{ext}"
        fig.savefig(out_p, dpi=300)
        assert out_p.exists() and out_p.stat().st_size > 5000, f"Output {out_p} missing or empty"
    plt.close(fig)
    print("[Saved] Figure2_TrackB_CI_Coverage.{pdf,svg,png} (240/240 cells verified)")


def build_figure_5() -> None:
    """
    Generate NEW Figure5_TrackB_Partitions_and_LitAudit.{pdf,svg,png}:
      A: Complete 168-row shared-patient partition study (shared_partition_vs_indep.csv)
      B: Continuous 2D normalized BLUP theory surface + Log-Normal MARE CV sensitivity
         (phase_diagram.csv, 214 rows)
      C: Complete 126-row undiluted single-swap paradox matrix & Swap S2 zero-paradox wall
         (undiluted_single_swaps.csv, 126 rows)
      D: Complete 25-study purposive literature audit rubric matrix (1993-2026)
         (audited_papers.csv, 25 rows x 6 rubric columns + top summary bars)
    """
    spi = pd.read_csv(THY_DIR / "shared_partition_vs_indep.csv")
    pd_df = pd.read_csv(THY_DIR / "phase_diagram.csv")
    us = pd.read_csv(EMP_DIR / "undiluted_single_swaps.csv")
    ap = pd.read_csv(POS_DIR / "audited_papers.csv")

    assert len(spi) == 168, f"Expected 168 rows in shared_partition_vs_indep.csv, got {len(spi)}"
    assert len(pd_df) == 214, f"Expected 214 rows in phase_diagram.csv, got {len(pd_df)}"
    assert len(us) == 126, f"Expected 126 rows in undiluted_single_swaps.csv, got {len(us)}"
    assert len(ap) == 25, f"Expected 25 rows in audited_papers.csv, got {len(ap)}"

    fig = plt.figure(figsize=(15.4, 11.4), facecolor="white")

    # Separate top and bottom GridSpecs for optimal balance across all 4 rich panels
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.052, right=0.985, top=0.848, bottom=0.562,
        width_ratios=[1.04, 1.02], wspace=0.16
    )
    gs_bot = gridspec.GridSpec(
        1, 2, figure=fig, left=0.098, right=0.985, top=0.425, bottom=0.078,
        width_ratios=[1.10, 0.94], wspace=0.29
    )

    # =========================================================================
    # PANEL A: All 168 Rows of shared_partition_vs_indep.csv
    #   A1 (left): Shared vs Indep vs Boole LB trajectories across R & kappa
    #   A2 (right): All 168 uncond + 16 fixed-cohort cond variance ratios (LTV)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0], width_ratios=[1.12, 1.0], wspace=0.26)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1])

    r_order = [1.0, 5.0, 25.0, 100.0, np.inf]
    x_r = np.arange(len(r_order))

    def extract_curve(model, scen, ng, col):
        sub = spi.query("model == @model and scenario == @scen and n_groups == @ng")
        xs, ys = [], []
        for idx_r, rv in enumerate(r_order):
            if np.isinf(rv):
                hit = sub[np.isinf(sub["R_replicates"])]
            else:
                hit = sub[np.isclose(sub["R_replicates"], rv)]
            if len(hit) > 0:
                xs.append(idx_r)
                ys.append(100.0 * float(hit.iloc[0][col]))
        return np.array(xs), np.array(ys)

    # A1 curves: Cramér separation + CPTAC vacuity + reversal overdispersion
    curves_a1 = [
        ("Gaussian_L2", "high_icc_kappa1p5", 50, C_TEAL, "^", "n=50 κ=1.5 (Cramér)"),
        ("Gaussian_L2", "cptac_random", 8, C_NAVY, "o", "CPTAC n=8 (L2)"),
        ("LogNormal_MARE_CV0p267", "cptac_random", 8, C_BLUE, "d", "CPTAC n=8 (MARE)"),
        ("Gaussian_L2", "high_icc_kappa2", 50, C_ORANGE, "s", "n=50 κ=2.0 (R⁻¹/²)"),
        ("Gaussian_L2", "high_penalty_reversal", 8, C_CRIMSON, "v", "Rev. n=8 η=0.75 (L2)"),
        ("LogNormal_MARE_CV0p267", "high_penalty_reversal", 8, C_MAGENTA, "P", "Rev. n=8 (MARE)"),
    ]
    for mod, sc, ng, col, mkr, lbl in curves_a1:
        xs, ys_sh = extract_curve(mod, sc, ng, "p_all_shared_uncond")
        _, ys_in = extract_curve(mod, sc, ng, "p_all_indep_emp")
        ax_a1.plot(xs, ys_sh, color=col, lw=1.8, ls="-", marker=mkr, markersize=5.0,
                   markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=4)
        ax_a1.plot(xs, ys_in, color=col, lw=1.1, ls="--", alpha=0.68, zorder=2)

    # Boole lower bound for CPTAC n=8 (dotted slate)
    xb, yb = extract_curve("Gaussian_L2", "cptac_random", 8, "boole_lb_theory")
    ax_a1.plot(xb, yb, color=C_SLATE, lw=1.25, ls=":", marker="x", markersize=4.5,
               label="Boole LB (CPTAC)", zorder=3)

    # Offset the 40.2 pp comparison bracket slightly right of R=100 (x=3.16) with crisp horizontal ticks
    # back to (R=100, 99.1%) and (R=100, 58.9%) so the bracket never touches the blue CPTAC markers at R=100
    _, y15 = extract_curve("Gaussian_L2", "high_icc_kappa1p5", 50, "p_all_shared_uncond")
    _, y20 = extract_curve("Gaussian_L2", "high_icc_kappa2", 50, "p_all_shared_uncond")
    x_br = 3.16
    ax_a1.plot([3.04, x_br], [y15[3], y15[3]], color=C_ORANGE, lw=1.15, zorder=5)
    ax_a1.plot([3.04, x_br], [y20[3], y20[3]], color=C_ORANGE, lw=1.15, zorder=5)
    ax_a1.annotate(
        "", xy=(x_br, y15[3]), xytext=(x_br, y20[3]),
        arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.35, shrinkA=1, shrinkB=1), zorder=5
    )
    ax_a1.annotate(
        f"Δ={y15[3]-y20[3]:.1f} pp (R=100)\nκ=1.5: {y15[3]:.1f}%\nκ=2.0: {y20[3]:.1f}%",
        xy=(x_br, 0.5 * (y15[3] + y20[3])), xytext=(4.26, 45.0),
        ha="right", va="center", fontsize=6.7, color=C_ORANGE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#FDBA74", alpha=0.96, lw=0.75),
        arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.18", color=C_ORANGE, lw=0.85, ls="--", connectionstyle="arc3,rad=0.14"),
        linespacing=1.08, zorder=6
    )

    ax_a1.set_xticks(x_r)
    ax_a1.set_xticklabels(["1", "5", "25", "100", "∞"], fontsize=8.2)
    ax_a1.set_xlim(-0.25, 4.30)
    ax_a1.set_ylim(-4, 108)
    ax_a1.set_yticks([0, 25, 50, 75, 100])
    ax_a1.set_xlabel("Virtual sampling replicates per slide (R)", fontsize=8.8)
    ax_a1.set_ylabel("All-n mismatched pass prob. (%)", fontsize=8.8)
    ax_a1.grid(True, color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
    ax_a1.set_title("Shared (solid) vs indep. pⁿ (dashed)", loc="left", pad=48, fontsize=9.1)
    ax_a1.legend(
        loc="lower left", bbox_to_anchor=(-0.03, 1.015), ncol=2, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.6,
        borderpad=0.20, labelspacing=0.14, columnspacing=0.65, handlelength=1.45, handletextpad=0.35
    )

    # A2: ALL 168 unconditional + 16 fixed-cohort conditional variance ratios vs triplet failure rate f
    f_emp = 1.0 - spi["p_triplet_emp"].to_numpy(float)
    vr_unc = spi["uncond_var_ratio"].to_numpy(float)
    is_l2 = (spi["model"] == "Gaussian_L2").to_numpy()
    sizes = 18.0 + 0.9 * spi["n_groups"].to_numpy(float)

    ax_a2.axhspan(1.0, 1.40, color="#EFF6FF", alpha=0.55, zorder=0)
    ax_a2.axhspan(0.68, 1.0, color="#FEF2F2", alpha=0.55, zorder=0)
    ax_a2.axhline(1.0, color=C_SLATE, lw=1.0, ls="--", zorder=1)

    ax_a2.scatter(
        100.0 * f_emp[is_l2], vr_unc[is_l2], s=sizes[is_l2],
        facecolor=C_NAVY, edgecolor="white", lw=0.45, alpha=0.78, marker="o",
        label="Uncond. shared L2 (120 cells)", zorder=3
    )
    ax_a2.scatter(
        100.0 * f_emp[~is_l2], vr_unc[~is_l2], s=sizes[~is_l2],
        facecolor=C_MAGENTA, edgecolor="white", lw=0.45, alpha=0.78, marker="^",
        label="Uncond. shared MARE (48 cells)", zorder=3
    )

    fc = spi[spi["fixed_cohort_cond_var_ratio"].notna()]
    ax_a2.scatter(
        100.0 * (1.0 - fc["p_triplet_emp"].to_numpy(float)),
        fc["fixed_cohort_cond_var_ratio"].to_numpy(float),
        s=32.0 + 0.9 * fc["n_groups"].to_numpy(float),
        facecolor=C_CRIMSON, edgecolor="white", lw=0.6, alpha=0.92, marker="D",
        label="Fixed-cohort cond. R=∞ (16 cells)", zorder=4
    )

    # Highlight the extreme LTV reversal pair at high_penalty_reversal (n=8, R=inf: 1.343 vs 0.736)
    rev_inf = spi.query("model == 'Gaussian_L2' and scenario == 'high_penalty_reversal' and n_groups == 8 and R_replicates == inf").iloc[0]
    fx_rev = 100.0 * (1.0 - float(rev_inf["p_triplet_emp"]))
    ax_a2.annotate(
        f"Uncond. overdisp.\nmax {spi['uncond_var_ratio'].max():.3f} (+6nV_P)",
        xy=(fx_rev, float(rev_inf["uncond_var_ratio"])), xytext=(24.5, 1.245),
        ha="left", va="center", fontsize=7.0, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=C_NAVY, lw=0.9),
        linespacing=1.06, zorder=5
    )
    ax_a2.annotate(
        f"Fixed-cohort depl.\nmin {fc['fixed_cohort_cond_var_ratio'].min():.3f} (−3nV_X)",
        xy=(fx_rev, float(rev_inf["fixed_cohort_cond_var_ratio"])), xytext=(24.5, 0.755),
        ha="left", va="center", fontsize=7.0, color=C_CRIMSON, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=C_CRIMSON, lw=0.9),
        linespacing=1.06, zorder=5
    )

    ax_a2.set_xlim(-1.5, 45.5)
    ax_a2.set_ylim(0.68, 1.42)
    ax_a2.set_yticks([0.75, 0.85, 1.00, 1.15, 1.30])
    ax_a2.set_xlabel("Triplet failure rate f = 1 − p_triplet (%)", fontsize=8.8)
    ax_a2.set_ylabel("Var(N_fail) / [n f (1 − f)]", fontsize=8.8)
    ax_a2.grid(True, color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
    ax_a2.text(
        0.02, 0.03, "Marker size ∝ n ∈ {8, 12, 24, 50}",
        transform=ax_a2.transAxes, ha="left", va="bottom", fontsize=6.9, color=C_SLATE, style="italic"
    )
    ax_a2.set_title("168 uncond. + 16 cond. (R=∞) cells", loc="left", pad=48, fontsize=9.0)
    ax_a2.legend(
        loc="lower left", bbox_to_anchor=(-0.02, 1.015), ncol=1, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.7,
        borderpad=0.22, labelspacing=0.16, handletextpad=0.35
    )

    fig.text(
        0.038, 0.962, "Shared-patient partitions (168 cells): Cramér rate & LTV split",
        fontsize=10.1, fontweight="bold", ha="left", va="bottom", color=C_TEXT
    )

    # =========================================================================
    # PANEL B: Continuous 2D BLUP Theory Surface + Log-Normal MARE CV Slice
    #          (phase_diagram.csv, all 214 rows represented)
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_top[1], width_ratios=[1.15, 0.045, 0.90], wspace=0.10)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_bcb = fig.add_subplot(gs_b[1])
    ax_b2 = fig.add_subplot(gs_b[2])
    # Give generous clean clearance between B1 colorbar label and B2 y-axis label
    pos_b1 = ax_b1.get_position()
    pos_cb = ax_bcb.get_position()
    pos_b2 = ax_b2.get_position()
    ax_b1.set_position([pos_b1.x0, pos_b1.y0, pos_b1.width - 0.015, pos_b1.height])
    ax_bcb.set_position([pos_cb.x0 - 0.014, pos_cb.y0, pos_cb.width, pos_cb.height])
    ax_b2.set_position([pos_b2.x0 + 0.042, pos_b2.y0, pos_b2.width - 0.036, pos_b2.height])

    # Smooth closed-form zero-baseline-noise surface: D_BLUP/(p+s) = ICC^2*(1-ICC)*(0.5-eta) / [ICC + (1-ICC)*(0.5+eta)]
    icc_g = np.linspace(0.0, 0.995, 250)
    eta_g = np.linspace(-0.22, 0.78, 250)
    ICC_M, ETA_M = np.meshgrid(icc_g, eta_g)
    G1_M = ICC_M
    denom = np.maximum(ICC_M + (1.0 - ICC_M) * (0.5 + ETA_M), 1e-6)
    G2_M = np.where(ICC_M > 0, ICC_M / denom, 0.0)
    Z_BLUP = G1_M * G2_M * (1.0 - ICC_M) * (0.5 - ETA_M)

    cmap_blup = LinearSegmentedColormap.from_list(
        "blup_surf",
        [
            (0.00, "#B91C1C"),
            (0.28, "#FCA5A5"),
            (0.35, "#F8FAFC"),
            (0.62, "#93C5FD"),
            (0.85, "#0072B2"),
            (1.00, "#003366"),
        ],
    )
    norm_blup = TwoSlopeNorm(vmin=-0.07, vcenter=0.0, vmax=0.13)
    cf = ax_b1.contourf(ICC_M, ETA_M, Z_BLUP, levels=np.linspace(-0.07, 0.13, 25), cmap=cmap_blup, norm=norm_blup, extend="both", zorder=0)
    cs_lines = ax_b1.contour(ICC_M, ETA_M, Z_BLUP, levels=[-0.03, 0.0, 0.03, 0.06, 0.09], colors=["#7F1D1D", "#0F172A", "#1E3A8A", "#1E3A8A", "#FFFFFF"], linewidths=[0.8, 1.5, 0.8, 0.8, 1.0], linestyles=["--", "-", "-", "-", "-"], zorder=2)
    ax_b1.clabel(
        cs_lines, fmt="%.2f", fontsize=7.0, inline=True, inline_spacing=3,
        manual=[(0.72, 0.68), (0.82, 0.50), (0.84, 0.25), (0.76, 0.14), (0.76, -0.07)]
    )

    # Overlay discrete phase_diagram.csv empirical calibration & zero-noise points
    emp_cal = pd_df.query("regime == 'empirical_cohorts_calibration' and eta_dW_over_sigS2 >= -0.22")
    ax_b1.scatter(
        emp_cal["icc"], emp_cal["eta_dW_over_sigS2"], s=36, facecolor="white",
        edgecolor="#0F172A", lw=1.1, marker="o", zorder=4, label="Empirical (ICC, η) locations (ν > 0)"
    )
    # Mark exact golden-ratio peak conditional on ν = 0, η = 0 (ICC*=0.618 -> 0.0902)
    phi_icc = (np.sqrt(5.0) - 1.0) / 2.0
    peak_val = phi_icc ** 2 * (1.0 - phi_icc) / (1.0 + phi_icc)
    ax_b1.scatter([phi_icc], [0.0], s=110, facecolor=C_AMBER, edgecolor="#0F172A", lw=1.0, marker="*", zorder=6,
                  label="Peak at ν = 0, η = 0 (ICC* = 0.618)")
    ax_b1.annotate(
        f"Peak (ν = 0, η = 0):\nICC* = {phi_icc:.3f} ({peak_val:.4f})",
        xy=(phi_icc, 0.0), xytext=(0.30, -0.14), ha="center", va="center",
        fontsize=7.2, color="#0F172A", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=C_AMBER, alpha=0.95, lw=0.9),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color="#0F172A", lw=0.9),
        linespacing=1.08, zorder=7
    )
    ax_b1.text(
        0.04, 0.535, "Zero-gain boundary (η = 0.50)", ha="left", va="bottom",
        fontsize=7.4, color="#0F172A", fontweight="bold"
    )
    ax_b1.set_xlim(0.0, 0.99)
    ax_b1.set_ylim(-0.22, 0.78)
    ax_b1.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b1.set_yticks([-0.2, 0.0, 0.2, 0.4, 0.6])
    ax_b1.set_xlabel("Biological specimen ICC", fontsize=8.8)
    ax_b1.set_ylabel("Normalized halving penalty η = ΔW / σ_S²", fontsize=8.8)
    ax_b1.set_title("Norm. D_BLUP / (σ_P² + σ_S²)  [ν = 0 slice]", loc="left", pad=48, fontsize=8.9)
    ax_b1.legend(
        loc="lower left", bbox_to_anchor=(-0.01, 1.015), ncol=1, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.7,
        borderpad=0.22, labelspacing=0.18, handletextpad=0.35
    )

    cb_b = fig.colorbar(cf, cax=ax_bcb)
    cb_b.set_ticks([-0.06, -0.03, 0.0, 0.03, 0.06, 0.09, 0.12])
    cb_b.ax.tick_params(labelsize=7.3)
    cb_b.set_label("Norm. gain", fontsize=8.0, labelpad=2)

    # B2: Log-Normal MARE CV scaling & Intact vs Mismatched Divergence (from 108 finite_R_and_MARE rows)
    fm_inf = pd_df[(pd_df["regime"] == "finite_R_and_MARE") & np.isinf(pd_df["R_replicates"])]
    fm_g = fm_inf.groupby(["scenario", "cv"], as_index=False)[["mare_intact_gain_pp", "mare_diff_gain_pp"]].first()
    cv_vals = [0.10, 0.26668, 0.50]
    x_cv = np.arange(len(cv_vals))

    b2_specs = [
        ("cptac_random", "CPTAC (η=0.02)", C_NAVY, "o"),
        ("theory_z_eq_1_critical", "Critical (η=0.50)", C_AMBER, "s"),
        ("theory_z_gt_1_reversal", "Reversal (η=0.75)", C_CRIMSON, "^"),
    ]
    ax_b2.axhline(0.0, color=C_SLATE, lw=0.95, ls="--", zorder=1)
    for sc, lbl, col, mkr in b2_specs:
        sub = fm_g.query("scenario == @sc").set_index("cv").loc[cv_vals]
        y_int = sub["mare_intact_gain_pp"].to_numpy(float)
        y_dif = sub["mare_diff_gain_pp"].to_numpy(float)
        ax_b2.plot(x_cv, y_int, color=col, lw=1.8, ls="-", marker=mkr, markersize=5.2,
                   markeredgecolor="white", markeredgewidth=0.5, label=lbl, zorder=4)
        ax_b2.plot(x_cv, y_dif, color=col, lw=1.2, ls=":", marker=mkr, markersize=4.0,
                   markerfacecolor="white", markeredgecolor=col, markeredgewidth=1.0, zorder=3)

    ax_b2.text(
        2.22, 7.60, "Mismatched (dotted)\nCPTAC: +6.66 pp", ha="right", va="bottom", fontsize=6.9,
        color=C_NAVY, fontweight="bold", linespacing=1.05
    )
    ax_b2.annotate(
        "Rev. mism.\n+4.87 pp", xy=(2.0, 4.82), xytext=(2.26, 3.88),
        ha="right", va="center", fontsize=6.8, color=C_CRIMSON, fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=C_CRIMSON, lw=0.8),
        linespacing=1.02, zorder=5
    )
    ax_b2.text(
        2.22, -1.35, "Intact η=0.75:\n−0.92 pp", ha="right", va="top", fontsize=6.9,
        color=C_CRIMSON, fontweight="bold", linespacing=1.05
    )
    ax_b2.set_xticks(x_cv)
    ax_b2.set_xticklabels(["0.10", "0.27", "0.50"], fontsize=8.2)
    ax_b2.set_xlim(-0.22, 2.34)
    ax_b2.set_ylim(-2.8, 9.7)
    ax_b2.set_yticks([-2, 0, 2, 4, 6, 8])
    ax_b2.set_xlabel("Log-Normal biological CV", fontsize=8.8)
    ax_b2.set_ylabel("MARE split gain (pp)", fontsize=8.6)
    ax_b2.grid(True, color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
    ax_b2.set_title("MARE CV distortion (R=∞)", loc="left", pad=48, fontsize=9.1)
    ax_b2.legend(
        loc="lower left", bbox_to_anchor=(-0.06, 1.015), ncol=1, frameon=True,
        facecolor="white", edgecolor="#CBD5E1", framealpha=0.96, fontsize=6.7,
        borderpad=0.22, labelspacing=0.16, handlelength=1.4
    )

    fig.text(
        0.534, 0.962, "BLUP utility surface & Log-Normal MARE CV scaling (214 rows)",
        fontsize=10.1, fontweight="bold", ha="left", va="bottom", color=C_TEXT
    )

    # =========================================================================
    # PANEL C: Complete 126-Row Undiluted Single-Swap Matrix (7 modes x 18 slices)
    #          + Right Summary Bar of Perturbed Groups Improved (%)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[0], width_ratios=[3.6, 1.05], wspace=0.08)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1], sharey=ax_c1)

    mode_order = [
        ("undiluted_role_source1_swap", "Swap S1 (undiluted)"),
        ("undiluted_2pert_assigned", "2-pert assigned"),
        ("diluted_all_assigned", "All-8 assigned"),
        ("undiluted_2pert_orig_target", "2-pert orig target"),
        ("diluted_all_orig_target", "All-8 orig target"),
        ("undiluted_role_target_swap", "Swap Target"),
        ("undiluted_role_source2_swap", "Swap S2 (zero wall)"),
    ]
    areas = [5, 2]
    strats = ["random", "systematic", "nearby"]
    metrics = ["L1_MARE_pct", "L2_RelRMSE_pct", "L2_RawRMSE"]
    metric_short = {"L1_MARE_pct": "MARE", "L2_RelRMSE_pct": "Rel", "L2_RawRMSE": "Raw"}
    strat_short = {"random": "Rand", "systematic": "Syst", "nearby": "Local"}

    slice_keys = [(a, st, mt) for a in areas for st in strats for mt in metrics]
    us["paradox_pct"] = 100.0 * us["scenarios_paradox_gain_up_error_worse"] / us["n_scenarios"]
    us_piv = us.set_index(["mode", "area_mm2", "strategy", "metric"])

    mat_c = np.zeros((len(mode_order), len(slice_keys)), dtype=float)
    for r_i, (mk, _) in enumerate(mode_order):
        for c_i, (a, st, mt) in enumerate(slice_keys):
            mat_c[r_i, c_i] = float(us_piv.loc[(mk, a, st, mt), "paradox_pct"])

    cmap_par = LinearSegmentedColormap.from_list(
        "paradox_map",
        [
            (0.00, "#CCFBF1"),  # 0% clean teal tint
            (0.02, "#FEF3C7"),  # low nonzero
            (0.30, "#FDBA74"),
            (0.65, "#EA580C"),
            (1.00, "#7F1D1D"),  # >85% deep crimson
        ],
    )
    ax_c1.imshow(mat_c, aspect="auto", cmap=cmap_par, vmin=0.0, vmax=90.0, interpolation="nearest")

    for r_i in range(mat_c.shape[0]):
        for c_i in range(mat_c.shape[1]):
            v = mat_c[r_i, c_i]
            txt_c = "#0F766E" if v == 0.0 else ("white" if v > 52.0 else "#111827")
            lbl_v = "0" if v == 0.0 else f"{v:.0f}"
            ax_c1.text(
                c_i, r_i, lbl_v, ha="center", va="center", fontsize=7.2,
                color=txt_c, fontweight="bold" if (v == 0.0 or v >= 75.0) else "normal"
            )

    # Frame the Swap S2 row (bottom row index 6) cleanly as the 0/5,913 zero-paradox wall
    rect_s2 = mpatches.Rectangle(
        (-0.48, 5.52), 17.96, 0.96, fill=False, edgecolor=C_TEAL, lw=2.0, zorder=6
    )
    ax_c1.add_patch(rect_s2)

    # Dividers between 5 mm2 (cols 0..8) and 2 mm2 (cols 9..17), and between strategies
    ax_c1.axvline(8.5, color="#0F172A", lw=1.8, zorder=5)
    for xd in [2.5, 5.5, 11.5, 14.5]:
        ax_c1.axvline(xd, color="#334155", lw=0.8, ls="--", zorder=4)
    for yg in np.arange(-0.5, 7.5, 1.0):
        ax_c1.axhline(yg, color="white", lw=0.6, zorder=2)

    ax_c1.set_yticks(np.arange(len(mode_order)))
    ax_c1.set_yticklabels([lbl for _, lbl in mode_order], fontsize=8.0)
    ax_c1.set_xticks(np.arange(18))
    ax_c1.set_xticklabels([metric_short[mt] for _, _, mt in slice_keys], fontsize=7.3, rotation=55, ha="right")
    ax_c1.tick_params(axis="x", length=2, pad=1)

    # Top strategy & area group labels cleanly positioned above heatmap
    for block_i, (a_val, s_val) in enumerate([(a, st) for a in areas for st in strats]):
        cx = block_i * 3 + 1.0
        ax_c1.text(cx, -0.68, strat_short[s_val], ha="center", va="bottom", fontsize=7.4, color=C_SLATE, fontweight="semibold")
    ax_c1.text(4.0, -1.22, "5 mm² (252 swaps/slice)", ha="center", va="bottom", fontsize=8.1, color=C_NAVY, fontweight="bold")
    ax_c1.text(13.0, -1.22, "2 mm² (405 swaps/slice)", ha="center", va="bottom", fontsize=8.1, color=C_NAVY, fontweight="bold")

    ax_c1.set_xlabel("Sampling strategy × loss metric (126/126 cells: paradox rate % = gain↑ & error↑)", fontsize=8.3, labelpad=4)
    for sp in ax_c1.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#334155")
        sp.set_linewidth(0.85)

    # C2: Perturbed groups improved (%) median [min-max] across all 18 slices per mode
    for r_i, (mk, _) in enumerate(mode_order):
        vals = us.query("mode == @mk")["perturbed_groups_improved_pct"].to_numpy(float)
        med, lo, hi = float(np.median(vals)), float(vals.min()), float(vals.max())
        col = C_TEAL if mk == "undiluted_role_source2_swap" else (C_ORANGE if "source1" in mk else C_NAVY)
        ax_c2.barh(r_i, med, height=0.58, color=col, alpha=0.82, zorder=2)
        ax_c2.plot([lo, hi], [r_i, r_i], color=C_TEXT, lw=1.4, zorder=3)
        if med > 65.0:
            ax_c2.text(lo - 2.5, r_i, f"{med:.1f}%", va="center", ha="right", fontsize=7.3, color="white", fontweight="bold", zorder=4)
        else:
            ax_c2.text(hi + 3.0, r_i, f"{med:.1f}%", va="center", ha="left", fontsize=7.3, color=col, fontweight="bold", zorder=4)

    ax_c2.set_xlim(0, 108)
    ax_c2.set_xticks([0, 50, 100])
    ax_c2.set_xlabel("% groups w/\nlower error\n(med & range)", fontsize=7.7)
    ax_c2.grid(axis="x", color=C_GRID, ls="--", lw=0.55, alpha=0.55, zorder=0)
    plt.setp(ax_c2.get_yticklabels(), visible=False)
    ax_c2.tick_params(axis="y", length=0)
    ax_c2.set_title("Lower-error\ngroups (%)", loc="center", pad=12, fontsize=8.2, color=C_TEXT)

    fig.text(
        0.038, 0.498,
        "Undiluted swaps (126 rows): Swap S1 4,647/5,913 (78.6%) vs Swap S2 0/5,913",
        fontsize=9.8, fontweight="bold", ha="left", va="bottom", color=C_TEXT
    )

    # =========================================================================
    # PANEL D: All 25 Published Studies (1993-2026) Literature Audit Rubric Matrix
    #          Top stacked summary bars + 25 x 6 tile heatmap
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[1], height_ratios=[0.24, 1.0], hspace=0.06)
    ax_d_top = fig.add_subplot(gs_d[0])
    ax_d_mat = fig.add_subplot(gs_d[1], sharex=ax_d_top)

    ap_sorted = ap.sort_values(["year_issue", "paper_id"]).reset_index(drop=True)
    # Encode 6 columns onto discrete status levels:
    #   2 = Strong/meets criterion (Navy #004488)
    #   1 = Partial / intermediate (Amber #E69F00 / Sky #60A5FA)
    #   0 = Absent / self-including / concordance-only (Light Slate #E2E8F0)
    #   Special 3 = Full-text evidence (Teal #009E73) vs 0 Abstract
    # Clean unified 3-level coding per column so visual reading is instant:
    #   3 = Meets criterion / Full text / Fixed budget / Independent / Scalar / Yes
    #   2 = Partial / Increasing / Mixed / LoA-SD or Distrib / Pairwise sim
    #   1 = Observational / Self-incl or No-target / Concordance / Abstract / None / No
    col_defs = [
        ("Evidence\nDepth", lambda r: (3, "FT") if r["evidence_depth_tier"] == "full_text_or_pdf" else (1, "Abs")),
        ("Within-Slide\nBudget‡", lambda r: (3, "Fix") if r["budget_regime"] == "fixed_budget_within_slide" else ((2, "Inc") if r["budget_regime"] == "increasing_area_or_units" else (1, "Obs"))),
        ("Held-Out\nTarget", lambda r: (3, "Ind") if r["reference_target_type"] == "independent_held_out_or_external" else ((2, "Mix") if r["reference_target_type"] == "mixed_self_and_independent" else (1, "Self"))),
        ("Error\nMetric", lambda r: (3, "Err") if r["error_metric_class"] == "scalar_abs_or_sq_error" else ((2, "LoA" if r["error_metric_class"] == "loa_sd_or_repeatability_only" else "Dist") if r["error_metric_class"] != "concordance_or_dispersion_only" else (1, "Conc"))),
        ("Mismatch\nControl*", lambda r: (2, "Sim") if r["patient_mismatch_control"] == "pairwise_similarity_only" else (1, "None")),
        ("Cohort\nBaseline†", lambda r: (3, "Yes") if r["population_mean_baseline"] == "yes" else (1, "No")),
        ("Paired-Sign\nMisuse", lambda r: (3, "Yes") if r["uses_paired_sign_or_winrate"] == "yes" else (1, "No")),
    ]

    n_cols_d = len(col_defs)
    mat_d = np.zeros((25, n_cols_d), dtype=int)
    codes_d = [[""] * n_cols_d for _ in range(25)]
    for i, row in ap_sorted.iterrows():
        for j, (_, fn) in enumerate(col_defs):
            lvl, code = fn(row)
            mat_d[i, j] = lvl
            codes_d[i][j] = code

    # Top summary bar chart showing % meeting primary criterion (level 3; plus level 2 stacked)
    pct_strong = [100.0 * np.mean(mat_d[:, j] == 3) for j in range(n_cols_d)]
    pct_partial = [100.0 * np.mean(mat_d[:, j] == 2) for j in range(n_cols_d)]
    x_cols = np.arange(n_cols_d)
    ax_d_top.bar(x_cols, pct_strong, width=0.68, color=C_NAVY, alpha=0.90, label="Meets primary criterion", zorder=3)
    ax_d_top.bar(x_cols, pct_partial, bottom=pct_strong, width=0.68, color=C_AMBER, alpha=0.80, label="Partial / intermediate", zorder=3)
    ax_d_top.bar(x_cols, [100.0 - s - p for s, p in zip(pct_strong, pct_partial)], bottom=[s + p for s, p in zip(pct_strong, pct_partial)], width=0.68, color="#E2E8F0", alpha=0.9, zorder=2)

    top_counts = [
        f"{int(np.sum(mat_d[:, 0]==3))}/25",
        f"{int(np.sum(mat_d[:, 1]==3))}/25‡",
        f"{int(np.sum(mat_d[:, 2]==3))}/25",
        f"{int(np.sum(mat_d[:, 3]==3))}/25",
        "0/25*",
        f"{int(np.sum(mat_d[:, 5]==3))}/25†",
        f"{int(np.sum(mat_d[:, 6]==3))}/25",
    ]
    for j, cnt_s in enumerate(top_counts):
        lbl_col = C_CRIMSON if j == 4 else (C_TEAL if j == 6 else C_NAVY)
        ax_d_top.text(j, 105.0, cnt_s, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=lbl_col)

    ax_d_top.set_ylim(0, 128)
    ax_d_top.set_yticks([0, 50, 100])
    ax_d_top.set_yticklabels(["0%", "50%", "100%"], fontsize=7.4)
    ax_d_top.grid(axis="y", color=C_GRID, ls="--", lw=0.5, alpha=0.5, zorder=0)
    plt.setp(ax_d_top.get_xticklabels(), visible=False)
    ax_d_top.tick_params(axis="x", length=0)
    lit_leg = [
        mpatches.Patch(facecolor="#004488", label="Meets criterion"),
        mpatches.Patch(facecolor="#FDE68A", edgecolor="#D97706", lw=0.5, label="Partial / intermediate"),
        mpatches.Patch(facecolor="#E2E8F0", edgecolor="#94A3B8", lw=0.5, label="Absent / self / none"),
    ]
    ax_d_top.legend(
        handles=lit_leg, loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=3,
        frameon=False, fontsize=7.1, handlelength=1.1, handletextpad=0.35, columnspacing=0.85
    )

    # Bottom 25 x 7 tile heatmap
    cmap_lit = ListedColormap(["#E2E8F0", "#FDE68A", "#004488"])  # levels 1, 2, 3
    ax_d_mat.imshow(mat_d, aspect="auto", cmap=cmap_lit, vmin=1, vmax=3, interpolation="nearest")

    # White gridlines separating all 25x7 tiles
    for yg in np.arange(-0.5, 25.5, 1.0):
        ax_d_mat.axhline(yg, color="white", lw=0.8, zorder=2)
    for xg in np.arange(-0.5, n_cols_d + 0.5, 1.0):
        ax_d_mat.axvline(xg, color="white", lw=1.0, zorder=2)

    # Compact citation labels on y-axis (cleanly readable at 7.1pt across ~4.2 in = 12pt/row!)
    def short_cit(c: str) -> str:
        c = c.replace(" et al.", "").replace(" (", " ").replace(")", "")
        return c

    y_cit_lbls = [short_cit(str(c)) for c in ap_sorted["citation"]]
    ax_d_mat.set_yticks(np.arange(25))
    ax_d_mat.set_yticklabels(y_cit_lbls, fontsize=7.1)
    ax_d_mat.tick_params(axis="y", length=0, pad=3)

    ax_d_mat.set_xticks(x_cols)
    ax_d_mat.set_xticklabels([name for name, _ in col_defs], fontsize=7.1, fontweight="semibold")
    ax_d_mat.tick_params(axis="x", length=0, pad=4)

    for sp in ax_d_mat.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#475569")
        sp.set_linewidth(0.8)

    # Compact inline tile legend placed cleanly across bottom margin
    fig.text(
        0.038, 0.008,
        "Panel D footnotes: ‡3/25 fixed within-slide budget (0/25 fixed cross-specimen); *0/25 full swap control (2/25 pairwise sim); "
        "†1/25 cohort prior (Nyman 2023; 0/25 continuous LOPO BLUP); 0/25 paired-sign win-rate misuse across all 25 studies.",
        fontsize=7.2, color=C_SLATE, ha="left", va="bottom"
    )
    fig.text(
        0.580, 0.498,
        "Purposive literature audit rubric (25 studies, 1993–2026)",
        fontsize=10.1, fontweight="bold", ha="left", va="bottom", color=C_TEXT
    )

    # Bold 14pt Panel Letters A, B, C, D
    fig.text(0.010, 0.975, "A", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.506, 0.975, "B", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.010, 0.520, "C", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.550, 0.520, "D", fontsize=14, fontweight="bold", va="top", ha="left")

    check_layout_overlaps(fig, "Figure5_TrackB_Partitions_and_LitAudit")

    for ext in ("pdf", "svg", "png"):
        out_p = POS_DIR / f"Figure5_TrackB_Partitions_and_LitAudit.{ext}"
        fig.savefig(out_p, dpi=300)
        assert out_p.exists() and out_p.stat().st_size > 5000, f"Output {out_p} missing or empty"
    plt.close(fig)
    print("[Saved] Figure5_TrackB_Partitions_and_LitAudit.{pdf,svg,png} (168 + 214 + 126 + 25 rows verified)")


def main() -> None:
    build_figure_2()
    build_figure_5()
    print("[ALL PASS] Track B Upgraded Figure 2 & New Figure 5 generated and layout-verified.")


if __name__ == "__main__":
    main()
