#!/usr/bin/env python3
"""
Reproducible publication-grade vector figure generator for Track B Empirical Figures 3 & 4:
  - Figure3_TrackB_5Cohort_BLUP_Atlas.{pdf,svg,png}:
      Complete 5-Cohort Out-of-Fold LOPO BLUP Atlas (4 data-dense panels):
        A: Exact calibration decomposition D_raw = D_BLUP + (C1 - C2) across 16 configs (Regimes I-IV)
        B: 6-arm normalized out-of-fold RMSE heatmap (M1_raw = 1.00) across the same 16 configs
        C: All 69 L2_RawMSE vc_blup configs in the 3-estimand decoupling plane (P2_BLUP vs D_BLUP, size=I2|1)
        D: All 69 configs scale-free vc_blup vs unconstrained ols_lopo M2 RMSE reduction vs cohort size n
  - Figure4_TrackB_Design_Scale_and_Spatial.{pdf,svg,png}:
      Sampling Geometry, Loss-Scale Divergence, Spatial Autocorrelation & Unbalanced Weighting (4 panels):
        A: All 144 fixed_ref_role_swaps.csv blocks (g_D vs g_C) + zoomed inset of 2 negative-sigma_P^2 reversals
        B: All 15 4-loss positive-density cohorts x 12 columns (D_raw, C1, D_BLUP x 4 losses = 180 cells)
        C: Spatial local (knn200/nearby) vs dispersed (b200/random/sys): all 54 configs in (kappa, W^2/S^2) + 8 paired gains
        D: All 14 same-site IMC strata (puch_discrepancy_audit.csv) exact between/within m_i-weighting decomposition + ICC shift

Strictly read-only on frozen CSVs under empirical/.
All outputs are written strictly inside positioning/.
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, FuncFormatter

# Paths (strictly read-only outside POS_DIR)
POS_DIR = Path(__file__).resolve().parent
SWARM_DIR = POS_DIR.parent
EMP_DIR = SWARM_DIR / "empirical"

# Shared Visual Design Standard (#64): Unified Okabe-Ito Colorblind-Safe Palette
C_NAVY = "#004488"       # Regime I / vc_blup / D_BLUP / between-patient P^2
C_BLUE = "#0072B2"       # Secondary blue / L2 Raw
C_SKY = "#56B4E9"        # Light accent
C_ORANGE = "#D55E00"     # Regime II / raw / C1-C2 absorption / L1 MAE / within-patient S^2
C_GOLD = "#E69F00"       # Highlight star / secondary warm
C_CRIMSON = "#CC3311"    # Regime III / cross-site / trap / negative D_BLUP / L1 MARE
C_MAGENTA = "#AA3377"    # Secondary crimson-magenta
C_TEAL = "#009E73"       # Regime IV / M0_LOPO / spatial local / L2 Rel
C_SLATE = "#555555"      # Neutral / reference lines
C_SLATE_DARK = "#1E293B"
C_GRID = "#CBD5E1"

# Global Matplotlib styling (shared visual standard #64)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def check_layout_overlaps(fig, name: str, margin_px: float = -0.5) -> None:
    """
    Programmatic visual QA via Agg renderer:
      1. Every visible text artist stays strictly inside the figure canvas.
      2. Zero bounding-box collisions among text artists across the entire figure.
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
            if leg.get_title() is not None and leg.get_title().get_text().strip():
                artists.append(leg.get_title())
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
                    clippings.append(f"  CLIP fig.text '{art.get_text().strip()}'")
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
                        f"({inter:.1f} px^2, {100*inter/min_area:.1f}%)"
                    )

    if clippings or overlaps:
        msg = f"[{name}] QA issues: {len(clippings)} clipping(s), {len(overlaps)} overlap(s):\n"
        msg += "\n".join(clippings[:15] + overlaps[:30])
        raise AssertionError(msg)
    print(f"[QA PASS] {name}: {len(text_boxes)} visible text boxes checked — 0 overlaps, 0 canvas clippings.")


def load_l2_summary(blup: pd.DataFrame) -> pd.DataFrame:
    """Build verified 69-row L2_RawMSE vc_blup summary table joined with ols_lopo M2 RMSE."""
    l2_vc = blup.query('model_type == "vc_blup" and loss_type == "L2_RawMSE"')
    l2_ols = blup.query('model_type == "ols_lopo" and loss_type == "L2_RawMSE" and contrast == "D_BLUP"').set_index(
        "cohort_id"
    )
    piv = l2_vc.pivot(index="cohort_id", columns="contrast", values="est")
    meta = l2_vc.drop_duplicates("cohort_id").set_index("cohort_id")[
        [
            "dataset",
            "design_type",
            "lesion_stratum",
            "site_scope",
            "readout",
            "sampler",
            "budget",
            "n_patients",
            "ICC_eq",
            "M0_LOPO",
            "M1_raw_full",
            "M1_blup_full",
            "M2_raw_split",
            "M2_blup_split",
            "M2_wrong_s2_blup",
            "M0_rmse",
            "M1_raw_rmse",
            "M1_blup_rmse",
            "M2_raw_rmse",
            "M2_blup_rmse",
            "M2_ws2_blup_rmse",
        ]
    ]
    m = meta.join(piv)
    assert len(m) == 69, f"Expected 69 L2_RawMSE cohorts, got {len(m)}"

    # Exact algebraic identity verification: D_BLUP = D_raw - C1 + C2
    resid = np.abs(m["D_BLUP"] - (m["raw_split_gain"] - m["cal_gain_1"] + m["cal_gain_2"]))
    scale = np.maximum(1.0, np.abs(m["M1_raw_full"]))
    assert float((resid / scale).max()) < 1e-13, "Algebraic identity violation!"

    # Standardized % of M1_raw MSE
    m["D_raw_pct"] = 100.0 * m["raw_split_gain"] / m["M1_raw_full"]
    m["D_blup_pct"] = 100.0 * m["D_BLUP"] / m["M1_raw_full"]
    m["C1_C2_pct"] = 100.0 * (m["cal_gain_1"] - m["cal_gain_2"]) / m["M1_raw_full"]
    m["P2_blup_pct"] = 100.0 * m["price_wrong_s2_blup"] / m["M1_raw_full"]
    m["I21_pct"] = 100.0 * m["I_2_given_1"] / m["M1_raw_full"]
    m["abs_pct"] = np.where(m["raw_split_gain"] > 0, 100.0 * (1.0 - m["D_BLUP"] / m["raw_split_gain"]), np.nan)
    m["M0_wins"] = m["M0_LOPO"] < np.minimum(m["M1_blup_full"], m["M2_blup_split"])

    # CI exclusion flags for D_BLUP
    d_ci = l2_vc.query('contrast == "D_BLUP"').set_index("cohort_id")
    m["all4_pos"] = (
        (d_ci["jack_refit_ci_lo"] > 0)
        & (d_ci["paired_t_ci_lo"] > 0)
        & (d_ci["boot_pct_ci_lo"] > 0)
        & (d_ci["boot_bca_ci_lo"] > 0)
    )

    # Table-3-aligned 4-regime classification across all 69 configs
    cross = m["design_type"] == "cross_site_compartment"
    is_zurich = m.index.str.startswith("Zurich")
    m["regime_id"] = np.where(
        m["M0_wins"],
        "IV",
        np.where(cross & ~is_zurich, "III", np.where(m["all4_pos"], "I", "II")),
    )

    # Scale-free vc_blup vs ols_lopo relative M2 RMSE & MSE reduction
    m["ols_M2_rmse"] = l2_ols.loc[m.index, "M2_blup_rmse"].to_numpy(float)
    m["ols_M2_mse"] = l2_ols.loc[m.index, "M2_blup_split"].to_numpy(float)
    m["rel_rmse_red_pct"] = 100.0 * (m["ols_M2_rmse"] - m["M2_blup_rmse"]) / m["ols_M2_rmse"]
    m["rel_mse_red_pct"] = 100.0 * (m["ols_M2_mse"] - m["M2_blup_split"]) / m["ols_M2_mse"]
    return m


def build_figure_3() -> dict:
    """Generate Figure3_TrackB_5Cohort_BLUP_Atlas.{pdf,svg,png}."""
    blup = pd.read_csv(EMP_DIR / "lopo_blup_results.csv")
    m = load_l2_summary(blup)

    # Curated 16 representative configurations spanning all 5 cohorts, tumour & immune, Regimes I-IV
    rows_16 = [
        ("CPTAC3_5mm2_random", "CPTAC 5 mm² rand (n=8)", "I"),
        ("CPTAC3_2mm2_random", "CPTAC 2 mm² rand (n=10)", "I"),
        ("PUCH_tumor_same10_tumour_b200", "PUCH tum. same (n=10)", "I"),
        ("PUCH_invasive_same16_tumour_b200", "PUCH inv. Tum (n=16)", "I"),
        ("NeoTRIP_n112_same_tumour_b200", "NeoTRIP Tum (n=112)", "I"),
        ("NeoTRIP_n112_same_immune_b200", "NeoTRIP Imm (n=112)", "I"),
        ("FDZS_TC_same24_tumour_b200", "FDZS TC Tum (n=24)", "II"),
        ("Zurich_cross51_tumour_b200", "Zürich cross Tum (n=51)", "II"),
        ("Zurich_cross51_immune_b200", "Zürich cross Imm (n=51)", "II"),
        ("FDZS_IM_same33_tumour_b200", "FDZS IM Tum (n=33)", "II"),
        ("FDZS_grid_all24_both", "FDZS grid all24 (n=24)", "II"),
        ("PUCH_cross16_tumour_b200", "PUCH cross Tum (n=16)", "III"),
        ("PUCH_cross16_immune_b200", "PUCH cross Imm (n=16)", "III"),
        ("FDZS_cross33_tumour_b200", "FDZS cross Tum (n=33)", "III"),
        ("FDZS_grid_single12_TC", "FDZS grid TC sgl (n=12)", "IV"),
        ("FDZS_IM_same_single18_tumour_b200", "FDZS IM sgl Tum (n=18)", "IV"),
    ]
    cids_16 = [r[0] for r in rows_16]
    labels_16 = [r[1] for r in rows_16]
    regimes_16 = [r[2] for r in rows_16]
    sub16 = m.loc[cids_16].copy()

    regime_colors = {"I": C_NAVY, "II": C_ORANGE, "III": C_CRIMSON, "IV": C_TEAL}
    regime_breaks = [5.5, 10.5, 13.5]  # between I/II, II/III, III/IV

    fig = plt.figure(figsize=(15.4, 11.4), facecolor="white")
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.12, 1.02],
        height_ratios=[1.16, 1.0],
        left=0.145,
        right=0.985,
        top=0.918,
        bottom=0.068,
        wspace=0.25,
        hspace=0.34,
    )

    # =========================================================================
    # PANEL A: Exact Calibration Decomposition D_raw = D_BLUP + (C1 - C2)
    # Broken linear x-axis: left [-116, -38] // right [-18, +42]
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[0, 0], width_ratios=[0.22, 0.78], wspace=0.045
    )
    ax_al = fig.add_subplot(gs_a[0])
    ax_ar = fig.add_subplot(gs_a[1], sharey=ax_al)

    y_pos = np.arange(len(rows_16))
    bar_h = 0.64
    reg2_highlight = {"Zurich_cross51_tumour_b200", "FDZS_IM_same33_tumour_b200", "FDZS_grid_all24_both"}

    for idx, (cid, lbl, reg) in enumerate(rows_16):
        row = sub16.loc[cid]
        d_raw = float(row["D_raw_pct"])
        d_blup = float(row["D_blup_pct"])
        c_diff = float(row["C1_C2_pct"])
        is_hl = cid in reg2_highlight

        for ax in (ax_al, ax_ar):
            if is_hl:
                ax.axhspan(idx - 0.44, idx + 0.44, color="#FEF3C7", alpha=0.58, zorder=0)
            if reg in ("I", "II"):
                # Both D_BLUP > 0 and C1-C2 > 0 -> exact additive stacking to D_raw
                ax.barh(idx, d_blup, height=bar_h, left=0.0, color=C_NAVY, edgecolor="white", lw=0.4, zorder=3)
                ax.barh(
                    idx, c_diff, height=bar_h, left=d_blup, color=C_ORANGE, alpha=0.86, edgecolor="white", lw=0.4, zorder=3
                )
            elif reg == "III":
                # Both D_BLUP < 0 and C1-C2 < 0 -> stack left from 0 to D_raw
                ax.barh(idx, d_blup, height=bar_h, left=0.0, color=C_CRIMSON, edgecolor="white", lw=0.4, zorder=3)
                ax.barh(
                    idx,
                    c_diff,
                    height=bar_h,
                    left=d_blup,
                    color="#FDBA74",
                    edgecolor=C_ORANGE,
                    hatch="///",
                    lw=0.65,
                    zorder=3,
                )
            else:
                # Regime IV: negative D_BLUP in crimson (matching legend D_BLUP < 0); teal kept on left gutter & label
                ax.barh(idx, d_blup, height=bar_h, left=0.0, color=C_CRIMSON, edgecolor="white", lw=0.4, zorder=3)
                ax.barh(
                    idx, c_diff, height=bar_h, left=0.0, color=C_ORANGE, alpha=0.86, edgecolor="white", lw=0.4, zorder=3
                )

            # Exact total D_raw diamond marker
            ax.scatter(
                d_raw,
                idx,
                s=34,
                marker="D",
                facecolor="white",
                edgecolor=C_SLATE_DARK,
                lw=1.15,
                zorder=5,
            )

        # Right-hand annotation column in ax_ar (x >= 26.2, strictly outside all bars <= 24.8)
        if reg in ("I", "II"):
            abs_p = float(row["abs_pct"])
            txt = f"{d_blup:+4.1f}%  (absorbed {abs_p:4.1f}%)"
            col_t = C_NAVY if reg == "I" else ("#92400E" if is_hl else "#B45309")
        elif reg == "III":
            txt = f"{d_blup:+4.1f}%  (raw {d_raw:+.0f}%)"
            col_t = C_CRIMSON
        else:
            d_str = f"{d_blup:+.2f}%" if abs(d_blup) < 0.095 else f"{d_blup:+4.1f}%"
            txt = f"{d_str}  (M0 wins)"
            col_t = C_TEAL
        ax_ar.text(26.0, idx, txt, va="center", ha="left", fontsize=7.25, color=col_t, fontweight="bold")

    # Styling broken axis pair
    ax_al.set_xlim(-114, -36)
    ax_ar.set_xlim(-18, 55.0)
    ax_al.set_xticks([-100, -60])
    ax_ar.set_xticks([-10, 0, 10, 20])
    ax_al.set_ylim(len(rows_16) - 0.55, -0.55)

    ax_al.set_yticks(y_pos)
    ax_al.set_yticklabels(labels_16, fontsize=8.0)
    for tick_lbl, (cid, _, reg) in zip(ax_al.get_yticklabels(), rows_16):
        tick_lbl.set_color("#92400E" if cid in reg2_highlight else C_SLATE_DARK)
        if cid in reg2_highlight:
            tick_lbl.set_fontweight("bold")
    plt.setp(ax_ar.get_yticklabels(), visible=False)
    ax_ar.tick_params(axis="y", length=0)
    ax_ar.spines["left"].set_visible(False)

    # Colored left regime bar indicators inside ax_al left margin
    for reg, y0, y1 in [("I", -0.45, 5.45), ("II", 5.55, 10.45), ("III", 10.55, 13.45), ("IV", 13.55, 15.45)]:
        ax_al.plot([-113.5, -113.5], [y0, y1], color=regime_colors[reg], lw=3.6, solid_capstyle="butt", zorder=6)

    for ax in (ax_al, ax_ar):
        ax.grid(axis="x", color=C_GRID, ls="--", lw=0.65, alpha=0.55, zorder=0)
        for yb in regime_breaks:
            ax.axhline(yb, color="#94A3B8", ls="--", lw=0.8, zorder=2)
    ax_ar.axvline(0.0, color=C_SLATE_DARK, lw=0.95, zorder=4)

    # Crisp diagonal break marks on bottom spine between ax_al and ax_ar
    d_brk = 0.014
    ax_al.plot((1 - d_brk * 3.0, 1 + d_brk * 3.0), (-d_brk, +d_brk), transform=ax_al.transAxes, color="#475569", lw=1.0, clip_on=False)
    ax_ar.plot((-d_brk, +d_brk), (-d_brk, +d_brk), transform=ax_ar.transAxes, color="#475569", lw=1.0, clip_on=False)

    # Balanced 2x3 legend cleanly placed above Panel A
    leg_a = [
        mpatches.Patch(facecolor=C_NAVY, label=r"$\widehat{D}_{\mathrm{BLUP}} > 0$"),
        mpatches.Patch(facecolor=C_ORANGE, alpha=0.86, label=r"Shrinkage $\widehat{C}_1-\widehat{C}_2 > 0$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=C_SLATE_DARK, markersize=5.0, markeredgewidth=1.1, label=r"Total $\widehat{D}_{\mathrm{raw}}$"),
        mpatches.Patch(facecolor=C_CRIMSON, label=r"$\widehat{D}_{\mathrm{BLUP}} < 0$"),
        mpatches.Patch(facecolor="#FDBA74", edgecolor=C_ORANGE, hatch="///", label=r"Shift removal $\widehat{C}_1-\widehat{C}_2 < 0$"),
        mpatches.Patch(facecolor="#FEF3C7", edgecolor="#D97706", lw=0.6, label="Reg. II 90.0–97.2% highlight"),
    ]
    ax_ar.legend(
        handles=leg_a,
        loc="lower center",
        bbox_to_anchor=(0.35, 1.006),
        ncol=3,
        frameon=False,
        fontsize=7.2,
        handlelength=1.15,
        columnspacing=0.85,
        handletextpad=0.40,
        labelspacing=0.22,
    )
    ax_al.set_title(
        r"Exact calibration decomposition: $\widehat{D}_{\mathrm{raw}} = \widehat{D}_{\mathrm{BLUP}} + (\widehat{C}_1 - \widehat{C}_2)$",
        loc="left",
        pad=38,
        fontsize=10.0,
    )
    # Shared x-label positioned cleanly beneath Panel A
    pos_al = ax_al.get_position()
    pos_ar = ax_ar.get_position()
    fig.text(
        0.5 * (pos_al.x0 + pos_ar.x1),
        pos_al.y0 - 0.043,
        "MSE reduction vs uncalibrated single-specimen baseline (% of M1_raw MSE)",
        ha="center",
        va="top",
        fontsize=9.0,
    )

    # =========================================================================
    # PANEL B: 6-Arm Normalized Out-of-Fold RMSE Heatmap (M1_raw = 1.00)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    arm_cols = ["M0_rmse", "M1_raw_rmse", "M1_blup_rmse", "M2_raw_rmse", "M2_blup_rmse", "M2_ws2_blup_rmse"]
    arm_labels = ["M0\nLOPO", "M1\nraw", "M1\nBLUP", "M2\nraw", "M2\nBLUP", "M2 wrong\nS2 BLUP"]

    mat_b = np.zeros((len(rows_16), len(arm_cols)))
    for i, cid in enumerate(cids_16):
        ref_r = float(sub16.loc[cid, "M1_raw_rmse"])
        for j, ac in enumerate(arm_cols):
            mat_b[i, j] = float(sub16.loc[cid, ac]) / ref_r

    # Custom Okabe-Ito-harmonized diverging colormap centered at 1.00 (Teal/Navy < 1, White = 1, Orange/Crimson > 1)
    cmap_b = mcolors.LinearSegmentedColormap.from_list(
        "okabe_div",
        ["#004488", "#2B8CBE", "#A6CEE3", "#FFFFFF", "#FDBF6F", "#D55E00", "#991B1B"],
    )
    norm_b = mcolors.TwoSlopeNorm(vmin=0.55, vcenter=1.00, vmax=1.55)
    im_b = ax_b.imshow(mat_b, cmap=cmap_b, norm=norm_b, aspect="auto", interpolation="nearest")

    # Annotate every cell & outline winning lowest-RMSE arm per row
    for i in range(len(rows_16)):
        win_j = int(np.argmin(mat_b[i]))
        for j in range(len(arm_cols)):
            v = mat_b[i, j]
            dark_bg = (v < 0.72) or (v > 1.36)
            txt_col = "white" if dark_bg else "#0F172A"
            cell_txt = f"{v:.2f}*" if j == win_j else f"{v:.2f}"
            ax_b.text(
                j,
                i,
                cell_txt,
                ha="center",
                va="center",
                fontsize=7.6,
                fontweight="bold" if j == win_j else "normal",
                color=txt_col,
            )
            if j == win_j:
                rect = mpatches.Rectangle(
                    (j - 0.48, i - 0.47),
                    0.96,
                    0.94,
                    fill=False,
                    edgecolor="#0F172A" if not dark_bg else "#FEF08A",
                    lw=1.7,
                    zorder=5,
                )
                ax_b.add_patch(rect)

    for yb in regime_breaks:
        ax_b.axhline(yb, color="#0F172A", lw=1.2, zorder=6)

    # Regime right-side labels outside heatmap
    for reg, ym, rtxt in [
        ("I", 2.5, "Reg. I"),
        ("II", 8.0, "Reg. II"),
        ("III", 12.0, "Reg. III"),
        ("IV", 14.5, "Reg. IV"),
    ]:
        ax_b.text(
            5.64,
            ym,
            rtxt,
            ha="left",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=regime_colors[reg],
            rotation=90,
        )

    ax_b.set_xticks(np.arange(len(arm_cols)))
    ax_b.set_xticklabels(arm_labels, fontsize=8.0)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"#{k+1}" for k in range(len(rows_16))], fontsize=7.6, color=C_SLATE)
    ax_b.set_xlim(-0.5, 5.5)
    ax_b.set_ylim(len(rows_16) - 0.5, -0.5)
    for sp in ("top", "right", "left", "bottom"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_color("#94A3B8")
        ax_b.spines[sp].set_linewidth(0.75)
    ax_b.set_title("Six-arm normalized OOF RMSE profile (M1_raw = 1.00; * = row best)", loc="left", pad=12, fontsize=10.0)

    # Clean horizontal colorbar below Panel B
    pos_b = ax_b.get_position()
    cax_b = fig.add_axes([pos_b.x0 + 0.04, pos_b.y0 - 0.052, pos_b.width - 0.08, 0.012])
    cb_b = fig.colorbar(im_b, cax=cax_b, orientation="horizontal", extend="both")
    cb_b.set_ticks([0.60, 0.80, 1.00, 1.25, 1.50])
    cb_b.ax.tick_params(labelsize=7.5)
    cb_b.set_label("Relative RMSE (M1_raw = 1.00; * = lowest unrounded RMSE; gold border = winner on dark cell)", fontsize=7.5, labelpad=2)

    # =========================================================================
    # PANEL C: All 69 L2_RawMSE Configs — 3-Estimand Decoupling Scatter
    # x = P2_BLUP (% M1_raw MSE), y = D_BLUP (% M1_raw MSE), size = I2|1
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    ax_c.set_xscale("symlog", linthresh=10.0, linscale=1.25)

    # Shade lower-right trap quadrant: P2_BLUP > 0 and D_BLUP <= 0
    ax_c.fill_between([0.0, 225.0], -8.5, 0.0, color="#FEE2E2", alpha=0.58, zorder=0)
    ax_c.axhline(0.0, color=C_SLATE_DARK, lw=0.95, zorder=1)
    ax_c.axvline(0.0, color=C_SLATE_DARK, lw=0.95, zorder=1)

    # Identity reference y = x (P2_BLUP == D_BLUP) in positive quadrant
    xs_id = np.concatenate([np.linspace(0.0, 10.0, 40), np.geomspace(10.0, 35.0, 40)])
    ax_c.plot(xs_id, xs_id, color=C_SLATE, ls=":", lw=1.1, zorder=1)
    ax_c.text(14.0, 15.2, r"$\widehat{D}_{\mathrm{BLUP}} = \widehat{P}_{2,\mathrm{BLUP}}$", ha="right", va="bottom", fontsize=7.4, color=C_SLATE, rotation=54)

    reg_meta = [
        ("I", "Regime I: Same-site 4-CI > 0 (12)", C_NAVY, "o"),
        ("II", "Regime II: Calib.-dom. / cross-0 (37)", C_ORANGE, "s"),
        ("III", "Regime III: Cross-site shift (16)", C_CRIMSON, "D"),
        ("IV", "Regime IV: M0 lowest (4)", C_TEAL, "^"),
    ]
    for reg, rlbl, col, mkr in reg_meta:
        sub_r = m[m["regime_id"] == reg]
        sizes = 28.0 + 4.8 * np.clip(sub_r["I21_pct"].to_numpy(float), 0.0, 32.0)
        ax_c.scatter(
            sub_r["P2_blup_pct"],
            sub_r["D_blup_pct"],
            s=sizes,
            c=col,
            marker=mkr,
            alpha=0.86,
            edgecolors="white",
            linewidths=0.6,
            label=rlbl,
            zorder=4 if reg in ("III", "IV") else 3,
        )

    trap_n = int(((m["P2_blup_pct"] > 0) & (m["D_blup_pct"] <= 0)).sum())
    assert trap_n == 12, f"Expected 12 trap configs, got {trap_n}"

    # Dashed origin zoom rectangle on main axis ([-2.3, +7.5] x [-3.0, +2.7])
    zoom_rect = mpatches.Rectangle((-2.3, -3.0), 9.8, 5.7, fill=False, edgecolor="#475569", ls="--", lw=0.9, zorder=5)
    ax_c.add_patch(zoom_rect)

    # Compact zoomed origin inset in completely empty upper-left whitespace (0/69 data points!)
    ins_c = ax_c.inset_axes([0.072, 0.368, 0.420, 0.340])
    ins_c.set_facecolor("white")
    ins_c.fill_between([0.0, 7.6], -3.1, 0.0, color="#FEE2E2", alpha=0.62, zorder=0)
    ins_c.axhline(0.0, color=C_SLATE_DARK, lw=0.8, zorder=1)
    ins_c.axvline(0.0, color=C_SLATE_DARK, lw=0.8, zorder=1)
    in_box = m[(m["P2_blup_pct"].between(-2.3, 7.5)) & (m["D_blup_pct"].between(-3.0, 2.7))]
    for reg, _, col, mkr in reg_meta:
        sr_i = in_box[in_box["regime_id"] == reg]
        if len(sr_i):
            sz_i = 24.0 + 4.2 * np.clip(sr_i["I21_pct"].to_numpy(float), 0.0, 32.0)
            ins_c.scatter(
                sr_i["P2_blup_pct"],
                sr_i["D_blup_pct"],
                s=sz_i,
                c=col,
                marker=mkr,
                alpha=0.88,
                edgecolors="white",
                linewidths=0.45,
                zorder=4 if reg in ("III", "IV") else 3,
            )
    # Clean inside-inset callouts (opaque white bbox on zero-line-crossing labels; well-separated PUCH labels)
    ins_ann = [
        ("PUCH_cross16_immune_b200", "PUCH cross Imm\n(+5.9, -0.1)", (7.28, -2.28), "right", C_CRIMSON, False),
        ("PUCH_cross16_tumour_b200", "PUCH cross Tum\n(+2.7, -2.2)", (2.25, -0.92), "center", C_CRIMSON, False),
        ("FDZS_cross33_tumour_b200", "FDZS cross33", (-2.12, -2.52), "left", C_CRIMSON, False),
        ("FDZS_grid_single12_TC", "FDZS grid TC (M0)", (-2.12, 1.95), "left", C_TEAL, True),
    ]
    for cid, txt, xy_t, ha_t, col_t, use_bg in ins_ann:
        px = float(m.loc[cid, "P2_blup_pct"])
        py = float(m.loc[cid, "D_blup_pct"])
        kw_bg = dict(bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.94)) if use_bg else {}
        ins_c.annotate(
            txt,
            xy=(px, py),
            xytext=xy_t,
            ha=ha_t,
            va="center",
            fontsize=6.5,
            color=col_t,
            fontweight="bold",
            linespacing=1.02,
            arrowprops=dict(arrowstyle="-|>,head_length=0.26,head_width=0.16", color=col_t, lw=0.75, shrinkA=1, shrinkB=2.8),
            zorder=6,
            **kw_bg,
        )
    ins_c.set_xlim(-2.3, 7.5)
    ins_c.set_ylim(-3.0, 2.7)
    ins_c.set_xticks([-2, 0, 2, 4, 6])
    ins_c.set_yticks([-2, 0, 2])
    ins_c.tick_params(labelsize=6.6, pad=1.5)
    ins_c.set_title(
        f"Origin & trap zoom (linear; {len(in_box)} configs)",
        fontsize=6.9,
        fontweight="bold",
        pad=3.0,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.95),
    )
    for sp in ("top", "right", "left", "bottom"):
        ins_c.spines[sp].set_visible(True)
        ins_c.spines[sp].set_color("#64748B")
        ins_c.spines[sp].set_linewidth(0.75)

    # Subtle connector arrow from dashed origin box up to inset
    ax_c.annotate(
        "",
        xy=(-2.0, 6.8),
        xytext=(-2.0, 2.8),
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.18", color="#475569", ls=":", lw=0.95),
        zorder=5,
    )

    # Clean outer-plane landmark callouts (zero crowding around origin!)
    ann_c = [
        ("CPTAC3_5mm2_random", "CPTAC 5/2 mm²\nP2=134–146%\n(6.5× D)", (210.0, 29.5), "right", C_NAVY),
        ("NeoTRIP_n112_same_tumour_b200", "NeoTRIP b200\n(P2 = 3.0× D)", (56.0, 3.2), "left", C_NAVY),
    ]
    for cid, txt, xy_t, ha_t, col_t in ann_c:
        px = float(m.loc[cid, "P2_blup_pct"])
        py = float(m.loc[cid, "D_blup_pct"])
        ax_c.annotate(
            txt,
            xy=(px, py),
            xytext=xy_t,
            ha=ha_t,
            va="center",
            fontsize=7.3,
            color=col_t,
            fontweight="bold",
            linespacing=1.1,
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=col_t, lw=0.85, shrinkA=1, shrinkB=4),
            zorder=6,
        )

    ax_c.text(
        212.0,
        -7.2,
        f"TRAP QUADRANT ({trap_n}/69 configs)\n" + r"$\widehat{P}_{2,\mathrm{BLUP}} > 0$ yet $\widehat{D}_{\mathrm{BLUP}} \leq 0$",
        ha="right",
        va="bottom",
        fontsize=7.4,
        fontweight="bold",
        color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=C_CRIMSON, alpha=0.92, lw=0.8),
        zorder=6,
    )

    ax_c.set_xlim(-5.2, 222.0)
    ax_c.set_ylim(-8.0, 32.5)
    ax_c.xaxis.set_major_locator(FixedLocator([-5, 0, 5, 10, 25, 50, 100, 150]))
    ax_c.xaxis.set_major_formatter(FixedFormatter(["-5", "0", "5", "10", "25", "50", "100", "150"]))
    ax_c.set_xlabel(r"Calibrated mismatch penalty $\widehat{P}_{2,\mathrm{BLUP}}$ (% of M1_raw MSE; symlog > 10)")
    ax_c.set_ylabel(r"Calibrated net split gain $\widehat{D}_{\mathrm{BLUP}}$ (% of M1_raw MSE)")
    ax_c.grid(True, color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)
    ax_c.set_title("All 69 configurations: 3-estimand decoupling (marker size ∝ I₂|₁)", loc="left", pad=8, fontsize=10.0)

    leg_c = ax_c.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=7.0,
        borderpad=0.32,
        labelspacing=0.25,
        markerscale=0.82,
    )
    leg_c.set_zorder(7)
    ax_c.add_artist(leg_c)

    # Compact marker-size legend for I_{2|1} cleanly in empty upper-center pocket
    size_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=np.sqrt(28.0 + 4.8 * val), label=f"{val}%")
        for val in (0, 10, 25)
    ]
    leg_sz = ax_c.legend(
        handles=size_handles,
        title=r"Size: $\widehat{\mathcal{I}}_{2|1}$",
        title_fontsize=7.0,
        loc="upper center",
        bbox_to_anchor=(0.615, 0.995),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=6.9,
        borderpad=0.30,
        labelspacing=0.35,
        handletextpad=0.4,
    )
    leg_sz.set_zorder(7)

    # =========================================================================
    # PANEL D: All 69 Configurations — Scale-Free vc_blup vs ols_lopo Win Atlas
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    ax_d.set_xscale("log")
    ax_d.set_yscale("symlog", linthresh=0.25, linscale=1.30)

    # Shade small-n zone n <= 18 and tiny negative-loss band [-0.02%, 0%)
    ax_d.axvspan(7.1, 19.5, color="#EFF6FF", alpha=0.72, zorder=0)
    ax_d.axhspan(-0.02, 0.0, color="#FEE2E2", alpha=0.85, zorder=0)
    ax_d.axhline(0.0, color=C_SLATE_DARK, lw=0.95, zorder=1)

    # Smooth 1/(n-4) theoretical small-n excess-risk shape envelope
    n_grid = np.geomspace(7.6, 118.0, 140)
    ref_curve = 6.2 / (n_grid - 4.0)
    ax_d.plot(n_grid, ref_curve, color=C_SLATE, ls="--", lw=1.35, alpha=0.85, zorder=2)
    ax_d.text(
        48.0,
        0.24,
        r"Decay shape $\propto 1/(n - 4)$" + "\n(Section 4 OLS excess risk)",
        ha="left",
        va="center",
        fontsize=7.4,
        color=C_SLATE,
        fontweight="bold",
        linespacing=1.12,
    )

    # Deterministic small x-jitter within identical n values so all 69 markers are individually distinct
    rng = np.random.default_rng(20261216)
    n_vals = m["n_patients"].to_numpy(float)
    x_jit = n_vals * np.exp(rng.uniform(-0.045, 0.045, size=len(m)))
    m_jit = pd.Series(x_jit, index=m.index)

    for reg, rlbl, col, mkr in reg_meta:
        sub_r = m[m["regime_id"] == reg]
        ax_d.scatter(
            m_jit.loc[sub_r.index],
            sub_r["rel_rmse_red_pct"],
            s=36,
            c=col,
            marker=mkr,
            alpha=0.86,
            edgecolors="white",
            linewidths=0.55,
            zorder=4 if reg in ("IV", "I") else 3,
        )

    wins_all = int((m["rel_rmse_red_pct"] > 0).sum())
    wins_small = int((m.loc[m["n_patients"] <= 18, "rel_rmse_red_pct"] > 0).sum())
    tot_small = int((m["n_patients"] <= 18).sum())
    assert wins_all == 65 and wins_small == 42 and tot_small == 44

    # Callouts for top small-n winners (strictly disjoint vertical bands -> zero crossing arrows/markers)
    ann_d = [
        ("FDZS_IM_same_single18_tumour_b200", "FDZS IM sgl Tum (n=18)\n+7.39% RMSE (+14.24% MSE)", (7.35, 11.4), "left", C_TEAL, 6.5),
        ("PUCH_tumor_same10_immune_b200", "PUCH tum Imm (n=10): +2.45%", (17.5, 3.85), "left", C_ORANGE, 4.0),
        ("FDZS_TC_same_single12_tumour_b200", "FDZS TC sgl (n=12): +1.79%", (23.0, 2.08), "left", C_ORANGE, 4.0),
        ("FDZS_grid_single12_TC", "FDZS grid TC sgl (n=12): +1.05% (PSD clamp)", (24.0, 1.24), "left", C_TEAL, 4.0),
        ("CPTAC3_5mm2_nearby", "CPTAC 5 mm² nearby (n=8): +0.96%", (24.0, 0.62), "left", C_ORANGE, 4.0),
    ]
    for cid, txt, xy_t, ha_t, col_t, sb in ann_d:
        px = float(m_jit.loc[cid])
        py = float(m.loc[cid, "rel_rmse_red_pct"])
        ax_d.annotate(
            txt,
            xy=(px, py),
            xytext=xy_t,
            ha=ha_t,
            va="center",
            fontsize=7.3,
            color=col_t,
            fontweight="bold",
            linespacing=1.1,
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=col_t, lw=0.85, shrinkA=1, shrinkB=sb),
            zorder=6,
        )

    ax_d.text(
        0.98,
        0.96,
        f"vc_blup wins {wins_all}/69 overall\n{wins_small}/{tot_small} at n ≤ 18 (4 losses ≥ -0.013%)",
        transform=ax_d.transAxes,
        ha="right",
        va="top",
        fontsize=7.5,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_NAVY, alpha=0.93, lw=0.85),
        zorder=7,
    )
    ax_d.text(
        11.8,
        -0.072,
        "Small-n zone (n ≤ 18)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=C_BLUE,
    )
    ax_d.text(
        52.0,
        -0.072,
        "Pink band: 4 tiny losses ∈ [-0.013%, -0.001%]",
        ha="center",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        color=C_CRIMSON,
    )

    ax_d.set_xlim(7.1, 130.0)
    ax_d.set_ylim(-0.105, 15.2)
    ax_d.xaxis.set_major_locator(FixedLocator([8, 10, 12, 16, 24, 33, 50, 112]))
    ax_d.xaxis.set_major_formatter(FixedFormatter(["8", "10", "12", "16", "24", "33", "50", "112"]))
    ax_d.xaxis.set_minor_locator(FixedLocator([]))
    ax_d.yaxis.set_major_locator(FixedLocator([-0.10, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 7.5]))
    ax_d.yaxis.set_major_formatter(FixedFormatter(["-0.1%", "0%", "+0.25%", "+0.5%", "+1%", "+2%", "+4%", "+7.5%"]))
    ax_d.set_xlabel("Cohort sample size n (patients, log scale)")
    ax_d.set_ylabel("Scale-free M2_blup RMSE reduction (%):\nvc_blup over ols_lopo (symlog > 0.25%)")
    ax_d.grid(True, color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)
    ax_d.set_title("All 69 configurations: vc_blup vs unconstrained ols_lopo win atlas", loc="left", pad=8, fontsize=10.0)

    # Bold 14pt Panel Letters A-D
    fig.text(0.012, 0.968, "A", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.545, 0.968, "B", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.012, 0.452, "C", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.545, 0.452, "D", fontsize=14, fontweight="bold", va="top", ha="left")

    check_layout_overlaps(fig, "Figure3_TrackB_5Cohort_BLUP_Atlas")

    for ext in ("pdf", "svg", "png"):
        out_p = POS_DIR / f"Figure3_TrackB_5Cohort_BLUP_Atlas.{ext}"
        fig.savefig(out_p, dpi=300)
        assert out_p.exists() and out_p.stat().st_size > 10000, f"Output {out_p} missing or empty"
    plt.close(fig)
    print("[Saved] Figure3_TrackB_5Cohort_BLUP_Atlas.{pdf,svg,png}")
    return {"n_configs_panel_ab": len(rows_16), "n_configs_panel_cd": len(m), "trap_n": trap_n, "wins_all": wins_all, "wins_small": wins_small}


def build_figure_4() -> dict:
    """Generate Figure4_TrackB_Design_Scale_and_Spatial.{pdf,svg,png}."""
    fr = pd.read_csv(EMP_DIR / "fixed_ref_role_swaps.csv")
    blup = pd.read_csv(EMP_DIR / "lopo_blup_results.csv")
    cs = pd.read_csv(EMP_DIR / "cohort_summary.csv")
    puch = pd.read_csv(EMP_DIR / "puch_discrepancy_audit.csv")
    m = load_l2_summary(blup)

    assert len(fr) == 144, f"Expected 144 fixed_ref rows, got {len(fr)}"
    assert len(puch) == 14, f"Expected 14 puch_discrepancy_audit rows, got {len(puch)}"

    fig = plt.figure(figsize=(15.4, 11.4), facecolor="white")
    outer = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        width_ratios=[1.0, 1.18],
        height_ratios=[1.04, 1.04],
        left=0.068,
        right=0.985,
        top=0.942,
        bottom=0.068,
        wspace=0.29,
        hspace=0.33,
    )

    # =========================================================================
    # PANEL A: All 144 Cohort x Loss Blocks — Role-Swap Asymmetry Landscape
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    fr = fr.copy()
    fr["gC_pct"] = 100.0 * fr["gain_C_mismatch_s2"] / fr["A_single_true"]
    fr["gD_pct"] = 100.0 * fr["gain_D_swap_s1"] / fr["A_single_true"]
    fr["loss_grp"] = fr["loss_type"].replace({"L2_MSE": "L2_RawMSE"})

    n_above = int((fr["gain_D_swap_s1"] > fr["gain_C_mismatch_s2"]).sum())
    assert n_above == 142, f"Expected 142/144 rows with g_D > g_C, got {n_above}"

    # Shade g_D > g_C region vs g_D < g_C region
    x_diag = np.linspace(-165, 55, 200)
    ax_a.fill_between(x_diag, x_diag, 535, color="#EFF6FF", alpha=0.45, zorder=0)
    ax_a.fill_between(x_diag, -125, x_diag, color="#FEF2F2", alpha=0.45, zorder=0)
    ax_a.plot(x_diag, x_diag, color=C_SLATE_DARK, ls="--", lw=1.15, zorder=1)
    ax_a.axhline(0.0, color="#94A3B8", ls=":", lw=0.8, zorder=1)
    ax_a.axvline(0.0, color="#94A3B8", ls=":", lw=0.8, zorder=1)

    loss_styles = [
        ("L2_RawMSE", "L2 Raw MSE (69)", C_NAVY, "o", 34),
        ("L1_MAE", "L1 MAE (45)", C_ORANGE, "s", 32),
        ("L1_MARE", "L1 MARE (15)", C_CRIMSON, "^", 40),
        ("L2_RelMSE", "L2 Rel MSE (15)", C_TEAL, "D", 34),
    ]
    for lg, lbl, col, mkr, sz in loss_styles:
        sub = fr[fr["loss_grp"] == lg]
        ax_a.scatter(
            sub["gC_pct"],
            sub["gD_pct"],
            s=sz,
            c=col,
            marker=mkr,
            alpha=0.82,
            edgecolors="white",
            linewidths=0.45,
            label=lbl,
            zorder=3,
        )

    # Highlight the 2 exact reversal rows (FDZS_grid_single12_TC L2_RawMSE & L2_RelMSE)
    rev = fr[fr["gain_D_swap_s1"] <= fr["gain_C_mismatch_s2"]]
    assert len(rev) == 2
    ax_a.scatter(
        rev["gC_pct"],
        rev["gD_pct"],
        s=95,
        facecolors="none",
        edgecolors=C_CRIMSON,
        linewidths=1.6,
        zorder=5,
    )

    # Landmark annotations (upper-right is completely empty -> legend & badge live there cleanly)
    r_cptac_mare = fr.query('cohort_id == "CPTAC3_5mm2_random" and loss_type == "L1_MARE"').iloc[0]
    ax_a.annotate(
        f"CPTAC 5 mm² MARE\n(g_C={r_cptac_mare['gC_pct']:.0f}%, g_D=+{r_cptac_mare['gD_pct']:.0f}%)",
        xy=(r_cptac_mare["gC_pct"], r_cptac_mare["gD_pct"]),
        xytext=(-155, 248),
        ha="left",
        va="center",
        fontsize=7.3,
        color=C_CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=C_CRIMSON, lw=0.85),
    )
    r_cptac_rel = fr.query('cohort_id == "CPTAC3_2mm2_systematic" and loss_type == "L2_RelMSE"').iloc[0]
    ax_a.annotate(
        "CPTAC L2 RelMSE\n(+465% to +500%)",
        xy=(r_cptac_rel["gC_pct"], r_cptac_rel["gD_pct"]),
        xytext=(-112, 488),
        ha="left",
        va="center",
        fontsize=7.3,
        color=C_TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=C_TEAL, lw=0.85),
    )
    r_fdzs_cr = fr.query('cohort_id == "FDZS_cross33_immune_b200" and loss_type == "L2_MSE"').iloc[0]
    ax_a.annotate(
        "FDZS cross33\n(large shift)",
        xy=(r_fdzs_cr["gC_pct"], r_fdzs_cr["gD_pct"]),
        xytext=(-156, -22),
        ha="left",
        va="center",
        fontsize=7.3,
        color=C_NAVY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.2", color=C_NAVY, lw=0.85),
    )

    ax_a.text(
        0.98,
        0.04,
        "142/144 blocks: g_D > g_C\n(140/140 with σ̂²_P,raw > 0)",
        transform=ax_a.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=C_NAVY, alpha=0.94, lw=0.85),
        zorder=6,
    )
    ax_a.text(-96, -110, r"$g_D = g_C$", fontsize=7.8, color=C_SLATE_DARK, fontweight="bold", rotation=18)

    # Zoomed inset placed strictly in the 100%-empty upper-right pocket (g_C in [-35, 44], g_D in [215, 390]: 0/144 points!)
    # Tighter [11.4, 20.5] x [10.5, 17.6] zoom moved cleanly higher (y0=0.545) so '12' x-tick sits well above blue points below
    ins_a = ax_a.inset_axes([0.585, 0.545, 0.385, 0.255])
    ins_a.set_facecolor("white")
    ins_x = np.linspace(10.5, 21.0, 50)
    ins_a.fill_between(ins_x, ins_x, 21.0, color="#EFF6FF", alpha=0.5, zorder=0)
    ins_a.fill_between(ins_x, 10.0, ins_x, color="#FEE2E2", alpha=0.6, zorder=0)
    ins_a.plot(ins_x, ins_x, color=C_SLATE_DARK, ls="--", lw=1.0, zorder=1)
    near_ins = fr[(fr["gC_pct"].between(11.4, 20.5)) & (fr["gD_pct"].between(10.5, 17.6))]
    for lg, _, col, mkr, sz in loss_styles:
        sub_i = near_ins[near_ins["loss_grp"] == lg]
        if len(sub_i):
            ins_a.scatter(sub_i["gC_pct"], sub_i["gD_pct"], s=sz + 2, c=col, marker=mkr, edgecolors="white", lw=0.45, zorder=3)
    ins_a.scatter(rev["gC_pct"], rev["gD_pct"], s=56, facecolors="none", edgecolors=C_CRIMSON, lw=1.35, zorder=5)
    rev_rel = rev[rev["loss_type"] == "L2_RelMSE"].iloc[0]
    rev_raw = rev[rev["loss_type"] == "L2_RawMSE"].iloc[0]
    ins_a.annotate(
        "L2 Rel (+14.9, +13.6)",
        xy=(float(rev_rel["gC_pct"]), float(rev_rel["gD_pct"])),
        xytext=(20.3, 14.0),
        ha="right",
        va="center",
        fontsize=6.2,
        color=C_TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14", color=C_TEAL, lw=0.75, shrinkB=4.0),
    )
    ins_a.annotate(
        "L2 Raw (+14.9, +13.0)",
        xy=(float(rev_raw["gC_pct"]), float(rev_raw["gD_pct"])),
        xytext=(20.3, 11.45),
        ha="right",
        va="center",
        fontsize=6.2,
        color=C_NAVY,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.25,head_width=0.14", color=C_NAVY, lw=0.75, shrinkB=4.0),
    )
    ins_a.text(11.65, 17.05, "2 reversals: FDZS TC sgl\n(σ̂²_P,raw < 0)", ha="left", va="top", fontsize=6.4, color=C_CRIMSON, fontweight="bold", linespacing=1.05)
    ins_a.set_xlim(11.4, 20.5)
    ins_a.set_ylim(10.5, 17.6)
    ins_a.set_xticks([12, 15, 18, 20])
    ins_a.set_yticks([11, 14, 17])
    ins_a.tick_params(labelsize=6.8)
    ins_a.set_title("Zoom: g_C ∈ [11%, 20%], g_D ∈ [11%, 18%]", fontsize=7.0, fontweight="bold", pad=2.5)
    for sp in ("top", "right", "left", "bottom"):
        ins_a.spines[sp].set_visible(True)
        ins_a.spines[sp].set_color("#64748B")
        ins_a.spines[sp].set_linewidth(0.75)

    # Subtle connector arrow from the circled reversal pair in main scatter up to the zoom inset
    ax_a.annotate(
        "",
        xy=(15.0, 232.0),
        xytext=(15.0, 26.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.2", color=C_CRIMSON, ls=":", lw=1.05, alpha=0.85),
        zorder=4,
    )

    ax_a.set_xlim(-162, 50)
    ax_a.set_ylim(-120, 535)
    ax_a.set_xticks([-150, -100, -50, 0, 50])
    ax_a.set_xlabel("Swap S2 gain g_C (% of A_single_true)")
    ax_a.set_ylabel("Swap S1 gain g_D (% of A_single_true)")
    ax_a.grid(True, color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)
    ax_a.set_title("All 144 cohort × loss blocks: role-swap asymmetry (g_D vs g_C)", loc="left", pad=8, fontsize=10.0)
    ax_a.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=7.3,
        borderpad=0.35,
        labelspacing=0.25,
    )

    # =========================================================================
    # PANEL B: All 15 Positive-Density Cohorts x 12 Cols (D_raw, C1, D_BLUP x 4 losses)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    rows_4loss = [
        ("CPTAC3_5mm2_random", "CPTAC 5 mm² rand"),
        ("CPTAC3_5mm2_systematic", "CPTAC 5 mm² sys"),
        ("CPTAC3_5mm2_nearby", "CPTAC 5 mm² nearby"),
        ("CPTAC3_2mm2_random", "CPTAC 2 mm² rand"),
        ("CPTAC3_2mm2_systematic", "CPTAC 2 mm² sys"),
        ("CPTAC3_2mm2_nearby", "CPTAC 2 mm² nearby"),
        ("FDZS_grid_all24_both", "FDZS all24 both"),
        ("FDZS_grid_all24_TC", "FDZS all24 TC"),
        ("FDZS_grid_all24_IM", "FDZS all24 IM"),
        ("FDZS_grid_multi12_both", "FDZS multi12 both"),
        ("FDZS_grid_multi12_TC", "FDZS multi12 TC"),
        ("FDZS_grid_multi12_IM", "FDZS multi12 IM"),
        ("FDZS_grid_single12_both", "FDZS single12 both"),
        ("FDZS_grid_single12_IM", "FDZS single12 IM"),
        ("FDZS_grid_single12_TC", "FDZS single12 TC"),
    ]
    c4_ids = [r[0] for r in rows_4loss]
    c4_lbls = [r[1] for r in rows_4loss]
    loss_order = ["L2_RawMSE", "L2_RelMSE", "L1_MAE", "L1_MARE"]
    loss_short = ["L2\nRaw", "L2\nRel", "L1\nMAE", "L1\nMARE"]
    contrast_blocks = [
        ("raw_split_gain", "Raw Split D_raw (%)"),
        ("cal_gain_1", "Single Calib C₁ (%)"),
        ("D_BLUP", "Calib Split D_BLUP (%)"),
    ]

    sub4 = blup.query('cohort_id in @c4_ids and model_type == "vc_blup" and contrast in ["raw_split_gain","cal_gain_1","D_BLUP"]')
    piv4 = sub4.pivot_table(index="cohort_id", columns=["contrast", "loss_type"], values="pct_reduction_vs_ref")

    mat_4 = np.zeros((len(rows_4loss), 12))
    for i, cid in enumerate(c4_ids):
        for bi, (con, _) in enumerate(contrast_blocks):
            for li, lt in enumerate(loss_order):
                mat_4[i, bi * 4 + li] = float(piv4.loc[cid, (con, lt)])

    cmap_4 = mcolors.LinearSegmentedColormap.from_list(
        "loss_div",
        ["#B91C1C", "#FCA5A5", "#FFFFFF", "#BAE6FD", "#0072B2", "#004488"],
    )
    norm_4 = mcolors.TwoSlopeNorm(vmin=-12.0, vcenter=0.0, vmax=55.0)
    im_4 = ax_b.imshow(mat_4, cmap=cmap_4, norm=norm_4, aspect="auto", interpolation="nearest")

    # Spotlight boxes for the 2 manuscript loss-scale sign reversals:
    # 1. CPTAC 5 mm2 random C1 block (row 0, cols 4..7): RawMSE +3.8% vs MARE -1.0% (13.54->13.68%) & RelMSE -4.3%
    # 2. FDZS_grid_single12_IM D_raw block (row 13, cols 0..3) & D_BLUP (row 13, cols 8..11)
    for (r_i, c_start, c_len) in [(0, 4, 4), (13, 0, 4), (13, 8, 4)]:
        rect = mpatches.Rectangle(
            (c_start - 0.48, r_i - 0.47),
            c_len - 0.04,
            0.94,
            fill=False,
            edgecolor=C_CRIMSON,
            lw=1.75,
            zorder=6,
        )
        ax_b.add_patch(rect)

    for i in range(len(rows_4loss)):
        for j in range(12):
            v = mat_4[i, j]
            dark_bg = (v > 34.0) or (v < -8.0)
            txt_col = "white" if dark_bg else ("#991B1B" if v < 0 else "#0F172A")
            if abs(v) < 0.05:
                fmt = f"{v:+.2f}"
            elif abs(v) < 10.0:
                fmt = f"{v:+.1f}"
            else:
                fmt = f"{v:+.0f}"
            ax_b.text(
                j,
                i,
                fmt,
                ha="center",
                va="center",
                fontsize=6.9,
                fontweight="bold" if (v < 0 or (i == 0 and 4 <= j <= 7) or (i == 13 and (j < 4 or j >= 8))) else "normal",
                color=txt_col,
            )

    # Bold block dividers
    ax_b.axvline(3.5, color="white", lw=2.6, zorder=5)
    ax_b.axvline(7.5, color="white", lw=2.6, zorder=5)
    ax_b.axhline(5.5, color="#0F172A", lw=1.35, zorder=5)

    # Top block group headers
    for bi, (_, btitle) in enumerate(contrast_blocks):
        ax_b.text(
            bi * 4 + 1.5,
            -0.95,
            btitle,
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=C_SLATE_DARK,
        )

    ax_b.set_xticks(np.arange(12))
    ax_b.set_xticklabels(loss_short * 3, fontsize=7.2)
    ax_b.set_yticks(np.arange(len(rows_4loss)))
    ax_b.set_yticklabels(c4_lbls, fontsize=7.6)
    ax_b.set_xlim(-0.5, 11.5)
    ax_b.set_ylim(len(rows_4loss) - 0.5, -0.5)
    for sp in ("top", "right", "left", "bottom"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_color("#94A3B8")
        ax_b.spines[sp].set_linewidth(0.75)
    ax_b.set_title("Loss-scale divergence: 15 density configs (red boxes = focal flips; red = negative)", loc="left", pad=22, fontsize=9.1)

    # Compact note beneath Panel B explaining all 3 red-boxed focal blocks + well-separated colorbar
    pos_b = ax_b.get_position()
    cax_4 = fig.add_axes([pos_b.x0, pos_b.y0 - 0.056, pos_b.width * 0.24, 0.012])
    cb_4 = fig.colorbar(im_4, cax=cax_4, orientation="horizontal", extend="both")
    cb_4.set_ticks([-10, 0, 20, 55])
    cb_4.ax.tick_params(labelsize=7.0)
    cb_4.set_label("% reduction vs ref", fontsize=7.2, labelpad=1.5)

    fig.text(
        pos_b.x1,
        pos_b.y0 - 0.053,
        "3 red-boxed flips: CPTAC 5 mm² C₁ (+3.8% Raw vs -1.0% MARE [13.5→13.7%]);\n"
        "FDZS sgl IM D_raw (+0.7% vs -0.4% MARE / -0.3% Rel) & D_BLUP (+0.3% vs -0.03%)",
        ha="right",
        va="center",
        fontsize=6.55,
        color="#991B1B",
        fontweight="bold",
        linespacing=1.18,
    )

    # =========================================================================
    # PANEL C: Spatial Local (knn200/nearby) vs Dispersed (b200/random/sys)
    # Left C1: All 54 configs in (kappa, W^2/S^2) plane; Right C2: 8 paired gain shifts
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 0], width_ratios=[1.10, 1.0], wspace=0.40)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1])

    # C1: Extract all 24 matched IMC (b200 vs spatial_knn200) pairs + 6 CPTAC configs from cohort_summary.csv
    cs_idx = cs.set_index("cohort_id")
    knn_cids = [c for c in m.index if "spatial_knn200" in c]
    assert len(knn_cids) == 24

    ax_c1.axvspan(0.95, 2.0, color="#ECFDF5", alpha=0.62, zorder=0)
    ax_c1.axvline(2.0, color=C_SLATE_DARK, ls="--", lw=1.1, zorder=1)
    ax_c1.set_yscale("log")

    disp_k, disp_w, loc_k, loc_w = [], [], [], []
    for kc in knn_cids:
        bc = kc.replace("_spatial_knn200", "_b200").replace("cross51_n49", "cross51")
        kb, wb = float(cs_idx.loc[bc, "halving_ratio"]), float(cs_idx.loc[bc, "noise_to_S_ratio"])
        kk, wk = float(cs_idx.loc[kc, "halving_ratio"]), float(cs_idx.loc[kc, "noise_to_S_ratio"])
        disp_k.append(kb)
        disp_w.append(wb)
        loc_k.append(kk)
        loc_w.append(wk)
        ax_c1.plot([kb, kk], [wb, wk], color="#94A3B8", lw=0.65, alpha=0.55, zorder=2)

    ax_c1.scatter(disp_k, disp_w, s=30, c=C_ORANGE, marker="o", alpha=0.85, edgecolors="white", lw=0.45, label="IMC dispersed b200 (24)", zorder=4)
    ax_c1.scatter(loc_k, loc_w, s=34, c=C_TEAL, marker="D", alpha=0.88, edgecolors="white", lw=0.45, label="IMC local knn200 (24)", zorder=4)

    # Add 6 CPTAC configs (random/systematic -> nearby for 5mm2 and 2mm2)
    cptac_disp = ["CPTAC3_5mm2_random", "CPTAC3_5mm2_systematic", "CPTAC3_2mm2_random", "CPTAC3_2mm2_systematic"]
    cptac_loc = ["CPTAC3_5mm2_nearby", "CPTAC3_2mm2_nearby"]
    for b_sz in ("5mm2", "2mm2"):
        c_r, c_s, c_n = f"CPTAC3_{b_sz}_random", f"CPTAC3_{b_sz}_systematic", f"CPTAC3_{b_sz}_nearby"
        for src in (c_r, c_s):
            ax_c1.annotate(
                "",
                xy=(float(cs_idx.loc[c_n, "halving_ratio"]), float(cs_idx.loc[c_n, "noise_to_S_ratio"])),
                xytext=(float(cs_idx.loc[src, "halving_ratio"]), float(cs_idx.loc[src, "noise_to_S_ratio"])),
                arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color=C_NAVY, lw=0.95, alpha=0.8),
                zorder=3,
            )
    ax_c1.scatter(
        cs_idx.loc[cptac_disp, "halving_ratio"],
        cs_idx.loc[cptac_disp, "noise_to_S_ratio"],
        s=50,
        c=C_NAVY,
        marker="s",
        edgecolors="white",
        lw=0.6,
        label="CPTAC rand/sys (4)",
        zorder=5,
    )
    ax_c1.scatter(
        cs_idx.loc[cptac_loc, "halving_ratio"],
        cs_idx.loc[cptac_loc, "noise_to_S_ratio"],
        s=62,
        c=C_CRIMSON,
        marker="^",
        edgecolors="white",
        lw=0.6,
        label="CPTAC nearby (2)",
        zorder=5,
    )

    ax_c1.text(1.48, 0.015, "Sub-canonical\nκ < 2 (η < 0)", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_TEAL)
    ax_c1.text(2.57, 1.55, "Super-canonical\nκ > 2 (FPC/SURS)", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_SLATE)

    ax_c1.set_xlim(0.98, 2.92)
    ax_c1.set_ylim(0.010, 12.0)
    ax_c1.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax_c1.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1.0, 10.0]))
    ax_c1.yaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "1", "10"]))
    ax_c1.yaxis.set_minor_locator(FixedLocator([]))
    ax_c1.set_xlabel(r"Empirical halving factor $\kappa = \sigma_{W,\mathrm{half}}^2 / \sigma_{W,\mathrm{full}}^2$")
    ax_c1.set_ylabel(r"Within-specimen noise ratio $\sigma_W^2 / \sigma_S^2$ (log)")
    ax_c1.grid(True, color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)
    ax_c1.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=6.9,
        borderpad=0.3,
        labelspacing=0.22,
        handletextpad=0.35,
    )

    # C2: Paired shift of D_raw (Orange) vs D_BLUP (Navy) when moving Dispersed -> Spatial Local
    c2_pairs = [
        ("CPTAC 5 mm²", "CPTAC3_5mm2_random", "CPTAC3_5mm2_nearby"),
        ("CPTAC 2 mm²", "CPTAC3_2mm2_random", "CPTAC3_2mm2_nearby"),
        ("NeoTRIP Tum", "NeoTRIP_n112_same_tumour_b200", "NeoTRIP_n112_same_tumour_spatial_knn200"),
        ("NeoTRIP Imm", "NeoTRIP_n112_same_immune_b200", "NeoTRIP_n112_same_immune_spatial_knn200"),
        ("FDZS TC Tum", "FDZS_TC_same24_tumour_b200", "FDZS_TC_same24_tumour_spatial_knn200"),
        ("FDZS TC Imm", "FDZS_TC_same24_immune_b200", "FDZS_TC_same24_immune_spatial_knn200"),
        ("FDZS IM Tum", "FDZS_IM_same33_tumour_b200", "FDZS_IM_same33_tumour_spatial_knn200"),
        ("Zürich Tum", "Zurich_cross51_tumour_b200", "Zurich_cross51_n49_tumour_spatial_knn200"),
    ]
    y_c2 = np.arange(len(c2_pairs))
    dy = 0.16
    for idx, (lbl, c_disp, c_loc) in enumerate(c2_pairs):
        dr_d = float(m.loc[c_disp, "D_raw_pct"])
        dr_l = float(m.loc[c_loc, "D_raw_pct"])
        db_d = float(m.loc[c_disp, "D_blup_pct"])
        db_l = float(m.loc[c_loc, "D_blup_pct"])

        # D_raw arrow (dispersed -> local) at idx - dy
        ax_c2.annotate(
            "",
            xy=(dr_l, idx - dy),
            xytext=(dr_d, idx - dy),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=C_ORANGE, lw=1.5),
            zorder=3,
        )
        ax_c2.scatter(dr_d, idx - dy, s=28, facecolor="white", edgecolor=C_ORANGE, lw=1.3, zorder=4)
        ax_c2.scatter(dr_l, idx - dy, s=32, facecolor=C_ORANGE, edgecolor="white", lw=0.5, marker="D", zorder=4)

        # D_BLUP arrow (dispersed -> local) at idx + dy
        ax_c2.annotate(
            "",
            xy=(db_l, idx + dy),
            xytext=(db_d, idx + dy),
            arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.22", color=C_NAVY, lw=1.5),
            zorder=3,
        )
        ax_c2.scatter(db_d, idx + dy, s=28, facecolor="white", edgecolor=C_NAVY, lw=1.3, zorder=4)
        ax_c2.scatter(db_l, idx + dy, s=32, facecolor=C_NAVY, edgecolor="white", lw=0.5, marker="D", zorder=4)

    ax_c2.axvline(0.0, color=C_SLATE_DARK, lw=0.85, zorder=1)
    ax_c2.set_yticks(y_c2)
    ax_c2.set_yticklabels([p[0] for p in c2_pairs], fontsize=7.6)
    ax_c2.set_ylim(len(c2_pairs) - 0.5, -0.5)
    ax_c2.set_xlim(-2.0, 44.5)
    ax_c2.set_xticks([0, 10, 20, 30, 40])
    ax_c2.set_xlabel("Split gain (% of M1_raw MSE)")
    ax_c2.grid(axis="x", color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)

    leg_c2 = [
        Line2D([0], [0], color=C_ORANGE, lw=1.5, marker="D", markersize=4.5, label=r"$\widehat{D}_{\mathrm{raw}}$ (disp→loc)"),
        Line2D([0], [0], color=C_NAVY, lw=1.5, marker="D", markersize=4.5, label=r"$\widehat{D}_{\mathrm{BLUP}}$ (disp→loc)"),
    ]
    ax_c2.legend(
        handles=leg_c2,
        loc="lower center",
        bbox_to_anchor=(0.48, 1.005),
        ncol=2,
        frameon=False,
        fontsize=7.1,
        handlelength=1.2,
        columnspacing=0.8,
        handletextpad=0.35,
    )
    ax_c1.set_title("C1. Geometry: 54 configs in (κ, W²/S²)", loc="left", pad=12, fontsize=9.3)
    ax_c2.set_title("C2. Paired raw vs BLUP shift (8 pairs)", loc="left", pad=22, fontsize=9.3)

    # =========================================================================
    # PANEL D: All 14 Same-Site IMC Strata (puch_discrepancy_audit.csv)
    # Left D1: Exact between-P^2 / within-S^2 gap decomposition; Right D2: ICC_ANOVA -> ICC_eq
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], width_ratios=[1.46, 0.78], wspace=0.14)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1], sharey=ax_d1)

    puch_s = puch.copy()
    puch_s["abs_gap"] = puch_s["gap_gC_total"].abs()
    puch_s = puch_s.sort_values(["is_balanced", "abs_gap"], ascending=[True, False]).reset_index(drop=True)

    short_map = {
        "PUCH_invasive_same16_immune_b200": "PUCH inv Imm (3–9)",
        "PUCH_invasive_same16_tumour_b200": "PUCH inv Tum (3–9)",
        "FDZS_IM_same_multi15_tumour_b200": "FDZS IM m15 Tum (3–4)",
        "FDZS_IM_same_multi15_immune_b200": "FDZS IM m15 Imm (3–4)",
        "PUCH_tumor_same10_tumour_b200": "PUCH tum10 Tum (3–4)",
        "FDZS_IM_same_single18_tumour_b200": "FDZS IM s18 Tum (3–4)",
        "FDZS_IM_same33_immune_b200": "FDZS IM33 Imm (3–4)",
        "PUCH_tumor_same10_immune_b200": "PUCH tum10 Imm (3–4)",
        "FDZS_IM_same33_tumour_b200": "FDZS IM33 Tum (3–4)",
        "FDZS_IM_same_single18_immune_b200": "FDZS IM s18 Imm (3–4)",
        "FDZS_TC_same24_tumour_b200": "FDZS TC24 Tum (m=3)",
        "FDZS_TC_same24_immune_b200": "FDZS TC24 Imm (m=3)",
        "NeoTRIP_n112_same_tumour_b200": "NeoTRIP Tum (m=3)",
        "NeoTRIP_n112_same_immune_b200": "NeoTRIP Imm (m=3)",
    }
    y_d = np.arange(len(puch_s))

    for i, row in puch_s.iterrows():
        gp = float(row["gap_gC_from_sigma_P2"])
        gs_v = float(row["gap_gC_from_sigma_S2"])
        gtot = float(row["gap_gC_total"])

        # Stack cleanly by sign (negative stack extends left; positive extends right)
        if gp * gs_v >= 0:
            ax_d1.barh(i, gp, height=0.64, left=0.0, color=C_NAVY, edgecolor="white", lw=0.4, zorder=3)
            ax_d1.barh(i, gs_v, height=0.64, left=gp, color=C_ORANGE, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)
        else:
            ax_d1.barh(i, gp, height=0.64, left=0.0, color=C_NAVY, edgecolor="white", lw=0.4, zorder=3)
            ax_d1.barh(i, gs_v, height=0.64, left=0.0, color=C_ORANGE, alpha=0.88, edgecolor="white", lw=0.4, zorder=3)

        ax_d1.scatter(gtot, i, s=30, marker="D", facecolor="white", edgecolor=C_SLATE_DARK, lw=1.1, zorder=5)

        # Right panel D2: ICC_ANOVA -> ICC_eq dumbbell
        ia = float(row["ICC_anova"])
        ie = float(row["ICC_eq"])
        ax_d2.plot([ia, ie], [i, i], color=C_SLATE, lw=1.35, zorder=2)
        ax_d2.scatter(ia, i, s=32, facecolor="white", edgecolor=C_ORANGE, lw=1.4, zorder=4)
        ax_d2.scatter(ie, i, s=34, facecolor=C_NAVY, edgecolor="white", lw=0.5, zorder=5)

    # Separator between 10 unbalanced and 4 balanced strata
    ax_d1.axhline(9.5, color=C_TEAL, ls="--", lw=1.0, zorder=4)
    ax_d2.axhline(9.5, color=C_TEAL, ls="--", lw=1.0, zorder=4)

    # Clean direct in-bar callouts on top 2 PUCH invasive strata (zero crossing arrows!) + balanced badge
    ax_d1.text(
        -24.5,
        0.0,
        "-51.7 pp² (72% P² + 28% S²)",
        ha="center",
        va="center",
        fontsize=7.0,
        color="white",
        fontweight="bold",
        zorder=6,
    )
    ax_d1.text(
        -20.8,
        1.0,
        "-44.2 pp² (77% P² + 23% S²)",
        ha="center",
        va="center",
        fontsize=7.0,
        color="white",
        fontweight="bold",
        zorder=6,
    )
    ax_d1.text(
        -53.5,
        11.5,
        "4 balanced strata (mᵢ = 3):\nexact 0.00 pp² gap\n(all 14 residuals < 10⁻¹³)",
        ha="left",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.75),
        zorder=6,
    )

    ax_d1.axvline(0.0, color=C_SLATE_DARK, lw=0.95, zorder=2)
    ax_d1.set_xlim(-56.0, 14.0)
    ax_d1.set_xticks([-50, -40, -30, -20, -10, 0, 10])
    ax_d1.set_yticks(y_d)
    ax_d1.set_yticklabels([short_map[c] for c in puch_s["cohort_id"]], fontsize=7.5)
    ax_d1.set_ylim(len(puch_s) - 0.5, -0.5)
    ax_d1.set_xlabel(r"Equal-patient minus ANOVA $g_C$ gap ($\mathrm{pp}^2$)")
    ax_d1.grid(axis="x", color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)

    leg_d1 = [
        mpatches.Patch(facecolor=C_NAVY, label=r"Between-patient $\sigma_P^2$"),
        mpatches.Patch(facecolor=C_ORANGE, alpha=0.88, label=r"Within-patient $\sigma_S^2$"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor=C_SLATE_DARK, markersize=4.8, label="Total gap"),
    ]
    ax_d1.legend(
        handles=leg_d1,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.34),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=6.9,
        borderpad=0.28,
        labelspacing=0.22,
    )

    # D2 styling
    ax_d2.axvline(0.50, color=C_CRIMSON, ls="--", lw=1.0, zorder=1)
    ax_d2.text(0.515, 13.2, "ICC=0.50", ha="left", va="center", fontsize=6.9, color=C_CRIMSON, fontweight="bold")
    ax_d2.annotate(
        "0.497→0.621",
        xy=(0.565, 1.0),
        xytext=(0.14, 0.05),
        ha="left",
        va="center",
        fontsize=6.9,
        color=C_CRIMSON,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-|>,head_length=0.28,head_width=0.16", color=C_CRIMSON, lw=0.8),
    )
    plt.setp(ax_d2.get_yticklabels(), visible=False)
    ax_d2.tick_params(axis="y", length=0)
    ax_d2.set_xlim(0.12, 0.84)
    ax_d2.set_xticks([0.2, 0.5, 0.8])
    ax_d2.set_xlabel("ICC shift")
    ax_d2.grid(axis="x", color=C_GRID, ls="--", lw=0.6, alpha=0.45, zorder=0)
    leg_d2 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_ORANGE, markeredgewidth=1.3, markersize=4.8, label=r"$\mathrm{ICC}_{\mathrm{ANOVA}}$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markeredgecolor="white", markersize=5.2, label=r"$\mathrm{ICC}_{\mathrm{eq}}$"),
    ]
    ax_d2.legend(
        handles=leg_d2,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.34),
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        framealpha=0.94,
        fontsize=6.8,
        borderpad=0.25,
        labelspacing=0.2,
        handletextpad=0.3,
    )
    ax_d1.set_title("D1. All 14 same-site IMC strata: mᵢ-weighting gap", loc="left", pad=12, fontsize=9.4)
    ax_d2.set_title("D2. ICC shift", loc="left", pad=12, fontsize=9.4)

    # Bold 14pt Panel Letters A-D
    fig.text(0.010, 0.968, "A", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.492, 0.968, "B", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.010, 0.458, "C", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.492, 0.458, "D", fontsize=14, fontweight="bold", va="top", ha="left")

    check_layout_overlaps(fig, "Figure4_TrackB_Design_Scale_and_Spatial")

    for ext in ("pdf", "svg", "png"):
        out_p = POS_DIR / f"Figure4_TrackB_Design_Scale_and_Spatial.{ext}"
        fig.savefig(out_p, dpi=300)
        assert out_p.exists() and out_p.stat().st_size > 10000, f"Output {out_p} missing or empty"
    plt.close(fig)
    print("[Saved] Figure4_TrackB_Design_Scale_and_Spatial.{pdf,svg,png}")
    return {"n_fixed_ref": len(fr), "n_above": n_above, "n_4loss_rows": len(rows_4loss), "n_spatial_points": 54, "n_puch_strata": len(puch_s)}


def main() -> None:
    s3 = build_figure_3()
    s4 = build_figure_4()
    print(f"[ALL PASS] Figure 3 ({s3}) & Figure 4 ({s4}) generated and layout-verified.")


if __name__ == "__main__":
    main()
