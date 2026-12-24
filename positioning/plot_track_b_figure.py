#!/usr/bin/env python3
"""
Reproducible publication-grade vector figure generator for Track B Figure 1:
  - Figure1_TrackB.{pdf,svg,png}: 4-panel data-dense main figure
      * Panel A: Multi-cohort Role-Swap Comparator Flip across 10 key configurations
        spanning all 5 cohorts (standardized % of M1_raw MSE) + motivating CPTAC L1 MARE callout.
      * Panel B: Complete 9-cell (3 strategies x 3 losses) Two-Way Partition Overlap
        P(1|2) vs P(2|1) across 1.0017e12 CPTAC 5 mm^2 partitions + All-8 sign-test vs R=1 collapse.
      * Panel C: Hierarchical (ICC_eq, eta) 4-Zone Phase Diagram plotting 24 same-site
        empirical strata (+ PUCH 2D ANOVA->equal-patient arrow & NeoTRIP spatial shift)
        plus 6 cross-site compartment strata in a dedicated outside-model strip (30 strata total).
      * Panel D: 15-row Multi-Regime Forest Plot comparing uncalibrated G_raw vs leakage-free
        LOPO BLUP G_BLUP (% MSE reduction) with exact full-refit delete-1 ratio jackknife 95% CIs.
  - panel_d_ratio_jackknife.csv: Exact 15-row full-refit delete-1 jackknife 95% CIs for
    G_raw and G_BLUP, verified against empirical/lopo_blup_results.csv to <1e-10.

Follows the Shared Visual Design Standard (Okabe-Ito colorblind-safe palette, 15 x 11 in,
dpi=300, fonts >= 7.5 pt, 0 overlaps / 0 canvas clippings, zero warnings under -W error).
Generates ONLY Figure1_TrackB.{pdf,svg,png} and panel_d_ratio_jackknife.csv inside
positioning/ (never modifies Figure 2 or any external file).
"""
import sys

sys.dont_write_bytecode = True

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

# Paths (strictly read-only outside POS_DIR)
POS_DIR = Path(__file__).resolve().parent
SWARM_DIR = POS_DIR.parent
EMP_DIR = SWARM_DIR / "empirical"
THY_DIR = SWARM_DIR / "theory"

# Shared Okabe-Ito colorblind-safe palette (cohesive across Figures 1 to 5)
C_NAVY = "#004488"       # Primary Regime I / L2 RawRMSE / vc_blup deep
C_BLUE = "#0072B2"       # Regime I / True Split / L1 MARE / jackknife_t
C_ORANGE = "#D55E00"     # Regime II / raw / Swap S1 / paired_t
C_CRIMSON = "#CC3311"    # Regime III / cross-site / L2 RelRMSE reversal / PUCH fix
C_PURPLE = "#AA3377"     # Accent / secondary cross-site / Zone III
C_TEAL = "#009E73"       # Regime IV / M0_LOPO / Swap S2
C_SLATE = "#555555"      # Neutral / reference
C_SLATE_LIGHT = "#94A3B8"
C_GRID = "#CBD5E1"

# Global Matplotlib styling (vector-embedded DejaVu Sans / Arial; readable >=7.5 pt everywhere)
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
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.85,
        "xtick.color": "#1E293B",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 300,
    }
)


def compute_panel_d_ratio_jackknife() -> pd.DataFrame:
    """
    Compute EXACT 15-row full-refit delete-1 jackknife 95% CIs for percentage MSE reductions
      G_raw  = 100 * (M1_raw_full  - M2_raw_split)  / M1_raw_full
      G_BLUP = 100 * (M1_blup_full - M2_blup_split) / M1_blup_full
    using the read-only evaluators from empirical/run_lopo_blup.py (bytecode disabled).
    Cross-checks every point estimate & MSE difference jackknife SE against
    lopo_blup_results.csv to <1e-10.
    """
    sys.path.insert(0, str(EMP_DIR))
    import run_lopo_blup as rlb  # read-only import; bytecode disabled

    blup_df = pd.read_csv(EMP_DIR / "lopo_blup_results.csv")

    def ratio_jack(full_m1: float, full_m2: float, loo_m1: np.ndarray, loo_m2: np.ndarray, n: int):
        est = 100.0 * (full_m1 - full_m2) / full_m1
        loo_g = 100.0 * (loo_m1 - loo_m2) / loo_m1
        crit = float(t_dist.ppf(0.975, n - 1))
        se = float(np.sqrt(n - 1) * np.std(loo_g, ddof=0))
        return est, se, est - crit * se, est + crit * se

    def extract_meta_and_verify(cid: str, n: int, full_dict: dict, loo_dict: dict, label: str, regime: str):
        sub = blup_df.query('cohort_id == @cid and model_type == "vc_blup" and loss_type == "L2_RawMSE"')
        d_row = sub.query('contrast == "D_BLUP"').iloc[0]
        r_row = sub.query('contrast == "raw_split_gain"').iloc[0]
        p_row = sub.query('contrast == "price_wrong_s2_blup"').iloc[0]

        m1r = float(np.mean(full_dict["M1_raw_full"]))
        m2r = float(np.mean(full_dict["M2_raw_split"]))
        m1b = float(np.mean(full_dict["M1_blup_full"]))
        m2b = float(np.mean(full_dict["M2_blup_split"]))
        m0 = float(np.mean(full_dict["M0_LOPO"]))

        assert abs(m1r - d_row["M1_raw_full"]) / max(1.0, abs(m1r)) < 1e-11, f"{cid} M1_raw mismatch"
        assert abs(m2r - d_row["M2_raw_split"]) / max(1.0, abs(m2r)) < 1e-11, f"{cid} M2_raw mismatch"
        assert abs(m1b - d_row["M1_blup_full"]) / max(1.0, abs(m1b)) < 1e-11, f"{cid} M1_blup mismatch"
        assert abs(m2b - d_row["M2_blup_split"]) / max(1.0, abs(m2b)) < 1e-11, f"{cid} M2_blup mismatch"

        g_raw, raw_se, raw_lo, raw_hi = ratio_jack(
            m1r, m2r, loo_dict["M1_raw_full"], loo_dict["M2_raw_split"], n
        )
        g_blup, blup_se, blup_lo, blup_hi = ratio_jack(
            m1b, m2b, loo_dict["M1_blup_full"], loo_dict["M2_blup_split"], n
        )
        assert abs(g_raw - r_row["pct_reduction_vs_ref"]) < 1e-10, f"{cid} G_raw pct mismatch"
        assert abs(g_blup - d_row["pct_reduction_vs_ref"]) < 1e-10, f"{cid} G_blup pct mismatch"

        diff_loo = loo_dict["M1_blup_full"] - loo_dict["M2_blup_split"]
        diff_se = float(np.sqrt(n - 1) * np.std(diff_loo, ddof=0))
        assert abs(diff_se - d_row["jack_refit_se"]) / max(1.0, abs(diff_se)) < 1e-10, f"{cid} diff SE mismatch"

        return {
            "cohort_id": cid,
            "label": label,
            "regime": regime,
            "n_patients": n,
            "ICC_eq": float(d_row["ICC_eq"]),
            "M0_rmse": float(np.sqrt(m0)),
            "M1_blup_rmse": float(np.sqrt(m1b)),
            "M2_blup_rmse": float(np.sqrt(m2b)),
            "M0_wins": bool(m0 < min(m1b, m2b)),
            "D_BLUP_mse": float(d_row["est"]),
            "D_BLUP_mse_jlo": float(d_row["jack_refit_ci_lo"]),
            "D_BLUP_mse_jhi": float(d_row["jack_refit_ci_hi"]),
            "pws2_blup_mse": float(p_row["est"]),
            "G_raw_pct": g_raw,
            "G_raw_jse": raw_se,
            "G_raw_jlo": raw_lo,
            "G_raw_jhi": raw_hi,
            "G_blup_pct": g_blup,
            "G_blup_jse": blup_se,
            "G_blup_jlo": blup_lo,
            "G_blup_jhi": blup_hi,
            "pos_n": int(d_row["pos_n"]),
        }

    records = []
    arms = ["M0_LOPO", "M1_raw_full", "M2_raw_split", "M1_blup_full", "M2_blup_split"]

    # 1. CPTAC 5 mm^2 systematic & random (Regime I)
    for strat, cid, lbl in [
        ("systematic", "CPTAC3_5mm2_systematic", "CPTAC 5 mm² sys. (n=8)"),
        ("random", "CPTAC3_5mm2_random", "CPTAC 5 mm² rand. (n=8)"),
    ]:
        n, _, ref, F, H = rlb.load_cptac3(5, strat)
        all_idx = list(range(n))
        f_res, _ = rlb.eval_cptac_subset(ref, F, H, all_idx, "vc_blup")
        j_loo = {a: np.zeros(n) for a in arms}
        for omit in range(n):
            s_res, _ = rlb.eval_cptac_subset(ref, F, H, [k for k in all_idx if k != omit], "vc_blup")
            for a in arms:
                j_loo[a][omit] = float(np.mean(s_res["L2_RawMSE"][a]))
        records.append(extract_meta_and_verify(cid, n, f_res["L2_RawMSE"], j_loo, lbl, "I"))

    # 2. IMC cohorts (hypergeometric b200 & spatially local knn200 across all 4 IMC datasets)
    neo = pd.read_csv(rlb.DERIVED / "replay_NeoTRIP.csv")
    neo_sp = pd.read_csv(rlb.DERIVED / "spatial/NeoTRIP.csv")
    fd = pd.read_csv(rlb.DERIVED / "replay_FDZS.csv")
    zur = pd.read_csv(rlb.DERIVED / "replay_Zurich.csv")
    puch = pd.read_csv(rlb.DERIVED / "replay_PUCH.csv")
    puch_all = pd.read_csv(rlb.DERIVED / "PUCH_all.csv")

    inv_pids = puch_all[puch_all.location == "invasive"].groupby("PID").size()
    inv_pids = inv_pids[inv_pids >= 3].index
    tum_pids = puch_all[puch_all.location == "tumor"].groupby("PID").size()
    tum_pids = tum_pids[tum_pids >= 3].index
    tc24_pids = fd[fd.location == "TC"].groupby("PID").size()
    tc24_pids = tc24_pids[tc24_pids >= 3].index

    neo_sp_sub = neo_sp[(neo_sp["mode"] == "neighbors") & (neo_sp["readout"] == "tumour")]
    neo_look = {(r.core, int(r.k)): (float(r.mu), float(r.var)) for r in neo_sp_sub.itertuples()}

    imc_jobs = [
        # (df_sub, trait, cid, sites, cross, spatial_look, label, regime)
        (
            puch_all[(puch_all.location == "tumor") & puch_all.PID.isin(tum_pids)],
            "tumour", "PUCH_tumor_same10_tumour_b200", ["tumor"], False, None,
            "PUCH tumor same (n=10)", "I",
        ),
        (
            puch_all[(puch_all.location == "invasive") & puch_all.PID.isin(inv_pids)],
            "tumour", "PUCH_invasive_same16_tumour_b200", ["invasive"], False, None,
            "PUCH inv. same (n=16)", "I",
        ),
        (
            neo,
            "tumour", "NeoTRIP_n112_same_tumour_b200", ["FOV"], False, None,
            "NeoTRIP tumor b200 (n=112)", "I",
        ),
        (
            neo.sort_values(["PID", "location", "core"]).reset_index(drop=True),
            "tumour", "NeoTRIP_n112_same_tumour_spatial_knn200", ["FOV"], False, neo_look,
            "NeoTRIP tumor knn (n=112)", "I",
        ),
        (
            fd[(fd.location == "TC") & fd.PID.isin(tc24_pids)],
            "tumour", "FDZS_TC_same24_tumour_b200", ["TC"], False, None,
            "FDZS TC same (n=24)", "II",
        ),
        (
            fd[fd.location == "IM"],
            "immune", "FDZS_IM_same33_immune_b200", ["IM"], False, None,
            "FDZS IM immune (n=33)", "II",
        ),
        (
            fd[fd.location == "IM"],
            "tumour", "FDZS_IM_same33_tumour_b200", ["IM"], False, None,
            "FDZS IM tumor (n=33)", "II",
        ),
        (
            zur,
            "tumour", "Zurich_cross51_tumour_b200", ["CENTER", "PERIPHERY"], True, None,
            "Zürich cross-site (n=51)", "II",
        ),
        (
            fd,
            "tumour", "FDZS_cross33_tumour_b200", ["TC", "IM"], True, None,
            "FDZS cross-site (n=33)", "III",
        ),
        (
            puch,
            "tumour", "PUCH_cross16_tumour_b200", ["tumor", "invasive"], True, None,
            "PUCH cross-site (n=16)", "III",
        ),
        (
            fd[(fd.location == "IM") & fd.single_lesion],
            "tumour", "FDZS_IM_same_single18_tumour_b200", ["IM"], False, None,
            "FDZS IM single18 (n=18)", "IV",
        ),
    ]
    for df_sub, trait, cid, sites, cross, sp_look, label, regime in imc_jobs:
        cache = rlb.build_imc_patient_cache(df_sub, trait, sites, cross, cap=200, spatial_look=sp_look)
        n = cache["n"]
        all_idx = list(range(n))
        l2_full, _, _ = rlb.eval_imc_subset(cache, all_idx, "vc_blup", compute_l1=False)
        j_loo = {a: np.zeros(n) for a in arms}
        for omit in range(n):
            l2_s, _, _ = rlb.eval_imc_subset(cache, [k for k in all_idx if k != omit], "vc_blup", compute_l1=False)
            for a in arms:
                j_loo[a][omit] = float(np.mean(l2_s[a]))
        records.append(extract_meta_and_verify(cid, n, l2_full, j_loo, label, regime))

    # 3. FDZS grid cohorts: all24 both (Regime II) & single12 TC (Regime IV)
    m_fd = pd.read_csv(rlb.DERIVED / "replay_FDZS.csv").sort_values(["PID", "location", "core"])
    cnt_fd = m_fd.groupby(["PID", "location"]).size().unstack()
    sel24 = cnt_fd.index[(cnt_fd[["TC", "IM"]] == 3).all(axis=1)]
    m24 = m_fd[m_fd.PID.isin(sel24)].set_index("core")
    grid = pd.read_csv(rlb.DERIVED / "fdzs_grid.csv").pivot(index="ROI", columns="square", values="n").loc[m24.index]
    x_idx, y_idx = np.triu_indices(16, 1)

    def run_grid_item(mask_arr, sites_use, cid, label, regime):
        sub_m = m24[mask_arr]
        pids = sorted(sub_m.PID.unique())
        n = len(pids)
        all_idx = list(range(n))
        site_full, site_loo = {}, {}
        for site in sites_use:
            f = sub_m[sub_m.location == site]
            tab = np.stack([grid.loc[f[f.PID == p].index].to_numpy(float) for p in pids])
            tot = tab.sum(axis=2)
            full_est = 8.0 * (tab[:, :, x_idx] + tab[:, :, y_idx])
            half_est = 16.0 * tab
            v_full = np.mean((full_est - tot[:, :, None]) ** 2, axis=2)
            v_half = np.mean((half_est - tot[:, :, None]) ** 2, axis=2)
            f_res, _ = rlb.eval_grid_site_subset(tot, full_est, half_est, v_full, v_half, all_idx, "vc_blup")
            j_loo = {a: np.zeros(n) for a in arms}
            for omit in range(n):
                s_res, _ = rlb.eval_grid_site_subset(
                    tot, full_est, half_est, v_full, v_half, [k for k in all_idx if k != omit], "vc_blup"
                )
                for a in arms:
                    j_loo[a][omit] = float(np.mean(s_res["L2_RawMSE"][a]))
            site_full[site] = f_res["L2_RawMSE"]
            site_loo[site] = j_loo
        if len(sites_use) == 2:
            full_comb = {a: 0.5 * (site_full["TC"][a] + site_full["IM"][a]) for a in arms}
            loo_comb = {a: 0.5 * (site_loo["TC"][a] + site_loo["IM"][a]) for a in arms}
        else:
            s = sites_use[0]
            full_comb = site_full[s]
            loo_comb = site_loo[s]
        return extract_meta_and_verify(cid, n, full_comb, loo_comb, label, regime)

    records.append(
        run_grid_item(np.ones(len(m24), bool), ["TC", "IM"], "FDZS_grid_all24_both", "FDZS grid all24 (n=24)", "II")
    )
    records.append(
        run_grid_item(
            m24.single_lesion.to_numpy(bool),
            ["TC"],
            "FDZS_grid_single12_TC",
            "FDZS grid TC s12 (n=12)",
            "IV",
        )
    )

    order = [
        "CPTAC3_5mm2_systematic",
        "CPTAC3_5mm2_random",
        "PUCH_tumor_same10_tumour_b200",
        "PUCH_invasive_same16_tumour_b200",
        "NeoTRIP_n112_same_tumour_b200",
        "NeoTRIP_n112_same_tumour_spatial_knn200",
        "FDZS_TC_same24_tumour_b200",
        "FDZS_IM_same33_immune_b200",
        "FDZS_IM_same33_tumour_b200",
        "Zurich_cross51_tumour_b200",
        "FDZS_grid_all24_both",
        "FDZS_cross33_tumour_b200",
        "PUCH_cross16_tumour_b200",
        "FDZS_grid_single12_TC",
        "FDZS_IM_same_single18_tumour_b200",
    ]
    out_df = pd.DataFrame(records).set_index("cohort_id").loc[order].reset_index()
    out_df.to_csv(POS_DIR / "panel_d_ratio_jackknife.csv", index=False)
    print(f"[Verified] panel_d_ratio_jackknife.csv saved ({len(out_df)} rows; all estimates & MSE SEs match lopo_blup_results.csv <1e-10).")
    return out_df


def check_layout_overlaps(fig, name: str, margin_px: float = -0.5, min_font_pt: float = 7.45) -> None:
    """
    Programmatic visual QA via Agg renderer:
      1. Every visible text artist stays strictly inside the figure canvas.
      2. Zero bounding-box collisions among text artists across all axes/figure texts.
      3. Every visible text artist meets the minimum readable font threshold (>=7.5 pt).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_bbox = fig.get_window_extent(renderer)

    text_boxes = []
    clippings = []
    tiny_fonts = []
    all_axes = []
    for ax in fig.axes:
        all_axes.append(ax)
        all_axes.extend(getattr(ax, "child_axes", []))
    for ax_idx, ax in enumerate(all_axes):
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
            fs = float(art.get_fontsize())
            if fs < min_font_pt:
                tiny_fonts.append(f"  TINY FONT ({fs:.2f}pt) ax({ax_idx}) '{txt.replace(chr(10), ' / ')}'")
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
                    f"  CLIP ax({ax_idx}) '{txt.replace(chr(10), ' / ')}': x=[{bb.x0:.1f},{bb.x1:.1f}] y=[{bb.y0:.1f},{bb.y1:.1f}] vs canvas [{fig_bbox.x0:.0f},{fig_bbox.x1:.0f}]x[{fig_bbox.y0:.0f},{fig_bbox.y1:.0f}]"
                )
            text_boxes.append((ax_idx, txt.replace("\n", " / "), bb))

    for art in fig.texts:
        if art.get_visible() and art.get_text().strip():
            bb = art.get_window_extent(renderer)
            if bb.width > 0 and bb.height > 0:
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
                if inter / max(min_area, 1e-9) > 0.01:
                    overlaps.append(
                        f"  OVERLAP ax({ax_i}) '{txt_i}' <-> ax({ax_j}) '{txt_j}' ({inter:.1f} px², {100*inter/min_area:.1f}%)"
                    )

    if clippings or overlaps or tiny_fonts:
        msg = f"[{name}] QA issues: {len(clippings)} clipping(s), {len(overlaps)} overlap(s), {len(tiny_fonts)} tiny font(s):\n"
        msg += "\n".join(clippings[:15] + overlaps[:25] + tiny_fonts[:15])
        raise AssertionError(msg)
    print(f"[QA PASS] {name}: {len(text_boxes)} visible text boxes checked — 0 overlaps, 0 clippings, all fonts >= {min_font_pt:.1f} pt.")


def build_figure_1(panel_d_df: pd.DataFrame) -> None:
    """Generate enriched data-dense Figure1_TrackB.{pdf,svg,png} strictly from verified CSVs."""
    fr = pd.read_csv(EMP_DIR / "fixed_ref_role_swaps.csv")
    us = pd.read_csv(EMP_DIR / "undiluted_single_swaps.csv")
    sp = pd.read_csv(EMP_DIR / "single_vs_double_partitions.csv")
    cs = pd.read_csv(EMP_DIR / "cohort_summary.csv")
    puch_aud = pd.read_csv(EMP_DIR / "puch_discrepancy_audit.csv")
    blup_df = pd.read_csv(EMP_DIR / "lopo_blup_results.csv")
    spi = pd.read_csv(THY_DIR / "shared_partition_vs_indep.csv")

    fig = plt.figure(figsize=(15.4, 11.2), facecolor="white")
    outer = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[0.96, 1.22], height_ratios=[0.96, 1.26],
        left=0.125, right=0.988, top=0.945, bottom=0.055, wspace=0.36, hspace=0.26
    )

    # =========================================================================
    # PANEL A: Universal Multi-Cohort Role-Swap Comparator Flip (10 configs, 5 cohorts)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])

    fr_l2 = fr[fr["loss_type"].isin(["L2_RawMSE", "L2_MSE"])].set_index("cohort_id")
    c5_mare = fr.query('cohort_id == "CPTAC3_5mm2_random" and loss_type == "L1_MARE"').iloc[0]
    u5_mare = us.query('area_mm2 == 5 and strategy == "random" and metric == "L1_MARE_pct"').set_index("mode")
    n_s1_par = int(u5_mare.loc["undiluted_role_source1_swap", "scenarios_paradox_gain_up_error_worse"])
    n_s2_par = int(u5_mare.loc["undiluted_role_source2_swap", "scenarios_paradox_gain_up_error_worse"])
    n_scen = int(u5_mare.loc["undiluted_role_source1_swap", "n_scenarios"])

    panel_a_specs = [
        ("FDZS_grid_single12_TC", "FDZS grid TC s12 (n=12)"),
        ("FDZS_cross33_tumour_b200", "FDZS cross33 (n=33)"),
        ("Zurich_cross51_tumour_b200", "Zürich cross51 (n=51)"),
        ("PUCH_cross16_tumour_b200", "PUCH cross16 (n=16)"),
        ("NeoTRIP_n112_same_tumour_b200", "NeoTRIP b200 (n=112)"),
        ("PUCH_invasive_same16_tumour_b200", "PUCH inv. same16 (n=16)"),
        ("CPTAC3_5mm2_nearby", "CPTAC 5 mm² local (n=8)"),
        ("CPTAC3_2mm2_random", "CPTAC 2 mm² rand. (n=10)"),
        ("CPTAC3_5mm2_random", "CPTAC 5 mm² rand. (n=8)"),
        ("CPTAC3_5mm2_systematic", "CPTAC 5 mm² sys. (n=8)"),
    ]

    ax_a.axvline(0.0, color="#334155", lw=1.0, ls="--", zorder=1)
    # Subtle shaded zones: negative vs positive gain
    ax_a.axvspan(-145, 0, color="#FEF2F2", alpha=0.45, zorder=0)

    for yi, (cid, lbl) in enumerate(panel_a_specs):
        r = fr_l2.loc[cid]
        a_ref = float(r["A_single_true"])
        g_b = 100.0 * float(r["gain_B_true"]) / a_ref
        g_c = 100.0 * float(r["gain_C_mismatch_s2"]) / a_ref
        g_d = 100.0 * float(r["gain_D_swap_s1"]) / a_ref

        if yi == 0:
            # Vertically dodge the 3 closely spaced ICC=0 points so g_D < g_B < g_C is directly readable
            ax_a.plot([g_d, g_c], [yi, yi], color=C_SLATE_LIGHT, lw=1.6, zorder=2)
            ax_a.scatter(g_c, yi + 0.22, s=44, facecolor=C_TEAL, edgecolor="white", lw=0.65, marker="^", zorder=5)
            ax_a.scatter(g_b, yi, s=38, facecolor=C_BLUE, edgecolor="white", lw=0.65, marker="o", zorder=4)
            ax_a.scatter(g_d, yi - 0.22, s=42, facecolor=C_ORANGE, edgecolor="white", lw=0.65, marker="D", zorder=5)
        else:
            # Horizontal dumbbell connector between Swap S2 (g_C) and Swap S1 (g_D)
            ax_a.plot([g_c, g_d], [yi, yi], color=C_SLATE_LIGHT, lw=2.0, zorder=2)
            ax_a.scatter(g_b, yi, s=46, facecolor=C_BLUE, edgecolor="white", lw=0.7, marker="o", zorder=4)
            ax_a.scatter(g_c, yi, s=54, facecolor=C_TEAL, edgecolor="white", lw=0.7, marker="^", zorder=5)
            ax_a.scatter(g_d, yi, s=52, facecolor=C_ORANGE, edgecolor="white", lw=0.7, marker="D", zorder=5)

    # Compact motivating CPTAC L1 MARE callout card in guaranteed empty middle-right pocket
    mare_box = (
        "CPTAC 5 mm² rand. (L1 MARE):\n"
        f"Identical 2-slide err = {c5_mare['C_split_mismatch_s2']:.2f}%\n"
        f"Swap S1: {c5_mare['gain_D_swap_s1']:+.2f} pp ({n_s1_par}/{n_scen} paradox)\n"
        f"Swap S2: {c5_mare['gain_C_mismatch_s2']:+.2f} pp ({n_s2_par}/{n_scen} paradox)\n"
        f"True split: {c5_mare['gain_B_true']:+.2f} pp | P₂ = +{c5_mare['price_wrong_s2']:.2f} pp"
    )
    ax_a.text(
        476, 2.85, mare_box, ha="right", va="center", fontsize=7.6, color="#0F172A",
        linespacing=1.15,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor=C_NAVY, lw=0.9, alpha=0.97),
        zorder=6,
    )

    # Magnified mini-inset for row 0 (FDZS grid TC s12, ICC=0) making g_D < g_B < g_C unmistakably legible
    r_tc0 = fr_l2.loc["FDZS_grid_single12_TC"]
    a_tc0 = float(r_tc0["A_single_true"])
    gd_tc0 = 100.0 * float(r_tc0["gain_D_swap_s1"]) / a_tc0
    gb_tc0 = 100.0 * float(r_tc0["gain_B_true"]) / a_tc0
    gc_tc0 = 100.0 * float(r_tc0["gain_C_mismatch_s2"]) / a_tc0

    ax_a_ins = ax_a.inset_axes([0.44, 0.025, 0.53, 0.115])
    ax_a_ins.set_facecolor("#F0FDFA")
    ax_a_ins.plot([gd_tc0, gc_tc0], [0.46, 0.46], color=C_SLATE_LIGHT, lw=1.8, zorder=2)
    ax_a_ins.scatter(gd_tc0, 0.46, s=44, facecolor=C_ORANGE, edgecolor="white", lw=0.65, marker="D", zorder=4)
    ax_a_ins.scatter(gb_tc0, 0.46, s=42, facecolor=C_BLUE, edgecolor="white", lw=0.65, marker="o", zorder=4)
    ax_a_ins.scatter(gc_tc0, 0.46, s=48, facecolor=C_TEAL, edgecolor="white", lw=0.65, marker="^", zorder=5)
    ax_a_ins.text(gd_tc0, 0.72, f"g_D {gd_tc0:+.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_ORANGE, fontweight="bold")
    ax_a_ins.text(gb_tc0, 0.18, f"g_B {gb_tc0:+.1f}%", ha="center", va="top", fontsize=7.5, color=C_BLUE, fontweight="semibold")
    ax_a_ins.text(gc_tc0, 0.72, f"g_C {gc_tc0:+.1f}%", ha="center", va="bottom", fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax_a_ins.set_xlim(11.9, 16.0)
    ax_a_ins.set_ylim(-0.28, 1.25)
    ax_a_ins.set_xticks([])
    ax_a_ins.set_yticks([])
    for sp_side in ("top", "right", "bottom", "left"):
        ax_a_ins.spines[sp_side].set_visible(True)
        ax_a_ins.spines[sp_side].set_color(C_TEAL)
        ax_a_ins.spines[sp_side].set_linewidth(0.85)
    ax_a_ins.set_title("Zoom: FDZS grid TC (ICC=0, g_D < g_C)", loc="left", pad=2.5, fontsize=7.5, color=C_TEAL, fontweight="bold")
    ax_a.annotate(
        "", xy=(130, 0.10), xytext=(22, 0.0),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=C_TEAL, lw=0.9, ls="--"),
        zorder=5,
    )

    # Crisp callout for PUCH cross16 Zone III fake gain under Swap S1 (arrow & text separated to avoid diagonal bbox false overlap)
    r_px = fr_l2.loc["PUCH_cross16_tumour_b200"]
    gd_px = 100.0 * float(r_px["gain_D_swap_s1"]) / float(r_px["A_single_true"])
    gb_px = 100.0 * float(r_px["gain_B_true"]) / float(r_px["A_single_true"])
    ax_a.annotate(
        "", xy=(gd_px + 7, 3.05), xytext=(244, 5.45),
        arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.20", color=C_ORANGE, lw=0.95),
        zorder=6,
    )
    ax_a.text(
        248, 5.55, f"PUCH cross16: True {gb_px:+.0f}% → S1 {gd_px:+.0f}%",
        ha="left", va="center", fontsize=7.6, color=C_ORANGE, fontweight="bold", zorder=6,
    )

    ax_a.set_yticks(np.arange(len(panel_a_specs)))
    ax_a.set_yticklabels([s[1] for s in panel_a_specs], fontsize=8.2)
    ax_a.set_xlim(-145, 485)
    ax_a.set_ylim(-0.68, len(panel_a_specs) - 0.18)
    ax_a.set_xticks([-100, 0, 100, 200, 300, 400])
    ax_a.set_xlabel("Apparent split gain (% of single-specimen M1_raw MSE)", fontsize=9.2)
    ax_a.grid(axis="x", color=C_GRID, ls="--", alpha=0.45, lw=0.7, zorder=0)
    ax_a.set_title("Multi-cohort comparator flip (Swap S1 vs Swap S2)", loc="left", pad=22, fontsize=10.5)

    leg_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_BLUE, markeredgecolor="white", markersize=6.8, label="True split (g_B)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_TEAL, markeredgecolor="white", markersize=7.2, label="Swap S2 (g_C)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_ORANGE, markeredgecolor="white", markersize=6.6, label="Swap S1 (g_D)"),
    ]
    ax_a.legend(handles=leg_a, loc="upper left", bbox_to_anchor=(-0.02, 1.09), ncol=3, frameon=False, handletextpad=0.25, columnspacing=0.85, fontsize=8.0)

    # =========================================================================
    # PANEL B: Full 9-Cell Two-Way Partition Overlap (B1) + All-8 vs R=1 Collapse (B2)
    # =========================================================================
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], width_ratios=[1.58, 0.92], wspace=0.24)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])

    sp5 = sp.query('area_mm2 == 5').set_index(["strategy", "metric"])

    # 9 rows: 3 strategies (nearby, random, systematic) x 3 losses (L2 RelRMSE, L1 MARE, L2 RawRMSE)
    b1_rows = []
    y_b1 = []
    cur_yb = 0.0
    strat_blocks = [
        ("nearby", "Local / Nearby"),
        ("random", "Random"),
        ("systematic", "Systematic"),
    ]
    loss_order = [
        ("L2_RelRMSE_pct", "L2 RelRMSE", C_CRIMSON),
        ("L1_MARE_pct", "L1 MARE", C_BLUE),
        ("L2_RawRMSE", "L2 RawRMSE", C_NAVY),
    ]
    strat_spans = []
    for s_idx, (s_key, s_lbl) in enumerate(strat_blocks):
        if s_idx > 0:
            cur_yb += 0.55
        ys_this = []
        for l_key, l_lbl, base_col in loss_order:
            r = sp5.loc[(s_key, l_key)]
            p12 = 100.0 * float(r["p_one_given_two"])
            p21 = 100.0 * float(r["p_two_given_one"])
            # Reserve crimson STRICTLY for true direction reversals where P(1|2) < P(2|1)
            col = C_CRIMSON if (p12 < p21) else (C_NAVY if l_key == "L2_RawRMSE" else C_BLUE)
            b1_rows.append((f"{s_lbl.split(' ')[0]} · {l_lbl}", p12, p21, col, l_key))
            y_b1.append(cur_yb)
            ys_this.append(cur_yb)
            cur_yb += 1.0
        strat_spans.append((s_lbl, min(ys_this), max(ys_this), s_idx))

    y_b1 = np.array(y_b1)
    for s_lbl, ylo, yhi, s_idx in strat_spans:
        if s_idx % 2 == 1:
            ax_b1.axhspan(ylo - 0.42, yhi + 0.42, color="#F1F5F9", alpha=0.85, zorder=0)

    for yi, (lbl, p12, p21, col, l_key) in zip(y_b1, b1_rows):
        ax_b1.plot([p21, p12], [yi, yi], color=col, lw=2.0, alpha=0.8, zorder=2)
        ax_b1.scatter(p12, yi, s=56, facecolor=col, edgecolor="white", lw=0.8, zorder=4)
        ax_b1.scatter(p21, yi, s=50, facecolor="white", edgecolor=col, lw=1.6, zorder=3)
        p12_s = f"{p12:.3f}" if p12 > 99.95 else f"{p12:.1f}"
        ax_b1.text(104.0, yi, f"{p12_s} | {p21:.1f}", va="center", ha="left", fontsize=7.6, color=col, fontweight="semibold")

    ax_b1.text(104.0, max(y_b1) + 0.62, "P(1|2) | P(2|1) %", va="bottom", ha="left", fontsize=7.6, color="#334155", fontweight="bold")
    ax_b1.set_yticks(y_b1)
    ax_b1.set_yticklabels([r[0] for r in b1_rows], fontsize=8.0)
    ax_b1.set_xlim(22, 138)
    ax_b1.set_xticks([25, 50, 75, 100])
    ax_b1.set_ylim(-0.6, max(y_b1) + 1.05)
    ax_b1.set_xlabel(r"Overlap across $1.0017\times 10^{12}$ CPTAC partitions (%)", fontsize=8.8)
    ax_b1.grid(axis="x", color=C_GRID, ls="--", alpha=0.45, lw=0.7, zorder=0)
    ax_b1.set_title("Two-way overlap & RelRMSE reversal", loc="left", pad=22, fontsize=10.5)

    leg_b1 = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markeredgecolor="white", markersize=6.5, label="P(1|2)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_NAVY, markeredgewidth=1.5, markersize=6.5, label="P(2|1)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_CRIMSON, markeredgecolor="white", markersize=6.5, label="Flip: P(1|2) < P(2|1)"),
    ]
    ax_b1.legend(handles=leg_b1, loc="upper left", bbox_to_anchor=(-0.02, 1.09), ncol=3, frameon=False, handletextpad=0.25, columnspacing=0.75, fontsize=7.8)

    # Panel B2: All-8 Mismatched Pass Rate (CPTAC empirical R=100 vs Gaussian R=1 collapse)
    r100_shr = 100.0 * float(spi.query('model == "Gaussian_L2" and scenario == "cptac_random" and n_groups == 8 and R_replicates == 100').iloc[0]["p_all_shared_uncond"])
    r1_shr = 100.0 * float(spi.query('model == "Gaussian_L2" and scenario == "cptac_random" and n_groups == 8 and R_replicates == 1').iloc[0]["p_all_shared_uncond"])
    emp_sys = 100.0 * float(sp5.loc[("systematic", "L1_MARE_pct"), "all_improve_frac"])
    emp_rnd = 100.0 * float(sp5.loc[("random", "L1_MARE_pct"), "all_improve_frac"])
    emp_loc = 100.0 * float(sp5.loc[("nearby", "L1_MARE_pct"), "all_improve_frac"])

    b2_labels = [
        "Model L2\nR = 1",
        "Model L2\nR = 100",
        "CPTAC local\n(R = 100)",
        "CPTAC rand.\n(R = 100)",
        "CPTAC sys.\n(R = 100)",
    ]
    b2_vals = [r1_shr, r100_shr, emp_loc, emp_rnd, emp_sys]
    b2_cols = [C_CRIMSON, C_TEAL, C_ORANGE, C_BLUE, C_NAVY]
    yb2 = np.array([0.0, 1.0, 2.50, 3.50, 4.50])

    ax_b2.barh(yb2, b2_vals, height=0.58, color=b2_cols, alpha=0.90, edgecolor="none", zorder=2)
    ax_b2.axhline(1.75, color="#64748B", lw=0.85, ls=":", zorder=1)
    for yi, v in zip(yb2, b2_vals):
        if v >= 68:
            ax_b2.text(v - 3.0, yi, f"{v:.1f}%", va="center", ha="right", fontsize=8.0, color="white", fontweight="bold")
        else:
            ax_b2.text(v + 3.0, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, color=C_CRIMSON, fontweight="bold")

    ax_b2.text(98.5, 1.84, "Empirical (L1 MARE)", ha="right", va="bottom", fontsize=7.5, color="#334155", style="italic")
    ax_b2.text(98.5, 1.66, "Gaussian L2 shared", ha="right", va="top", fontsize=7.5, color="#334155", style="italic")

    ax_b2.set_yticks(yb2)
    ax_b2.set_yticklabels(b2_labels, fontsize=8.0)
    ax_b2.set_xlim(0, 106)
    ax_b2.set_xticks([0, 25, 50, 75, 100])
    ax_b2.set_ylim(-0.55, 5.10)
    ax_b2.set_xlabel("All-8 pass (%)", fontsize=9.0)
    ax_b2.grid(axis="x", color=C_GRID, ls="--", alpha=0.45, lw=0.7, zorder=0)
    ax_b2.set_title("Sign vacuity vs R=1", loc="left", pad=22, fontsize=10.3)

    # =========================================================================
    # PANEL C: Full 4-Zone (ICC_eq, eta) Phase Diagram (24 same-site + 6 cross-site = 30 strata)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[4.3, 1.15], hspace=0.32)
    ax_c = fig.add_subplot(gs_c[0])
    ax_c_out = fig.add_subplot(gs_c[1], sharex=ax_c)

    icc_grid = np.linspace(0.0, 0.96, 500)
    r_grid = icc_grid / (1.0 - icc_grid)
    b_c = 0.5 * (1.0 - r_grid)
    b_b = np.full_like(icc_grid, 0.5)
    b_d = 0.5 * (1.0 + 3.0 * r_grid)
    ymin_c, ymax_c = -0.45, 0.88

    # Shaded theoretical zones
    ax_c.fill_between(icc_grid, ymin_c, np.clip(b_c, ymin_c, ymax_c), color="#FEF3C7", alpha=0.50, zorder=0)
    ax_c.fill_between(icc_grid, np.clip(b_c, ymin_c, ymax_c), b_b, color="#DBEAFE", alpha=0.50, zorder=0)
    ax_c.fill_between(icc_grid, b_b, np.clip(b_d, b_b, ymax_c), color="#FCE7F3", alpha=0.45, zorder=0)
    ax_c.fill_between(icc_grid, np.clip(b_d, b_b, ymax_c), ymax_c, color="#E2E8F0", alpha=0.55, zorder=0)

    ax_c.plot(icc_grid, b_c, color=C_TEAL, lw=1.6, ls="-", zorder=2)
    ax_c.plot(icc_grid, b_b, color=C_NAVY, lw=1.6, ls="--", zorder=2)
    ax_c.plot(icc_grid, b_d, color=C_CRIMSON, lw=1.6, ls="-.", zorder=2)
    ax_c.axhline(0.0, color="#64748B", lw=0.8, ls=":", zorder=1)

    # Clean in-zone labels positioned strictly in guaranteed open pockets (zero curve crossings)
    ax_c.text(0.02, -0.34, "Zone I (+ + +)\nLow-ICC shrinkage", fontsize=7.8, color="#92400E", fontweight="bold", ha="left", va="center", linespacing=1.15)
    ax_c.text(0.84, 0.35, "Zone II (+ − +)\nComparator flip", fontsize=7.8, color=C_NAVY, fontweight="bold", ha="center", va="center", linespacing=1.15)
    ax_c.text(0.75, 0.72, "Zone III (− − +)\nSplit fails; Swap S1\nstill fakes gain", fontsize=7.8, color="#9D174D", fontweight="bold", ha="center", va="center", linespacing=1.12)
    ax_c.text(-0.025, 0.81, "Zone IV\n(− − −)", fontsize=7.6, color="#334155", fontweight="bold", ha="left", va="center", linespacing=1.12)

    cs_idx = cs.set_index("cohort_id")
    blup_d = blup_df.query('model_type == "vc_blup" and loss_type == "L2_RawMSE" and contrast == "D_BLUP"').set_index("cohort_id")
    puch_r = puch_aud.query('cohort_id == "PUCH_invasive_same16_tumour_b200"').iloc[0]

    def get_eta_eq(cid):
        if cid in puch_aud["cohort_id"].values:
            pr = puch_aud.query('cohort_id == @cid').iloc[0]
            return float(pr["ICC_eq"]), float(pr["pen_eq"] / pr["sigma_S2_eq"])
        row_c = cs_idx.loc[cid]
        icc_val = float(blup_d.loc[cid, "ICC_eq"]) if cid in blup_d.index else float(row_c["ICC_specimen"])
        eta_val = float(row_c["halving_penalty_L2"] / row_c["sigma_S2"])
        return icc_val, eta_val

    # PUCH 2D correction arrow (m_i-weighted ANOVA -> equal-patient), arced cleanly ABOVE eta=0 markers
    puch_x0, puch_y0 = float(puch_r["ICC_anova"]), float(puch_r["pen_roi_pooled"] / puch_r["sigma_S2_anova"])
    puch_x1, puch_y1 = float(puch_r["ICC_eq"]), float(puch_r["pen_eq"] / puch_r["sigma_S2_eq"])
    ax_c.scatter(puch_x0, puch_y0, s=54, facecolor="white", edgecolor=C_CRIMSON, lw=1.6, marker="s", zorder=5)
    ax_c.annotate(
        "", xy=(puch_x1 - 0.008, puch_y1 + 0.022), xytext=(puch_x0 + 0.008, puch_y0 + 0.022),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.45,head_width=0.24",
            color=C_CRIMSON, lw=1.8, connectionstyle="arc3,rad=-0.42"
        ),
        zorder=8
    )
    ax_c.annotate(
        f"PUCH weight fix\n({puch_x0:.2f}→{puch_x1:.2f})",
        xy=(0.5 * (puch_x0 + puch_x1), puch_y1 + 0.075), xytext=(0.58, 0.25),
        ha="center", va="bottom", fontsize=7.6, color=C_CRIMSON, fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=C_CRIMSON, lw=0.85, ls="--"), linespacing=1.10, zorder=8
    )

    # All 24 same-site empirical strata (shape = dataset; color = calibrated regime strictly!)
    # Shape: CPTAC=o, NeoTRIP=D, PUCH=s, FDZS=^, Zurich=h (bottom strip); off-scale=v
    # Color: Regime I (gain > 0)=C_NAVY, Regime II (cross-zero)=C_ORANGE, Regime III (cross-site)=C_CRIMSON, Regime IV (M0 lowest)=C_TEAL
    same_site_24 = [
        # CPTAC (6)
        ("CPTAC3_5mm2_random", "o", C_NAVY),
        ("CPTAC3_5mm2_systematic", "o", C_NAVY),
        ("CPTAC3_5mm2_nearby", "o", C_ORANGE),
        ("CPTAC3_2mm2_random", "o", C_NAVY),
        ("CPTAC3_2mm2_systematic", "o", C_NAVY),
        ("CPTAC3_2mm2_nearby", "o", C_NAVY),  # plotted as off-scale downward triangle (eta = -1.106)
        # NeoTRIP (4)
        ("NeoTRIP_n112_same_tumour_b200", "D", C_NAVY),
        ("NeoTRIP_n112_same_immune_b200", "D", C_NAVY),
        ("NeoTRIP_n112_same_tumour_spatial_knn200", "D", C_NAVY),
        ("NeoTRIP_n112_same_immune_spatial_knn200", "D", C_NAVY),
        # PUCH same-site (4)
        ("PUCH_invasive_same16_tumour_b200", "s", C_NAVY),
        ("PUCH_invasive_same16_immune_b200", "s", C_NAVY),
        ("PUCH_tumor_same10_tumour_b200", "s", C_NAVY),
        ("PUCH_tumor_same10_immune_b200", "s", C_ORANGE),
        # FDZS same-site TC/IM/grid (10)
        ("FDZS_TC_same24_tumour_b200", "^", C_ORANGE),
        ("FDZS_TC_same24_immune_b200", "^", C_ORANGE),
        ("FDZS_TC_same24_tumour_spatial_knn200", "^", C_ORANGE),
        ("FDZS_IM_same33_tumour_b200", "^", C_ORANGE),
        ("FDZS_IM_same33_immune_b200", "^", C_ORANGE),
        ("FDZS_IM_same_single18_tumour_b200", "^", C_TEAL),
        ("FDZS_grid_all24_both", "^", C_ORANGE),
        ("FDZS_grid_multi12_both", "^", C_ORANGE),
        ("FDZS_grid_single12_IM", "^", C_ORANGE),
        ("FDZS_grid_single12_TC", "^", C_TEAL),
    ]

    # NeoTRIP b200 -> knn200 vertical shift arrow
    nt_x0, nt_y0 = get_eta_eq("NeoTRIP_n112_same_tumour_b200")
    nt_x1, nt_y1 = get_eta_eq("NeoTRIP_n112_same_tumour_spatial_knn200")
    ax_c.annotate(
        "", xy=(nt_x1, nt_y1 + 0.025), xytext=(nt_x0, nt_y0 - 0.025),
        arrowprops=dict(arrowstyle="-|>,head_length=0.40,head_width=0.22", color=C_NAVY, lw=1.2, ls=":"), zorder=4
    )

    for cid, mkr, col in same_site_24:
        xv, yv = get_eta_eq(cid)
        if yv < ymin_c:
            # Explicit off-scale downward triangle at bottom boundary for CPTAC 2mm2 nearby (eta = -1.106)
            ax_c.scatter(xv, ymin_c + 0.032, s=58, facecolor=col, edgecolor="white", lw=0.8, marker="v", zorder=6)
        else:
            ax_c.scatter(xv, yv, s=52, facecolor=col, edgecolor="white", lw=0.8, marker=mkr, zorder=6)

    # Selective, crisp non-overlapping landmark labels (zero curve crossings, both M0-lowest strata explicitly marked!)
    landmark_annots = [
        ("CPTAC3_5mm2_random", "CPTAC 5 & 2 mm²\n(rand/sys)", (0.87, 0.12), "center", "bottom", C_NAVY),
        ("CPTAC3_5mm2_nearby", "CPTAC 5 mm²\nlocal", (0.955, -0.17), "right", "top", C_ORANGE),
        ("NeoTRIP_n112_same_tumour_spatial_knn200", "NeoTRIP knn\n(tum/imm)", (0.48, -0.25), "right", "center", C_NAVY),
        ("FDZS_TC_same24_tumour_spatial_knn200", "FDZS TC knn", (0.44, -0.39), "right", "center", C_ORANGE),
        ("FDZS_grid_single12_IM", "FDZS grid IM", (0.58, 0.44), "right", "center", C_ORANGE),
        ("FDZS_grid_all24_both", "FDZS grid\nall24 / multi12", (0.33, 0.34), "center", "bottom", C_ORANGE),
        ("FDZS_grid_single12_TC", "FDZS grid TC\n(ICC=0; M0)", (0.04, 0.20), "left", "bottom", C_TEAL),
        ("FDZS_IM_same_single18_tumour_b200", "FDZS IM s18 (M0)\n& all33", (0.16, -0.14), "center", "top", C_TEAL),
    ]
    for cid, txt, (tx, ty), ha, va, lcol in landmark_annots:
        xv, yv = get_eta_eq(cid)
        ax_c.annotate(
            txt, xy=(xv, yv), xytext=(tx, ty), ha=ha, va=va, fontsize=7.6, color="#1E293B",
            fontweight="semibold", linespacing=1.08,
            arrowprops=dict(arrowstyle="-", color=lcol, lw=0.75, shrinkA=1, shrinkB=4),
            zorder=7,
        )
    # Explicit off-scale label for CPTAC 2 mm^2 nearby (eta = -1.11), leader anchored strictly outside text!
    ax_c.annotate(
        "CPTAC 2 mm²\nlocal (η=−1.11)", xy=(0.865, ymin_c + 0.032), xytext=(0.66, -0.355),
        ha="left", va="center", fontsize=7.5, color=C_NAVY, fontweight="semibold", linespacing=1.06,
        arrowprops=dict(arrowstyle="-", color=C_NAVY, lw=0.8, shrinkA=2, shrinkB=4, connectionstyle="arc3,rad=0.14"), zorder=7
    )

    ax_c.set_xlim(-0.04, 0.97)
    ax_c.set_ylim(ymin_c, ymax_c)
    ax_c.set_ylabel("Finite-budget halving penalty η = (κ/2 − 1)ν", fontsize=9.1)
    ax_c.set_title("Hierarchical phase plane (24 same-site + 6 cross-site strata)", loc="left", pad=34, fontsize=10.5)
    plt.setp(ax_c.get_xticklabels(), visible=False)

    # Two-tier unambiguous legend: Row 1 = Cohort shapes (incl. Zürich & off-scale); Row 2 = Calibrated Regime colors
    leg_c_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=6.0, label="CPTAC"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=5.8, label="NeoTRIP"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=5.8, label="PUCH"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=6.2, label="FDZS-1"),
        Line2D([0], [0], marker="h", color="none", markerfacecolor=C_SLATE, markeredgecolor="white", markersize=6.4, label="Zürich"),
        Line2D([0], [0], marker="v", color="none", markerfacecolor=C_NAVY, markeredgecolor="white", markersize=6.2, label="Off-scale η"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_NAVY, markeredgecolor="white", markersize=6.0, label="Reg. I (gain)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_ORANGE, markeredgecolor="white", markersize=6.0, label="Reg. II (≈0)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_CRIMSON, markeredgecolor="white", markersize=6.0, label="Reg. III (cross)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_TEAL, markeredgecolor="white", markersize=6.0, label="Reg. IV (M0)"),
    ]
    ax_c.legend(
        handles=leg_c_handles, loc="upper left", bbox_to_anchor=(-0.02, 1.155), ncol=5,
        frameon=False, handletextpad=0.18, columnspacing=0.55, labelspacing=0.22, fontsize=7.5
    )

    # Bottom cross-site margin strip (6 cross-site strata: tumor filled, immune open; Zürich uses distinct hexagon 'h')
    ax_c_out.set_facecolor("#FFF7ED")
    cross_pairs = [
        ("Zurich_cross51_tumour_b200", "Zurich_cross51_immune_b200", "Zürich", "h", (0.33, 0.68), "right"),
        ("FDZS_cross33_tumour_b200", "FDZS_cross33_immune_b200", "FDZS cross", "^", (0.485, 0.72), "left"),
        ("PUCH_cross16_tumour_b200", "PUCH_cross16_immune_b200", "PUCH cross", "s", (0.74, 0.62), "left"),
    ]
    for cid_t, cid_i, sname, mkr, (tx, ty), ha in cross_pairs:
        icc_t, dt = float(blup_d.loc[cid_t, "ICC_eq"]), abs(float(blup_d.loc[cid_t, "site_mean_diff"]))
        icc_i, di = float(blup_d.loc[cid_i, "ICC_eq"]), abs(float(blup_d.loc[cid_i, "site_mean_diff"]))
        col_x = C_ORANGE if "Zurich" in cid_t else C_CRIMSON
        ax_c_out.scatter(icc_t, 0.72, s=54, facecolor=col_x, edgecolor="white", lw=0.8, marker=mkr, zorder=4)
        ax_c_out.scatter(icc_i, 0.24, s=50, facecolor="white", edgecolor=col_x, lw=1.6, marker=mkr, zorder=4)
        lbl = f"{sname}\n|Δ|={dt:.1f}/{di:.1f}"
        ax_c_out.annotate(
            lbl, xy=(icc_t, 0.72), xytext=(tx, ty), ha=ha, va="center", fontsize=7.5,
            color=col_x, fontweight="semibold", linespacing=1.08,
            arrowprops=dict(arrowstyle="-", color=col_x, lw=0.7, shrinkB=4), zorder=5
        )
    ax_c_out.text(0.00, 0.22, "● tumor   ○ immune", ha="left", va="center", fontsize=7.5, color="#475569", style="italic")
    ax_c_out.set_ylim(0.0, 1.05)
    ax_c_out.set_yticks([])
    ax_c_out.set_xlabel("Equal-patient specimen ICC (ICC_eq)", fontsize=9.2)
    ax_c_out.set_title("Outside exchangeable model: cross-site shifts (6 strata; |Δ| in pp)", loc="left", pad=4, fontsize=8.3, color=C_CRIMSON, fontweight="bold")
    ax_c_out.grid(axis="x", color="#FED7AA", ls="--", alpha=0.6, lw=0.7, zorder=0)

    # =========================================================================
    # PANEL D: 15-Row Multi-Regime Forest Plot (Raw G_raw vs Calibrated G_BLUP)
    # =========================================================================
    gs_d = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1, 1], width_ratios=[0.66, 1.34], wspace=0.06)
    ax_d1 = fig.add_subplot(gs_d[0])
    ax_d2 = fig.add_subplot(gs_d[1], sharey=ax_d1)

    # Compute y coordinates with clean gaps between the 4 regimes (15 rows total)
    y_coords = []
    cur_y = 0.0
    prev_reg = None
    regime_spans = {}
    for _, row in panel_d_df.iloc[::-1].iterrows():
        reg = row["regime"]
        if prev_reg is not None and reg != prev_reg:
            cur_y += 0.78
        y_coords.append(cur_y)
        regime_spans.setdefault(reg, []).append(cur_y)
        cur_y += 1.0
        prev_reg = reg
    y_coords = np.array(y_coords[::-1])

    reg_bg = {"I": "#EFF6FF", "II": "#FFF7ED", "III": "#FEF2F2", "IV": "#F0FDFA"}
    reg_titles = {
        "I": "I. Sustained gain (all 6 CIs > 0)",
        "II": "II. Calibration-dominated (cross-zero)",
        "III": "III. Cross-site shift (non-positive)",
        "IV": "IV. Near-zero ICC (M0 lowest RMSE)",
    }
    reg_tcols = {"I": C_NAVY, "II": C_ORANGE, "III": C_CRIMSON, "IV": C_TEAL}
    for reg, ys in regime_spans.items():
        y_lo, y_hi = min(ys) - 0.42, max(ys) + 0.42
        for ax_d in (ax_d1, ax_d2):
            ax_d.axhspan(y_lo, y_hi, color=reg_bg[reg], alpha=0.75, zorder=0)

    ax_d1.axvline(0.0, color="#334155", lw=0.95, ls="--", zorder=1)
    ax_d2.axvline(0.0, color="#334155", lw=0.95, ls="--", zorder=1)

    for idx, (_, row) in enumerate(panel_d_df.iterrows()):
        yi = y_coords[idx]
        reg = row["regime"]

        # Left column: Raw split gain (% of M1_raw MSE) with refined small hollow markers & crisp capped CI bars
        r_est, r_lo, r_hi = row["G_raw_pct"], row["G_raw_jlo"], row["G_raw_jhi"]
        x_lo_c, x_hi_c = max(-175.0, r_lo), min(42.0, r_hi)
        ax_d1.plot([x_lo_c, x_hi_c], [yi, yi], color=C_SLATE, lw=1.35, zorder=4)
        ax_d1.plot([x_lo_c, x_lo_c], [yi - 0.14, yi + 0.14], color=C_SLATE, lw=1.05, zorder=4)
        ax_d1.plot([x_hi_c, x_hi_c], [yi - 0.14, yi + 0.14], color=C_SLATE, lw=1.05, zorder=4)
        ax_d1.scatter(r_est, yi, s=15, facecolor="white", edgecolor=C_SLATE, lw=1.05, zorder=3)

        # Right column: Calibrated D_BLUP (% of M1_blup MSE) with exact refit ratio jackknife CI
        b_est, b_lo, b_hi = row["G_blup_pct"], row["G_blup_jlo"], row["G_blup_jhi"]
        if reg == "I":
            col, mkr = C_NAVY, "o"
        elif reg == "II":
            col, mkr = C_ORANGE, "o"
        elif reg == "III":
            col, mkr = C_CRIMSON, "s"
        else:
            col, mkr = C_TEAL, "D"

        ax_d2.plot([max(-14.5, b_lo), min(42.0, b_hi)], [yi, yi], color=col, lw=1.8, zorder=2)
        ax_d2.scatter(b_est, yi, s=46, facecolor=col, edgecolor="white", lw=0.75, marker=mkr, zorder=4)

        ax_d2.text(
            50.5, yi, f"{b_est:+.1f}% [{b_lo:+.1f}, {b_hi:+.1f}]",
            va="center", ha="left", fontsize=7.6, color=col,
            fontweight="bold" if reg in ("I", "III", "IV") else "normal"
        )

    ax_d2.text(50.5, max(y_coords) + 0.45, "G_BLUP [95% CI]", va="bottom", ha="left", fontsize=7.6, color="#334155", fontweight="bold")

    # Regime section headers with opaque white/band backing so the vertical x=0 line never cuts through text
    for reg, ys in regime_spans.items():
        y_top = max(ys) + 0.45
        ax_d2.text(
            -14.2, y_top, reg_titles[reg], va="bottom", ha="left", fontsize=7.7,
            color=reg_tcols[reg], fontweight="bold", style="italic",
            bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.96),
            zorder=6,
        )

    # Crisp counterexample badges shifted clear of CI right tips (b_hi <= +2.72% vs badge start at x = 6.2)
    puch_x_idx = panel_d_df.index[panel_d_df["cohort_id"] == "PUCH_cross16_tumour_b200"][0]
    puch_x_row = panel_d_df.loc[puch_x_idx]
    ax_d2.text(
        6.2, y_coords[puch_x_idx],
        f"P₂,BLUP=+{puch_x_row['pws2_blup_mse']:.1f} (CI crosses 0)",
        va="center", ha="left", fontsize=7.5, color=C_CRIMSON, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_CRIMSON, lw=0.75),
        zorder=6
    )

    tc_idx = panel_d_df.index[panel_d_df["cohort_id"] == "FDZS_grid_single12_TC"][0]
    tc_row = panel_d_df.loc[tc_idx]
    ax_d2.text(
        6.2, y_coords[tc_idx],
        f"M0 lowest ({tc_row['M0_rmse']:.1f} < {tc_row['M1_blup_rmse']:.1f})",
        va="center", ha="left", fontsize=7.5, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_TEAL, lw=0.75),
        zorder=6
    )

    im18_idx = panel_d_df.index[panel_d_df["cohort_id"] == "FDZS_IM_same_single18_tumour_b200"][0]
    im18_row = panel_d_df.loc[im18_idx]
    ax_d2.text(
        6.2, y_coords[im18_idx],
        f"M0 lowest ({im18_row['M0_rmse']:.2f} < {im18_row['M1_blup_rmse']:.2f})",
        va="center", ha="left", fontsize=7.5, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor=C_TEAL, lw=0.75),
        zorder=6
    )

    ax_d1.set_yticks(y_coords)
    ax_d1.set_yticklabels(panel_d_df["label"].tolist(), fontsize=8.0)
    ax_d1.set_xlim(-178, 44)
    ax_d1.set_xticks([-150, -75, 0, 30])
    ax_d1.set_ylim(min(y_coords) - 0.65, max(y_coords) + 1.05)
    ax_d1.set_xlabel("Raw G_raw (% M1_raw)", fontsize=8.8)
    ax_d1.grid(axis="x", color=C_GRID, ls="--", alpha=0.45, lw=0.7, zorder=0)
    ax_d1.set_title("Uncalibrated raw", loc="center", pad=10, fontsize=9.6, color=C_SLATE)

    ax_d2.set_xlim(-15.0, 91.5)
    ax_d2.set_xticks([-10, 0, 10, 20, 30])
    ax_d2.set_xlabel("Calibrated G_BLUP (% M1_blup, exact refit ratio jackknife 95% CI)", fontsize=8.8)
    ax_d2.grid(axis="x", color=C_GRID, ls="--", alpha=0.45, lw=0.7, zorder=0)
    ax_d2.set_title("15-config LOPO BLUP forest (vc_blup, L2 RawMSE)", loc="left", pad=10, fontsize=10.2, color=C_NAVY)
    plt.setp(ax_d2.get_yticklabels(), visible=False)
    ax_d2.tick_params(axis="y", length=0)

    # Bold Panel Letters A, B, C, D (14 pt, cohesive across Figures 1 to 5)
    fig.text(0.010, 0.980, "A", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.492, 0.980, "B", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.010, 0.545, "C", fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.492, 0.545, "D", fontsize=14, fontweight="bold", va="top", ha="left")

    # Strict programmatic QA before saving
    check_layout_overlaps(fig, "Figure1_TrackB")

    for ext in ("pdf", "svg", "png"):
        out_p = POS_DIR / f"Figure1_TrackB.{ext}"
        fig.savefig(out_p, dpi=300)
        assert out_p.exists() and out_p.stat().st_size > 10000, f"Output {out_p} missing or empty"
    plt.close(fig)
    print("[Saved] Figure1_TrackB.{pdf,svg,png}")


def main() -> None:
    if "--use-cached-ratio" in sys.argv and (POS_DIR / "panel_d_ratio_jackknife.csv").exists():
        panel_d_df = pd.read_csv(POS_DIR / "panel_d_ratio_jackknife.csv")
    else:
        panel_d_df = compute_panel_d_ratio_jackknife()
    build_figure_1(panel_d_df)
    print("[ALL PASS] Enriched Track B Figure 1 & 15-row ratio jackknife table generated and verified.")


if __name__ == "__main__":
    main()
