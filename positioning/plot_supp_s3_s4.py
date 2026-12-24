#!/usr/bin/env python3
"""Rebuild Track B Figures S3 and S4 from the five frozen CSVs, with 300 dpi Agg QA."""
import sys

sys.dont_write_bytecode = True

import os
from pathlib import Path
from unittest.mock import patch

POS = Path(__file__).resolve().parent
EMP = POS.parent / "empirical"
S3 = "FigureS3_TrackB_Spatial24_and_OLS_Comparison"
S4 = "FigureS4_TrackB_CPTAC_Partitions_and_FullCohort_Inventory"

# Avoid Matplotlib's temporary config directory in a read-only home. Read the
# existing font index outside the output directory, including on sandboxed Macs.
os.environ["MPLCONFIGDIR"] = str(POS)
import matplotlib as mpl

mpl.use("Agg")
with patch.object(mpl, "get_cachedir", return_value=str(Path.home() / ".matplotlib")):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd


NAVY, BLUE, SKY = "#004488", "#0072B2", "#56B4E9"
ORANGE, GOLD, CRIMSON = "#D55E00", "#E69F00", "#CC3311"
MAGENTA, TEAL, SLATE = "#AA3377", "#009E73", "#555555"
INK, DARK, GRID, BAND = "#0F172A", "#1E293B", "#CBD5E1", "#F1F5F9"
WIDTH, HEIGHT, DPI = 15.5 * 72, 11.2 * 72, 300

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelsize": 9.3, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#475569", "axes.linewidth": 0.85,
    "xtick.color": "#334155", "ytick.color": "#334155", "text.color": INK,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "svg.hashsalt": "RadioPath-TrackB-S3-S4", "savefig.dpi": DPI,
    "savefig.bbox": None, "axes.unicode_minus": True,
})


def canvas():
    fig = Figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


STRATEGIES = ["random", "systematic", "nearby"]
METRICS = {"L1_MARE_pct": "MARE", "L1_MARE_pct_indep": "MARE (ind.)",
           "L1_MAE_raw": "MAE", "L2_RelRMSE_pct": "Rel. RMSE", "L2_RawRMSE": "RMSE"}
MODES = {
    "diluted_all_assigned": "All · assigned",
    "diluted_all_orig_target": "All · original",
    "undiluted_2pert_assigned": "Two · assigned",
    "undiluted_2pert_orig_target": "Two · original",
    "undiluted_role_source1_swap": "Swap S1",
    "undiluted_role_source2_swap": "Swap S2",
    "undiluted_role_target_swap": "Swap target",
}


def fill(fig, x, y, w, h, color):
    fig.add_artist(Rectangle((x / WIDTH, 1 - (y + h) / HEIGHT), w / WIDTH, h / HEIGHT,
                             transform=fig.transFigure, facecolor=color, lw=0, zorder=0.5))


def value_cell(fig, x, y, w, h, val, hue, low):
    if pd.isna(val):
        fill(fig, x - w / 2, y - h / 2, w, h, BAND)
        center(fig, x, y, "–", 8, SLATE)
        return
    assert low <= val <= 1
    depth = 0.08 + 0.92 * (val - low) / (1 - low)
    rgb = 1 - depth * (1 - np.array(to_rgb(hue)))
    luminance = np.dot(((rgb + 0.055) / 1.055) ** 2.4, [0.2126, 0.7152, 0.0722])
    fill(fig, x - w / 2, y - h / 2, w, h, rgb)
    center(fig, x, y, f"{100 * val:.3f}", 8.25, "white" if luminance < 0.2 else INK)


def partitions(fig):
    t = pd.read_csv(EMP / "single_vs_double_partitions.csv")
    exact = t.exact_threshold_enumerated.eq(1)
    assert len(t) == 37 and exact.equals(t.n_patients.eq(8))
    assert t.groupby(["area_mm2", "subset", "n_patients"]).size().to_dict() == {
        (5, "all8", 8): 13, (2, "common8", 8): 12, (2, "all10", 10): 12}
    assert t.loc[exact, "unresolved_boundary"].eq(0).all()
    np.testing.assert_allclose(t.all_improve_frac, t.all_improve_count / t.total_partitions)
    for field, denominator in [("p_one_given_two", "two_accurate_count"),
                               ("p_two_given_one", "one_accurate_count")]:
        assert t[field].notna().equals(exact)
        np.testing.assert_allclose(t.loc[exact, field],
                                   t.loc[exact, "overlap_one_and_two_count"] / t.loc[exact, denominator])
    # One strategy × metric row per line. The 2 mm² all-10 subset has pass
    # probabilities only. Never turn its unenumerated overlaps into zeros.
    rows = [(s, m) for s in STRATEGIES for m in METRICS if m != "L1_MARE_pct_indep" or s == "random"]
    table = t.set_index(["strategy", "metric", "subset"], verify_integrity=True)
    columns = [(s, "all_improve_frac") for s in ("all8", "common8", "all10")]
    columns += [(s, field) for s in ("all8", "common8") for field in ("p_one_given_two", "p_two_given_one")]
    mat = np.full((len(rows), len(columns)), np.nan)
    for i, (strategy, metric) in enumerate(rows):
        for j, (subset, col) in enumerate(columns):
            index = (strategy, metric, subset)
            if index in table.index:
                mat[i, j] = table.at[index, col]
    assert np.isfinite(mat[:, :3]).sum() == len(t) and np.isfinite(mat[:, 3:]).sum() == 2 * exact.sum()
    heading(fig, 18, 22, "A", f"CPTAC mismatched partitions across {len(t)} sampling conditions")
    xs = [166, 220, 274, 336, 390, 452, 506]
    center(fig, 220, 44, "All groups improve (%)", 9, NAVY, True)
    center(fig, 421, 44, "Exact threshold overlap (%)", 9, DARK, True)
    rule(fig, 139, 52, 301, NAVY, 1.0)
    rule(fig, 309, 52, 533, TEAL, 1.0)
    label(fig, 18, 74, "Strategy", 8.1, SLATE, True)
    label(fig, 80, 74, "Metric", 8.1, SLATE, True)
    for x, area, sub in zip(xs, ["5 mm²", "2 mm²", "2 mm²"], ["All 8", "Common 8", "All 10"]):
        center(fig, x, 63, area, 8.3, NAVY, True)
        center(fig, x, 76, sub, 7.9, DARK)
    for x, text in [(363, "5 mm² · all 8"), (479, "2 mm² · common 8")]:
        center(fig, x, 63, text, 8.3, DARK, True)
        center(fig, x - 27, 76, "P(1 | 2)", 8.1, DARK)
        center(fig, x + 27, 76, "P(2 | 1)", 8.1, DARK)
    y, step = 86, 19.3
    for i, (strategy, metric) in enumerate(rows):
        if i and rows[i - 1][0] != strategy:
            y += 5
        if i == 0 or rows[i - 1][0] != strategy:
            count = sum(s == strategy for s, _ in rows)
            rule(fig, 18, y, 134)
            label(fig, 18, y + count * step / 2, strategy.capitalize(), 8.2, DARK, True)
        label(fig, 80, y + step / 2, METRICS[metric], 8.1)
        for j, x in enumerate(xs):
            value_cell(fig, x, y + step / 2, 52.7, step - 1.2, mat[i, j],
                       NAVY if j < 3 else "#00664F", 0.70 if j < 3 else 0.30)
        y += step
    label(fig, 18, 362, f"All {len(t)} rows have a pass rate. Exact overlap is available for {exact.sum()} rows with n = 8, "
          f"and was not enumerated for n = 10.", 8.1, DARK)
    label(fig, 18, 377, "1 and 2 denote one- and two-slide errors at or below their respective intact-cohort thresholds.", 8.1, DARK)
    label(fig, 18, 392, "MARE (ind.) uses independent draws. Dashes mark unavailable comparisons. Darker cells indicate higher rates.", 8.1, DARK)
    print(f"S4A | {len(t)} pass rates | {exact.sum()} exact pairs | {(~exact).sum()} unenumerated"
          f" | range {t.all_improve_frac.min():.3%} to {t.all_improve_frac.max():.3%}")


def swaps(fig):
    df = pd.read_csv(EMP / "undiluted_single_swaps.csv")
    fields = ["mode", "area_mm2", "strategy", "metric"]
    metrics = ["L1_MARE_pct", "L2_RelRMSE_pct", "L2_RawRMSE"]
    expected = pd.MultiIndex.from_product([list(MODES), [5, 2], STRATEGIES, metrics], names=fields)
    assert len(df) == len(expected) == 126 and not df.duplicated(fields).any()
    assert expected.difference(pd.MultiIndex.from_frame(df[fields])).empty
    assert df.n_scenarios.equals(df.area_mm2.map({5: 252, 2: 405}))
    np.testing.assert_allclose(df.delta_two_error, df.swapped_two - df.intact_two)
    np.testing.assert_allclose(df.delta_gain, df.swapped_gain - df.intact_gain)
    paradox = "scenarios_paradox_gain_up_error_worse"
    improved = "perturbed_groups_improved"
    assert df.n_perturbed_groups.eq(2 * df.n_scenarios).all()
    df["rate"] = 100 * df[paradox] / df.n_scenarios
    np.testing.assert_allclose(df.perturbed_groups_improved_pct, 100 * df[improved] / df.n_perturbed_groups)
    grouped = df.groupby(["mode", "area_mm2"])
    counts = grouped[[paradox, "n_scenarios", improved, "n_perturbed_groups"]].sum()
    heading(fig, 579, 22, "B", f"Single-slide swaps across seven evaluation modes ({len(df)} rows)")
    key(fig, 584, 43, "s", NAVY, "5 mm² · 252 swaps per slice", ms=5)
    key(fig, 730, 43, "s", ORANGE, "2 mm² · 405 swaps per slice", ms=5)
    label(fig, 873, 43, "Each swap perturbs two groups.", 8.2, DARK)
    label(fig, 579, 68, "Mode", 8.2, SLATE, True)
    center(fig, 660, 68, "mm²", 7.9, SLATE, True)
    top, step = 86, 17.85
    plots = []
    for x, title, num, den, field in [
        (681, "Swaps with paradox (%)", paradox, "n_scenarios", "rate"),
        (894, "Perturbed groups improved (%)", improved, "n_perturbed_groups", "perturbed_groups_improved_pct"),
    ]:
        center(fig, x + 76, 68, title, 8.5, DARK, True)
        center(fig, x + 183, 68, "Pooled", 7.9, SLATE, True)
        ax = axes(fig, x, top, 152, step * 14)
        ax.set(xlim=(0, 100), ylim=(13.5, -0.5), xticks=[0, 25, 50, 75, 100], yticks=[])
        grid(ax, "x")
        ax.spines["left"].set_visible(False)
        plots.append((ax, x + 183, num, den, field))
    for i, (mode, title) in enumerate(MODES.items()):
        if i:
            rule(fig, 579, top + 2 * i * step, 1096, lw=0.55)
        is_s2 = mode == "undiluted_role_source2_swap"
        label(fig, 579, top + (2 * i + 1) * step, title, 8.1, NAVY if is_s2 else DARK, True)
        for j, (area, hue) in enumerate([(5, NAVY), (2, ORANGE)]):
            row = 2 * i + j
            y = top + (row + 0.5) * step
            center(fig, 660, y, area, 8.1, hue, True)
            c = counts.loc[mode, area]
            slices = grouped.get_group((mode, area))
            for ax, x, num, den, field in plots:
                rate = 100 * c[num] / c[den]
                ax.barh(row, rate, height=0.56, color=hue, alpha=0.28, zorder=2)
                ax.scatter(slices[field], row + np.linspace(-0.39, 0.39, 9), s=3, color=hue,
                           linewidth=0.18, edgecolor="white", clip_on=False, zorder=3)
                center(fig, x, y, f"{rate:.2f}", 8.1, hue, True)
    for ax, *_ in plots:
        assert sum(len(c.get_offsets()) for c in ax.collections) == len(df)
    s1 = df.loc[df["mode"].eq("undiluted_role_source1_swap"), "rate"]
    s2 = counts.loc["undiluted_role_source2_swap"]
    zero = [f"{s2.at[a, paradox]:,}/{s2.at[a, 'n_scenarios']:,}" for a in [5, 2]]
    total = f"{s2[paradox].sum():,}/{s2.n_scenarios.sum():,}"
    assert total == "0/5,913"
    label(fig, 579, 362, f"Swap S2 had {zero[0]} and {zero[1]} paradoxes ({total} overall). "
          f"Swap S1 ranged from {s1.min():.1f}% to {s1.max():.1f}%.", 8.1, NAVY, True)
    label(fig, 579, 377, "A paradox means gain and two-slide error both rose. All includes unchanged groups. Two keeps only the swapped pair.", 8, DARK)
    label(fig, 579, 392, "Dots show each strategy × metric slice. Bars pool nine slices per area. Improvement means lower error with two slides.", 8, DARK)
    print(f"S4B | {len(df)} rows | S2 {zero} = {total} | S1 {s1.min():.2f}–{s1.max():.2f}%")


# Compose the tabular and graphical columns on the same grid, in printer's
# points from the top left. Only the data axes use statistical coordinates.
def axes(fig, x, y, w, h):
    return fig.add_axes([x / WIDTH, 1 - (y + h) / HEIGHT, w / WIDTH, h / HEIGHT])


def label(fig, x, y, s, size=8.2, color=INK, bold=False, align="left"):
    return fig.text(x / WIDTH, 1 - y / HEIGHT, str(s), fontsize=size, color=color,
                    va="center", ha=align, weight="bold" if bold else "normal")


def center(fig, x, y, s, *args, **kwargs):
    return label(fig, x, y, s, *args, align="center", **kwargs)


def heading(fig, x, y, letter, title):
    label(fig, x, y, letter, 14, INK, True)
    label(fig, x + 21, y, title, 10.5, INK, True)


def rule(fig, x, y, end, color=GRID, lw=0.7):
    fig.add_artist(Line2D([x / WIDTH, end / WIDTH], [1 - y / HEIGHT] * 2,
                          transform=fig.transFigure, color=color, lw=lw))


def key(fig, x, y, marker, color, title, *, hollow=False, ms=5.3, size=8.2):
    fig.add_artist(Line2D([x / WIDTH], [1 - y / HEIGHT], transform=fig.transFigure,
                          marker=marker, ms=ms, mec=color, mew=1.0,
                          mfc="white" if hollow else color, ls="none"))
    label(fig, x + max(8, ms / 2 + 5), y, title, size, DARK)


def grid(ax, axis="both"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, ls="--", lw=0.6, alpha=0.65)
    ax.tick_params(length=2.6, width=0.7, pad=3)


def rows_axis(fig, x, top, width, step, n, limits, ticks):
    ax = axes(fig, x, top, width, step * n)
    ax.set(ylim=(n - 0.5, -0.5), yticks=[], xlim=limits, xticks=ticks)
    ax.spines["left"].set_visible(False)
    for i in range(0, n, 4):
        ax.axhspan(i - 0.5, i + 1.5, color=BAND, lw=0, zorder=0)
    grid(ax, "x")
    if limits[0] < 0 < limits[1]:
        ax.axvline(0, color=SLATE, lw=0.8)
    return ax


def check_text(fig, name):
    """Inspect every nonempty visible Text descendant, including nested axes,
    ticks, legends, annotations and figure-level text, in one coordinate system.
    """
    assert isinstance(fig.canvas, FigureCanvasAgg) and fig.dpi == DPI
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes, clips, clashes = [], [], []
    for artist in fig.findobj(match=Text):
        s = artist.get_text().strip()
        if not artist.get_visible() or not s:
            continue
        assert artist.get_fontsize() >= 7.5, (s, artist.get_fontsize())
        box = artist.get_window_extent(renderer)
        if artist.get_bbox_patch() is not None:
            box = Bbox.union([box, artist.get_bbox_patch().get_window_extent(renderer)])
        assert np.isfinite(box.extents).all() and box.width > 0 and box.height > 0, s
        if not (fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)):
            clips.append((s, box.bounds))
        for t, other in boxes:
            if box.overlaps(other):
                clashes.append((s, t, box.bounds, other.bounds))
        boxes.append((s, box))
    print(f"{name} | Agg {DPI} dpi | {len(boxes)} text boxes | "
          f"{len(clashes)} overlaps | {len(clips)} canvas clippings")
    if not boxes or clips or clashes:
        raise AssertionError((name, clips, clashes))


def export(fig, name):
    check_text(fig, name)
    for fmt, meta in (("pdf", {"CreationDate": None, "ModDate": None}),
                      ("svg", {"Date": None}), ("png", {})):
        path = POS / f"{name}.{fmt}"
        fig.savefig(path, format=fmt, dpi=DPI, metadata=meta)
        assert path.stat().st_size > 10000, path


B200, KNN = "hypergeometric_b200", "spatial_knn_neighbors_200"
SAME, CROSS = "same_site_exchangeable", "cross_site_compartment"


def load_l2():
    src = pd.read_csv(EMP / "lopo_blup_results.csv")
    l2 = src.loc[src.loss_type.eq("L2_RawMSE")]
    models = []
    for model in ("vc_blup", "ols_lopo"):
        df = l2.loc[l2.model_type.eq(model)]
        contrasts = df.pivot(index="cohort_id", columns="contrast", values="est")
        m = df.loc[df.contrast.eq("D_BLUP")].set_index("cohort_id", verify_integrity=True).copy()
        assert len(m) == len(contrasts) == 69 and (m.M1_raw_full > 0).all()
        raw = contrasts.raw_split_gain.reindex(m.index)
        np.testing.assert_allclose(raw, m.M1_raw_full - m.M2_raw_split, rtol=1e-10)
        np.testing.assert_allclose(m.est, m.M1_blup_full - m.M2_blup_split, rtol=1e-10)
        m["raw"] = 100 * raw / m.M1_raw_full
        m["blup"] = 100 * m.est / m.M1_raw_full
        m["absorbed"] = 100 * (1 - m.est / raw.where(raw > 0))
        m["lowest"] = m.M0_LOPO < m[["M1_blup_full", "M2_blup_split"]].min(axis=1)
        models.append(m)
    vc, ols = models
    ols = ols.loc[vc.index]
    for col in ["n_patients", "unit", "sampler", "M1_raw_full"]:
        assert vc[col].equals(ols[col]), col
    vc["ols"] = ols.blup
    vc["gap"] = (vc.blup - vc.ols).abs()
    vc["absolute"] = (ols.M2_blup_rmse - vc.M2_blup_rmse).abs()
    for arm in ("M1", "M2"):
        col = arm + "_blup_rmse"
        vc[arm] = 100 * (1 - vc[col] / ols[col])
    return vc


def spatial_data(vc):
    # Cohort size is deliberately not a join key. Two Zürich cores fall below
    # the spatial budget, leaving 49 rather than 51 patients in each k-NN row.
    fields = ["dataset", "design_type", "lesion_stratum", "site_scope", "readout"]
    cols = ["n_patients", "raw", "blup", "absorbed", "lowest"]
    b, k = [vc.loc[vc.sampler.eq(s), fields + cols] for s in (B200, KNN)]
    all_imc = b.merge(k, on=fields, how="outer", suffixes=("_b", "_k"),
                      validate="one_to_one", indicator=True)
    assert len(b) == 28 and len(k) == 24 and not all_imc._merge.eq("right_only").any()
    all_imc["site"] = all_imc.site_scope.map({
        "FOV_unlabeled": "NeoTRIP", "TC": "FDZS TC", "IM": "FDZS IM",
        "TC_vs_IM": "FDZS TC/IM", "CENTER_vs_PERIPHERY": "Zürich",
        "tumor_vs_invasive": "PUCH", "invasive": "PUCH invasive", "tumor": "PUCH tumor",
    })
    all_imc["order"] = all_imc.site.map({s: i for i, s in enumerate([
        "NeoTRIP", "FDZS TC", "FDZS IM", "PUCH invasive", "PUCH tumor",
        "Zürich", "PUCH", "FDZS TC/IM"])})
    all_imc["lesion"] = all_imc.lesion_stratum.map(
        {"single_lesion": "single", "multi_lesion": "multiple"}).fillna("")
    all_imc["cell"] = all_imc.readout.str.removesuffix("_proportion").replace({"tumour": "tumor"}).str.capitalize()
    assert all_imc.order.notna().all() and set(all_imc.cell) == {"Tumor", "Immune"}
    all_imc["stratum"] = (all_imc.site + " " + all_imc.lesion).str.strip()
    all_imc["sub"] = all_imc.lesion.map({"": 0, "single": 1, "multiple": 2})
    all_imc = all_imc.sort_values(["order", "sub", "cell"], ascending=[True, True, False])
    pairs = all_imc.loc[all_imc._merge.eq("both")]
    assert pairs.design_type.value_counts().to_dict() == {SAME: 14, CROSS: 10}
    assert (pairs.n_patients_b.ne(pairs.n_patients_k) == pairs.site.eq("Zürich")).all()
    positive = all_imc.loc[all_imc[["absorbed_b", "absorbed_k"]].notna().any(axis=1)]
    return pairs, positive


def dumbbells(ax, left, right, color):
    # A slight vertical separation keeps both marks visible near equality.
    for i, (a, b) in enumerate(zip(left, right)):
        if np.isfinite(a) and np.isfinite(b):
            ax.plot([a, b], [i - 0.08, i + 0.08], color=color, lw=1.25, zorder=2)
    y = np.arange(len(left))
    ax.scatter(left, y - 0.08, s=28, facecolor="white", edgecolor=color, lw=1.2, zorder=3)
    ax.scatter(right, y + 0.08, s=20, marker="D", facecolor=color, edgecolor="white",
               lw=0.5, zorder=4)


def gains(fig, pairs):
    heading(fig, 18, 22, "A", f"Split gains under dispersed and spatial sampling in {len(pairs)} IMC strata")
    key(fig, 23, 42, "o", SLATE, "Dispersed b200", hollow=True)
    key(fig, 125, 42, "D", SLATE, "Contiguous k-NN 200")
    label(fig, 259, 42, "Gains as % of full-budget raw M₁ MSE", 8.3, DARK)
    step = 11.4
    for scope, title, top, rawlim, rawticks, blim, bticks in [
        (SAME, "Same site", 72, (20, 45), range(20, 46, 5), (-4, 32), range(0, 31, 5)),
        (CROSS, "Cross-site", 267, (-150, 35), [-140, -100, -60, -20, 0, 30], (-6, 3), range(-6, 4)),
    ]:
        part = pairs.loc[pairs.design_type.eq(scope)]
        y = top - 10
        label(fig, 18, y, f"{title} ({len(part)})", 8.4, DARK if scope == SAME else CRIMSON, True)
        center(fig, 124, y, "Readout", 7.8, SLATE, True)
        center(fig, 161, y, "n", 8, SLATE, True)
        center(fig, 272, y, "Raw gain  D_raw", 8.6, ORANGE, True)
        center(fig, 461, y, "Calibrated gain  D_BLUP", 8.6, NAVY, True)
        for i, r in enumerate(part.itertuples()):
            yy = top + (i + 0.5) * step
            label(fig, 18, yy, r.stratum, 7.9)
            center(fig, 124, yy, r.cell, 7.8, DARK)
            n = str(r.n_patients_b) if r.n_patients_b == r.n_patients_k else f"{r.n_patients_b}/{r.n_patients_k:.0f}"
            center(fig, 161, yy, n, 7.7, SLATE)
        raw = rows_axis(fig, 186, top, 172, step, len(part), rawlim, rawticks)
        bl = rows_axis(fig, 375, top, 172, step, len(part), blim, bticks)
        dumbbells(raw, part.raw_b, part.raw_k, ORANGE)
        dumbbells(bl, part.blup_b, part.blup_k, NAVY)
    print(f"S3A | {len(pairs)} pairs | higher spatial D_raw {(pairs.raw_k > pairs.raw_b).sum()}"
          f" | same/cross {sum(pairs.design_type == SAME)}/{sum(pairs.design_type == CROSS)}")


def absorption(fig, positive):
    both = positive.dropna(subset=["absorbed_b", "absorbed_k"])
    higher = int((both.absorbed_k > both.absorbed_b).sum())
    counts = positive[["absorbed_b", "absorbed_k"]].count()
    assert len(both) == 16 and tuple(counts) == (20, 17)
    heading(fig, 579, 22, "B", "Fraction of positive raw gain absorbed by calibration")
    key(fig, 584, 42, "o", TEAL, "Dispersed b200", hollow=True)
    key(fig, 685, 42, "D", TEAL, "Contiguous k-NN 200")
    label(fig, 818, 42, "Absorption = 100 × (1 − D_BLUP / D_raw)", 8.3, DARK)
    label(fig, 579, 62, "Stratum and readout", 8.1, DARK, True)
    for x, title in [(818, "Absorption (%)"), (945, "b200"), (995, "k-NN"), (1063, "M₀ lowest")]:
        center(fig, x, 62, title, 8.2, DARK, True)
    top, step = 72, 11.4
    ax = rows_axis(fig, 717, top, 202, step, len(positive), (-27, 115), range(-20, 101, 20))
    ax.axvline(100, color=SLATE, lw=0.8, ls=":")
    dumbbells(ax, positive.absorbed_b, positive.absorbed_k, TEAL)
    for i, r in enumerate(positive.itertuples()):
        y = top + (i + 0.5) * step
        cross = r.design_type == CROSS
        if i and positive.iloc[i - 1].design_type != r.design_type:
            rule(fig, 579, y - step / 2, 1097)
        label(fig, 579, y, f"{r.stratum} · {r.cell.lower()}", 7.9, CRIMSON if cross else INK)
        for x, val, raw in [(945, r.absorbed_b, r.raw_b), (995, r.absorbed_k, r.raw_k)]:
            txt = f"{val:.2f}".replace("-", "−") if np.isfinite(val) else ("n/a" if pd.isna(raw) else "D ≤ 0")
            center(fig, x, y, txt, 7.9, DARK if np.isfinite(val) else SLATE)
        winners = [s for s, win in (("b200", r.lowest_b), ("k-NN", r.lowest_k)) if pd.notna(win) and win]
        if winners:
            center(fig, 1063, y, "Both" if len(winners) == 2 else winners[0], 8.1, NAVY, True)
    label(fig, 579, 340, f"Spatial absorption was higher in {higher} of {len(both)} strata with positive raw gain under both samplers.",
          8.5, NAVY, True)
    label(fig, 579, 356, "M₀ lowest means lower LOPO MSE than both calibrated models. Values above 100% imply negative D_BLUP.", 8)
    label(fig, 579, 372, "PUCH has no same-site k-NN rows (n/a). Its cross-site immune gain is positive only under k-NN.", 8)
    label(fig, 579, 388, "Red labels denote cross-site strata. Zürich includes 51 patients under b200 and 49 under k-NN.", 8)
    print(f"S3B | positive b200/k-NN {counts.iloc[0]}/{counts.iloc[1]} | absorption higher {higher}/{len(both)}"
          f" | M0 lowest {positive.lowest_b.sum()}/{positive.lowest_k.sum()}")


def ranked_rmse(fig, vc):
    # The 6th and 7th differences both round to 1.89 in S6B. Rank on the
    # unrounded CSV values, not the order of the rounded table entries.
    ranked = vc.nlargest(15, "absolute")
    units = {"(cells/mm2)^2": "cells/mm²", "(nuclei/mm2)^2": "nuclei/mm²", "pp2": "pp"}
    assert len(ranked) == 15 and ranked.unit.isin(units).all()
    assert ranked[["M1", "M2"]].min().min() > 0 and ranked[["M1", "M2"]].max().max() < 8
    heading(fig, 18, 424, "C", "RMSE reduction with vc_blup relative to ols_lopo")
    label(fig, 18, 444, "Table S6B · Descriptive ranking by absolute M₂ RMSE difference in the original units.", 8.4, DARK)
    key(fig, 23, 461, "s", NAVY, "M₂ reduction")
    key(fig, 118, 461, "o", ORANGE, "M₁ reduction", hollow=True)
    label(fig, 222, 461, "Reduction = 100 × (RMSE of OLS − RMSE of VC) / RMSE of OLS", 8, DARK)
    top, step = 491, 16.55
    label(fig, 18, 480, "Rank", 7.6, SLATE, True)
    label(fig, 46, 480, "Configuration", 8, DARK, True)
    for x, txt in [(222, "RMSE unit"), (259, "n"), (293, "|ΔM₂|"), (400, "RMSE reduction (%)"),
                   (500, "M₁ %"), (536, "M₂ %")]:
        center(fig, x, 480, txt, 7.9, DARK, True)
    ax = rows_axis(fig, 321, top, 157, step, len(ranked), (0, 8), range(9))
    y = np.arange(len(ranked))
    ax.barh(y, ranked.M2, color=NAVY, height=0.45, zorder=2)
    ax.scatter(ranked.M1, y, s=25, facecolor="white", edgecolor=ORANGE,
               lw=1.15, clip_on=False, zorder=3)
    for i, (name, r) in enumerate(ranked.iterrows()):
        yy = top + (i + 0.5) * step
        center(fig, 28, yy, i + 1, 7.8, SLATE)
        label(fig, 46, yy, name, 7.7)
        center(fig, 222, yy, units[r.unit], 7.7, MAGENTA if r.unit == "pp2" else DARK)
        center(fig, 259, yy, r.n_patients, 8)
        center(fig, 293, yy, f"{r.absolute:.4f}", 7.7, DARK)
        center(fig, 500, yy, f"{r.M1:.2f}", 8)
        center(fig, 536, yy, f"{r.M2:.2f}", 8, NAVY, True)
    label(fig, 18, 773, "Density RMSE uses cells/mm² or nuclei/mm². IMC proportions use percentage points (pp).", 8.1, DARK)
    label(fig, 18, 788, "Ranking by the unscaled difference favors density readouts. The percentages compare models within a row.", 8.1, DARK)
    print(f"S3C | {len(ranked)} S6B rows | RMSE units {ranked.unit.map(units).value_counts().to_dict()}"
          f" | M2 reduction {ranked.M2.min():.3f} to {ranked.M2.max():.3f}%")


def concordance(fig, vc):
    small = vc.n_patients.le(18)
    heading(fig, 579, 424, "D", f"Calibrated split gains across all {len(vc)} L2 configurations")
    key(fig, 584, 445, "o", ORANGE, f"n ≤ 18  ({small.sum()})")
    key(fig, 676, 445, "D", NAVY, f"n > 18  ({(~small).sum()})", ms=4.5)
    label(fig, 771, 445, "Dashed line indicates equal gains. Both axes use % of raw M₁ MSE.", 8, DARK)
    ax = axes(fig, 624, 464, 469, 279)
    zoom = ax.inset_axes([0.594, 0.128, 0.375, 0.37])
    zone = (-1.35, 2.4)
    for plot, bounds, ticks in [(ax, (-10, 32), range(-10, 31, 5)), (zoom, zone, [-1, 0, 1, 2])]:
        plot.set(xlim=bounds, ylim=bounds, xticks=ticks, yticks=ticks)
        grid(plot)
        plot.plot(bounds, bounds, ls="--", color=SLATE, lw=1, zorder=1)
        for subset, color, shape in [(vc[small], ORANGE, "o"), (vc[~small], NAVY, "D")]:
            plot.scatter(subset.blup, subset.ols, s=31 if shape == "o" else 23,
                         c=color, marker=shape, edgecolor="white", lw=0.55, alpha=0.87, zorder=3)
    assert sum(len(c.get_offsets()) for c in ax.collections) == len(vc)
    assert vc[["blup", "ols"]].min().min() > -10 and vc[["blup", "ols"]].max().max() < 32
    ax.set_xlabel("Empirical Bayes (vc_blup)   D_BLUP (%)", labelpad=5)
    ax.set_ylabel("Unconstrained OLS (ols_lopo)   D_BLUP (%)", labelpad=5)
    ax.add_patch(Rectangle((zone[0], zone[0]), zone[1] - zone[0], zone[1] - zone[0],
                           facecolor="none", edgecolor=SLATE, lw=0.85, zorder=2))
    zoom.spines[["right", "top"]].set_visible(True)
    zoom.tick_params(labelsize=7.6)
    zoom.set_title("Near zero · same axes", fontsize=8.1, color=DARK, pad=4)
    ax.add_patch(Rectangle((0.022, 0.635), 0.575, 0.340, transform=ax.transAxes,
                           facecolor="white", edgecolor="none", alpha=1.0, zorder=2.5))
    ax.text(0.036, 0.93, "Absolute gap in D_BLUP (percentage points)", fontsize=8.5,
            color=DARK, weight="bold", transform=ax.transAxes, zorder=3)
    for i, (group, mask, color) in enumerate([("n ≤ 18", small, ORANGE), ("n > 18", ~small, NAVY)]):
        d = vc.loc[mask, "gap"]
        y = 0.86 - 0.061 * i
        ax.text(0.036, y, group, transform=ax.transAxes, color=color, weight="bold", fontsize=8.3, zorder=3)
        ax.text(0.132, y, f"Median {d.median():.3f}     Maximum {d.max():.3f}",
                transform=ax.transAxes, fontsize=8.3, zorder=3)
    for i, dataset in enumerate(["NeoTRIP-IMC", "Zurich-IMC"]):
        g = vc.loc[vc.dataset.eq(dataset)]
        ns = ", ".join(map(str, sorted(g.n_patients.unique())))
        title = dataset.split("-")[0].replace("Zurich", "Zürich")
        ax.text(0.036, 0.725 - 0.056 * i, f"{title} (n = {ns})     Maximum {g.gap.max():.3f}",
                fontsize=8, color=DARK, transform=ax.transAxes, zorder=3)
    out = vc.loc[vc.gap.idxmax()]
    assert out.name == "FDZS_IM_same_single18_tumour_b200"
    ax.annotate(f"FDZS IM · single lesion\nTumor, b200 (n = {out.n_patients})",
                xy=(out.blup, out.ols), xytext=(2.4, -6.7), ha="left", va="center",
                arrowprops=dict(arrowstyle="-", lw=0.85, color=ORANGE, shrinkB=4),
                bbox=dict(facecolor="white", edgecolor="none", pad=1.6, alpha=1.0),
                fontsize=7.9, color=DARK, zorder=5)
    label(fig, 579, 788, f"VC had lower out-of-fold M₂ RMSE in {(vc.M2 > 0).sum()}/{len(vc)} configurations, "
          f"including {(vc.loc[small, 'M2'] > 0).sum()}/{small.sum()} with n ≤ 18.", 8.3, NAVY, True)
    print(f"S3D | {len(vc)} configurations | n ≤ 18 / n > 18 {small.sum()}/{(~small).sum()}"
          f" | VC lower RMSE M2 {(vc.M2 > 0).sum()}, M1 {(vc.M1 > 0).sum()}")


def figure_s3():
    fig = canvas()
    vc = load_l2()
    pairs, positive = spatial_data(vc)
    gains(fig, pairs)
    absorption(fig, positive)
    ranked_rmse(fig, vc)
    concordance(fig, vc)
    return fig


def marker_scale(symbol):
    # Matplotlib scales the marker path, so equal s gives a triangle and a
    # circle different areas. Express each filled area in circle equivalents.
    if symbol == "o":
        return 1.0
    marker = MarkerStyle(symbol)
    polygon, = marker.get_path().to_polygons(marker.get_transform())
    x, y = polygon.T
    area = abs(x[:-1] @ y[1:] - y[:-1] @ x[1:]) / 2
    return (np.pi / 4) / area


def inventory(fig):
    df = pd.read_csv(EMP / "cohort_summary.csv")
    assert len(df) == 86 and df.cohort_id.is_unique and df.eligible_3plus.isin([0, 1]).all()
    # The two CPTAC designs share a source. TCGA contributes inventory records
    # only, with no identifiable between-specimen variance.
    df["source"] = df.dataset.str.split("-").str[0].replace({"Zurich": "Zürich"})
    colors = {"CPTAC": ORANGE, "FDZS": NAVY, "NeoTRIP": GOLD, "PUCH": MAGENTA, "Zürich": TEAL}
    assert df.source.value_counts().to_dict() == {
        "CPTAC": 20, "FDZS": 45, "NeoTRIP": 4, "PUCH": 8, "Zürich": 6, "TCGA": 3}
    tcga = df.loc[df.source.eq("TCGA")].set_index("dataset", verify_integrity=True)
    assert tcga.n_patients.to_dict() == {"TCGA-KIRC": 42, "TCGA-LUAD": 10, "TCGA-KIRP": 0}
    assert tcga[["ICC_specimen", "noise_to_S_ratio"]].isna().all().all()
    obs = df.loc[df.source.isin(colors)]
    assert obs.ICC_specimen.between(0, 1).all() and obs.noise_to_S_ratio.between(0.01, 10).all()
    np.testing.assert_allclose(obs.noise_to_S_ratio, obs.sigma_W2_full / obs.sigma_S2)
    samplers = {
        "random": ("^", "Random"), "systematic": ("v", "Systematic"), "nearby": ("h", "Nearby"),
        B200: ("o", "Dispersed b200"), "hypergeometric_b24": ("P", "Dispersed b24"),
        KNN: ("D", "Spatial k-NN 200"), "250um_squares_2vs1plus1": ("s", "250 µm squares"),
    }
    assert set(obs.sampler) == set(samplers)
    heading(fig, 18, 424, "C", f"Specimen ICC and sampling noise in the full inventory ({len(df)} rows)")
    label(fig, 18, 445, f"{len(obs)} strata from five datasets have both estimates.", 8.3, DARK)
    ax = axes(fig, 63, 462, 310, 250)
    ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10]
    ax.set(yscale="log", xlim=(-0.035, 1.02), ylim=(0.01, 10), xticks=np.arange(0, 1.01, 0.2))
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Specimen ICC", labelpad=4)
    ax.set_ylabel("Full-budget noise variance / specimen variance", labelpad=5)
    grid(ax)
    ax.axhline(1, color=SLATE, lw=0.8, ls=":")
    # Draw large bubbles first at the observed coordinates, without jitter.
    area = 2.0
    scales = {s: marker_scale(marker) for s, (marker, _) in samplers.items()}
    for r in obs.sort_values("n_patients", ascending=False).itertuples():
        hue = colors[r.source]
        ax.scatter(r.ICC_specimen, r.noise_to_S_ratio, marker=samplers[r.sampler][0],
                   s=area * scales[r.sampler] * r.n_patients, facecolor=hue if r.eligible_3plus else "none",
                   edgecolor="white" if r.eligible_3plus else hue,
                   linewidth=0.55 if r.eligible_3plus else 1, alpha=0.87, zorder=3)
    assert sum(len(c.get_offsets()) for c in ax.collections) + len(tcga) == len(df)

    label(fig, 394, 445, "Source", 8.2, DARK, True)
    center(fig, 482, 445, "Rows", 8, DARK, True)
    center(fig, 524, 445, "Eligible", 8, DARK, True)
    rule(fig, 394, 453, 545)
    for i, source in enumerate([*colors, "TCGA", "Total"]):
        y = 463 + 15 * i
        total = source == "Total"
        group = df if total else df.loc[df.source.eq(source)]
        if source in colors:
            key(fig, 398, y, "s", colors[source], source, ms=5)
        else:
            label(fig, 406, y, source, 8.2, DARK, total)
        if total:
            rule(fig, 394, y - 8, 545)
        center(fig, 482, y, len(group), 8.2, DARK, total)
        center(fig, 524, y, group.eligible_3plus.sum(), 8.2, DARK, total)

    label(fig, 394, 578, "Sampler", 8.2, DARK, True)
    center(fig, 524, 578, "Plotted", 8, DARK, True)
    rule(fig, 394, 586, 545)
    for i, (sampler, (marker, title)) in enumerate(samplers.items()):
        y = 596 + 15 * i
        key(fig, 398, y, marker, SLATE, title)
        center(fig, 524, y, obs.sampler.eq(sampler).sum(), 8.2, DARK)
    rule(fig, 394, 699, 545)
    key(fig, 398, 712, "o", SLATE, "Eligible for ≥3-specimen split")
    key(fig, 398, 728, "o", SLATE, "Ineligible", hollow=True)
    label(fig, 18, 758, "Patients per stratum", 8.1, DARK, True)
    for x, n in [(128, 10), (181, 50), (240, 112)]:
        key(fig, x, 758, "o", SLATE, str(n), ms=np.sqrt(area * n))
    label(fig, 282, 758, "Open symbols mark 6 two-specimen and 8 full-budget-only strata.", 8, DARK)
    label(fig, 18, 776, "Three TCGA rows lack both estimates. KIRC (42 patients) and LUAD (10) have one slide per patient.", 8.1, DARK)
    label(fig, 18, 791, "KIRP records image provenance only. The same patients can contribute to more than one stratum.", 8.1, DARK)
    print(f"S4C | {len(df)} rows | {len(obs)} plotted | {len(tcga)} TCGA without estimates"
          f" | {df.eligible_3plus.sum()} eligible | {len(samplers)} samplers")


def paper_audit(fig):
    papers = pd.read_csv(POS / "audited_papers.csv")
    assert len(papers) == 25 and papers.paper_id.is_unique
    heading(fig, 579, 424, "D", f"Evidence, sampling budgets and outcomes in {len(papers)} audited studies")
    breakdowns = [
        ("evidence_depth_tier", "Evidence depth", [
            ("full_text_or_pdf", "Full text", 22), ("abstract_only", "Abstract only", 3)]),
        ("budget_regime", "Budget regime", [
            ("increasing_area_or_units", "Increasing area or units", 15),
            ("observational_multi_unit", "Observational", 7),
            ("fixed_budget_within_slide", "Fixed within\nslide", 3),
            ("fixed_budget_cross_specimen", "Fixed across specimens", 0)]),
        ("reference_target_type", "Reference target type", [
            ("self_including_wsi_or_volume", "Self-including whole slide or volume", 10),
            ("self_including_composite_mean", "Composite\nmean", 2),
            ("no_target_dispersion_or_pairwise_only", "Dispersion only", 7),
            ("mixed_self_and_independent", "Mixed", 4),
            ("independent_held_out_or_external", "Strictly\nindependent", 2)]),
        ("error_metric_class", "Error metric class", [
            ("concordance_or_dispersion_only", "Concordance or dispersion", 13),
            ("loa_sd_or_repeatability_only", "LoA, SD or\nrepeatability", 4),
            ("distributional_or_probabilistic_only", "KL or Brier", 3),
            ("scalar_abs_or_sq_error", "Scalar error", 5)]),
    ]
    palette = [NAVY, BLUE, TEAL, GOLD, MAGENTA]
    for i, (field, title, categories) in enumerate(breakdowns):
        counts = papers[field].value_counts()
        assert counts.to_dict() == {code: n for code, _, n in categories if n}
        y = 447 + 58 * i
        label(fig, 579, y, title, 8.5, DARK, True)
        x = 579
        for (code, caption, _), color in zip(categories, palette):
            count = counts.get(code, 0)
            if not count:
                label(fig, 1097, y, f"{caption}   {count}", 8.3, NAVY, True, align="right")
                continue
            w = 518 * count / len(papers)
            fill(fig, x + 0.5, y + 9, w - 1, 17, color)
            center(fig, x + w / 2, y + 17.5, count, 8.6, INK if color in [GOLD, TEAL] else "white", True)
            center(fig, x + w / 2, y + 39, caption, 7.9, DARK)
            x += w

    years = papers.year_issue.value_counts().reindex(range(1993, 2027), fill_value=0)
    assert years.sum() == len(papers) and years.iloc[0] and years.iloc[-1]
    label(fig, 579, 678, "Studies by publication year", 8.5, DARK, True)
    ax = axes(fig, 616, 694, 481, 68)
    ax.set(xlim=(1992.3, 2026.7), ylim=(0, 3.25), xticks=range(1993, 2027, 3), yticks=range(4))
    ax.set_xticks(years.index, minor=True)
    ax.set_ylabel("Studies", fontsize=8.0, color=DARK, labelpad=4)
    ax.set_xlabel("Publication year", fontsize=8.0, color=DARK, labelpad=2)
    grid(ax, "y")
    ax.bar(years.index, years.values, width=0.76, color=NAVY)
    print(f"S4D | {len(papers)} studies | {len(breakdowns)} classifications | 1993–2026")


def figure_s4():
    fig = canvas()
    partitions(fig)
    swaps(fig)
    inventory(fig)
    paper_audit(fig)
    return fig


if __name__ == "__main__":
    export(figure_s3(), S3)
    export(figure_s4(), S4)
