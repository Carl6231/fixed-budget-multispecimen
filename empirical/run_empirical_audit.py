#!/usr/bin/env python3
"""Unified multi-cohort empirical validation script for RadioPath-Limits.

Read-only with respect to all original RadioPath-Limits and discovery_20261215
data tables. Compiles the local C++17 exact partition counter inside this
output directory (if needed) and writes strictly inside:
    empirical/

Deliverables written:
    1. single_vs_double_partitions.csv
    2. undiluted_single_swaps.csv
    3. cohort_summary.csv
    4. fixed_ref_role_swaps.csv
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, t as t_dist

EMP_DIR = Path(__file__).resolve().parent
DISC_DIR = EMP_DIR.parents[1]
ROOT_DIR = DISC_DIR.parent
RES_DIR = ROOT_DIR / "results"
DISC_RES = DISC_DIR / "results"
DERIVED = DISC_DIR / "derived"
PRIOR_ART = DISC_DIR / "prior_art"

CPP_SRC = EMP_DIR / "partition_overlap.cpp"
CPP_BIN = EMP_DIR / "partition_overlap"

TOL = 1e-9


def ensure_cpp_binary() -> Path:
    """Compile partition_overlap.cpp locally inside EMP_DIR if missing or older."""
    if not CPP_BIN.exists() or CPP_BIN.stat().st_mtime < CPP_SRC.stat().st_mtime:
        cxx = os.environ.get("CXX", "c++")
        subprocess.run(
            [cxx, "-std=c++17", "-O3", str(CPP_SRC), "-o", str(CPP_BIN)],
            check=True,
        )
    return CPP_BIN


# ---------------------------------------------------------------------------
# Helpers: statistics, jackknife, ANOVA variance components, independent abs
# ---------------------------------------------------------------------------
def jackknife_pair_matrix(mat: np.ndarray) -> dict:
    """Joint-delete patient-level jackknife on an (n, n) receiver x donor matrix.

    Diagonal entries are ignored. Deleting patient m removes m from BOTH the
    receiver set and the donor pool.
    """
    n = mat.shape[0]
    assert mat.shape == (n, n) and n >= 3
    eye = np.eye(n, dtype=bool)
    a = np.where(eye, 0.0, mat)
    per_pat = a.sum(axis=1) / (n - 1)
    est = float(per_pat.mean())
    tot = a.sum()
    row_s = a.sum(axis=1)
    col_s = a.sum(axis=0)
    loo = (tot - row_s - col_s) / ((n - 1) * (n - 2))
    assert np.isclose(loo.mean(), est, atol=1e-10, rtol=1e-10)
    se = float(np.sqrt(n - 1) * np.std(loo, ddof=0))
    hw = float(t_dist.ppf(0.975, n - 1) * se)
    return dict(
        est=est,
        ci_lo=est - hw,
        ci_hi=est + hw,
        per_pat=per_pat,
        loo=loo,
        se=se,
    )


def jackknife_vector(vec: np.ndarray) -> dict:
    """Leave-one-patient-out jackknife on a length-n patient vector."""
    n = len(vec)
    assert n >= 3
    est = float(vec.mean())
    loo = (vec.sum() - vec) / (n - 1)
    se = float(np.sqrt(n - 1) * np.std(loo, ddof=0))
    hw = float(t_dist.ppf(0.975, n - 1) * se)
    return dict(est=est, ci_lo=est - hw, ci_hi=est + hw, per_pat=vec, loo=loo, se=se)


def jackknife_from_loo(est: float, loo: np.ndarray) -> tuple[float, float]:
    """95% t-interval from exact leave-one-patient-out jackknife estimates."""
    n = len(loo)
    se = float(np.sqrt(n - 1) * np.std(loo, ddof=0))
    hw = float(t_dist.ppf(0.975, n - 1) * se)
    return est - hw, est + hw


def sign_stats(per_pat: np.ndarray, tol: float = 1e-12) -> tuple[int, int, float, float]:
    """Count strictly positive patients and exact two-sided binomial sign p-value."""
    n = len(per_pat)
    pos = int(np.sum(per_pat > tol))
    frac = pos / n
    pval = float(binomtest(pos, n, 0.5, alternative="two-sided").pvalue)
    return pos, n, frac, pval


def anova_vc_arrays(pids: np.ndarray, vals: np.ndarray) -> dict:
    """Unbiased 1-way random-effects ANOVA variance components (balanced or unbalanced)."""
    df = pd.DataFrame({"pid": pids, "val": vals})
    g = df.groupby("pid", sort=True)["val"]
    n_i = g.size().to_numpy(float)
    m_i = g.mean().to_numpy(float)
    N = float(n_i.sum())
    k = len(n_i)
    grand = float(df["val"].mean())
    ss_b = float(np.sum(n_i * (m_i - grand) ** 2))
    # Pure within-patient sum of squares
    centered = df["val"].to_numpy(float) - df.groupby("pid")["val"].transform("mean").to_numpy(float)
    ss_w = float(np.sum(centered ** 2))
    ms_b = ss_b / (k - 1)
    ms_w = ss_w / (N - k)
    m0 = (N - float(np.sum(n_i ** 2)) / N) / (k - 1)
    sigma_s2 = ms_w
    sigma_p2_raw = (ms_b - ms_w) / m0
    sigma_p2 = max(0.0, sigma_p2_raw)
    denom_raw = sigma_p2_raw + sigma_s2
    denom = sigma_p2 + sigma_s2
    icc_raw = sigma_p2_raw / denom_raw if denom_raw > 0 else np.nan
    icc = sigma_p2 / denom if denom > 0 else np.nan
    return dict(
        n_patients=k,
        n_specimens=int(N),
        mean_specimens_per_patient=N / k,
        grand_mean=grand,
        sigma_P2_raw=sigma_p2_raw,
        sigma_P2=sigma_p2,
        sigma_S2=sigma_s2,
        ICC_specimen_raw=icc_raw,
        ICC_specimen=icc,
    )


def pool_site_vcs(vcs: list[dict], n_patients: int, n_specimens: int) -> dict:
    """Pool site-specific ANOVA variance components consistently across sites.

    Computes both ICC_specimen_raw and ICC_specimen from the pooled variance
    components so that ICC_specimen and ICC_total share identical variance
    definitions and always satisfy ICC_total <= ICC_specimen.
    """
    grand = float(np.mean([v["grand_mean"] for v in vcs]))
    p2_raw = float(np.mean([v["sigma_P2_raw"] for v in vcs]))
    p2 = max(0.0, p2_raw)
    s2 = float(np.mean([v["sigma_S2"] for v in vcs]))
    denom_raw = p2_raw + s2
    denom = p2 + s2
    icc_raw = p2_raw / denom_raw if denom_raw > 0 else np.nan
    icc = p2 / denom if denom > 0 else np.nan
    return dict(
        n_patients=n_patients,
        n_specimens=n_specimens,
        mean_specimens_per_patient=n_specimens / n_patients,
        grand_mean=grand,
        sigma_P2_raw=p2_raw,
        sigma_P2=p2,
        sigma_S2=s2,
        ICC_specimen_raw=icc_raw,
        ICC_specimen=icc,
    )


def independent_abs_sum(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Exact E|x + z| over all 100x100 independent draw pairings (sorted cumsum)."""
    t_sorted = np.sort(z, axis=1)
    cs = np.c_[np.zeros(len(t_sorted)), np.cumsum(t_sorted, axis=1)]
    u = np.stack([np.searchsorted(b, -a) for a, b in zip(x, t_sorted)])
    neg = np.take_along_axis(cs, u, axis=1)
    return ((t_sorted.shape[1] - 2 * u) * x + cs[:, [-1]] - 2 * neg).mean(axis=1) / t_sorted.shape[1]


# ---------------------------------------------------------------------------
# Data loaders (strictly read-only)
# ---------------------------------------------------------------------------
def load_cptac3(area: int, strategy: str, patient_subset: list[str] | None = None):
    rows = pd.read_parquet(RES_DIR / "third_draws.parquet")
    pats = (
        pd.read_csv(RES_DIR / "third_patients.csv")
        .query('domain=="primary" and budget==@area and strategy==@strategy')
        .patient_id.sort_values()
        .tolist()
    )
    if patient_subset is not None:
        pats = sorted(set(pats) & set(patient_subset))
    rows = rows[
        (rows.domain == "primary")
        & (rows.strategy == strategy)
        & (rows.patient_id.isin(pats))
    ].sort_values(["patient_id", "slide_id", "repeat"])
    n = len(pats)
    full = rows[rows.mm2 == area]
    half = rows[rows.mm2 == area / 2]
    assert list(full.patient_id.drop_duplicates()) == pats
    assert full[["slide_id", "repeat", "reference"]].reset_index(drop=True).equals(
        half[["slide_id", "repeat", "reference"]].reset_index(drop=True)
    )
    ref = full.reference.to_numpy(float).reshape(n, 3, 100)[:, :, 0]
    F = (full["count"] / full["actual"]).to_numpy(float).reshape(n, 3, 100)
    H = (half["count"] / half["actual"]).to_numpy(float).reshape(n, 3, 100)
    return n, pats, ref, F, H


# ---------------------------------------------------------------------------
# TASK 1: Exact single-slide vs two-slide partition overlap on CPTAC-CCRCC
# ---------------------------------------------------------------------------
def run_task1_partitions() -> pd.DataFrame:
    print("[Task 1] Exact single-slide vs two-slide mismatched partition overlap...", flush=True)
    bin_path = ensure_cpp_binary()
    _, pats_5mm2, _, _, _ = load_cptac3(5, "random")
    assert len(pats_5mm2) == 8

    def score_triplets(n, ref_flat, F_flat, H_flat, metric):
        genuine = np.arange(3 * n).reshape(n, 3)
        foreign = np.asarray(
            [np.array(g) * 3 + s for g in combinations(range(n), 3) for s in product(range(3), repeat=3)]
        )
        all_sets = np.r_[genuine, foreign]
        ones, twos = [], []
        for k in range(3):
            a, b, t = np.roll(all_sets, k, axis=1).T
            y = ref_flat[t, None]
            if metric == "L1_MARE_pct":
                o = 50.0 * ((np.abs(F_flat[a] - y) + np.abs(F_flat[b] - y)) / y).mean(axis=1)
                w = 100.0 * (np.abs(0.5 * (H_flat[a] + H_flat[b]) - y) / y).mean(axis=1)
            elif metric == "L1_MARE_pct_indep":
                o = 50.0 * ((np.abs(F_flat[a] - y) + np.abs(F_flat[b] - y)) / y).mean(axis=1)
                w = 50.0 * independent_abs_sum(H_flat[a] - y, H_flat[b] - y) / y.ravel()
            elif metric == "L1_MAE_raw":
                o = 0.5 * (np.abs(F_flat[a] - y) + np.abs(F_flat[b] - y)).mean(axis=1)
                w = np.abs(0.5 * (H_flat[a] + H_flat[b]) - y).mean(axis=1)
            elif metric == "L2_RelRMSE_pct":
                o = 5000.0 * (((F_flat[a] - y) / y) ** 2 + ((F_flat[b] - y) / y) ** 2).mean(axis=1)
                w = 10000.0 * (((0.5 * (H_flat[a] + H_flat[b]) - y) / y) ** 2).mean(axis=1)
            elif metric == "L2_RawRMSE":
                o = 0.5 * ((F_flat[a] - y) ** 2 + (F_flat[b] - y) ** 2).mean(axis=1)
                w = ((0.5 * (H_flat[a] + H_flat[b]) - y) ** 2).mean(axis=1)
            else:
                raise ValueError(metric)
            ones.append(o)
            twos.append(w)
        return all_sets, np.mean(ones, axis=0), np.mean(twos, axis=0)

    configs = []
    # Area 5mm2 (n=8): all 3 strategies x 4 metrics + independent draws check for random
    for strat in ["random", "systematic", "nearby"]:
        metrics = ["L1_MARE_pct", "L1_MAE_raw", "L2_RelRMSE_pct", "L2_RawRMSE"]
        if strat == "random":
            metrics.insert(1, "L1_MARE_pct_indep")
        for m in metrics:
            configs.append((5, "all8", None, strat, m, True))
    # Area 2mm2 common 8 patients (apples-to-apples exact overlap at 2mm2)
    for strat in ["random", "systematic", "nearby"]:
        for m in ["L1_MARE_pct", "L1_MAE_raw", "L2_RelRMSE_pct", "L2_RawRMSE"]:
            configs.append((2, "common8", pats_5mm2, strat, m, True))
    # Area 2mm2 full n=10 cohort (exact DP sign counts + min/max bounds; B&B leaves >1e8)
    for strat in ["random", "systematic", "nearby"]:
        for m in ["L1_MARE_pct", "L1_MAE_raw", "L2_RelRMSE_pct", "L2_RawRMSE"]:
            configs.append((2, "all10", None, strat, m, False))

    records = []
    for area, subset_lbl, pat_sub, strat, metric, run_bb in configs:
        n, _, ref, F, H = load_cptac3(area, strat, pat_sub)
        all_sets, one, two = score_triplets(n, ref.ravel(), F.reshape(3 * n, 100), H.reshape(3 * n, 100), metric)
        orig_one, orig_two = one[:n], two[:n]
        for_sets, for_one, for_two = all_sets[n:], one[n:], two[n:]
        is_l2 = metric.startswith("L2_")
        fmt = (lambda v: float(np.sqrt(v))) if is_l2 else (lambda v: float(v))

        # Integer scaling with guaranteed headroom below int64 max
        max_v = max(float(np.max(one)), float(np.max(two)), 1.0)
        exp = max(0, min(8, int(np.floor(14 - np.log10(max_v * n)))))
        scale = 10 ** exp
        th1 = int(sum(round(float(v) * scale) for v in orig_one))
        th2 = int(sum(round(float(v) * scale) for v in orig_two))
        slack = 4 * n
        do_bb = 1 if run_bb else 0
        max_nodes = 500_000_000

        lines = [f"{n} {th1} {th2} {slack} {do_bb} {max_nodes}\n"]
        for (i, j, k), c1, c2 in zip(for_sets, for_one, for_two):
            lines.append(f"{i} {j} {k} {int(c1 > c2)} {round(float(c1) * scale)} {round(float(c2) * scale)}\n")
        res = subprocess.run([str(bin_path)], input="".join(lines), text=True, capture_output=True, check=True)
        vals = list(map(int, res.stdout.split()))
        ways, all_win, miss_one, miss_two, lo1, hi1, lo2, hi2, bb_status, nodes = vals[:10]
        cnt = vals[10:]

        real_pos = int(np.sum(orig_one > orig_two))
        f_pos = int(np.sum(for_one > for_two))
        if real_pos == n:
            match_sign = all_win
        elif real_pos == n - 1:
            match_sign = all_win + miss_one
        elif real_pos == n - 2:
            match_sign = all_win + miss_one + miss_two
        else:
            match_sign = -1

        r1, r2 = fmt(orig_one.mean()), fmt(orig_two.mean())
        w1, w2 = fmt(for_one.mean()), fmt(for_two.mean())
        min1, max1 = fmt(lo1 / (scale * n)), fmt(hi1 / (scale * n))
        min2, max2 = fmt(lo2 / (scale * n)), fmt(hi2 / (scale * n))

        if run_bb:
            assert bb_status == 1, f"B&B aborted unexpectedly for {area} {subset_lbl} {strat} {metric}"
            # Verify zero unresolved boundary partitions!
            assert cnt[0] == cnt[1] and cnt[2] == cnt[3] and cnt[4] == cnt[5], (
                f"Unresolved boundary cases for {area} {subset_lbl} {strat} {metric}: {cnt}"
            )
            assert cnt[6] == cnt[7] and cnt[8] == cnt[9] and cnt[10] == cnt[11]
            one_acc = cnt[0]
            two_acc = cnt[2]
            ov_12 = cnt[4]
            two_pos = cnt[6]
            one_pos = cnt[8]
            all3 = cnt[10]
            two_only = two_acc - ov_12
            p_1_g_2 = ov_12 / two_acc if two_acc > 0 else np.nan
            p_2_g_1 = ov_12 / one_acc if one_acc > 0 else np.nan
            one_ppm = 1e6 * one_acc / ways
            two_ppm = 1e6 * two_acc / ways
            ov_ppm = 1e6 * ov_12 / ways
        else:
            one_acc = two_acc = ov_12 = two_pos = one_pos = all3 = two_only = pd.NA
            p_1_g_2 = p_2_g_1 = one_ppm = two_ppm = ov_ppm = np.nan

        records.append(
            dict(
                area_mm2=area,
                subset=subset_lbl,
                n_patients=n,
                strategy=strat,
                metric=metric,
                real_positive_groups=real_pos,
                real_one=r1,
                real_two=r2,
                real_gain=r1 - r2,
                wrong_triplets_total=len(for_one),
                wrong_triplets_positive=f_pos,
                wrong_mean_one=w1,
                wrong_mean_two=w2,
                wrong_mean_gain=w1 - w2,
                min_partition_one=min1,
                max_partition_one=max1,
                min_partition_two=min2,
                max_partition_two=max2,
                total_partitions=ways,
                all_improve_count=all_win,
                all_improve_frac=all_win / ways,
                match_real_sign_count=match_sign,
                match_real_sign_frac=match_sign / ways if match_sign >= 0 else np.nan,
                exact_threshold_enumerated=int(run_bb),
                one_accurate_count=one_acc,
                one_accurate_per_million=one_ppm,
                two_accurate_count=two_acc,
                two_accurate_per_million=two_ppm,
                overlap_one_and_two_count=ov_12,
                overlap_per_million=ov_ppm,
                two_only_count=two_only,
                p_one_given_two=p_1_g_2,
                p_two_given_one=p_2_g_1,
                two_and_all_improve_count=two_pos,
                one_and_all_improve_count=one_pos,
                one_two_and_all_improve_count=all3,
                unresolved_boundary=0 if run_bb else pd.NA,
            )
        )

    df = pd.DataFrame(records)

    # Cross-check exact published / audited integers on primary 5mm2 random L1_MARE_pct
    p5 = df.query('area_mm2==5 and subset=="all8" and strategy=="random" and metric=="L1_MARE_pct"').iloc[0]
    assert int(p5["total_partitions"]) == 1_001_695_548_672
    assert int(p5["all_improve_count"]) == 980_527_289_472
    assert int(p5["one_accurate_count"]) == 1_455_718
    assert int(p5["two_accurate_count"]) == 642_330
    assert int(p5["overlap_one_and_two_count"]) == 641_529
    assert int(p5["two_only_count"]) == 801
    assert int(p5["two_and_all_improve_count"]) == 574_218

    # Cross-check against discovery_20261215/results/other_designs.csv
    od = pd.read_csv(DISC_RES / "other_designs.csv")
    for strat in ["random", "systematic", "nearby"]:
        ref_row = od.query('strategy==@strat and draws=="gain"').iloc[0]
        cur_row = df.query('area_mm2==5 and subset=="all8" and strategy==@strat and metric=="L1_MARE_pct"').iloc[0]
        assert int(cur_row["all_improve_count"]) == int(ref_row["all_positive"])
        assert abs(cur_row["real_one"] - ref_row["real_one"]) < TOL
        assert abs(cur_row["real_two"] - ref_row["real_two"]) < TOL

    # Cross-check 2mm2 all10 random against sign_specificity.csv
    ss = pd.read_csv(DISC_RES / "sign_specificity.csv").query('area==2 and mode=="gain"').iloc[0]
    cur2 = df.query('area_mm2==2 and subset=="all10" and strategy=="random" and metric=="L1_MARE_pct"').iloc[0]
    assert int(cur2["total_partitions"]) == int(ss["partitions"])
    assert int(cur2["all_improve_count"]) == int(ss["all_positive"])
    assert int(cur2["match_real_sign_count"]) == int(ss["at_least"])

    df.to_csv(EMP_DIR / "single_vs_double_partitions.csv", index=False)
    print(f"  PASS Task 1 ({len(df)} rows verified, zero unresolved boundary cases).", flush=True)
    return df


# ---------------------------------------------------------------------------
# TASK 2: Undiluted single-swap decomposition (252 at 5mm2, 405 at 2mm2)
# ---------------------------------------------------------------------------
def run_task2_undiluted_swaps() -> pd.DataFrame:
    print("[Task 2] Undiluted single-swap decomposition (removing untouched-group dilution)...", flush=True)
    ORDERS = list(permutations(range(3)))
    modes = [
        "diluted_all_assigned",
        "undiluted_2pert_assigned",
        "diluted_all_orig_target",
        "undiluted_2pert_orig_target",
        "undiluted_role_source1_swap",
        "undiluted_role_source2_swap",
        "undiluted_role_target_swap",
    ]
    rows = []
    for area in [5, 2]:
        for strat in ["random", "systematic", "nearby"]:
            n, _, ref, F, H = load_cptac3(area, strat)
            S = 3 * n
            ref_f = ref.ravel()
            F_f = F.reshape(S, 100)
            H_f = H.reshape(S, 100)
            M_f = 0.5 * (H_f[:, None, :] + H_f[None, :, :])  # (S, S, 100)
            triples = np.arange(S).reshape(n, 3)

            for metric in ["L1_MARE_pct", "L2_RelRMSE_pct", "L2_RawRMSE"]:
                is_l2 = metric.startswith("L2_")
                one_mat = np.empty((S, S), dtype=float)
                two_mat = np.empty((S, S, S), dtype=float)
                for tg in range(S):
                    y = ref_f[tg]
                    if metric == "L1_MARE_pct":
                        one_mat[:, tg] = 100.0 * np.abs(F_f - y).mean(axis=1) / y
                        two_mat[:, :, tg] = 100.0 * np.abs(M_f - y).mean(axis=2) / y
                    elif metric == "L2_RelRMSE_pct":
                        one_mat[:, tg] = 10000.0 * (((F_f - y) / y) ** 2).mean(axis=1)
                        two_mat[:, :, tg] = 10000.0 * (((M_f - y) / y) ** 2).mean(axis=2)
                    elif metric == "L2_RawRMSE":
                        one_mat[:, tg] = ((F_f - y) ** 2).mean(axis=1)
                        two_mat[:, :, tg] = ((M_f - y) ** 2).mean(axis=2)

                def gscore(src_s, tgt_s):
                    o = np.mean([one_mat[src_s[a], tgt_s[c]] for a, b, c in ORDERS])
                    w = np.mean([two_mat[src_s[a], src_s[b], tgt_s[c]] for a, b, c in ORDERS])
                    return o, w

                def role_scores(foreign_s, own1, own2, orig_s):
                    return dict(
                        role_s1=(
                            0.5 * (one_mat[foreign_s, own2] + one_mat[foreign_s, own1]),
                            0.5 * (two_mat[foreign_s, own1, own2] + two_mat[foreign_s, own2, own1]),
                            0.5 * (one_mat[orig_s, own2] + one_mat[orig_s, own1]),
                            0.5 * (two_mat[orig_s, own1, own2] + two_mat[orig_s, own2, own1]),
                        ),
                        role_s2=(
                            0.5 * (one_mat[own1, own2] + one_mat[own2, own1]),
                            0.5 * (two_mat[own1, foreign_s, own2] + two_mat[own2, foreign_s, own1]),
                            0.5 * (one_mat[own1, own2] + one_mat[own2, own1]),
                            0.5 * (two_mat[own1, orig_s, own2] + two_mat[own2, orig_s, own1]),
                        ),
                        role_tgt=(
                            0.5 * (one_mat[own1, foreign_s] + one_mat[own2, foreign_s]),
                            0.5 * (two_mat[own1, own2, foreign_s] + two_mat[own2, own1, foreign_s]),
                            0.5 * (one_mat[own1, orig_s] + one_mat[own2, orig_s]),
                            0.5 * (two_mat[own1, own2, orig_s] + two_mat[own2, own1, orig_s]),
                        ),
                    )

                intact = np.array([gscore(t, t) for t in triples])
                all_int = intact.mean(axis=0)
                rec = {m: [] for m in modes}

                for i, j in combinations(range(n), 2):
                    keep_mask = np.ones(n, dtype=bool)
                    keep_mask[[i, j]] = False
                    keep_sum = intact[keep_mask].sum(axis=0)
                    keep_wins = int(np.sum(intact[keep_mask, 0] > intact[keep_mask, 1]))
                    p2_int = 0.5 * (intact[i] + intact[j])
                    for a, b in product(range(3), repeat=2):
                        ti, tj = triples[i].copy(), triples[j].copy()
                        orig_i_s, orig_j_s = ti[a], tj[b]
                        ti[a], tj[b] = orig_j_s, orig_i_s
                        own_i = [x for idx, x in enumerate(triples[i]) if idx != a]
                        own_j = [x for idx, x in enumerate(triples[j]) if idx != b]

                        gi_as, gj_as = gscore(ti, ti), gscore(tj, tj)
                        all_as = (keep_sum + np.array(gi_as) + np.array(gj_as)) / n
                        p2_as = 0.5 * (np.array(gi_as) + np.array(gj_as))
                        w_as = int(gi_as[0] > gi_as[1]) + int(gj_as[0] > gj_as[1])
                        rec["diluted_all_assigned"].append(
                            (int(keep_wins + w_as == n), w_as, all_int[0], all_int[1], all_as[0], all_as[1])
                        )
                        rec["undiluted_2pert_assigned"].append(
                            (int(w_as == 2), w_as, p2_int[0], p2_int[1], p2_as[0], p2_as[1])
                        )

                        gi_ot, gj_ot = gscore(ti, triples[i]), gscore(tj, triples[j])
                        all_ot = (keep_sum + np.array(gi_ot) + np.array(gj_ot)) / n
                        p2_ot = 0.5 * (np.array(gi_ot) + np.array(gj_ot))
                        w_ot = int(gi_ot[0] > gi_ot[1]) + int(gj_ot[0] > gj_ot[1])
                        rec["diluted_all_orig_target"].append(
                            (int(keep_wins + w_ot == n), w_ot, all_int[0], all_int[1], all_ot[0], all_ot[1])
                        )
                        rec["undiluted_2pert_orig_target"].append(
                            (int(w_ot == 2), w_ot, p2_int[0], p2_int[1], p2_ot[0], p2_ot[1])
                        )

                        ri = role_scores(orig_j_s, own_i[0], own_i[1], orig_i_s)
                        rj = role_scores(orig_i_s, own_j[0], own_j[1], orig_j_s)
                        for rkey, mname in [
                            ("role_s1", "undiluted_role_source1_swap"),
                            ("role_s2", "undiluted_role_source2_swap"),
                            ("role_tgt", "undiluted_role_target_swap"),
                        ]:
                            si_o, si_w, ii_o, ii_w = ri[rkey]
                            sj_o, sj_w, ij_o, ij_w = rj[rkey]
                            w_r = int(si_o > si_w) + int(sj_o > sj_w)
                            rec[mname].append(
                                (
                                    int(w_r == 2),
                                    w_r,
                                    0.5 * (ii_o + ij_o),
                                    0.5 * (ii_w + ij_w),
                                    0.5 * (si_o + sj_o),
                                    0.5 * (si_w + sj_w),
                                )
                            )

                for m in modes:
                    arr = np.asarray(rec[m], dtype=float)
                    n_sc = len(arr)
                    n_pg = 2 * n_sc
                    sc_all = int(arr[:, 0].sum())
                    pg_imp = int(arr[:, 1].sum())
                    io, iw, so, sw = arr[:, 2], arr[:, 3], arr[:, 4], arr[:, 5]
                    err_worse = int(np.sum(sw > iw + 1e-12))
                    err_le = int(np.sum(sw <= iw + 1e-12))
                    if is_l2:
                        sc_int_gain = np.sqrt(io) - np.sqrt(iw)
                        sc_swp_gain = np.sqrt(so) - np.sqrt(sw)
                        gain_up = int(np.sum(sc_swp_gain > sc_int_gain + 1e-12))
                        paradox = int(np.sum((sc_swp_gain > sc_int_gain + 1e-12) & (sw > iw + 1e-12)))
                        m_io, m_iw = float(np.sqrt(io.mean())), float(np.sqrt(iw.mean()))
                        m_so, m_sw = float(np.sqrt(so.mean())), float(np.sqrt(sw.mean()))
                    else:
                        sc_int_gain = io - iw
                        sc_swp_gain = so - sw
                        gain_up = int(np.sum(sc_swp_gain > sc_int_gain + 1e-12))
                        paradox = int(np.sum((sc_swp_gain > sc_int_gain + 1e-12) & (sw > iw + 1e-12)))
                        m_io, m_iw = float(io.mean()), float(iw.mean())
                        m_so, m_sw = float(so.mean()), float(sw.mean())

                    if m == "undiluted_role_source2_swap":
                        # When Source 1 and Target are fixed, single error is unchanged,
                        # so gain can NEVER rise while two-slide error worsens.
                        assert paradox == 0, f"Unexpected paradox in source2 swap: {paradox}"

                    rows.append(
                        dict(
                            area_mm2=area,
                            n_patients=n,
                            strategy=strat,
                            metric=metric,
                            mode=m,
                            n_scenarios=n_sc,
                            n_perturbed_groups=n_pg,
                            scenarios_all_improve=sc_all,
                            scenarios_all_improve_pct=100.0 * sc_all / n_sc,
                            perturbed_groups_improved=pg_imp,
                            perturbed_groups_improved_pct=100.0 * pg_imp / n_pg,
                            scenarios_error_worse=err_worse,
                            scenarios_error_le_intact=err_le,
                            scenarios_gain_increased=gain_up,
                            scenarios_paradox_gain_up_error_worse=paradox,
                            intact_one=m_io,
                            intact_two=m_iw,
                            intact_gain=m_io - m_iw,
                            swapped_one=m_so,
                            swapped_two=m_sw,
                            swapped_gain=m_so - m_sw,
                            delta_two_error=m_sw - m_iw,
                            delta_gain=(m_so - m_sw) - (m_io - m_iw),
                        )
                    )

    df = pd.DataFrame(rows)
    # Cross-check exact match with one_swap_signs.csv and swap_roles.csv
    oss = pd.read_csv(DISC_RES / "one_swap_signs.csv")
    sr = pd.read_csv(DISC_RES / "swap_roles.csv").set_index(["area", "role"])
    for area in [5, 2]:
        q = df.query('area_mm2==@area and strategy=="random" and metric=="L1_MARE_pct"').set_index("mode")
        assert abs(q.loc["diluted_all_assigned", "swapped_one"] - sr.loc[(area, "assigned"), "one"]) < TOL
        assert abs(q.loc["diluted_all_assigned", "swapped_two"] - sr.loc[(area, "assigned"), "two"]) < TOL
        assert abs(q.loc["diluted_all_orig_target", "swapped_two"] - sr.loc[(area, "original_target"), "two"]) < TOL
        assert abs(q.loc["undiluted_role_source1_swap", "swapped_gain"] - sr.loc[(area, "first"), "gain"]) < TOL
        assert abs(q.loc["undiluted_role_source2_swap", "swapped_gain"] - sr.loc[(area, "second"), "gain"]) < TOL
        assert abs(q.loc["undiluted_role_target_swap", "swapped_gain"] - sr.loc[(area, "target"), "gain"]) < TOL
        # Symmetry: swapped_two identical for source1 vs source2 swap
        assert abs(
            q.loc["undiluted_role_source1_swap", "swapped_two"]
            - q.loc["undiluted_role_source2_swap", "swapped_two"]
        ) < TOL
    q5 = df.query('area_mm2==5 and strategy=="random" and metric=="L1_MARE_pct"').set_index("mode")
    assert int(q5.loc["diluted_all_assigned", "scenarios_all_improve"]) == int(
        oss.query('target=="assigned"')["all_improve"].sum()
    )
    assert int(q5.loc["diluted_all_orig_target", "scenarios_all_improve"]) == int(
        oss.query('target=="original_target"')["all_improve"].sum()
    )
    assert int(q5.loc["diluted_all_assigned", "scenarios_error_le_intact"]) == int(
        oss.query('target=="assigned"')["as_accurate"].sum()
    )
    assert int(q5.loc["diluted_all_orig_target", "scenarios_error_le_intact"]) == int(
        oss.query('target=="original_target"')["as_accurate"].sum()
    )

    df.to_csv(EMP_DIR / "undiluted_single_swaps.csv", index=False)
    print(f"  PASS Task 2 ({len(df)} rows verified against one_swap_signs.csv & swap_roles.csv).", flush=True)
    return df


# ---------------------------------------------------------------------------
# TASK 3 & 4: Cohort inventory, variance components, and Fixed-Ref Role Swaps
# ---------------------------------------------------------------------------
@lru_cache(None)
def hyper_pmf(y: int, N: int, b: int) -> np.ndarray:
    scale = comb(N, b)
    return np.array([comb(y, k) * comb(N - y, b - k) / scale for k in range(b + 1)], dtype=float)


def dot1d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b))


def matvec(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    # Avoid spurious macOS Accelerate BLAS matmul FP warnings on small matrices
    return np.sum(M * v[None, :], axis=1)


def summarize_benchmark_row(
    meta: dict,
    loss_type: str,
    unit: str,
    mats: dict[str, np.ndarray],
    e_vec: np.ndarray,
    e_loo: np.ndarray,
    is_l2_mse: bool,
) -> dict:
    """Summarize arms A-F, directional gains, and joint-delete jackknife 95% CIs."""
    jA = jackknife_pair_matrix(mats["A"])
    jB = jackknife_pair_matrix(mats["B"])
    jC = jackknife_pair_matrix(mats["C"])
    jD1 = jackknife_pair_matrix(mats["D1"])
    jD2 = jackknife_pair_matrix(mats["D2"])
    jF1 = jackknife_pair_matrix(mats["F1"])
    jF2 = jackknife_pair_matrix(mats["F2"])
    e_est = float(e_vec.mean())
    e_lo, e_hi = jackknife_from_loo(e_est, e_loo)

    # Gains (positive = split/own better than baseline)
    gB = jackknife_pair_matrix(mats["A"] - mats["B"])
    gC = jackknife_pair_matrix(mats["A"] - mats["C"])
    gD = jackknife_pair_matrix(mats["D1"] - mats["D2"])
    gF = jackknife_pair_matrix(mats["F1"] - mats["F2"])
    price_s2 = jackknife_pair_matrix(mats["C"] - mats["B"])

    # Own vs Population mean (joint-delete jackknife!)
    # Note: e_loo[m] is mean over i!=m of E_err(i; omitting m).
    # For A and B, their LOO mean over i!=m is jA['loo'][m] and jB['loo'][m] (exact!).
    vs_pop_A_est = e_est - jA["est"]
    vs_pop_A_loo = e_loo - jA["loo"]
    vs_pop_A_lo, vs_pop_A_hi = jackknife_from_loo(vs_pop_A_est, vs_pop_A_loo)
    vs_pop_A_pat = e_vec - jA["per_pat"]

    vs_pop_B_est = e_est - jB["est"]
    vs_pop_B_loo = e_loo - jB["loo"]
    vs_pop_B_lo, vs_pop_B_hi = jackknife_from_loo(vs_pop_B_est, vs_pop_B_loo)
    vs_pop_B_pat = e_vec - jB["per_pat"]

    posB, n, fracB, pB = sign_stats(gB["per_pat"])
    posC, _, fracC, pC = sign_stats(gC["per_pat"])
    posD, _, fracD, pD = sign_stats(gD["per_pat"])
    posF, _, fracF, pF = sign_stats(gF["per_pat"])
    pos_eA, _, frac_eA, p_eA = sign_stats(vs_pop_A_pat)
    pos_eB, _, frac_eB, p_eB = sign_stats(vs_pop_B_pat)

    rec = dict(
        **meta,
        loss_type=loss_type,
        unit=unit,
        A_single_true=jA["est"],
        A_ci_lo=jA["ci_lo"],
        A_ci_hi=jA["ci_hi"],
        B_split_true=jB["est"],
        B_ci_lo=jB["ci_lo"],
        B_ci_hi=jB["ci_hi"],
        C_split_mismatch_s2=jC["est"],
        C_ci_lo=jC["ci_lo"],
        C_ci_hi=jC["ci_hi"],
        D1_single_swap_s1=jD1["est"],
        D1_ci_lo=jD1["ci_lo"],
        D1_ci_hi=jD1["ci_hi"],
        D2_split_swap_s1=jD2["est"],
        D2_ci_lo=jD2["ci_lo"],
        D2_ci_hi=jD2["ci_hi"],
        E_pop_mean_loo=e_est,
        E_ci_lo=e_lo,
        E_ci_hi=e_hi,
        F1_single_wrong_target=jF1["est"],
        F2_split_wrong_target=jF2["est"],
        A_rmse=float(np.sqrt(max(0.0, jA["est"]))) if is_l2_mse else np.nan,
        B_rmse=float(np.sqrt(max(0.0, jB["est"]))) if is_l2_mse else np.nan,
        C_rmse=float(np.sqrt(max(0.0, jC["est"]))) if is_l2_mse else np.nan,
        D1_rmse=float(np.sqrt(max(0.0, jD1["est"]))) if is_l2_mse else np.nan,
        D2_rmse=float(np.sqrt(max(0.0, jD2["est"]))) if is_l2_mse else np.nan,
        E_rmse=float(np.sqrt(max(0.0, e_est))) if is_l2_mse else np.nan,
        F1_rmse=float(np.sqrt(max(0.0, jF1["est"]))) if is_l2_mse else np.nan,
        F2_rmse=float(np.sqrt(max(0.0, jF2["est"]))) if is_l2_mse else np.nan,
        gain_B_true=gB["est"],
        gain_B_ci_lo=gB["ci_lo"],
        gain_B_ci_hi=gB["ci_hi"],
        gain_B_pos_n=posB,
        gain_B_pos_frac=fracB,
        gain_B_sign_p=pB,
        gain_C_mismatch_s2=gC["est"],
        gain_C_ci_lo=gC["ci_lo"],
        gain_C_ci_hi=gC["ci_hi"],
        gain_C_pos_n=posC,
        gain_C_pos_frac=fracC,
        gain_C_sign_p=pC,
        gain_D_swap_s1=gD["est"],
        gain_D_ci_lo=gD["ci_lo"],
        gain_D_ci_hi=gD["ci_hi"],
        gain_D_pos_n=posD,
        gain_D_pos_frac=fracD,
        gain_D_sign_p=pD,
        gain_F_wrong_target=gF["est"],
        gain_F_ci_lo=gF["ci_lo"],
        gain_F_ci_hi=gF["ci_hi"],
        gain_F_pos_n=posF,
        gain_F_pos_frac=fracF,
        gain_F_sign_p=pF,
        price_wrong_s2=price_s2["est"],
        price_wrong_s2_ci_lo=price_s2["ci_lo"],
        price_wrong_s2_ci_hi=price_s2["ci_hi"],
        own_single_vs_pop=vs_pop_A_est,
        own_single_vs_pop_ci_lo=vs_pop_A_lo,
        own_single_vs_pop_ci_hi=vs_pop_A_hi,
        own_single_vs_pop_pos_n=pos_eA,
        own_single_vs_pop_pos_frac=frac_eA,
        own_single_vs_pop_sign_p=p_eA,
        own_split_vs_pop=vs_pop_B_est,
        own_split_vs_pop_ci_lo=vs_pop_B_lo,
        own_split_vs_pop_ci_hi=vs_pop_B_hi,
        own_split_vs_pop_pos_n=pos_eB,
        own_split_vs_pop_pos_frac=frac_eB,
        own_split_vs_pop_sign_p=p_eB,
    )
    return rec


def run_tasks3_and_4() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[Tasks 3 & 4] Multi-cohort inventory, variance components, and Fixed-Ref Role Swaps...", flush=True)
    cohort_rows: list[dict] = []
    bench_rows: list[dict] = []
    ORDERS3 = list(permutations(range(3)))

    def make_cohort_row(
        cohort_id, dataset, modality, design_type, eligible_3plus, lesion_stratum, site_scope,
        readout, sampler, budget, unit, vc, w2_full, w2_half, source_path, notes="", site_mean_diff=np.nan
    ):
        hr = w2_half / w2_full if (np.isfinite(w2_full) and w2_full > 0 and np.isfinite(w2_half)) else np.nan
        pen = 0.5 * w2_half - w2_full if (np.isfinite(w2_full) and np.isfinite(w2_half)) else np.nan
        s2 = vc["sigma_S2"]
        p2 = vc["sigma_P2"]
        n_to_s = w2_full / s2 if (np.isfinite(w2_full) and np.isfinite(s2) and s2 > 0) else np.nan
        p_to_s = p2 / s2 if (np.isfinite(p2) and np.isfinite(s2) and s2 > 0) else np.nan
        icc_tot = p2 / (p2 + s2 + w2_full) if (np.isfinite(p2) and np.isfinite(s2) and np.isfinite(w2_full) and (p2 + s2 + w2_full) > 0) else np.nan
        if np.isfinite(icc_tot) and np.isfinite(vc["ICC_specimen"]):
            assert icc_tot <= vc["ICC_specimen"] + 1e-12, (cohort_id, icc_tot, vc["ICC_specimen"])
        rec = dict(
            cohort_id=cohort_id,
            dataset=dataset,
            modality=modality,
            design_type=design_type,
            eligible_3plus=int(eligible_3plus),
            lesion_stratum=lesion_stratum,
            site_scope=site_scope,
            readout=readout,
            sampler=sampler,
            budget=budget,
            unit=unit,
            n_patients=vc["n_patients"],
            n_specimens=vc["n_specimens"],
            mean_specimens_per_patient=vc["mean_specimens_per_patient"],
            grand_mean=vc["grand_mean"],
            site_mean_diff=site_mean_diff,
            sigma_P2_raw=vc["sigma_P2_raw"],
            sigma_P2=p2,
            sigma_S2=s2,
            sigma_W2_full=w2_full,
            sigma_W2_half=w2_half,
            halving_ratio=hr,
            halving_penalty_L2=pen,
            noise_to_S_ratio=n_to_s,
            patient_to_S_ratio=p_to_s,
            ICC_specimen_raw=vc["ICC_specimen_raw"],
            ICC_specimen=vc["ICC_specimen"],
            ICC_total=icc_tot,
            source_path=source_path,
            notes=notes,
        )
        cohort_rows.append(rec)
        return rec

    # -----------------------------------------------------------------------
    # 1. CPTAC-CCRCC 3-specimen H&E (5 mm² n=8 and 2 mm² n=10, 3 strategies)
    # -----------------------------------------------------------------------
    for area in [5, 2]:
        for strat in ["random", "systematic", "nearby"]:
            n, pats, ref, F, H = load_cptac3(area, strat)
            pids_arr = np.repeat(np.arange(n), 3)
            vc = anova_vc_arrays(pids_arr, ref.ravel())
            w2_full = float(np.mean(((F - ref[:, :, None]) ** 2).mean(axis=2).mean(axis=1)))
            w2_half = float(np.mean(((H - ref[:, :, None]) ** 2).mean(axis=2).mean(axis=1)))
            cid = f"CPTAC3_{area}mm2_{strat}"
            c_rec = make_cohort_row(
                cid, "CPTAC-CCRCC-3", "H&E_WSI", "same_site_exchangeable", True, "primary_renal", "whole_tumor",
                "nuclear_density", strat, f"{area}mm2", "nuclei/mm2", vc, w2_full, w2_half,
                "results/third_draws.parquet",
                notes="3 distinct slides/patient; 100 cached draws at full and half area"
            )

            # Benchmark matrices for L1 MARE (%), L1 MAE (nuclei/mm2), L2 RelMSE (%^2), L2 RawMSE ((nuclei/mm2)^2)
            loss_specs = [
                ("L1_MARE", "pct", False),
                ("L1_MAE", "nuclei/mm2", False),
                ("L2_RelMSE", "pct2", True),
                ("L2_RawMSE", "(nuclei/mm2)^2", True),
            ]
            mats_all = {
                ls[0]: {k: np.zeros((n, n)) for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]}
                for ls in loss_specs
            }
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    acc = {ls[0]: {k: 0.0 for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]} for ls in loss_specs}
                    for s1, s2, tg in ORDERS3:
                        y = ref[i, tg]
                        a = F[i, s1]
                        b_est = 0.5 * (H[i, s1] + H[i, s2])
                        c_est = 0.5 * (H[i, s1][None, :] + H[j, :, :])
                        d1_est = F[j, :, :]
                        d2_est = 0.5 * (H[j, :, :] + H[i, s2][None, :])
                        yj = ref[j, :][:, None]

                        # L1 MAE raw
                        eA_r = float(np.abs(a - y).mean())
                        eB_r = float(np.abs(b_est - y).mean())
                        eC_r = float(np.abs(c_est - y).mean())
                        eD1_r = float(np.abs(d1_est - y).mean())
                        eD2_r = float(np.abs(d2_est - y).mean())
                        eF1_r = float(np.abs(a[None, :] - yj).mean())
                        eF2_r = float(np.abs(b_est[None, :] - yj).mean())
                        for k, v in [("A", eA_r), ("B", eB_r), ("C", eC_r), ("D1", eD1_r), ("D2", eD2_r), ("F1", eF1_r), ("F2", eF2_r)]:
                            acc["L1_MAE"][k] += v / 6.0

                        # L1 MARE %
                        acc["L1_MARE"]["A"] += (100.0 * eA_r / y) / 6.0
                        acc["L1_MARE"]["B"] += (100.0 * eB_r / y) / 6.0
                        acc["L1_MARE"]["C"] += (100.0 * eC_r / y) / 6.0
                        acc["L1_MARE"]["D1"] += (100.0 * eD1_r / y) / 6.0
                        acc["L1_MARE"]["D2"] += (100.0 * eD2_r / y) / 6.0
                        acc["L1_MARE"]["F1"] += float(100.0 * (np.abs(a[None, :] - yj) / yj).mean()) / 6.0
                        acc["L1_MARE"]["F2"] += float(100.0 * (np.abs(b_est[None, :] - yj) / yj).mean()) / 6.0

                        # L2 RawMSE
                        qA_r = float(((a - y) ** 2).mean())
                        qB_r = float(((b_est - y) ** 2).mean())
                        qC_r = float(((c_est - y) ** 2).mean())
                        qD1_r = float(((d1_est - y) ** 2).mean())
                        qD2_r = float(((d2_est - y) ** 2).mean())
                        qF1_r = float(((a[None, :] - yj) ** 2).mean())
                        qF2_r = float(((b_est[None, :] - yj) ** 2).mean())
                        for k, v in [("A", qA_r), ("B", qB_r), ("C", qC_r), ("D1", qD1_r), ("D2", qD2_r), ("F1", qF1_r), ("F2", qF2_r)]:
                            acc["L2_RawMSE"][k] += v / 6.0

                        # L2 RelMSE (%^2)
                        acc["L2_RelMSE"]["A"] += (10000.0 * qA_r / (y * y)) / 6.0
                        acc["L2_RelMSE"]["B"] += (10000.0 * qB_r / (y * y)) / 6.0
                        acc["L2_RelMSE"]["C"] += (10000.0 * qC_r / (y * y)) / 6.0
                        acc["L2_RelMSE"]["D1"] += (10000.0 * qD1_r / (y * y)) / 6.0
                        acc["L2_RelMSE"]["D2"] += (10000.0 * qD2_r / (y * y)) / 6.0
                        acc["L2_RelMSE"]["F1"] += float(10000.0 * (((a[None, :] - yj) / yj) ** 2).mean()) / 6.0
                        acc["L2_RelMSE"]["F2"] += float(10000.0 * (((b_est[None, :] - yj) / yj) ** 2).mean()) / 6.0

                    for lname in mats_all:
                        for k in mats_all[lname]:
                            mats_all[lname][k][i, j] = acc[lname][k]

            # Verify exact symmetry C == D2
            for lname in mats_all:
                assert np.allclose(mats_all[lname]["C"], mats_all[lname]["D2"], atol=1e-10)

            # Population mean E (exact LOO + joint-delete jackknife)
            pat_m = ref.mean(axis=1)
            def pop_eval_cptac(omit: int | None):
                keep = [p for p in range(n) if p != omit]
                out_d = {ls[0]: [] for ls in loss_specs}
                for i in keep:
                    mu = float(np.mean([pat_m[k] for k in keep if k != i]))
                    out_d["L1_MAE"].append(float(np.mean(np.abs(mu - ref[i]))))
                    out_d["L1_MARE"].append(float(np.mean(100.0 * np.abs(mu - ref[i]) / ref[i])))
                    out_d["L2_RawMSE"].append(float(np.mean((mu - ref[i]) ** 2)))
                    out_d["L2_RelMSE"].append(float(np.mean(10000.0 * ((mu - ref[i]) / ref[i]) ** 2)))
                return {k: np.array(v) for k, v in out_d.items()}

            e_full = pop_eval_cptac(None)
            e_loo_all = {ls[0]: np.zeros(n) for ls in loss_specs}
            for omit in range(n):
                eo = pop_eval_cptac(omit)
                for ls in loss_specs:
                    e_loo_all[ls[0]][omit] = eo[ls[0]].mean()

            meta = dict(
                cohort_id=cid, dataset="CPTAC-CCRCC-3", design_type="same_site_exchangeable",
                lesion_stratum="primary_renal", site_scope="whole_tumor", readout="nuclear_density",
                sampler=strat, budget=f"{area}mm2", n_patients=n,
                ICC_specimen=c_rec["ICC_specimen"], noise_to_S_ratio=c_rec["noise_to_S_ratio"],
                halving_ratio=c_rec["halving_ratio"],
            )
            for lname, unit, is_l2 in loss_specs:
                bench_rows.append(summarize_benchmark_row(meta, lname, unit, mats_all[lname], e_full[lname], e_loo_all[lname], is_l2))

    # -----------------------------------------------------------------------
    # 2. CPTAC-CCRCC 2-specimen, CPTAC3 additional phenotypes, KIRC, LUAD, KIRP (cohort_summary only)
    # -----------------------------------------------------------------------
    cd = pd.read_parquet(RES_DIR / "cptac_draws.parquet").query('domain=="primary" and axis=="mm2"')
    for area in [5, 2]:
        for strat in ["random", "systematic", "nearby"]:
            sub = cd[(cd.strategy == strat) & (cd.budget.isin([area, area / 2]))]
            pats_ok = [
                pid for pid, g in sub.groupby("patient_id")
                if g.slide_id.nunique() == 2 and g.total_mm2.min() >= area
            ]
            sub = sub[sub.patient_id.isin(pats_ok)]
            slides = sub[sub.budget == area].groupby(["patient_id", "slide_id"], as_index=False)["reference"].first()
            vc = anova_vc_arrays(slides["patient_id"].to_numpy(), slides["reference"].to_numpy(float))
            s_full = sub[sub.budget == area].assign(err2=lambda d: (d.density_mm2 - d.reference) ** 2)
            s_half = sub[sub.budget == area / 2].assign(err2=lambda d: (d.density_mm2 - d.reference) ** 2)
            w2_full = float(s_full.groupby(["patient_id", "slide_id"])["err2"].mean().groupby("patient_id").mean().mean())
            w2_half = float(s_half.groupby(["patient_id", "slide_id"])["err2"].mean().groupby("patient_id").mean().mean())
            make_cohort_row(
                f"CPTAC2_{area}mm2_{strat}", "CPTAC-CCRCC-2", "H&E_WSI", "two_specimen_k2_only", False,
                "primary_renal", "whole_tumor", "nuclear_density", strat, f"{area}mm2", "nuclei/mm2",
                vc, w2_full, w2_half, "results/cptac_draws.parquet",
                notes="k=2 slides/patient (<3): variance components reported; ineligible for 3-slide held-out benchmark"
            )

    # CPTAC3 4 additional phenotypes (specimen_phenotype_draws_3.parquet, no half-budget draws cached)
    sp3 = pd.read_parquet(RES_DIR / "specimen_phenotype_draws_3.parquet").query('domain=="original" and strategy=="random"')
    for area in [5.0, 2.0]:
        sub = sp3[sp3.budget == area]
        slides = sub.groupby(["patient_id", "slide_id"], as_index=False).first()
        for ph, unit in [
            ("mask_fraction", "fraction"),
            ("median_um2", "um2"),
            ("cv_density", "cv"),
            ("nn20_um", "um"),
        ]:
            ref_col = "ref_" + ph
            vc = anova_vc_arrays(slides["patient_id"].to_numpy(), slides[ref_col].to_numpy(float))
            w2_full = float(
                ((sub[ph] - sub[ref_col]) ** 2)
                .groupby([sub["patient_id"], sub["slide_id"]])
                .mean()
                .groupby("patient_id")
                .mean()
                .mean()
            )
            make_cohort_row(
                f"CPTAC3_{int(area)}mm2_random_{ph}", "CPTAC-CCRCC-3", "H&E_WSI", "three_specimen_no_half_budget", False,
                "primary_renal", "whole_tumor", ph, "random", f"{int(area)}mm2", unit,
                vc, w2_full, np.nan, "results/specimen_phenotype_draws_3.parquet",
                notes="3 slides/patient; full-budget draws cached (half-budget draws not cached for non-density phenotypes)"
            )

    # Single-slide cohorts (KIRC, LUAD) and provenance-only control (KIRP)
    kirc_files = sorted((ROOT_DIR / "data/derived/sampling").glob("*.parquet"))
    if kirc_files:
        kirc_df = pd.concat([pd.read_parquet(p) for p in kirc_files], ignore_index=True)
        kirc_full = kirc_df[kirc_df.strategy.eq("full")]
        kirc_5 = kirc_df[(kirc_df.axis == "mm2") & (kirc_df.budget == 5) & (kirc_df.strategy == "random")].copy()
        kirc_5["ref"] = kirc_5["patient_id"].map(kirc_full.set_index("patient_id")["density_mm2"])
        w2_k = float(((kirc_5["density_mm2"] - kirc_5["ref"]) ** 2).groupby(kirc_5["patient_id"]).mean().mean())
        vc_k = dict(
            n_patients=int(kirc_full.patient_id.nunique()), n_specimens=int(len(kirc_full)),
            mean_specimens_per_patient=1.0, grand_mean=float(kirc_full.density_mm2.mean()),
            sigma_P2_raw=np.nan, sigma_P2=np.nan, sigma_S2=np.nan, ICC_specimen_raw=np.nan, ICC_specimen=np.nan
        )
        make_cohort_row(
            "TCGA_KIRC_5mm2_random", "TCGA-KIRC", "H&E_WSI", "single_specimen_k1_only", False,
            "primary_renal", "whole_tumor", "nuclear_density", "random", "5mm2", "nuclei/mm2",
            vc_k, w2_k, np.nan, "data/derived/sampling/*.parquet",
            notes="k=1 slide/patient: sigma_S2 unidentifiable; ineligible for multi-specimen split"
        )

    luad_df = pd.read_parquet(RES_DIR / "luad_draws.parquet").query('domain=="primary" and axis=="mm2"')
    luad_5 = luad_df[(luad_df.budget == 5) & (luad_df.strategy == "random")]
    luad_ref = luad_5.groupby("patient_id")["reference"].first()
    w2_l = float(((luad_5["density_mm2"] - luad_5["reference"]) ** 2).groupby(luad_5["patient_id"]).mean().mean())
    vc_l = dict(
        n_patients=int(len(luad_ref)), n_specimens=int(len(luad_ref)),
        mean_specimens_per_patient=1.0, grand_mean=float(luad_ref.mean()),
        sigma_P2_raw=np.nan, sigma_P2=np.nan, sigma_S2=np.nan, ICC_specimen_raw=np.nan, ICC_specimen=np.nan
    )
    make_cohort_row(
        "TCGA_LUAD_5mm2_random", "TCGA-LUAD", "H&E_WSI", "single_specimen_k1_only", False,
        "primary_lung", "whole_tumor", "nuclear_density", "random", "5mm2", "nuclei/mm2",
        vc_l, w2_l, np.nan, "results/luad_draws.parquet",
        notes="k=1 slide/patient: sigma_S2 unidentifiable; ineligible for multi-specimen split"
    )

    kirp_ctrl = pd.read_csv(DISC_RES / "kirp_declared_controls.csv")
    vc_kirp = dict(
        n_patients=0, n_specimens=int(len(kirp_ctrl)), mean_specimens_per_patient=np.nan,
        grand_mean=np.nan, sigma_P2_raw=np.nan, sigma_P2=np.nan, sigma_S2=np.nan,
        ICC_specimen_raw=np.nan, ICC_specimen=np.nan
    )
    make_cohort_row(
        "TCGA_KIRP_provenance_only", "TCGA-KIRP", "H&E_patch_provenance", "not_multi_specimen_sampling", False,
        "na", "na", "patch_source_recovery", "na", "na", "na",
        vc_kirp, np.nan, np.nan, "discovery_20261215/results/kirp_declared_controls.csv",
        notes="Cached KIRP files are image-source provenance verification controls only, not multi-specimen density tables"
    )

    # -----------------------------------------------------------------------
    # 3. FDZS-1 Spatial Grid IMC (250 um squares, cell density, same-site 3 ROIs)
    # -----------------------------------------------------------------------
    m_fd = pd.read_csv(DERIVED / "replay_FDZS.csv").sort_values(["PID", "location", "core"])
    cnt_fd = m_fd.groupby(["PID", "location"]).size().unstack()
    sel24 = cnt_fd.index[(cnt_fd[["TC", "IM"]] == 3).all(axis=1)]
    m24 = m_fd[m_fd.PID.isin(sel24)].set_index("core")
    grid = pd.read_csv(DERIVED / "fdzs_grid.csv").pivot(index="ROI", columns="square", values="n").loc[m24.index]
    x_idx, y_idx = np.triu_indices(16, 1)

    for sub_lbl, mask_arr in [
        ("all24", np.ones(len(m24), bool)),
        ("single12", m24.single_lesion.to_numpy(bool)),
        ("multi12", ~m24.single_lesion.to_numpy(bool)),
    ]:
        sub_m = m24[mask_arr]
        pids = sorted(sub_m.PID.unique())
        n = len(pids)
        # First compute per-site variance components
        vc_by_site = {}
        w2_by_site = {}
        for site in ["TC", "IM"]:
            f = sub_m[sub_m.location == site]
            tab = np.stack([grid.loc[f[f.PID == p].index].to_numpy(float) for p in pids])  # (n, 3, 16)
            tot = tab.sum(axis=2)  # (n, 3)
            full_est = 8.0 * (tab[:, :, x_idx] + tab[:, :, y_idx])
            half_est = 16.0 * tab
            v_full = np.mean((full_est - tot[:, :, None]) ** 2, axis=2)
            v_half = np.mean((half_est - tot[:, :, None]) ** 2, axis=2)
            vc = anova_vc_arrays(np.repeat(np.arange(n), 3), tot.ravel())
            w2_f = float(v_full.mean(axis=1).mean())
            w2_h = float(v_half.mean(axis=1).mean())
            vc_by_site[site] = vc
            w2_by_site[site] = (w2_f, w2_h)
            make_cohort_row(
                f"FDZS_grid_{sub_lbl}_{site}", "FDZS-1-IMC", "IMC_spatial_grid", "same_site_exchangeable", True,
                sub_lbl, site, "cell_density", "250um_squares_2vs1plus1", "0.125mm2_nominal", "cells/mm2",
                vc, w2_f, w2_h, "discovery_20261215/derived/fdzs_grid.csv",
                notes="Exact enumeration over C(16,2)=120 2-square and 16x16=256 1+1-square draws; FPC halving ratio=15/7"
            )

        # Pooled across both sites consistently from variance components
        vc_both = pool_site_vcs([vc_by_site["TC"], vc_by_site["IM"]], n_patients=n, n_specimens=6 * n)
        w2_both_f = 0.5 * (w2_by_site["TC"][0] + w2_by_site["IM"][0])
        w2_both_h = 0.5 * (w2_by_site["TC"][1] + w2_by_site["IM"][1])
        c_both = make_cohort_row(
            f"FDZS_grid_{sub_lbl}_both", "FDZS-1-IMC", "IMC_spatial_grid", "same_site_exchangeable", True,
            sub_lbl, "TC_and_IM_avg", "cell_density", "250um_squares_2vs1plus1", "0.125mm2_nominal", "cells/mm2",
            vc_both, w2_both_f, w2_both_h, "discovery_20261215/derived/fdzs_grid.csv",
            notes="Equal average of TC and IM same-site 3-ROI benchmarks (matches field_control.csv)",
            site_mean_diff=vc_by_site["TC"]["grand_mean"] - vc_by_site["IM"]["grand_mean"],
        )

        # Fixed-reference benchmark for TC, IM, and both
        loss_specs_g = [
            ("L1_MARE", "pct", False),
            ("L1_MAE", "cells/mm2", False),
            ("L2_RelMSE", "pct2", True),
            ("L2_RawMSE", "(cells/mm2)^2", True),
        ]
        site_mats = {}
        site_pop = {}
        for site in ["TC", "IM"]:
            f = sub_m[sub_m.location == site]
            tab = np.stack([grid.loc[f[f.PID == p].index].to_numpy(float) for p in pids])
            tot = tab.sum(axis=2)
            full_est = 8.0 * (tab[:, :, x_idx] + tab[:, :, y_idx])  # (n, 3, 120)
            half_est = 16.0 * tab  # (n, 3, 16)
            v_full = np.mean((full_est - tot[:, :, None]) ** 2, axis=2)
            v_half = np.mean((half_est - tot[:, :, None]) ** 2, axis=2)

            mats_s = {
                ls[0]: {k: np.zeros((n, n)) for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]}
                for ls in loss_specs_g
            }
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    acc = {ls[0]: {k: 0.0 for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]} for ls in loss_specs_g}
                    for s1, s2, tg in ORDERS3:
                        y = tot[i, tg]
                        fA = full_est[i, s1]
                        mB = 0.5 * (half_est[i, s1][:, None] + half_est[i, s2][None, :])
                        mC = 0.5 * (half_est[i, s1][None, :, None] + half_est[j, :, None, :])
                        fD1 = full_est[j]
                        mD2 = 0.5 * (half_est[j, :, :, None] + half_est[i, s2][None, None, :])
                        yj = tot[j][:, None]

                        eA = float(np.abs(fA - y).mean())
                        eB = float(np.abs(mB - y).mean())
                        eC = float(np.abs(mC - y).mean())
                        eD1 = float(np.abs(fD1 - y).mean())
                        eD2 = float(np.abs(mD2 - y).mean())
                        eF1 = float(np.abs(fA[None, :] - yj).mean())
                        eF2 = float(np.abs(mB.ravel()[None, :] - yj).mean())

                        for k, v in [("A", eA), ("B", eB), ("C", eC), ("D1", eD1), ("D2", eD2), ("F1", eF1), ("F2", eF2)]:
                            acc["L1_MAE"][k] += v / 6.0
                        acc["L1_MARE"]["A"] += (100.0 * eA / y) / 6.0
                        acc["L1_MARE"]["B"] += (100.0 * eB / y) / 6.0
                        acc["L1_MARE"]["C"] += (100.0 * eC / y) / 6.0
                        acc["L1_MARE"]["D1"] += (100.0 * eD1 / y) / 6.0
                        acc["L1_MARE"]["D2"] += (100.0 * eD2 / y) / 6.0
                        acc["L1_MARE"]["F1"] += float(100.0 * (np.abs(fA[None, :] - yj) / yj).mean()) / 6.0
                        acc["L1_MARE"]["F2"] += float(100.0 * (np.abs(mB.ravel()[None, :] - yj) / yj).mean()) / 6.0

                        # Exact closed-form L2 MSE (verified against brute force)
                        qA = float((tot[i, s1] - y) ** 2 + v_full[i, s1])
                        qB = float((0.5 * (tot[i, s1] + tot[i, s2]) - y) ** 2 + 0.25 * (v_half[i, s1] + v_half[i, s2]))
                        qC = float(np.mean((0.5 * (tot[i, s1] + tot[j]) - y) ** 2 + 0.25 * (v_half[i, s1] + v_half[j])))
                        qD1 = float(np.mean((tot[j] - y) ** 2 + v_full[j]))
                        qD2 = float(np.mean((0.5 * (tot[j] + tot[i, s2]) - y) ** 2 + 0.25 * (v_half[j] + v_half[i, s2])))
                        qF1_arr = (tot[i, s1] - tot[j]) ** 2 + v_full[i, s1]
                        qF2_arr = (0.5 * (tot[i, s1] + tot[i, s2]) - tot[j]) ** 2 + 0.25 * (v_half[i, s1] + v_half[i, s2])

                        for k, v in [
                            ("A", qA), ("B", qB), ("C", qC), ("D1", qD1), ("D2", qD2),
                            ("F1", float(qF1_arr.mean())), ("F2", float(qF2_arr.mean()))
                        ]:
                            acc["L2_RawMSE"][k] += v / 6.0
                        acc["L2_RelMSE"]["A"] += (10000.0 * qA / (y * y)) / 6.0
                        acc["L2_RelMSE"]["B"] += (10000.0 * qB / (y * y)) / 6.0
                        acc["L2_RelMSE"]["C"] += (10000.0 * qC / (y * y)) / 6.0
                        acc["L2_RelMSE"]["D1"] += (10000.0 * qD1 / (y * y)) / 6.0
                        acc["L2_RelMSE"]["D2"] += (10000.0 * qD2 / (y * y)) / 6.0
                        acc["L2_RelMSE"]["F1"] += float(10000.0 * np.mean(qF1_arr / (tot[j] ** 2))) / 6.0
                        acc["L2_RelMSE"]["F2"] += float(10000.0 * np.mean(qF2_arr / (tot[j] ** 2))) / 6.0

                    for lname in mats_s:
                        for k in mats_s[lname]:
                            mats_s[lname][k][i, j] = acc[lname][k]

            for lname in mats_s:
                assert np.allclose(mats_s[lname]["C"], mats_s[lname]["D2"], atol=1e-10)
            site_mats[site] = mats_s

            pm = tot.mean(axis=1)
            def pop_eval_grid(omit: int | None):
                keep = [p for p in range(n) if p != omit]
                out_d = {ls[0]: [] for ls in loss_specs_g}
                for i in keep:
                    mu = float(np.mean([pm[k] for k in keep if k != i]))
                    out_d["L1_MAE"].append(float(np.mean(np.abs(mu - tot[i]))))
                    out_d["L1_MARE"].append(float(np.mean(100.0 * np.abs(mu - tot[i]) / tot[i])))
                    out_d["L2_RawMSE"].append(float(np.mean((mu - tot[i]) ** 2)))
                    out_d["L2_RelMSE"].append(float(np.mean(10000.0 * ((mu - tot[i]) / tot[i]) ** 2)))
                return {k: np.array(v) for k, v in out_d.items()}

            ef = pop_eval_grid(None)
            el = {ls[0]: np.zeros(n) for ls in loss_specs_g}
            for omit in range(n):
                eo = pop_eval_grid(omit)
                for ls in loss_specs_g:
                    el[ls[0]][omit] = eo[ls[0]].mean()
            site_pop[site] = (ef, el)

        for site_lbl in ["both", "TC", "IM"]:
            if site_lbl == "both":
                m_use = {
                    ls[0]: {k: 0.5 * (site_mats["TC"][ls[0]][k] + site_mats["IM"][ls[0]][k]) for k in site_mats["TC"][ls[0]]}
                    for ls in loss_specs_g
                }
                ef_use = {ls[0]: 0.5 * (site_pop["TC"][0][ls[0]] + site_pop["IM"][0][ls[0]]) for ls in loss_specs_g}
                el_use = {ls[0]: 0.5 * (site_pop["TC"][1][ls[0]] + site_pop["IM"][1][ls[0]]) for ls in loss_specs_g}
                icc_u = c_both["ICC_specimen"]
                ns_u = c_both["noise_to_S_ratio"]
                hr_u = c_both["halving_ratio"]
            else:
                m_use = site_mats[site_lbl]
                ef_use, el_use = site_pop[site_lbl]
                icc_u = vc_by_site[site_lbl]["ICC_specimen"]
                ns_u = w2_by_site[site_lbl][0] / vc_by_site[site_lbl]["sigma_S2"]
                hr_u = w2_by_site[site_lbl][1] / w2_by_site[site_lbl][0]
            meta = dict(
                cohort_id=f"FDZS_grid_{sub_lbl}_{site_lbl}", dataset="FDZS-1-IMC",
                design_type="same_site_exchangeable", lesion_stratum=sub_lbl,
                site_scope=site_lbl, readout="cell_density",
                sampler="250um_squares_2vs1plus1", budget="0.125mm2_nominal", n_patients=n,
                ICC_specimen=icc_u, noise_to_S_ratio=ns_u, halving_ratio=hr_u,
            )
            for lname, unit, is_l2 in loss_specs_g:
                bench_rows.append(summarize_benchmark_row(meta, lname, unit, m_use[lname], ef_use[lname], el_use[lname], is_l2))

    # Cross-check FDZS grid against field_control.csv
    fc = pd.read_csv(DISC_RES / "field_control.csv").query('omit==0 and grouping=="same"')
    b_tmp = pd.DataFrame(bench_rows)
    for n_fc, lbl in [(24, "all24"), (12, "single12")]:
        for site_lbl in ["both", "TC", "IM"]:
            ref_r = fc.query('n==@n_fc and site==@site_lbl').iloc[0]
            cur_r = b_tmp.query(
                'cohort_id==@cid and loss_type=="L1_MARE"',
                local_dict=dict(cid=f"FDZS_grid_{lbl}_{site_lbl}")
            ).iloc[0]
            assert abs(cur_r["A_single_true"] - ref_r["single"]) < TOL
            assert abs(cur_r["B_split_true"] - ref_r["split"]) < TOL
            assert abs(cur_r["gain_B_true"] - ref_r["gain"]) < TOL
    print("  Verified FDZS-1 spatial grid exact match to field_control.csv (<1e-9).", flush=True)

    # -----------------------------------------------------------------------
    # 4. Multi-ROI IMC Cell-Proportion Cohorts (Hypergeometric + Spatially Local k-NN)
    # -----------------------------------------------------------------------
    def eval_imc_cohort(
        df: pd.DataFrame,
        cohort_id_base: str,
        dataset: str,
        design_type: str,
        lesion_stratum: str,
        site_scope: str,
        sites: list[str],
        cross_site: bool,
        source_path: str,
        cap: int = 200,
        spatial_csv: Path | None = None,
        notes: str = "",
    ):
        df = df.sort_values(["PID", "location", "core"]).reset_index(drop=True)
        pids = sorted(df.PID.unique())
        n = len(pids)

        spatial_df = pd.read_csv(spatial_csv) if spatial_csv is not None else None

        for trait in ["tumour", "immune"]:
            # 1) Variance components (within-site averaged for cross-site; direct for same-site)
            groups = {}
            roi = {}
            for row in df.itertuples():
                roi[row.core] = (int(getattr(row, trait)), int(row.n))
                groups.setdefault((row.PID, row.location), []).append(row.core)

            def p_val(c):
                y, N = roi[c]
                return y / N

            def var_h(c, b):
                y, N = roi[c]
                p = y / N
                return p * (1.0 - p) / b * (N - b) / (N - 1.0)

            site_vcs = {}
            site_w2_f = []
            site_w2_h = []
            for s in sites:
                sdf = df[df.location == s]
                vals_pp = 100.0 * sdf[trait].to_numpy(float) / sdf["n"].to_numpy(float)
                site_vcs[s] = anova_vc_arrays(sdf["PID"].to_numpy(), vals_pp)
                bf = np.floor(np.minimum(sdf["n"].to_numpy(float), cap) / 2.0) * 2.0
                bh = bf / 2.0
                p_arr = sdf[trait].to_numpy(float) / sdf["n"].to_numpy(float)
                N_arr = sdf["n"].to_numpy(float)
                vf = 10000.0 * p_arr * (1.0 - p_arr) / bf * (N_arr - bf) / (N_arr - 1.0)
                vh = 10000.0 * p_arr * (1.0 - p_arr) / bh * (N_arr - bh) / (N_arr - 1.0)
                tmp = pd.DataFrame({"PID": sdf["PID"].to_numpy(), "vf": vf, "vh": vh})
                site_w2_f.append(float(tmp.groupby("PID")["vf"].mean().mean()))
                site_w2_h.append(float(tmp.groupby("PID")["vh"].mean().mean()))

            if len(sites) == 1:
                vc_use = site_vcs[sites[0]]
                sdiff = np.nan
            else:
                vc_use = pool_site_vcs([site_vcs[s] for s in sites], n_patients=n, n_specimens=int(len(df)))
                sdiff = float(site_vcs[sites[0]]["grand_mean"] - site_vcs[sites[1]]["grand_mean"])

            w2_f = float(np.mean(site_w2_f))
            w2_h = float(np.mean(site_w2_h))
            cid = f"{cohort_id_base}_{trait}_b{cap}"
            c_rec = make_cohort_row(
                cid, dataset, "IMC_multiplex", design_type, True, lesion_stratum, site_scope,
                f"{trait}_proportion", f"hypergeometric_b{cap}", f"{cap}_cells", "pp",
                vc_use, w2_f, w2_h, source_path, notes=notes, site_mean_diff=sdiff
            )

            # 2) Exact hypergeometric L1 (MAE pp) and L2 (MSE pp^2) benchmark
            res_l2 = {k: np.zeros((n, n)) for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]}
            res_l1 = {k: np.zeros((n, n)) for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]}

            @lru_cache(None)
            def donor_lookup(u_site: str, v_site: str, b: int):
                grid_p = np.arange(b + 1) / b
                t_mae = np.empty((n, b + 1), dtype=float)
                aux_pmf = np.empty((n, b // 2 + 1), dtype=float)
                s1h_pmf = np.empty((n, b // 2 + 1), dtype=float)
                s1f_pmf = [None] * n
                # Also precompute L2 donor moments
                t_m1 = np.empty(n, dtype=float)
                t_m2 = np.empty(n, dtype=float)
                aux_m1 = np.empty(n, dtype=float)
                aux_m2v = np.empty(n, dtype=float)
                s1h_m1 = np.empty(n, dtype=float)
                s1h_m2v = np.empty(n, dtype=float)
                s1f_m1 = np.empty(n, dtype=float)
                s1f_m2v = np.empty(n, dtype=float)
                for idx_j, j_pid in enumerate(pids):
                    ps_t = np.array([p_val(c) for c in groups[(j_pid, u_site)]], dtype=float)
                    t_mae[idx_j] = np.abs(grid_p[None, :] - ps_t[:, None]).mean(axis=0)
                    t_m1[idx_j] = ps_t.mean()
                    t_m2[idx_j] = np.mean(ps_t ** 2)

                    c_aux = [c for c in groups[(j_pid, v_site)] if roi[c][1] >= b // 2]
                    aux_pmf[idx_j] = np.mean([hyper_pmf(*roi[c], b // 2) for c in c_aux], axis=0)
                    p_aux = np.array([p_val(c) for c in c_aux], dtype=float)
                    v_aux = np.array([var_h(c, b // 2) for c in c_aux], dtype=float)
                    aux_m1[idx_j] = p_aux.mean()
                    aux_m2v[idx_j] = np.mean(p_aux ** 2 + v_aux)

                    c_s1h = [c for c in groups[(j_pid, u_site)] if roi[c][1] >= b // 2]
                    s1h_pmf[idx_j] = np.mean([hyper_pmf(*roi[c], b // 2) for c in c_s1h], axis=0)
                    p_s1h = np.array([p_val(c) for c in c_s1h], dtype=float)
                    v_s1h = np.array([var_h(c, b // 2) for c in c_s1h], dtype=float)
                    s1h_m1[idx_j] = p_s1h.mean()
                    s1h_m2v[idx_j] = np.mean(p_s1h ** 2 + v_s1h)

                    c_s1f = [c for c in groups[(j_pid, u_site)] if roi[c][1] >= b]
                    if c_s1f:
                        s1f_pmf[idx_j] = np.mean([hyper_pmf(*roi[c], b) for c in c_s1f], axis=0)
                        p_s1f = np.array([p_val(c) for c in c_s1f], dtype=float)
                        v_s1f = np.array([var_h(c, b) for c in c_s1f], dtype=float)
                        s1f_m1[idx_j] = p_s1f.mean()
                        s1f_m2v[idx_j] = np.mean(p_s1f ** 2 + v_s1f)
                    else:
                        # Rare fallback when donor has no core with n >= b (Zurich n=24/100 cores)
                        p_list, v_list = [], []
                        for c in groups[(j_pid, u_site)]:
                            bb = min(roi[c][1], b) // 2 * 2
                            p_list.append(p_val(c))
                            v_list.append(var_h(c, bb))
                        s1f_m1[idx_j] = float(np.mean(p_list))
                        s1f_m2v[idx_j] = float(np.mean(np.array(p_list) ** 2 + np.array(v_list)))
                return (
                    grid_p, t_mae, aux_pmf, s1h_pmf, s1f_pmf,
                    t_m1, t_m2, aux_m1, aux_m2v, s1h_m1, s1h_m2v, s1f_m1, s1f_m2v
                )

            for i_idx, pid in enumerate(pids):
                site_l2 = {k: np.zeros(n) for k in res_l2}
                site_l1 = {k: np.zeros(n) for k in res_l1}
                for u in sites:
                    v = sites[1 - sites.index(u)] if cross_site else u
                    u_cores = groups[(pid, u)]
                    v_cores = groups[(pid, v)]
                    triples = [
                        (s1, s2, tg)
                        for s1, tg in permutations(u_cores, 2)
                        for s2 in v_cores
                        if s2 != s1 and s2 != tg
                    ]
                    acc_l2 = {k: np.zeros(n) for k in res_l2}
                    acc_l1 = {k: np.zeros(n) for k in res_l1}
                    for s1, s2, tg in triples:
                        b = min(roi[s1][1], roi[s2][1], cap) // 2 * 2
                        m1, m2, z = p_val(s1), p_val(s2), p_val(tg)
                        v1_f, v1_h, v2_h = var_h(s1, b), var_h(s1, b // 2), var_h(s2, b // 2)
                        (
                            grid_p, t_mae, aux_pmf, s1h_pmf, s1f_pmf,
                            t_m1, t_m2, aux_m1, aux_m2v, s1h_m1, s1h_m2v, s1f_m1, s1f_m2v
                        ) = donor_lookup(u, v, b)

                        # L2 vectorized across all donors j=0..n-1
                        acc_l2["A"] += (m1 - z) ** 2 + v1_f
                        acc_l2["B"] += (0.5 * (m1 + m2) - z) ** 2 + 0.25 * (v1_h + v2_h)
                        h_c = 0.5 * m1 - z
                        acc_l2["C"] += h_c * h_c + h_c * aux_m1 + 0.25 * (v1_h + aux_m2v)
                        h_d2 = 0.5 * m2 - z
                        acc_l2["D2"] += h_d2 * h_d2 + h_d2 * s1h_m1 + 0.25 * (v2_h + s1h_m2v)
                        acc_l2["D1"] += s1f_m2v - 2.0 * z * s1f_m1 + z * z
                        acc_l2["F1"] += m1 * m1 - 2.0 * m1 * t_m1 + t_m2 + v1_f
                        mm = 0.5 * (m1 + m2)
                        acc_l2["F2"] += mm * mm - 2.0 * mm * t_m1 + t_m2 + 0.25 * (v1_h + v2_h)

                        # L1 exact hypergeometric
                        pmf_A = hyper_pmf(*roi[s1], b)
                        pmf_s1h = hyper_pmf(*roi[s1], b // 2)
                        pmf_s2h = hyper_pmf(*roi[s2], b // 2)
                        pmf_B = np.convolve(pmf_s1h, pmf_s2h)
                        delta = np.abs(grid_p - z)
                        acc_l1["A"] += dot1d(pmf_A, delta)
                        acc_l1["B"] += dot1d(pmf_B, delta)
                        acc_l1["C"] += matvec(aux_pmf, np.correlate(delta, pmf_s1h, mode="valid"))
                        acc_l1["D2"] += matvec(s1h_pmf, np.correlate(delta, pmf_s2h, mode="valid"))
                        acc_l1["F1"] += matvec(t_mae, pmf_A)
                        acc_l1["F2"] += matvec(t_mae, pmf_B)
                        for idx_j, pmf_j in enumerate(s1f_pmf):
                            if idx_j == i_idx:
                                continue
                            if pmf_j is not None:
                                acc_l1["D1"][idx_j] += dot1d(pmf_j, delta)
                            else:
                                vals_j = []
                                for c in groups[(pids[idx_j], u)]:
                                    bb = min(roi[c][1], b) // 2 * 2
                                    vals_j.append(dot1d(hyper_pmf(*roi[c], bb), np.abs(np.arange(bb + 1) / bb - z)))
                                acc_l1["D1"][idx_j] += float(np.mean(vals_j))

                    nt = len(triples)
                    for k in res_l2:
                        site_l2[k] += acc_l2[k] / nt / len(sites)
                        site_l1[k] += acc_l1[k] / nt / len(sites)
                for k in res_l2:
                    res_l2[k][i_idx] = site_l2[k] * 10000.0
                    res_l1[k][i_idx] = site_l1[k] * 100.0

            if not cross_site:
                assert np.allclose(res_l2["C"], res_l2["D2"], atol=1e-10)
                assert np.allclose(res_l1["C"], res_l1["D2"], atol=1e-10)

            # Population mean E (exact LOO + joint-delete jackknife)
            site_p_means = {
                s: np.array([np.mean([p_val(c) for c in groups[(p, s)]]) for p in pids], dtype=float)
                for s in sites
            }
            site_zs = {
                s: [np.array([p_val(c) for c in groups[(p, s)]], dtype=float) for p in pids]
                for s in sites
            }

            def pop_eval_imc(omit: int | None):
                keep = [idx for idx in range(n) if idx != omit]
                e2, e1 = [], []
                for idx in keep:
                    others = [k for k in keep if k != idx]
                    s2_val = 0.0
                    s1_val = 0.0
                    for s in sites:
                        mu = float(np.mean(site_p_means[s][others]))
                        zs = site_zs[s][idx]
                        s2_val += float(np.mean((mu - zs) ** 2)) * 10000.0 / len(sites)
                        s1_val += float(np.mean(np.abs(mu - zs))) * 100.0 / len(sites)
                    e2.append(s2_val)
                    e1.append(s1_val)
                return np.array(e2), np.array(e1)

            e2_full, e1_full = pop_eval_imc(None)
            e2_loo = np.zeros(n)
            e1_loo = np.zeros(n)
            for omit in range(n):
                eo2, eo1 = pop_eval_imc(omit)
                e2_loo[omit] = eo2.mean()
                e1_loo[omit] = eo1.mean()

            meta = dict(
                cohort_id=cid, dataset=dataset, design_type=design_type,
                lesion_stratum=lesion_stratum, site_scope=site_scope,
                readout=f"{trait}_proportion", sampler=f"hypergeometric_b{cap}",
                budget=f"{cap}_cells", n_patients=n,
                ICC_specimen=c_rec["ICC_specimen"], noise_to_S_ratio=c_rec["noise_to_S_ratio"],
                halving_ratio=c_rec["halving_ratio"],
            )
            bench_rows.append(summarize_benchmark_row(meta, "L2_MSE", "pp2", res_l2, e2_full, e2_loo, True))
            bench_rows.append(summarize_benchmark_row(meta, "L1_MAE", "pp", res_l1, e1_full, e1_loo, False))

            # 3) Optional spatially local k-NN (neighbors, k=200 vs 100) L2 MSE check
            if spatial_df is not None and cap == 200:
                sp_sub = spatial_df[(spatial_df["mode"] == "neighbors") & (spatial_df["readout"] == trait)]
                look = {(r.core, int(r.k)): (float(r.mu), float(r.var)) for r in sp_sub.itertuples()}
                # Restrict to patients whose ALL cores in this cohort have exact (core, 200) and (core, 100) cached
                ok_pids = [
                    p for p in pids
                    if all((c, 200) in look and (c, 100) in look for s in sites for c in groups[(p, s)])
                ]
                if len(ok_pids) >= 3:
                    n_sp = len(ok_pids)
                    df_sp = df[df.PID.isin(ok_pids)].copy()
                    # Recompute variance components on ok_pids if subsetted (e.g. Zurich 49/51)
                    if n_sp == n:
                        vc_sp = vc_use
                        sdiff_sp = sdiff
                        e2_sp_full, e2_sp_loo = e2_full, e2_loo
                    else:
                        sp_vcs = {
                            s: anova_vc_arrays(
                                df_sp[df_sp.location == s]["PID"].to_numpy(),
                                100.0 * df_sp[df_sp.location == s][trait].to_numpy(float)
                                / df_sp[df_sp.location == s]["n"].to_numpy(float),
                            )
                            for s in sites
                        }
                        if len(sites) == 1:
                            vc_sp = sp_vcs[sites[0]]
                            sdiff_sp = np.nan
                        else:
                            vc_sp = pool_site_vcs([sp_vcs[s] for s in sites], n_patients=n_sp, n_specimens=int(len(df_sp)))
                            sdiff_sp = float(sp_vcs[sites[0]]["grand_mean"] - sp_vcs[sites[1]]["grand_mean"])
                        sp_pm = {
                            s: np.array([np.mean([p_val(c) for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                            for s in sites
                        }
                        sp_zs = {
                            s: [np.array([p_val(c) for c in groups[(p, s)]], dtype=float) for p in ok_pids]
                            for s in sites
                        }
                        def pop_sp(omit_idx: int | None):
                            keep = [idx for idx in range(n_sp) if idx != omit_idx]
                            vals = []
                            for idx in keep:
                                oth = [k for k in keep if k != idx]
                                v_tot = 0.0
                                for s in sites:
                                    mu = float(np.mean(sp_pm[s][oth]))
                                    v_tot += float(np.mean((mu - sp_zs[s][idx]) ** 2)) * 10000.0 / len(sites)
                                vals.append(v_tot)
                            return np.array(vals)
                        e2_sp_full = pop_sp(None)
                        e2_sp_loo = np.array([pop_sp(m).mean() for m in range(n_sp)])

                    sw_f_list, sw_h_list = [], []
                    for s in sites:
                        sdf = df_sp[df_sp.location == s]
                        vals_f = [
                            (r_s.PID, 10000.0 * ((look[(r_s.core, 200)][0] - p_val(r_s.core)) ** 2 + look[(r_s.core, 200)][1]))
                            for r_s in sdf.itertuples()
                        ]
                        vals_h = [
                            (r_s.PID, 10000.0 * ((look[(r_s.core, 100)][0] - p_val(r_s.core)) ** 2 + look[(r_s.core, 100)][1]))
                            for r_s in sdf.itertuples()
                        ]
                        sw_f_list.append(float(pd.DataFrame(vals_f, columns=["p", "v"]).groupby("p")["v"].mean().mean()))
                        sw_h_list.append(float(pd.DataFrame(vals_h, columns=["p", "v"]).groupby("p")["v"].mean().mean()))
                    sw2_f, sw2_h = float(np.mean(sw_f_list)), float(np.mean(sw_h_list))
                    tag_n = f"_n{n_sp}" if n_sp != n else ""
                    cid_sp = f"{cohort_id_base}{tag_n}_{trait}_spatial_knn200"
                    sp_note = (
                        f"Exact spatially contiguous k-NN windows (mode=neighbors, k=200 vs 100, L2 MSE"
                        + (f"; restricted to {n_sp}/{n} patients with all cores n>=200" if n_sp != n else "")
                        + f"); {notes}"
                    )
                    c_sp = make_cohort_row(
                        cid_sp, dataset, "IMC_multiplex", design_type, True, lesion_stratum, site_scope,
                        f"{trait}_proportion", "spatial_knn_neighbors_200", "200_cells_local_knn", "pp",
                        vc_sp, sw2_f, sw2_h, f"{source_path} + {spatial_csv.relative_to(ROOT_DIR)}",
                        notes=sp_note,
                        site_mean_diff=sdiff_sp,
                    )

                    # Vectorized L2 donor moments for spatial k-NN (k=200 and k=100)
                    sp_donor = {}
                    for s in sites:
                        t_m1 = np.array([np.mean([p_val(c) for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                        t_m2 = np.array([np.mean([p_val(c) ** 2 for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                        h_m1 = np.array([np.mean([look[(c, 100)][0] for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                        h_m2v = np.array([np.mean([look[(c, 100)][0] ** 2 + look[(c, 100)][1] for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                        f_m1 = np.array([np.mean([look[(c, 200)][0] for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                        f_m2v = np.array([np.mean([look[(c, 200)][0] ** 2 + look[(c, 200)][1] for c in groups[(p, s)]]) for p in ok_pids], dtype=float)
                        sp_donor[s] = (t_m1, t_m2, h_m1, h_m2v, f_m1, f_m2v)

                    sp_l2 = {k: np.zeros((n_sp, n_sp)) for k in ["A", "B", "C", "D1", "D2", "F1", "F2"]}
                    for i_idx, pid in enumerate(ok_pids):
                        site_sp = {k: np.zeros(n_sp) for k in sp_l2}
                        for u in sites:
                            v = sites[1 - sites.index(u)] if cross_site else u
                            t_m1, t_m2, u_hm1, u_hm2v, u_fm1, u_fm2v = sp_donor[u]
                            _, _, v_hm1, v_hm2v, _, _ = sp_donor[v]
                            triples = [
                                (s1, s2, tg)
                                for s1, tg in permutations(groups[(pid, u)], 2)
                                for s2 in groups[(pid, v)]
                                if s2 != s1 and s2 != tg
                            ]
                            acc_sp = {k: np.zeros(n_sp) for k in sp_l2}
                            for s1, s2, tg in triples:
                                z = p_val(tg)
                                p1f, v1f = look[(s1, 200)]
                                p1h, v1h = look[(s1, 100)]
                                p2h, v2h = look[(s2, 100)]
                                acc_sp["A"] += (p1f - z) ** 2 + v1f
                                acc_sp["B"] += (0.5 * (p1h + p2h) - z) ** 2 + 0.25 * (v1h + v2h)
                                hc = 0.5 * p1h - z
                                acc_sp["C"] += hc * hc + hc * v_hm1 + 0.25 * (v1h + v_hm2v)
                                hd2 = 0.5 * p2h - z
                                acc_sp["D2"] += hd2 * hd2 + hd2 * u_hm1 + 0.25 * (v2h + u_hm2v)
                                acc_sp["D1"] += u_fm2v - 2.0 * z * u_fm1 + z * z
                                acc_sp["F1"] += p1f * p1f - 2.0 * p1f * t_m1 + t_m2 + v1f
                                mm = 0.5 * (p1h + p2h)
                                acc_sp["F2"] += mm * mm - 2.0 * mm * t_m1 + t_m2 + 0.25 * (v1h + v2h)
                            nt = len(triples)
                            for k in sp_l2:
                                site_sp[k] += acc_sp[k] / nt / len(sites)
                        for k in sp_l2:
                            sp_l2[k][i_idx] = site_sp[k] * 10000.0
                    if not cross_site:
                        assert np.allclose(sp_l2["C"], sp_l2["D2"], atol=1e-10)
                    meta_sp = dict(
                        cohort_id=cid_sp, dataset=dataset, design_type=design_type,
                        lesion_stratum=lesion_stratum, site_scope=site_scope,
                        readout=f"{trait}_proportion", sampler="spatial_knn_neighbors_200",
                        budget="200_cells_local_knn", n_patients=n_sp,
                        ICC_specimen=c_sp["ICC_specimen"], noise_to_S_ratio=c_sp["noise_to_S_ratio"],
                        halving_ratio=c_sp["halving_ratio"],
                    )
                    bench_rows.append(summarize_benchmark_row(meta_sp, "L2_MSE", "pp2", sp_l2, e2_sp_full, e2_sp_loo, True))

    # 4a. NeoTRIP Breast IMC (n=112, 3 exchangeable FOVs)
    neo = pd.read_csv(DERIVED / "replay_NeoTRIP.csv")
    eval_imc_cohort(
        neo, "NeoTRIP_n112_same", "NeoTRIP-IMC", "same_site_exchangeable", "all", "FOV_unlabeled",
        ["FOV"], cross_site=False, source_path="discovery_20261215/derived/replay_NeoTRIP.csv",
        cap=200, spatial_csv=DERIVED / "spatial/NeoTRIP.csv",
        notes="112 patients with exactly 3 exchangeable FOVs (336 FOVs), no site labels"
    )

    # 4b. FDZS-1 IMC Same-Site TC (n=24: 12 single, 12 multi) & IM (n=33: 18 single, 15 multi) & Cross-Site (n=33: 18 single, 15 multi)
    fd = pd.read_csv(DERIVED / "replay_FDZS.csv")
    tc24_pids = fd[fd.location == "TC"].groupby("PID").size()
    tc24_pids = tc24_pids[tc24_pids >= 3].index
    eval_imc_cohort(
        fd[(fd.location == "TC") & fd.PID.isin(tc24_pids)], "FDZS_TC_same24", "FDZS-1-IMC",
        "same_site_exchangeable", "all24", "TC", ["TC"], cross_site=False,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Same-site tumor core (3 TC ROIs/patient)"
    )
    eval_imc_cohort(
        fd[(fd.location == "TC") & fd.PID.isin(tc24_pids) & fd.single_lesion], "FDZS_TC_same_single12", "FDZS-1-IMC",
        "same_site_exchangeable", "single_lesion", "TC", ["TC"], cross_site=False,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Single-lesion CRLM subset, same-site TC (3 ROIs/patient)"
    )
    eval_imc_cohort(
        fd[(fd.location == "TC") & fd.PID.isin(tc24_pids) & (~fd.single_lesion)], "FDZS_TC_same_multi12", "FDZS-1-IMC",
        "same_site_exchangeable", "multi_lesion", "TC", ["TC"], cross_site=False,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Multi-lesion CRLM subset, same-site TC (3 ROIs/patient; ROIs may span lesions)"
    )
    eval_imc_cohort(
        fd[fd.location == "IM"], "FDZS_IM_same33", "FDZS-1-IMC",
        "same_site_exchangeable", "all33", "IM", ["IM"], cross_site=False,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Same-site invasive margin (3-4 IM ROIs/patient)"
    )
    eval_imc_cohort(
        fd[(fd.location == "IM") & fd.single_lesion], "FDZS_IM_same_single18", "FDZS-1-IMC",
        "same_site_exchangeable", "single_lesion", "IM", ["IM"], cross_site=False,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Single-lesion CRLM subset, same-site IM (3-4 ROIs/patient)"
    )
    eval_imc_cohort(
        fd[(fd.location == "IM") & (~fd.single_lesion)], "FDZS_IM_same_multi15", "FDZS-1-IMC",
        "same_site_exchangeable", "multi_lesion", "IM", ["IM"], cross_site=False,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Multi-lesion CRLM subset, same-site IM (3-4 ROIs/patient)"
    )
    eval_imc_cohort(
        fd, "FDZS_cross33", "FDZS-1-IMC",
        "cross_site_compartment", "all33", "TC_vs_IM", ["TC", "IM"], cross_site=True,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Cross-site design: Source 1 & Target in site u, Source 2 in opposite site v (strong compartment shift)"
    )
    eval_imc_cohort(
        fd[fd.single_lesion], "FDZS_cross_single18", "FDZS-1-IMC",
        "cross_site_compartment", "single_lesion", "TC_vs_IM", ["TC", "IM"], cross_site=True,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Single-lesion CRLM subset, cross-site TC vs IM"
    )
    eval_imc_cohort(
        fd[~fd.single_lesion], "FDZS_cross_multi15", "FDZS-1-IMC",
        "cross_site_compartment", "multi_lesion", "TC_vs_IM", ["TC", "IM"], cross_site=True,
        source_path="discovery_20261215/derived/replay_FDZS.csv", cap=200, spatial_csv=DERIVED / "spatial/FDZS.csv",
        notes="Multi-lesion CRLM subset, cross-site TC vs IM"
    )

    # 4c. Zurich Breast IMC (n=51 balanced 2+2 CENTER/PERIPHERY, cross-site; b=200 primary + b=24 uniform sensitivity)
    zur = pd.read_csv(DERIVED / "replay_Zurich.csv")
    eval_imc_cohort(
        zur, "Zurich_cross51", "Zurich-IMC",
        "cross_site_compartment", "all51", "CENTER_vs_PERIPHERY", ["CENTER", "PERIPHERY"], cross_site=True,
        source_path="discovery_20261215/derived/replay_Zurich.csv", cap=200, spatial_csv=DERIVED / "spatial/Zurich.csv",
        notes="Balanced 2 CENTER + 2 PERIPHERY/patient (2 cores have n<200: capped at min(n1,n2,200))"
    )
    eval_imc_cohort(
        zur, "Zurich_cross51_uniform", "Zurich-IMC",
        "cross_site_compartment", "all51", "CENTER_vs_PERIPHERY", ["CENTER", "PERIPHERY"], cross_site=True,
        source_path="discovery_20261215/derived/replay_Zurich.csv", cap=24, spatial_csv=None,
        notes="Uniform b=24 sensitivity check eliminating 2-core cap heterogeneity"
    )

    # 4d. PUCH Melanoma IMC (cross-site n=16 + same-site invasive n=16 & tumor n=10)
    puch = pd.read_csv(DERIVED / "replay_PUCH.csv")
    eval_imc_cohort(
        puch, "PUCH_cross16", "PUCH-IMC",
        "cross_site_compartment", "all16", "tumor_vs_invasive", ["tumor", "invasive"], cross_site=True,
        source_path="discovery_20261215/derived/replay_PUCH.csv", cap=200, spatial_csv=DERIVED / "spatial/PUCH.csv",
        notes="Cross-site melanoma IMC (>=2 tumor and >=2 invasive ROIs/patient)"
    )
    puch_all = pd.read_csv(DERIVED / "PUCH_all.csv")
    for site_p in ["invasive", "tumor"]:
        sp_pids = puch_all[puch_all.location == site_p].groupby("PID").size()
        sp_pids = sp_pids[sp_pids >= 3].index
        eval_imc_cohort(
            puch_all[(puch_all.location == site_p) & puch_all.PID.isin(sp_pids)],
            f"PUCH_{site_p}_same{len(sp_pids)}", "PUCH-IMC",
            "same_site_exchangeable", f"all{len(sp_pids)}", site_p, [site_p], cross_site=False,
            source_path="discovery_20261215/derived/PUCH_all.csv", cap=200, spatial_csv=None,
            notes=f"Same-site melanoma IMC (>=3 {site_p} ROIs/patient)"
        )

    df_cohort = pd.DataFrame(cohort_rows)
    df_bench = pd.DataFrame(bench_rows)

    # -----------------------------------------------------------------------
    # Cross-verification assertions against existing audited tables (< 1e-9)
    # -----------------------------------------------------------------------
    # 1) CPTAC3 5mm2 & 2mm2 random vs swap_roles.csv
    sr = pd.read_csv(DISC_RES / "swap_roles.csv").set_index(["area", "role"])
    for area in [5, 2]:
        r_c = df_bench.query('cohort_id==@cid and loss_type=="L1_MARE"', local_dict=dict(cid=f"CPTAC3_{area}mm2_random")).iloc[0]
        assert abs(r_c["A_single_true"] - sr.loc[(area, "intact"), "one"]) < TOL
        assert abs(r_c["B_split_true"] - sr.loc[(area, "intact"), "two"]) < TOL
        assert abs(r_c["C_split_mismatch_s2"] - sr.loc[(area, "second"), "two"]) < TOL
        assert abs(r_c["D1_single_swap_s1"] - sr.loc[(area, "first"), "one"]) < TOL
        assert abs(r_c["gain_C_mismatch_s2"] - sr.loc[(area, "second"), "gain"]) < TOL
        assert abs(r_c["gain_D_swap_s1"] - sr.loc[(area, "first"), "gain"]) < TOL
        assert abs(r_c["gain_F_wrong_target"] - sr.loc[(area, "target"), "gain"]) < TOL

    # 2) IMC cohorts vs prior_art/mismatch_estimates.csv and results/no_patient.csv
    me = pd.read_csv(PRIOR_ART / "mismatch_estimates.csv").query('cap=="observed" and loss=="MSE"').set_index(["cohort", "marker", "contrast"])
    np_df = pd.read_csv(DISC_RES / "no_patient.csv").set_index(["cohort", "trait", "rule"])
    for orig_coh, our_base in [
        ("Zurich", "Zurich_cross51"),
        ("FDZS", "FDZS_cross33"),
        ("PUCH", "PUCH_cross16"),
        ("NeoTRIP", "NeoTRIP_n112_same"),
    ]:
        for trait in ["tumour", "immune"]:
            r_i = df_bench.query(
                'cohort_id==@cid and loss_type=="L2_MSE"',
                local_dict=dict(cid=f"{our_base}_{trait}_b200")
            ).iloc[0]
            assert abs(r_i["gain_B_true"] - me.loc[(orig_coh, trait, "gain"), "estimate"]) < 1e-7
            assert abs(r_i["gain_C_mismatch_s2"] - me.loc[(orig_coh, trait, "gain_wrong_aux"), "estimate"]) < 1e-7
            assert abs(r_i["gain_F_wrong_target"] - me.loc[(orig_coh, trait, "gain_wrong_target"), "estimate"]) < 1e-7
            assert abs(r_i["price_wrong_s2"] - me.loc[(orig_coh, trait, "wrong_aux_loss_minus_real_mixed_loss"), "estimate"]) < 1e-7
            assert abs(r_i["E_rmse"] - np_df.loc[(orig_coh, trait, "one"), "rmse_0"]) < 1e-7
            assert abs(r_i["A_rmse"] - np_df.loc[(orig_coh, trait, "one"), "rmse"]) < 1e-7
            assert abs(r_i["B_rmse"] - np_df.loc[(orig_coh, trait, "split"), "rmse"]) < 1e-7
            assert abs(r_i["own_single_vs_pop"] - np_df.loc[(orig_coh, trait, "one"), "mse_saved"]) < 1e-7
            assert abs(r_i["own_single_vs_pop_ci_lo"] - np_df.loc[(orig_coh, trait, "one"), "jack_low"]) < 1e-6
            assert abs(r_i["own_single_vs_pop_ci_hi"] - np_df.loc[(orig_coh, trait, "one"), "jack_high"]) < 1e-6

    df_cohort.to_csv(EMP_DIR / "cohort_summary.csv", index=False)
    df_bench.to_csv(EMP_DIR / "fixed_ref_role_swaps.csv", index=False)
    print(f"  PASS Tasks 3 & 4 ({len(df_cohort)} cohort rows, {len(df_bench)} benchmark rows, all cross-checks <1e-7).", flush=True)
    return df_cohort, df_bench


def main() -> None:
    t0 = time.time()
    run_task1_partitions()
    run_task2_undiluted_swaps()
    run_tasks3_and_4()
    print(f"ALL EMPIRICAL AUDIT DELIVERABLES COMPLETE in {time.time() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
