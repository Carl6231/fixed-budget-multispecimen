#!/usr/bin/env python3
"""Track B Zero-Leakage Out-of-Fold LOPO BLUP & Unbalanced-Cohort Audit.

Strictly read-only with respect to all original RadioPath-Limits,
discovery_20261215, and Phase 1 empirical CSVs. Writes ONLY inside:
    empirical/

New Track B deliverables written:
    1. puch_discrepancy_audit.csv
    2. lopo_blup_results.csv

Methodological guarantees:
- Strict Leave-One-Patient-Out (LOPO) zero leakage: in every fold holding out
  patient i, ALL means, variance components, cross-site covariances, BLUP/OLS
  weights, and mismatched-donor pools are estimated strictly from the n-1
  training patients (verified programmatically via perturbation invariance).
- Evaluates BOTH:
    (a) vc_blup  : Equal-patient Empirical-Bayes variance-component BLUP
                   (PSD-constrained 2x2 patient covariance in cross-site designs)
    (b) ols_lopo : Exact patient-balanced training-moment OLS linear regression
                   (cross-checked <1e-7 against discovery_20261215/results/no_patient.csv)
- Evaluates ALL 8 arms (M0_LOPO, M1_raw_full, M1_blup_full, M1_blup_half,
  M2_raw_split, M2_blup_split, M2_wrong_s2_raw, M2_wrong_s2_blup) and 9 contrasts
  (including conditional linear incremental value I_2_given_1 and fixed-budget
  net predictive utility D_BLUP) separately under L2_RawMSE (exact theoretical
  estimand), L1_MAE, plus L2_RelMSE and L1_MARE on positive density cohorts.
- Reports 4 clearly labeled 95% CIs for EVERY contrast:
    1. paired_t      : Paired t-interval on patient-level OOF contrasts (== OOF jackknife)
    2. jack_refit    : Exact refit delete-1 jackknife (re-fitting all LOPO weights
                       and donor pools on every n-1 leave-one-patient-out cohort)
    3. boot_pct      : Patient-level paired bootstrap percentile CI (B=5,000, seed=20261215)
    4. boot_bca      : Patient-level paired bootstrap BCa CI (with explicit bca_valid flag)
"""
from __future__ import annotations

import time
import warnings
from functools import lru_cache
from itertools import permutations
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm, t as t_dist

EMP_DIR = Path(__file__).resolve().parent
DISC_DIR = EMP_DIR.parents[1]
ROOT_DIR = DISC_DIR.parent
RES_DIR = ROOT_DIR / "results"
DISC_RES = DISC_DIR / "results"
DERIVED = DISC_DIR / "derived"

SEED = 20261215
N_BOOT = 5000
ORDERS3 = list(permutations(range(3)))

ARM_NAMES = [
    "M0_LOPO",
    "M1_raw_full",
    "M1_blup_full",
    "M1_blup_half",
    "M2_raw_split",
    "M2_blup_split",
    "M2_wrong_s2_raw",
    "M2_wrong_s2_blup",
]

# Contrast definitions: (name, arm_a, arm_b, ref_arm) meaning contrast = arm_a - arm_b
# Positive values mean arm_b beats arm_a (lower loss), EXCEPT price_wrong_s2 where
# arm_a = wrong_s2 and arm_b = true_split so positive = extra error caused by mismatch.
CONTRAST_SPECS = [
    ("I_2_given_1", "M1_blup_half", "M2_blup_split", "M1_blup_half"),
    ("D_BLUP", "M1_blup_full", "M2_blup_split", "M1_blup_full"),
    ("raw_split_gain", "M1_raw_full", "M2_raw_split", "M1_raw_full"),
    ("cal_gain_1", "M1_raw_full", "M1_blup_full", "M1_raw_full"),
    ("cal_gain_2", "M2_raw_split", "M2_blup_split", "M2_raw_split"),
    ("M0_vs_M1_blup", "M0_LOPO", "M1_blup_full", "M0_LOPO"),
    ("M0_vs_M2_blup", "M0_LOPO", "M2_blup_split", "M0_LOPO"),
    ("price_wrong_s2_raw", "M2_wrong_s2_raw", "M2_raw_split", "M2_raw_split"),
    ("price_wrong_s2_blup", "M2_wrong_s2_blup", "M2_blup_split", "M2_blup_split"),
]


# ---------------------------------------------------------------------------
# Numeric & statistical utilities
# ---------------------------------------------------------------------------
def dot1d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(a * b))


@lru_cache(None)
def hyper_pmf(y: int, N: int, b: int) -> np.ndarray:
    scale = comb(N, b)
    return np.array([comb(y, k) * comb(N - y, b - k) / scale for k in range(b + 1)], dtype=float)


@lru_cache(None)
def get_boot_indices(n: int) -> np.ndarray:
    """Deterministic paired patient bootstrap index matrix shared across contrasts of size n."""
    rng = np.random.default_rng(SEED + int(n))
    return rng.integers(0, n, size=(N_BOOT, n))


def sign_stats(per_pat: np.ndarray, tol: float = 1e-12) -> tuple[int, int, float, float]:
    n = len(per_pat)
    pos = int(np.sum(per_pat > tol))
    frac = pos / n
    pval = float(binomtest(pos, n, 0.5, alternative="two-sided").pvalue)
    return pos, n, frac, pval


def psd_clamp_2x2(a: float, b: float, c: float) -> tuple[float, float, float]:
    """Project a symmetric 2x2 matrix [[a, b], [b, c]] onto the PSD cone."""
    mat = np.array([[a, b], [b, c]], dtype=float)
    vals, vecs = np.linalg.eigh(mat)
    vals = np.maximum(vals, 0.0)
    # Reconstruct without BLAS matmul to avoid spurious macOS Accelerate FP warnings
    rec = (
        vals[0] * np.outer(vecs[:, 0], vecs[:, 0])
        + vals[1] * np.outer(vecs[:, 1], vecs[:, 1])
    )
    return float(rec[0, 0]), float(0.5 * (rec[0, 1] + rec[1, 0])), float(rec[1, 1])


def solve_2x2_safe(s11: float, s12: float, s22: float, c1: float, c2: float) -> tuple[float, float]:
    """Closed-form 2x2 symmetric linear solver with safe degenerate fallback."""
    det = s11 * s22 - s12 * s12
    scale = max(abs(s11 * s22), 1.0)
    if det > 1e-14 * scale:
        return float((s22 * c1 - s12 * c2) / det), float((-s12 * c1 + s11 * c2) / det)
    # Degenerate fallback via pseudoinverse
    mat = np.array([[s11, s12], [s12, s22]], dtype=float)
    rhs = np.array([c1, c2], dtype=float)
    sol = np.linalg.lstsq(mat, rhs, rcond=1e-12)[0]
    return float(sol[0]), float(sol[1])


def solve_gram_safe(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve linear normal equations safely without macOS BLAS matmul warnings."""
    try:
        cond = np.linalg.cond(gram)
        if np.isfinite(cond) and cond < 1e12:
            return np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        pass
    return np.linalg.lstsq(gram, rhs, rcond=1e-12)[0]


def quad_form_vec(v: np.ndarray, M: np.ndarray) -> float:
    """Exact v^T M v avoiding BLAS matmul warnings."""
    return float(np.sum(np.outer(v, v) * M))


@lru_cache(None)
def unit_grid(n_steps: int) -> np.ndarray:
    return np.arange(n_steps + 1, dtype=float) / float(n_steps)


def exact_l1_bilinear_hyper(
    pmf1: np.ndarray,
    pmf2: np.ndarray,
    h: int,
    b0: float,
    w1: float,
    w2: float,
    z: float,
    pmf2_cdfs: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> float:
    """Exact E|b0 + w1*X1 + w2*X2 - z| for independent discrete draws on {0..h}/h.

    O(h) closed-form using exact CDF/first-moment prefix sums (zero h x h matrix).
    """
    grid = unit_grid(h)
    c = (b0 - z) + w1 * grid  # length h+1
    if abs(w2) <= 1e-15:
        return dot1d(pmf1, np.abs(c))
    if w2 < 0.0:
        c = -c
        w2 = -w2
    if pmf2_cdfs is None:
        cdf_p = np.empty(h + 2, dtype=float)
        cdf_p[0] = 0.0
        np.cumsum(pmf2, out=cdf_p[1:])
        cdf_m = np.empty(h + 2, dtype=float)
        cdf_m[0] = 0.0
        np.cumsum(pmf2 * grid, out=cdf_m[1:])
        mean_x2 = cdf_m[-1]
    else:
        cdf_p, cdf_m, mean_x2 = pmf2_cdfs
    u = np.ceil(-float(h) * c / w2)
    u = np.clip(u, 0.0, float(h + 1)).astype(np.int64)
    inner = c * (1.0 - 2.0 * cdf_p[u]) + w2 * (mean_x2 - 2.0 * cdf_m[u])
    return dot1d(pmf1, inner)


def precompute_pmf_cdfs(pmf: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray, float]:
    grid = unit_grid(h)
    cdf_p = np.empty(h + 2, dtype=float)
    cdf_p[0] = 0.0
    np.cumsum(pmf, out=cdf_p[1:])
    cdf_m = np.empty(h + 2, dtype=float)
    cdf_m[0] = 0.0
    np.cumsum(pmf * grid, out=cdf_m[1:])
    return cdf_p, cdf_m, float(cdf_m[-1])


def verify_l1_bilinear_identity() -> None:
    """Unit test proving exact_l1_bilinear_hyper matches brute-force 2D to <1e-14."""
    rng = np.random.default_rng(12345)
    for h in [12, 50, 100]:
        p1 = rng.dirichlet(np.ones(h + 1))
        p2 = rng.dirichlet(np.ones(h + 1))
        g = np.arange(h + 1, dtype=float) / float(h)
        for b0, w1, w2, z in [
            (0.1, 0.6, 0.3, 0.45),
            (0.25, 0.7, -0.2, 0.50),
            (0.0, 0.5, 0.5, 0.0),
            (0.3, 0.0, 0.0, 0.3),
            (-0.1, 0.4, 0.8, 0.6),
            (0.5, -0.3, -0.4, 0.2),
        ]:
            fast = exact_l1_bilinear_hyper(p1, p2, h, b0, w1, w2, z)
            brute = float(
                np.sum(
                    np.outer(p1, p2) * np.abs(b0 + w1 * g[:, None] + w2 * g[None, :] - z)
                )
            )
            assert abs(fast - brute) < 1e-14, (h, b0, w1, w2, z, fast, brute)


def abs_sum_against_sorted(x: np.ndarray, z_sorted: np.ndarray, z_cumsum: np.ndarray) -> np.ndarray:
    """Exact mean_k |x + z_k| for array x against pre-sorted array z_sorted."""
    M = len(z_sorted)
    u = np.searchsorted(z_sorted, -x)
    neg_sum = z_cumsum[u]
    return ((M - 2 * u) * x + z_cumsum[-1] - 2.0 * neg_sum) / float(M)


def summarize_lopo_rows(
    meta: dict,
    model_type: str,
    loss_type: str,
    unit: str,
    is_l2: bool,
    arm_per_pat: dict[str, np.ndarray],
    arm_jack_loo: dict[str, np.ndarray],
    mean_weights: dict[str, float],
) -> list[dict]:
    """Emit 9 tidy contrast rows with all 8 arm losses/RMSEs and 4 labeled 95% CIs."""
    n = len(arm_per_pat["M0_LOPO"])
    crit = float(t_dist.ppf(0.975, n - 1))
    boot_idx = get_boot_indices(n)

    arm_means = {k: float(np.mean(arm_per_pat[k])) for k in ARM_NAMES}
    arm_rmses = {
        "M0_rmse": float(np.sqrt(max(0.0, arm_means["M0_LOPO"]))) if is_l2 else np.nan,
        "M1_raw_rmse": float(np.sqrt(max(0.0, arm_means["M1_raw_full"]))) if is_l2 else np.nan,
        "M1_blup_rmse": float(np.sqrt(max(0.0, arm_means["M1_blup_full"]))) if is_l2 else np.nan,
        "M1_blup_half_rmse": float(np.sqrt(max(0.0, arm_means["M1_blup_half"]))) if is_l2 else np.nan,
        "M2_raw_rmse": float(np.sqrt(max(0.0, arm_means["M2_raw_split"]))) if is_l2 else np.nan,
        "M2_blup_rmse": float(np.sqrt(max(0.0, arm_means["M2_blup_split"]))) if is_l2 else np.nan,
        "M2_ws2_raw_rmse": float(np.sqrt(max(0.0, arm_means["M2_wrong_s2_raw"]))) if is_l2 else np.nan,
        "M2_ws2_blup_rmse": float(np.sqrt(max(0.0, arm_means["M2_wrong_s2_blup"]))) if is_l2 else np.nan,
    }

    rows = []
    for cname, arm_a, arm_b, ref_arm in CONTRAST_SPECS:
        per_pat = arm_per_pat[arm_a] - arm_per_pat[arm_b]
        j_loo = arm_jack_loo[arm_a] - arm_jack_loo[arm_b]
        est = float(np.mean(per_pat))
        ref_val = arm_means[ref_arm]
        pct_red = (100.0 * est / ref_val) if (np.isfinite(ref_val) and abs(ref_val) > 1e-15) else np.nan

        # 1. Paired t 95% CI (== OOF-fixed delete-1 jackknife)
        sd = float(np.std(per_pat, ddof=1))
        t_se = sd / np.sqrt(n)
        t_lo = est - crit * t_se
        t_hi = est + crit * t_se

        # 2. Exact refit delete-1 jackknife 95% CI
        j_se = float(np.sqrt(n - 1) * np.std(j_loo, ddof=0))
        j_lo = est - crit * j_se
        j_hi = est + crit * j_se

        # 3 & 4. Patient-level paired bootstrap (percentile + BCa)
        boot = per_pat[boot_idx].mean(axis=1)
        b_pct_lo, b_pct_hi = [float(x) for x in np.percentile(boot, [2.5, 97.5])]
        bca_valid = False
        b_bca_lo, b_bca_hi = np.nan, np.nan
        if n >= 4 and sd > 1e-14:
            prop_lt = float(np.mean(boot < est))
            if 0.0 < prop_lt < 1.0:
                z0 = float(norm.ppf(prop_lt))
                oof_loo = (per_pat.sum() - per_pat) / float(n - 1)
                diff_j = float(np.mean(oof_loo)) - oof_loo
                denom = 6.0 * (float(np.sum(diff_j ** 2)) ** 1.5)
                if denom > 1e-30:
                    acc = float(np.sum(diff_j ** 3)) / denom
                    z_lo, z_hi = float(norm.ppf(0.025)), float(norm.ppf(0.975))
                    d1 = 1.0 - acc * (z0 + z_lo)
                    d2 = 1.0 - acc * (z0 + z_hi)
                    if d1 > 1e-9 and d2 > 1e-9:
                        a1 = float(norm.cdf(z0 + (z0 + z_lo) / d1))
                        a2 = float(norm.cdf(z0 + (z0 + z_hi) / d2))
                        if 0.0 < a1 < a2 < 1.0:
                            b_bca_lo = float(np.quantile(boot, a1))
                            b_bca_hi = float(np.quantile(boot, a2))
                            bca_valid = True

        pos_n, _, pos_frac, sign_p = sign_stats(per_pat)
        rows.append(
            dict(
                **meta,
                model_type=model_type,
                loss_type=loss_type,
                unit=unit,
                mean_w1_full=mean_weights["w1_full"],
                mean_w1_half=mean_weights["w1_half"],
                mean_w2_s1=mean_weights["w2_s1"],
                mean_w2_s2=mean_weights["w2_s2"],
                **arm_means,
                **arm_rmses,
                contrast=cname,
                est=est,
                pct_reduction_vs_ref=pct_red,
                paired_t_se=t_se,
                paired_t_ci_lo=t_lo,
                paired_t_ci_hi=t_hi,
                jack_refit_se=j_se,
                jack_refit_ci_lo=j_lo,
                jack_refit_ci_hi=j_hi,
                boot_pct_ci_lo=b_pct_lo,
                boot_pct_ci_hi=b_pct_hi,
                boot_bca_ci_lo=b_bca_lo,
                boot_bca_ci_hi=b_bca_hi,
                bca_valid=int(bca_valid),
                pos_n=pos_n,
                pos_frac=pos_frac,
                sign_p=sign_p,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# PART A: PUCH Discrepancy Algebraic Resolution & Zurich <200-Cell Budget Audit
# ---------------------------------------------------------------------------
def run_puch_and_unbalanced_audit() -> pd.DataFrame:
    print("[Part A] Algebraic resolution of PUCH & unbalanced same-site cohorts...", flush=True)
    bench = pd.read_csv(EMP_DIR / "fixed_ref_role_swaps.csv")
    fd = pd.read_csv(DERIVED / "replay_FDZS.csv")
    neo = pd.read_csv(DERIVED / "replay_NeoTRIP.csv")
    puch_all = pd.read_csv(DERIVED / "PUCH_all.csv")

    tc24_pids = fd[fd.location == "TC"].groupby("PID").size()
    tc24_pids = tc24_pids[tc24_pids >= 3].index

    cohorts_to_audit = []
    for site_p in ["invasive", "tumor"]:
        sp_pids = puch_all[puch_all.location == site_p].groupby("PID").size()
        sp_pids = sp_pids[sp_pids >= 3].index
        cohorts_to_audit.append(
            (
                f"PUCH_{site_p}_same{len(sp_pids)}",
                "PUCH-IMC",
                puch_all[(puch_all.location == site_p) & puch_all.PID.isin(sp_pids)].copy(),
            )
        )
    cohorts_to_audit.extend(
        [
            ("FDZS_IM_same33", "FDZS-1-IMC", fd[fd.location == "IM"].copy()),
            ("FDZS_IM_same_single18", "FDZS-1-IMC", fd[(fd.location == "IM") & fd.single_lesion].copy()),
            ("FDZS_IM_same_multi15", "FDZS-1-IMC", fd[(fd.location == "IM") & (~fd.single_lesion)].copy()),
            # Balanced reference controls (gap == 0.0 identically)
            ("FDZS_TC_same24", "FDZS-1-IMC", fd[(fd.location == "TC") & fd.PID.isin(tc24_pids)].copy()),
            ("NeoTRIP_n112_same", "NeoTRIP-IMC", neo.copy()),
        ]
    )

    audit_rows = []
    for cid_base, dataset, df in cohorts_to_audit:
        df = df.sort_values(["PID", "core"]).reset_index(drop=True)
        for trait in ["tumour", "immune"]:
            y_pp = 100.0 * df[trait].to_numpy(float) / df["n"].to_numpy(float)
            p_arr = df[trait].to_numpy(float) / df["n"].to_numpy(float)
            N_arr = df["n"].to_numpy(float)
            b_full = np.floor(np.minimum(N_arr, 200.0) / 2.0) * 2.0
            b_half = b_full / 2.0
            vf = 10000.0 * p_arr * (1.0 - p_arr) / b_full * (N_arr - b_full) / (N_arr - 1.0)
            vh = 10000.0 * p_arr * (1.0 - p_arr) / b_half * (N_arr - b_half) / (N_arr - 1.0)
            tmp = pd.DataFrame({"PID": df["PID"].to_numpy(), "y": y_pp, "vf": vf, "vh": vh})

            g = tmp.groupby("PID", sort=True)
            m_i = g.size().to_numpy(float)
            bar_y = g["y"].mean().to_numpy(float)
            s2_i = g["y"].var(ddof=1).to_numpy(float)
            k = len(m_i)
            N_tot = float(m_i.sum())
            is_bal = int(np.min(m_i) == np.max(m_i))

            # 1) m_i-weighted 1-way ANOVA (used in cohort_summary.csv)
            grand_anova = float(tmp["y"].mean())
            ss_b = float(np.sum(m_i * (bar_y - grand_anova) ** 2))
            centered = tmp["y"].to_numpy(float) - tmp.groupby("PID")["y"].transform("mean").to_numpy(float)
            ss_w = float(np.sum(centered ** 2))
            ms_b = ss_b / (k - 1)
            ms_w = ss_w / (N_tot - k)
            m0 = (N_tot - float(np.sum(m_i ** 2)) / N_tot) / (k - 1)
            s2_anova = ms_w
            p2_anova_raw = (ms_b - ms_w) / m0
            p2_anova = max(0.0, p2_anova_raw)
            icc_anova_raw = p2_anova_raw / (p2_anova_raw + s2_anova)
            icc_anova = p2_anova / (p2_anova + s2_anova)

            # Sampling penalty (equal-patient mean over ROIs; all these cohorts have n>=200)
            assert np.all(N_arr >= 200.0), f"Unexpected core with n<200 in {cid_base}"
            w_f_eq = float(g["vf"].mean().mean())
            w_h_eq = float(g["vh"].mean().mean())
            pen_eq = 0.5 * w_h_eq - w_f_eq
            # Pooled ROI-weighted penalty for complete bookkeeping
            w_f_roi = float(np.mean(vf))
            w_h_roi = float(np.mean(vh))
            pen_roi = 0.5 * w_h_roi - w_f_roi

            # Note: cohort_summary.csv computed w2_f/w2_h using equal-patient mean (`pen_eq`)
            # while sigma_P2/sigma_S2 used m_i-weighted ANOVA (`p2_anova_raw`, `s2_anova`).
            pred_gB_anova = 0.5 * s2_anova - pen_eq
            pred_gC_anova = 0.5 * (s2_anova - p2_anova_raw) - pen_eq
            pred_price_anova = 0.5 * p2_anova_raw

            # 2) Exact equal-patient unbiased estimators (matching equal-patient benchmark identically)
            s2_eq = float(np.mean(s2_i))
            p2_eq_raw = float(np.var(bar_y, ddof=1) - np.mean(s2_i / m_i))
            p2_eq = max(0.0, p2_eq_raw)
            icc_eq_raw = p2_eq_raw / (p2_eq_raw + s2_eq)
            icc_eq = p2_eq / (p2_eq + s2_eq)

            pred_A_eq = 2.0 * s2_eq + w_f_eq
            pred_B_eq = 1.5 * s2_eq + 0.5 * w_h_eq
            pred_C_eq = 1.5 * s2_eq + 0.5 * p2_eq_raw + 0.5 * w_h_eq
            pred_gB_eq = 0.5 * s2_eq - pen_eq
            pred_gC_eq = 0.5 * (s2_eq - p2_eq_raw) - pen_eq
            pred_price_eq = 0.5 * p2_eq_raw

            # Cross-check against observed Phase 1 fixed_ref_role_swaps.csv to machine precision!
            cid_full = f"{cid_base}_{trait}_b200"
            obs = bench.query('cohort_id == @cid_full and loss_type == "L2_MSE"').iloc[0]
            obs_A = float(obs["A_single_true"])
            obs_B = float(obs["B_split_true"])
            obs_C = float(obs["C_split_mismatch_s2"])
            obs_gB = float(obs["gain_B_true"])
            obs_gC = float(obs["gain_C_mismatch_s2"])
            obs_price = float(obs["price_wrong_s2"])

            resid_A = obs_A - pred_A_eq
            resid_B = obs_B - pred_B_eq
            resid_C = obs_C - pred_C_eq
            resid_gB = obs_gB - pred_gB_eq
            resid_gC = obs_gC - pred_gC_eq
            resid_price = obs_price - pred_price_eq

            assert abs(resid_A) < 1e-11, (cid_full, resid_A)
            assert abs(resid_B) < 1e-11, (cid_full, resid_B)
            assert abs(resid_C) < 1e-11, (cid_full, resid_C)
            assert abs(resid_gB) < 1e-11, (cid_full, resid_gB)
            assert abs(resid_gC) < 1e-11, (cid_full, resid_gC)
            assert abs(resid_price) < 1e-11, (cid_full, resid_price)

            gap_gC_total = obs_gC - pred_gC_anova
            gap_from_P2 = -0.5 * (p2_eq_raw - p2_anova_raw)
            gap_from_S2 = 0.5 * (s2_eq - s2_anova)
            assert abs(gap_gC_total - (gap_from_P2 + gap_from_S2)) < 1e-11
            if is_bal:
                assert abs(gap_gC_total) < 1e-11

            sqdev = (bar_y - grand_anova) ** 2
            corr_m_sqdev = float(np.corrcoef(m_i, sqdev)[0, 1]) if (not is_bal and np.std(sqdev) > 0) else np.nan
            corr_m_s2 = float(np.corrcoef(m_i, s2_i)[0, 1]) if (not is_bal and np.std(s2_i) > 0) else np.nan

            audit_rows.append(
                dict(
                    cohort_id=cid_full,
                    dataset=dataset,
                    trait=trait,
                    n_patients=k,
                    n_rois=int(N_tot),
                    min_m_i=int(np.min(m_i)),
                    max_m_i=int(np.max(m_i)),
                    is_balanced=is_bal,
                    sigma_P2_anova_raw=p2_anova_raw,
                    sigma_S2_anova=s2_anova,
                    ICC_anova_raw=icc_anova_raw,
                    ICC_anova=icc_anova,
                    sigma_P2_eq_raw=p2_eq_raw,
                    sigma_S2_eq=s2_eq,
                    ICC_eq_raw=icc_eq_raw,
                    ICC_eq=icc_eq,
                    pen_eq=pen_eq,
                    pen_roi_pooled=pen_roi,
                    pred_gB_anova=pred_gB_anova,
                    pred_gC_anova=pred_gC_anova,
                    pred_price_anova=pred_price_anova,
                    pred_gB_eq=pred_gB_eq,
                    pred_gC_eq=pred_gC_eq,
                    pred_price_eq=pred_price_eq,
                    obs_A=obs_A,
                    obs_B=obs_B,
                    obs_C=obs_C,
                    obs_gB=obs_gB,
                    obs_gC=obs_gC,
                    obs_price_wrong_s2=obs_price,
                    resid_gB_eq=resid_gB,
                    resid_gC_eq=resid_gC,
                    resid_price_eq=resid_price,
                    gap_gC_total=gap_gC_total,
                    gap_gC_from_sigma_P2=gap_from_P2,
                    gap_gC_from_sigma_S2=gap_from_S2,
                    pct_gap_from_sigma_P2=(
                        100.0 * gap_from_P2 / gap_gC_total if abs(gap_gC_total) > 1e-9 else np.nan
                    ),
                    pct_gap_from_sigma_S2=(
                        100.0 * gap_from_S2 / gap_gC_total if abs(gap_gC_total) > 1e-9 else np.nan
                    ),
                    corr_mi_sqdev=corr_m_sqdev,
                    corr_mi_s2i=corr_m_s2,
                    notes=(
                        "Balanced m_i: pooled ANOVA == equal-patient identically"
                        if is_bal
                        else "Unbalanced m_i: equal-patient estimator matches observed benchmark to <1e-12"
                    ),
                )
            )

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(EMP_DIR / "puch_discrepancy_audit.csv", index=False)

    # Verify PUCH_invasive_same16_tumour_b200 key numbers
    r_puch = df_audit.query('cohort_id == "PUCH_invasive_same16_tumour_b200"').iloc[0]
    assert abs(r_puch["ICC_anova"] - 0.497159) < 1e-5
    assert abs(r_puch["ICC_eq"] - 0.621292) < 1e-5
    assert abs(r_puch["resid_gC_eq"]) < 1e-12
    print(
        f"  PASS Part A ({len(df_audit)} rows; PUCH_invasive_tumour ICC_anova={r_puch['ICC_anova']:.5f} -> "
        f"ICC_eq={r_puch['ICC_eq']:.5f}, resid_gC_eq={r_puch['resid_gC_eq']:.3e}).",
        flush=True,
    )

    # Verify Zurich <200-cell cores exact counts (logged for Track B report)
    zur = pd.read_csv(DERIVED / "replay_Zurich.csv").sort_values(["PID", "location", "core"])
    small = zur[zur["n"] < 200]
    assert len(small) == 2, f"Expected 2 Zurich cores with n<200, found {len(small)}"
    assert sorted(small["n"].tolist()) == [24, 101]
    print(
        f"  Verified Zurich <200-cell cores: {len(small)}/204 cores "
        f"({list(zip(small['PID'].tolist(), small['core'].tolist(), small['location'].tolist(), small['n'].tolist()))}).",
        flush=True,
    )
    return df_audit


# ---------------------------------------------------------------------------
# PART B: Family 1 — CPTAC-CCRCC 3-specimen H&E LOPO BLUP & OLS
# ---------------------------------------------------------------------------
def load_cptac3(area: int, strategy: str):
    rows = pd.read_parquet(RES_DIR / "third_draws.parquet")
    pats = (
        pd.read_csv(RES_DIR / "third_patients.csv")
        .query('domain == "primary" and budget == @area and strategy == @strategy')
        .patient_id.sort_values()
        .tolist()
    )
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


def fit_cptac_fold(
    ref: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    train_idx: list[int],
    model_type: str,
) -> dict:
    """Fit same-site predictors strictly on training patients train_idx (ZERO leakage)."""
    tr_ref = ref[train_idx]  # (nt, 3)
    tr_F = F[train_idx]      # (nt, 3, 100)
    tr_H = H[train_idx]      # (nt, 3, 100)
    bar_y = tr_ref.mean(axis=1)
    mu0 = float(bar_y.mean())

    if model_type == "vc_blup":
        s2_k = tr_ref.var(axis=1, ddof=1)
        sigma_s2 = float(s2_k.mean())
        sigma_p2 = max(0.0, float(np.var(bar_y, ddof=1) - np.mean(s2_k / 3.0)))
        w_full = float(np.mean((tr_F - tr_ref[:, :, None]) ** 2))
        w_half = float(np.mean((tr_H - tr_ref[:, :, None]) ** 2))
        d1f = sigma_p2 + sigma_s2 + w_full
        d1h = sigma_p2 + sigma_s2 + w_half
        d2 = sigma_p2 + 0.5 * (sigma_s2 + w_half)
        w1f = sigma_p2 / d1f if d1f > 1e-15 else 0.0
        w1h = sigma_p2 / d1h if d1h > 1e-15 else 0.0
        w2 = sigma_p2 / d2 if d2 > 1e-15 else 0.0
        return dict(
            mu0=mu0,
            b0_1f=mu0 * (1.0 - w1f),
            w1_full=w1f,
            b0_1h=mu0 * (1.0 - w1h),
            w1_half=w1h,
            b0_2=mu0 * (1.0 - w2),
            w2_s1=0.5 * w2,
            w2_s2=0.5 * w2,
        )

    assert model_type == "ols_lopo"
    # Exact equal-patient training moments over all 6 ordered triples (s1, s2, tg) and 100 draws
    ez = 0.0
    ex1f = ex1f2 = ex1fz = 0.0
    ex1h = ex1h2 = ex1hz = 0.0
    exb = exb2 = exbz = 0.0
    for s1, s2, tg in ORDERS3:
        z = tr_ref[:, tg][:, None]
        x1f = tr_F[:, s1, :]
        x1h = tr_H[:, s1, :]
        xb = 0.5 * (tr_H[:, s1, :] + tr_H[:, s2, :])
        ez += float(z.mean()) / 6.0
        ex1f += float(x1f.mean()) / 6.0
        ex1f2 += float((x1f * x1f).mean()) / 6.0
        ex1fz += float((x1f * z).mean()) / 6.0
        ex1h += float(x1h.mean()) / 6.0
        ex1h2 += float((x1h * x1h).mean()) / 6.0
        ex1hz += float((x1h * z).mean()) / 6.0
        exb += float(xb.mean()) / 6.0
        exb2 += float((xb * xb).mean()) / 6.0
        exbz += float((xb * z).mean()) / 6.0

    def ols1(ex: float, ex2: float, exz: float) -> tuple[float, float]:
        vx = ex2 - ex * ex
        cov = exz - ex * ez
        w = cov / vx if vx > 1e-15 else 0.0
        return ez - w * ex, w

    b0_1f, w1f = ols1(ex1f, ex1f2, ex1fz)
    b0_1h, w1h = ols1(ex1h, ex1h2, ex1hz)
    b0_2, w2 = ols1(exb, exb2, exbz)
    return dict(
        mu0=mu0,
        b0_1f=b0_1f,
        w1_full=w1f,
        b0_1h=b0_1h,
        w1_half=w1h,
        b0_2=b0_2,
        w2_s1=0.5 * w2,
        w2_s2=0.5 * w2,
    )


def eval_cptac_subset(
    ref: np.ndarray,
    F: np.ndarray,
    H: np.ndarray,
    subset_idx: list[int],
    model_type: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Run strict LOPO on subset_idx across all 4 losses on CPTAC-CCRCC."""
    m = len(subset_idx)
    losses = ["L2_RawMSE", "L2_RelMSE", "L1_MAE", "L1_MARE"]
    out = {ln: {a: np.zeros(m) for a in ARM_NAMES} for ln in losses}
    ws = {k: [] for k in ["w1_full", "w1_half", "w2_s1", "w2_s2"]}

    for pos_i, i in enumerate(subset_idx):
        tr_idx = [k for k in subset_idx if k != i]
        p = fit_cptac_fold(ref, F, H, tr_idx, model_type)
        ws["w1_full"].append(p["w1_full"])
        ws["w1_half"].append(p["w1_half"])
        ws["w2_s1"].append(p["w2_s1"])
        ws["w2_s2"].append(p["w2_s2"])

        H_donors = H[tr_idx]  # (m-1, 3, 100)
        acc = {ln: {a: 0.0 for a in ARM_NAMES} for ln in losses}
        for s1, s2, tg in ORDERS3:
            y = ref[i, tg]
            x1f = F[i, s1]
            x1h = H[i, s1]
            x2h = H[i, s2]

            preds = {
                "M0_LOPO": np.full_like(x1f, p["mu0"]),
                "M1_raw_full": x1f,
                "M1_blup_full": p["b0_1f"] + p["w1_full"] * x1f,
                "M1_blup_half": p["b0_1h"] + p["w1_half"] * x1h,
                "M2_raw_split": 0.5 * (x1h + x2h),
                "M2_blup_split": p["b0_2"] + p["w2_s1"] * x1h + p["w2_s2"] * x2h,
                "M2_wrong_s2_raw": 0.5 * (x1h[None, None, :] + H_donors),
                "M2_wrong_s2_blup": p["b0_2"] + p["w2_s1"] * x1h[None, None, :] + p["w2_s2"] * H_donors,
            }
            for arm, pr in preds.items():
                err = pr - y
                mse = float(np.mean(err * err))
                mae = float(np.mean(np.abs(err)))
                acc["L2_RawMSE"][arm] += mse / 6.0
                acc["L2_RelMSE"][arm] += (10000.0 * mse / (y * y)) / 6.0
                acc["L1_MAE"][arm] += mae / 6.0
                acc["L1_MARE"][arm] += (100.0 * mae / y) / 6.0

        for ln in losses:
            for arm in ARM_NAMES:
                out[ln][arm][pos_i] = acc[ln][arm]

    mean_w = {k: float(np.mean(v)) for k, v in ws.items()}
    return out, mean_w


def run_cptac_lopo() -> list[dict]:
    print("[Part C1] CPTAC-CCRCC LOPO BLUP & OLS (5 & 2 mm2 x 3 strategies)...", flush=True)
    bench = pd.read_csv(EMP_DIR / "fixed_ref_role_swaps.csv")
    rows = []
    loss_meta = [
        ("L2_RawMSE", "(nuclei/mm2)^2", True),
        ("L2_RelMSE", "pct2", True),
        ("L1_MAE", "nuclei/mm2", False),
        ("L1_MARE", "pct", False),
    ]
    for area in [5, 2]:
        for strat in ["random", "systematic", "nearby"]:
            n, pats, ref, F, H = load_cptac3(area, strat)
            bar_y = ref.mean(axis=1)
            s2_eq = float(ref.var(axis=1, ddof=1).mean())
            p2_eq = max(0.0, float(np.var(bar_y, ddof=1) - np.mean(ref.var(axis=1, ddof=1) / 3.0)))
            w_f = float(np.mean((F - ref[:, :, None]) ** 2))
            icc_eq = p2_eq / (p2_eq + s2_eq) if (p2_eq + s2_eq) > 0 else 0.0
            icc_tot = p2_eq / (p2_eq + s2_eq + w_f) if (p2_eq + s2_eq + w_f) > 0 else 0.0
            cid = f"CPTAC3_{area}mm2_{strat}"
            meta = dict(
                cohort_id=cid,
                dataset="CPTAC-CCRCC-3",
                design_type="same_site_exchangeable",
                lesion_stratum="primary_renal",
                site_scope="whole_tumor",
                readout="nuclear_density",
                sampler=strat,
                budget=f"{area}mm2",
                n_patients=n,
                ICC_eq=icc_eq,
                ICC_total_eq=icc_tot,
                site_mean_diff=np.nan,
            )
            all_idx = list(range(n))
            for mtype in ["vc_blup", "ols_lopo"]:
                full_res, mean_w = eval_cptac_subset(ref, F, H, all_idx, mtype)
                jack_loo = {ln: {a: np.zeros(n) for a in ARM_NAMES} for ln, _, _ in loss_meta}
                for omit in range(n):
                    sub_idx = [k for k in all_idx if k != omit]
                    sub_res, _ = eval_cptac_subset(ref, F, H, sub_idx, mtype)
                    for ln, _, _ in loss_meta:
                        for arm in ARM_NAMES:
                            jack_loo[ln][arm][omit] = float(np.mean(sub_res[ln][arm]))

                # Cross-check raw arms & M0 against Phase 1 fixed_ref_role_swaps.csv (<1e-9)
                for ln, unit, is_l2 in loss_meta:
                    ref_r = bench.query('cohort_id == @cid and loss_type == @ln').iloc[0]
                    assert abs(np.mean(full_res[ln]["M0_LOPO"]) - ref_r["E_pop_mean_loo"]) < 1e-9
                    assert abs(np.mean(full_res[ln]["M1_raw_full"]) - ref_r["A_single_true"]) < 1e-9
                    assert abs(np.mean(full_res[ln]["M2_raw_split"]) - ref_r["B_split_true"]) < 1e-9
                    assert abs(np.mean(full_res[ln]["M2_wrong_s2_raw"]) - ref_r["C_split_mismatch_s2"]) < 1e-9
                    rows.extend(
                        summarize_lopo_rows(
                            meta, mtype, ln, unit, is_l2, full_res[ln], jack_loo[ln], mean_w
                        )
                    )
    print(f"  PASS CPTAC-CCRCC ({len(rows)} rows; raw arms verified <1e-9 vs Phase 1).", flush=True)
    return rows


# ---------------------------------------------------------------------------
# PART C2: Family 2 — FDZS-1 Spatial Grid LOPO BLUP & OLS
# ---------------------------------------------------------------------------
def fit_grid_fold(
    tot: np.ndarray,
    v_full: np.ndarray,
    v_half: np.ndarray,
    train_idx: list[int],
    model_type: str,
) -> dict:
    """Fit same-site FDZS spatial-grid predictor strictly on train_idx (ZERO leakage)."""
    tr_tot = tot[train_idx]      # (nt, 3)
    tr_vf = v_full[train_idx]    # (nt, 3)
    tr_vh = v_half[train_idx]    # (nt, 3)
    bar_y = tr_tot.mean(axis=1)
    mu0 = float(bar_y.mean())

    if model_type == "vc_blup":
        s2_k = tr_tot.var(axis=1, ddof=1)
        sigma_s2 = float(s2_k.mean())
        sigma_p2 = max(0.0, float(np.var(bar_y, ddof=1) - np.mean(s2_k / 3.0)))
        w_f = float(tr_vf.mean())
        w_h = float(tr_vh.mean())
        d1f = sigma_p2 + sigma_s2 + w_f
        d1h = sigma_p2 + sigma_s2 + w_h
        d2 = sigma_p2 + 0.5 * (sigma_s2 + w_h)
        w1f = sigma_p2 / d1f if d1f > 1e-15 else 0.0
        w1h = sigma_p2 / d1h if d1h > 1e-15 else 0.0
        w2 = sigma_p2 / d2 if d2 > 1e-15 else 0.0
        return dict(
            mu0=mu0,
            b0_1f=mu0 * (1.0 - w1f),
            w1_full=w1f,
            b0_1h=mu0 * (1.0 - w1h),
            w1_half=w1h,
            b0_2=mu0 * (1.0 - w2),
            w2_s1=0.5 * w2,
            w2_s2=0.5 * w2,
        )

    assert model_type == "ols_lopo"
    # Exact unbiased grid moments: E[X_full|ROI] = tot, Var(X_full|ROI) = v_full, etc.
    ez = ex1 = float(tr_tot.mean())
    ex1f2 = float(np.mean(tr_tot ** 2 + tr_vf))
    ex1h2 = float(np.mean(tr_tot ** 2 + tr_vh))
    # Cross-ROI E[tot[s1] * tot[tg]] over distinct pairs s1 != tg
    cross_sum = 0.0
    xb2_sum = 0.0
    for s1, s2, tg in ORDERS3:
        cross_sum += float(np.mean(tr_tot[:, s1] * tr_tot[:, tg])) / 6.0
        xb2_sum += float(
            np.mean((0.5 * (tr_tot[:, s1] + tr_tot[:, s2])) ** 2 + 0.25 * (tr_vh[:, s1] + tr_vh[:, s2]))
        ) / 6.0

    def ols1(ex: float, ex2: float, exz: float) -> tuple[float, float]:
        vx = ex2 - ex * ex
        cov = exz - ex * ez
        w = cov / vx if vx > 1e-15 else 0.0
        return ez - w * ex, w

    b0_1f, w1f = ols1(ex1, ex1f2, cross_sum)
    b0_1h, w1h = ols1(ex1, ex1h2, cross_sum)
    b0_2, w2 = ols1(ex1, xb2_sum, cross_sum)
    return dict(
        mu0=mu0,
        b0_1f=b0_1f,
        w1_full=w1f,
        b0_1h=b0_1h,
        w1_half=w1h,
        b0_2=b0_2,
        w2_s1=0.5 * w2,
        w2_s2=0.5 * w2,
    )


def eval_grid_site_subset(
    tot: np.ndarray,
    full_est: np.ndarray,
    half_est: np.ndarray,
    v_full: np.ndarray,
    v_half: np.ndarray,
    subset_idx: list[int],
    model_type: str,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    """Exact enumeration over all 120 / 16 / 256 square draws on one FDZS grid site."""
    m = len(subset_idx)
    losses = ["L2_RawMSE", "L2_RelMSE", "L1_MAE", "L1_MARE"]
    out = {ln: {a: np.zeros(m) for a in ARM_NAMES} for ln in losses}
    ws = {k: [] for k in ["w1_full", "w1_half", "w2_s1", "w2_s2"]}

    for pos_i, i in enumerate(subset_idx):
        tr_idx = [k for k in subset_idx if k != i]
        p = fit_grid_fold(tot, v_full, v_half, tr_idx, model_type)
        ws["w1_full"].append(p["w1_full"])
        ws["w1_half"].append(p["w1_half"])
        ws["w2_s1"].append(p["w2_s1"])
        ws["w2_s2"].append(p["w2_s2"])

        # Donor moments & sorted donor draws for exact L2 and fast O((16+M) log M) L1
        tr_tot = tot[tr_idx]
        tr_vh = v_half[tr_idx]
        d_m1 = float(tr_tot.mean())
        d_m2v = float(np.mean(tr_tot ** 2 + tr_vh))

        tr_h_flat = half_est[tr_idx].ravel()
        z_raw_sorted = np.sort(0.5 * tr_h_flat)
        z_raw_cs = np.r_[0.0, np.cumsum(z_raw_sorted)]
        z_blup_sorted = np.sort(p["w2_s2"] * tr_h_flat)
        z_blup_cs = np.r_[0.0, np.cumsum(z_blup_sorted)]

        acc = {ln: {a: 0.0 for a in ARM_NAMES} for ln in losses}
        for s1, s2, tg in ORDERS3:
            y = tot[i, tg]
            m1, m2 = tot[i, s1], tot[i, s2]
            v1f, v1h, v2h = v_full[i, s1], v_half[i, s1], v_half[i, s2]
            f1 = full_est[i, s1]     # (120,)
            h1 = half_est[i, s1]     # (16,)
            h2 = half_est[i, s2]     # (16,)

            # Exact closed-form L2 RawMSE
            q_m0 = (p["mu0"] - y) ** 2
            q_1r = (m1 - y) ** 2 + v1f
            q_1bf = (p["b0_1f"] + p["w1_full"] * m1 - y) ** 2 + (p["w1_full"] ** 2) * v1f
            q_1bh = (p["b0_1h"] + p["w1_half"] * m1 - y) ** 2 + (p["w1_half"] ** 2) * v1h
            q_2r = (0.5 * (m1 + m2) - y) ** 2 + 0.25 * (v1h + v2h)
            q_2b = (
                (p["b0_2"] + p["w2_s1"] * m1 + p["w2_s2"] * m2 - y) ** 2
                + (p["w2_s1"] ** 2) * v1h
                + (p["w2_s2"] ** 2) * v2h
            )
            a_raw = 0.5 * m1 - y
            q_ws2r = a_raw * a_raw + a_raw * d_m1 + 0.25 * (v1h + d_m2v)
            a_blup = p["b0_2"] + p["w2_s1"] * m1 - y
            q_ws2b = (
                a_blup * a_blup
                + 2.0 * a_blup * p["w2_s2"] * d_m1
                + (p["w2_s1"] ** 2) * v1h
                + (p["w2_s2"] ** 2) * d_m2v
            )

            # Exact enumerated L1 MAE
            e_m0 = abs(p["mu0"] - y)
            e_1r = float(np.abs(f1 - y).mean())
            e_1bf = float(np.abs(p["b0_1f"] + p["w1_full"] * f1 - y).mean())
            e_1bh = float(np.abs(p["b0_1h"] + p["w1_half"] * h1 - y).mean())
            e_2r = float(np.abs(0.5 * (h1[:, None] + h2[None, :]) - y).mean())
            e_2b = float(
                np.abs(p["b0_2"] + p["w2_s1"] * h1[:, None] + p["w2_s2"] * h2[None, :] - y).mean()
            )
            e_ws2r = float(abs_sum_against_sorted(0.5 * h1 - y, z_raw_sorted, z_raw_cs).mean())
            e_ws2b = float(
                abs_sum_against_sorted(p["b0_2"] + p["w2_s1"] * h1 - y, z_blup_sorted, z_blup_cs).mean()
            )

            q_map = dict(
                M0_LOPO=q_m0,
                M1_raw_full=q_1r,
                M1_blup_full=q_1bf,
                M1_blup_half=q_1bh,
                M2_raw_split=q_2r,
                M2_blup_split=q_2b,
                M2_wrong_s2_raw=q_ws2r,
                M2_wrong_s2_blup=q_ws2b,
            )
            e_map = dict(
                M0_LOPO=e_m0,
                M1_raw_full=e_1r,
                M1_blup_full=e_1bf,
                M1_blup_half=e_1bh,
                M2_raw_split=e_2r,
                M2_blup_split=e_2b,
                M2_wrong_s2_raw=e_ws2r,
                M2_wrong_s2_blup=e_ws2b,
            )
            for arm in ARM_NAMES:
                acc["L2_RawMSE"][arm] += q_map[arm] / 6.0
                acc["L2_RelMSE"][arm] += (10000.0 * q_map[arm] / (y * y)) / 6.0
                acc["L1_MAE"][arm] += e_map[arm] / 6.0
                acc["L1_MARE"][arm] += (100.0 * e_map[arm] / y) / 6.0

        for ln in losses:
            for arm in ARM_NAMES:
                out[ln][arm][pos_i] = acc[ln][arm]

    mean_w = {k: float(np.mean(v)) for k, v in ws.items()}
    return out, mean_w


def run_fdzs_grid_lopo() -> list[dict]:
    print("[Part C2] FDZS-1 spatial grid LOPO BLUP & OLS (all24/single12/multi12 x both/TC/IM)...", flush=True)
    bench = pd.read_csv(EMP_DIR / "fixed_ref_role_swaps.csv")
    m_fd = pd.read_csv(DERIVED / "replay_FDZS.csv").sort_values(["PID", "location", "core"])
    cnt_fd = m_fd.groupby(["PID", "location"]).size().unstack()
    sel24 = cnt_fd.index[(cnt_fd[["TC", "IM"]] == 3).all(axis=1)]
    m24 = m_fd[m_fd.PID.isin(sel24)].set_index("core")
    grid = pd.read_csv(DERIVED / "fdzs_grid.csv").pivot(index="ROI", columns="square", values="n").loc[m24.index]
    x_idx, y_idx = np.triu_indices(16, 1)

    loss_meta = [
        ("L2_RawMSE", "(cells/mm2)^2", True),
        ("L2_RelMSE", "pct2", True),
        ("L1_MAE", "cells/mm2", False),
        ("L1_MARE", "pct", False),
    ]
    rows = []

    for sub_lbl, mask_arr in [
        ("all24", np.ones(len(m24), bool)),
        ("single12", m24.single_lesion.to_numpy(bool)),
        ("multi12", ~m24.single_lesion.to_numpy(bool)),
    ]:
        sub_m = m24[mask_arr]
        pids = sorted(sub_m.PID.unique())
        n = len(pids)
        all_idx = list(range(n))

        site_data = {}
        site_vcs = {}
        for site in ["TC", "IM"]:
            f = sub_m[sub_m.location == site]
            tab = np.stack([grid.loc[f[f.PID == p].index].to_numpy(float) for p in pids])  # (n, 3, 16)
            tot = tab.sum(axis=2)
            full_est = 8.0 * (tab[:, :, x_idx] + tab[:, :, y_idx])
            half_est = 16.0 * tab
            v_full = np.mean((full_est - tot[:, :, None]) ** 2, axis=2)
            v_half = np.mean((half_est - tot[:, :, None]) ** 2, axis=2)
            site_data[site] = (tot, full_est, half_est, v_full, v_half)
            bar_y = tot.mean(axis=1)
            s2_eq = float(tot.var(axis=1, ddof=1).mean())
            p2_eq_raw = float(np.var(bar_y, ddof=1) - np.mean(tot.var(axis=1, ddof=1) / 3.0))
            p2_eq = max(0.0, p2_eq_raw)
            w_f = float(v_full.mean())
            site_vcs[site] = dict(
                mean=float(tot.mean()),
                p2_raw=p2_eq_raw,
                p2=p2_eq,
                s2=s2_eq,
                w_f=w_f,
                icc=p2_eq / (p2_eq + s2_eq) if (p2_eq + s2_eq) > 0 else 0.0,
                icc_tot=p2_eq / (p2_eq + s2_eq + w_f) if (p2_eq + s2_eq + w_f) > 0 else 0.0,
            )

        for mtype in ["vc_blup", "ols_lopo"]:
            site_full = {}
            site_jack = {}
            site_mw = {}
            for site in ["TC", "IM"]:
                tot, full_est, half_est, v_full, v_half = site_data[site]
                f_res, mw = eval_grid_site_subset(tot, full_est, half_est, v_full, v_half, all_idx, mtype)
                j_loo = {ln: {a: np.zeros(n) for a in ARM_NAMES} for ln, _, _ in loss_meta}
                for omit in range(n):
                    sub_idx = [k for k in all_idx if k != omit]
                    s_res, _ = eval_grid_site_subset(tot, full_est, half_est, v_full, v_half, sub_idx, mtype)
                    for ln, _, _ in loss_meta:
                        for arm in ARM_NAMES:
                            j_loo[ln][arm][omit] = float(np.mean(s_res[ln][arm]))
                site_full[site] = f_res
                site_jack[site] = j_loo
                site_mw[site] = mw

            for site_lbl in ["both", "TC", "IM"]:
                cid = f"FDZS_grid_{sub_lbl}_{site_lbl}"
                if site_lbl == "both":
                    p2_b = max(0.0, 0.5 * (site_vcs["TC"]["p2_raw"] + site_vcs["IM"]["p2_raw"]))
                    s2_b = 0.5 * (site_vcs["TC"]["s2"] + site_vcs["IM"]["s2"])
                    wf_b = 0.5 * (site_vcs["TC"]["w_f"] + site_vcs["IM"]["w_f"])
                    icc_u = p2_b / (p2_b + s2_b) if (p2_b + s2_b) > 0 else 0.0
                    icc_tu = p2_b / (p2_b + s2_b + wf_b) if (p2_b + s2_b + wf_b) > 0 else 0.0
                    sdiff = site_vcs["TC"]["mean"] - site_vcs["IM"]["mean"]
                    f_use = {
                        ln: {a: 0.5 * (site_full["TC"][ln][a] + site_full["IM"][ln][a]) for a in ARM_NAMES}
                        for ln, _, _ in loss_meta
                    }
                    j_use = {
                        ln: {a: 0.5 * (site_jack["TC"][ln][a] + site_jack["IM"][ln][a]) for a in ARM_NAMES}
                        for ln, _, _ in loss_meta
                    }
                    mw_use = {k: 0.5 * (site_mw["TC"][k] + site_mw["IM"][k]) for k in site_mw["TC"]}
                else:
                    icc_u = site_vcs[site_lbl]["icc"]
                    icc_tu = site_vcs[site_lbl]["icc_tot"]
                    sdiff = np.nan
                    f_use = site_full[site_lbl]
                    j_use = site_jack[site_lbl]
                    mw_use = site_mw[site_lbl]

                meta = dict(
                    cohort_id=cid,
                    dataset="FDZS-1-IMC",
                    design_type="same_site_exchangeable",
                    lesion_stratum=sub_lbl,
                    site_scope=site_lbl,
                    readout="cell_density",
                    sampler="250um_squares_2vs1plus1",
                    budget="0.125mm2_nominal",
                    n_patients=n,
                    ICC_eq=icc_u,
                    ICC_total_eq=icc_tu,
                    site_mean_diff=sdiff,
                )
                for ln, unit, is_l2 in loss_meta:
                    ref_r = bench.query('cohort_id == @cid and loss_type == @ln').iloc[0]
                    assert abs(np.mean(f_use[ln]["M0_LOPO"]) - ref_r["E_pop_mean_loo"]) < 1e-8
                    assert abs(np.mean(f_use[ln]["M1_raw_full"]) - ref_r["A_single_true"]) < 1e-8
                    assert abs(np.mean(f_use[ln]["M2_raw_split"]) - ref_r["B_split_true"]) < 1e-8
                    assert abs(np.mean(f_use[ln]["M2_wrong_s2_raw"]) - ref_r["C_split_mismatch_s2"]) < 1e-8
                    rows.extend(
                        summarize_lopo_rows(meta, mtype, ln, unit, is_l2, f_use[ln], j_use[ln], mw_use)
                    )
    print(f"  PASS FDZS-1 spatial grid ({len(rows)} rows; raw arms verified <1e-8 vs Phase 1).", flush=True)
    return rows


# ---------------------------------------------------------------------------
# PART C3: Family 3 — Multi-ROI IMC Proportions (Hypergeometric + Spatial k-NN)
# ---------------------------------------------------------------------------
def build_imc_patient_cache(
    df: pd.DataFrame,
    trait: str,
    sites: list[str],
    cross_site: bool,
    cap: int = 200,
    spatial_look: dict | None = None,
) -> dict:
    """Precompute exact per-patient sufficient statistics for fast LOPO + refit jackknife.

    All quantities are stored strictly per patient index i = 0..n-1 so that any
    training fold T_i touches ONLY indices k in T_i (zero leakage by construction).
    """
    df = df.sort_values(["PID", "location", "core"]).reset_index(drop=True)
    pids = sorted(df.PID.unique())
    n = len(pids)
    roi = {}
    groups = {}
    for row in df.itertuples():
        roi[row.core] = (int(getattr(row, trait)), int(row.n))
        groups.setdefault((row.PID, row.location), []).append(row.core)

    def p_val(c: str) -> float:
        y, N = roi[c]
        return y / float(N)

    def var_h(c: str, b: int) -> float:
        y, N = roi[c]
        p = y / float(N)
        return p * (1.0 - p) / float(b) * float(N - b) / float(N - 1)

    is_spatial = spatial_look is not None

    # Per-patient, per-site core means, sample variances, and core counts (for vc_blup)
    bar_y = {s: np.zeros(n) for s in sites}
    s2_y = {s: np.zeros(n) for s in sites}
    m_cnt = {s: np.zeros(n) for s in sites}
    z_list = {s: [] for s in sites}
    for i, pid in enumerate(pids):
        for s in sites:
            ps = np.array([p_val(c) for c in groups[(pid, s)]], dtype=float)
            bar_y[s][i] = float(ps.mean())
            s2_y[s][i] = float(ps.var(ddof=1))
            m_cnt[s][i] = float(len(ps))
            z_list[s].append(ps)

    # Exact per-patient triple structures & sufficient moments per direction u in sites
    # Moment matrices for exact patient-balanced OLS (matching region_replication.py):
    #   M_1f : 3x3 for [1, X1f, Z]
    #   M_1h : 3x3 for [1, X1h, Z]
    #   M_2  : 4x4 for [1, X1h, X2h, Z] (cross-site) OR 3x3 for [1, (X1h+X2h)/2, Z] (same-site)
    M_1f = {u: np.zeros((n, 3, 3)) for u in sites}
    M_1h = {u: np.zeros((n, 3, 3)) for u in sites}
    dim2 = 4 if cross_site else 3
    M_2 = {u: np.zeros((n, dim2, dim2)) for u in sites}

    # Within-ROI noise variances averaged over triples of patient i in direction u
    # (for vc_blup: strictly computed from training patients k in T_i!)
    W_1f = {u: np.zeros(n) for u in sites}
    W_1h = {u: np.zeros(n) for u in sites}
    W_2h = {u: np.zeros(n) for u in sites}

    # Exact per-patient target moments (for M0_LOPO fast L2)
    z_m1 = {u: np.zeros(n) for u in sites}
    z_m2 = {u: np.zeros(n) for u in sites}

    # Exact per-patient triple lists for M2_wrong_s2 (L2) and exact L1 MAE
    triples_info = {u: [] for u in sites}
    distinct_b_by_dir = {u: set() for u in sites}

    for u in sites:
        v = sites[1 - sites.index(u)] if cross_site else u
        for i, pid in enumerate(pids):
            u_cores = groups[(pid, u)]
            v_cores = groups[(pid, v)]
            tris = [
                (s1, s2, tg)
                for s1, tg in permutations(u_cores, 2)
                for s2 in v_cores
                if s2 != s1 and s2 != tg
            ]
            nt = len(tris)
            t_records = []
            m1f_acc = np.zeros((3, 3))
            m1h_acc = np.zeros((3, 3))
            m2_acc = np.zeros((dim2, dim2))
            w1f_acc = w1h_acc = w2h_acc = 0.0
            zm1_acc = zm2_acc = 0.0

            for s1, s2, tg in tris:
                z = p_val(tg)
                zm1_acc += z
                zm2_acc += z * z
                if is_spatial:
                    b = 200
                    x1f, v1f = spatial_look[(s1, 200)]
                    x1h, v1h = spatial_look[(s1, 100)]
                    x2h, v2h = spatial_look[(s2, 100)]
                    # Total sampling MSE around whole-core truth (bias^2 + var) for vc_blup
                    w1f_acc += (x1f - p_val(s1)) ** 2 + v1f
                    w1h_acc += (x1h - p_val(s1)) ** 2 + v1h
                    w2h_acc += (x2h - p_val(s2)) ** 2 + v2h
                else:
                    b = min(roi[s1][1], roi[s2][1], cap) // 2 * 2
                    x1f = x1h = p_val(s1)
                    x2h = p_val(s2)
                    v1f = var_h(s1, b)
                    v1h = var_h(s1, b // 2)
                    v2h = var_h(s2, b // 2)
                    w1f_acc += v1f
                    w1h_acc += v1h
                    w2h_acc += v2h
                    distinct_b_by_dir[u].add(b)

                a1f = np.array([1.0, x1f, z])
                m_a = np.outer(a1f, a1f)
                m_a[1, 1] += v1f
                m1f_acc += m_a

                a1h = np.array([1.0, x1h, z])
                m_b = np.outer(a1h, a1h)
                m_b[1, 1] += v1h
                m1h_acc += m_b

                if cross_site:
                    a2 = np.array([1.0, x1h, x2h, z])
                    m_c = np.outer(a2, a2)
                    m_c[1, 1] += v1h
                    m_c[2, 2] += v2h
                    m2_acc += m_c
                else:
                    xm = 0.5 * (x1h + x2h)
                    a2 = np.array([1.0, xm, z])
                    m_c = np.outer(a2, a2)
                    m_c[1, 1] += 0.25 * (v1h + v2h)
                    m2_acc += m_c

                if is_spatial:
                    t_records.append((b, x1f, v1f, x1h, v1h, x2h, v2h, z))
                else:
                    h = b // 2
                    pmf_1f = hyper_pmf(*roi[s1], b)
                    pmf_1h = hyper_pmf(*roi[s1], h)
                    pmf_2h = hyper_pmf(*roi[s2], h)
                    pmf_2raw = np.convolve(pmf_1h, pmf_2h)
                    g_f = unit_grid(b)
                    e1r_const = dot1d(pmf_1f, np.abs(g_f - z))
                    e2r_const = dot1d(pmf_2raw, np.abs(g_f - z))
                    pmf2_cdfs = precompute_pmf_cdfs(pmf_2h, h)
                    t_records.append(
                        (
                            b, x1f, v1f, x1h, v1h, x2h, v2h, z,
                            pmf_1f, pmf_1h, pmf_2h, pmf_2raw, e1r_const, e2r_const, pmf2_cdfs,
                        )
                    )

            M_1f[u][i] = m1f_acc / nt
            M_1h[u][i] = m1h_acc / nt
            M_2[u][i] = m2_acc / nt
            W_1f[u][i] = w1f_acc / nt
            W_1h[u][i] = w1h_acc / nt
            W_2h[u][i] = w2h_acc / nt
            z_m1[u][i] = zm1_acc / nt
            z_m2[u][i] = zm2_acc / nt
            triples_info[u].append(t_records)

    # Precompute donor moments & PMFs per (direction u, budget b) for M2_wrong_s2
    donor_aux_m1 = {}
    donor_aux_m2v = {}
    donor_aux_pmf = {}
    for u in sites:
        v = sites[1 - sites.index(u)] if cross_site else u
        if is_spatial:
            am1 = np.zeros(n)
            am2v = np.zeros(n)
            for j, pid in enumerate(pids):
                ms = np.array([spatial_look[(c, 100)][0] for c in groups[(pid, v)]], dtype=float)
                vs = np.array([spatial_look[(c, 100)][1] for c in groups[(pid, v)]], dtype=float)
                am1[j] = float(ms.mean())
                am2v[j] = float(np.mean(ms * ms + vs))
            donor_aux_m1[(u, 200)] = am1
            donor_aux_m2v[(u, 200)] = am2v
        else:
            for b in sorted(distinct_b_by_dir[u]):
                h = b // 2
                am1 = np.zeros(n)
                am2v = np.zeros(n)
                apmf = np.zeros((n, h + 1))
                for j, pid in enumerate(pids):
                    c_aux = [c for c in groups[(pid, v)] if roi[c][1] >= h]
                    assert len(c_aux) >= 1, (pid, v, h)
                    ps = np.array([p_val(c) for c in c_aux], dtype=float)
                    vs = np.array([var_h(c, h) for c in c_aux], dtype=float)
                    am1[j] = float(ps.mean())
                    am2v[j] = float(np.mean(ps * ps + vs))
                    apmf[j] = np.mean([hyper_pmf(*roi[c], h) for c in c_aux], axis=0)
                donor_aux_m1[(u, b)] = am1
                donor_aux_m2v[(u, b)] = am2v
                donor_aux_pmf[(u, b)] = apmf

    # Full-cohort equal-patient variance summary (descriptive metadata only; NEVER used in folds!)
    vc_site_list = []
    for s in sites:
        s2_eq = float(np.mean(s2_y[s]))
        p2_eq_raw = float(np.var(bar_y[s], ddof=1) - np.mean(s2_y[s] / m_cnt[s]))
        vc_site_list.append((float(np.mean(bar_y[s])), p2_eq_raw, s2_eq, float(np.mean(W_1f[s]))))
    p2_pool = max(0.0, float(np.mean([x[1] for x in vc_site_list])))
    s2_pool = float(np.mean([x[2] for x in vc_site_list]))
    wf_pool = float(np.mean([x[3] for x in vc_site_list]))
    icc_eq = p2_pool / (p2_pool + s2_pool) if (p2_pool + s2_pool) > 0 else 0.0
    icc_tot_eq = p2_pool / (p2_pool + s2_pool + wf_pool) if (p2_pool + s2_pool + wf_pool) > 0 else 0.0
    sdiff_pp = 100.0 * (vc_site_list[0][0] - vc_site_list[1][0]) if len(sites) == 2 else np.nan

    return dict(
        n=n,
        pids=pids,
        sites=sites,
        cross_site=cross_site,
        is_spatial=is_spatial,
        bar_y=bar_y,
        s2_y=s2_y,
        m_cnt=m_cnt,
        z_list=z_list,
        M_1f=M_1f,
        M_1h=M_1h,
        M_2=M_2,
        W_1f=W_1f,
        W_1h=W_1h,
        W_2h=W_2h,
        z_m1=z_m1,
        z_m2=z_m2,
        triples_info=triples_info,
        donor_aux_m1=donor_aux_m1,
        donor_aux_m2v=donor_aux_m2v,
        donor_aux_pmf=donor_aux_pmf,
        icc_eq=icc_eq,
        icc_tot_eq=icc_tot_eq,
        sdiff_pp=sdiff_pp,
    )


def fit_imc_fold_dir(cache: dict, u: str, train_idx: list[int], model_type: str) -> dict:
    """Fit predictor strictly on training patients train_idx for direction u (ZERO leakage)."""
    sites = cache["sites"]
    cross_site = cache["cross_site"]
    v = sites[1 - sites.index(u)] if cross_site else u

    by_u = cache["bar_y"][u][train_idx]
    mu_u = float(by_u.mean())

    if model_type == "vc_blup":
        s2_u_arr = cache["s2_y"][u][train_idx]
        m_u_arr = cache["m_cnt"][u][train_idx]
        sig_s2_u = float(s2_u_arr.mean())
        sig_p2_u_raw = float(np.var(by_u, ddof=1) - np.mean(s2_u_arr / m_u_arr))
        wf_u = float(cache["W_1f"][u][train_idx].mean())
        wh_u = float(cache["W_1h"][u][train_idx].mean())

        if not cross_site:
            sig_p2 = max(0.0, sig_p2_u_raw)
            d1f = sig_p2 + sig_s2_u + wf_u
            d1h = sig_p2 + sig_s2_u + wh_u
            d2 = sig_p2 + 0.5 * (sig_s2_u + wh_u)
            w1f = sig_p2 / d1f if d1f > 1e-15 else 0.0
            w1h = sig_p2 / d1h if d1h > 1e-15 else 0.0
            w2 = sig_p2 / d2 if d2 > 1e-15 else 0.0
            return dict(
                mu0=mu_u,
                b0_1f=mu_u * (1.0 - w1f),
                w1_full=w1f,
                b0_1h=mu_u * (1.0 - w1h),
                w1_half=w1h,
                b0_2=mu_u * (1.0 - w2),
                w2_s1=0.5 * w2,
                w2_s2=0.5 * w2,
            )

        # Cross-site bivariate Empirical-Bayes BLUP with PSD-clamped 2x2 Sigma_P
        by_v = cache["bar_y"][v][train_idx]
        mu_v = float(by_v.mean())
        s2_v_arr = cache["s2_y"][v][train_idx]
        m_v_arr = cache["m_cnt"][v][train_idx]
        sig_s2_v = float(s2_v_arr.mean())
        sig_p2_v_raw = float(np.var(by_v, ddof=1) - np.mean(s2_v_arr / m_v_arr))
        # Exact unbiased cross-site patient covariance (no within-site bias term)
        sig_p_uv_raw = float(np.cov(by_u, by_v, ddof=1)[0, 1])
        p_uu, p_uv, p_vv = psd_clamp_2x2(sig_p2_u_raw, sig_p_uv_raw, sig_p2_v_raw)

        wh_v = float(cache["W_2h"][u][train_idx].mean())
        d1f = p_uu + sig_s2_u + wf_u
        d1h = p_uu + sig_s2_u + wh_u
        w1f = p_uu / d1f if d1f > 1e-15 else 0.0
        w1h = p_uu / d1h if d1h > 1e-15 else 0.0
        s11 = p_uu + sig_s2_u + wh_u
        s22 = p_vv + sig_s2_v + wh_v
        w21, w22 = solve_2x2_safe(s11, p_uv, s22, p_uu, p_uv)
        b0_2 = mu_u - w21 * mu_u - w22 * mu_v
        return dict(
            mu0=mu_u,
            b0_1f=mu_u * (1.0 - w1f),
            w1_full=w1f,
            b0_1h=mu_u * (1.0 - w1h),
            w1_half=w1h,
            b0_2=b0_2,
            w2_s1=w21,
            w2_s2=w22,
        )

    assert model_type == "ols_lopo"
    m1f = cache["M_1f"][u][train_idx].mean(axis=0)
    b1f = solve_gram_safe(m1f[:-1, :-1], m1f[:-1, -1])

    m1h = cache["M_1h"][u][train_idx].mean(axis=0)
    b1h = solve_gram_safe(m1h[:-1, :-1], m1h[:-1, -1])

    m2 = cache["M_2"][u][train_idx].mean(axis=0)
    b2 = solve_gram_safe(m2[:-1, :-1], m2[:-1, -1])
    if cross_site:
        b0_2, w21, w22 = float(b2[0]), float(b2[1]), float(b2[2])
    else:
        b0_2, w21, w22 = float(b2[0]), 0.5 * float(b2[1]), 0.5 * float(b2[1])
    return dict(
        mu0=mu_u,
        b0_1f=float(b1f[0]),
        w1_full=float(b1f[1]),
        b0_1h=float(b1h[0]),
        w1_half=float(b1h[1]),
        b0_2=b0_2,
        w2_s1=w21,
        w2_s2=w22,
    )


def eval_imc_subset(
    cache: dict,
    subset_idx: list[int],
    model_type: str,
    compute_l1: bool,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, dict[str, float]]:
    """Run strict LOPO on subset_idx for an IMC cohort (L2 exact + optional L1 exact)."""
    m = len(subset_idx)
    sites = cache["sites"]
    n_sites = len(sites)
    cross_site = cache["cross_site"]
    is_spatial = cache["is_spatial"]

    l2_out = {a: np.zeros(m) for a in ARM_NAMES}
    l1_out = {a: np.zeros(m) for a in ARM_NAMES} if compute_l1 else None
    ws = {k: [] for k in ["w1_full", "w1_half", "w2_s1", "w2_s2"]}

    # Precompute subset totals for O(1) leave-i-out donor & moment subtraction (zero leakage: i excluded)
    sub_dm1_sum = {key: float(arr[subset_idx].sum()) for key, arr in cache["donor_aux_m1"].items()}
    sub_dm2v_sum = {key: float(arr[subset_idx].sum()) for key, arr in cache["donor_aux_m2v"].items()}
    sub_dpmf_sum = (
        {key: arr[subset_idx].sum(axis=0) for key, arr in cache["donor_aux_pmf"].items()}
        if compute_l1
        else {}
    )
    inv_m1 = 1.0 / float(m - 1)

    for pos_i, i in enumerate(subset_idx):
        tr_idx = [k for k in subset_idx if k != i]
        for u in sites:
            p = fit_imc_fold_dir(cache, u, tr_idx, model_type)
            ws["w1_full"].append(p["w1_full"])
            ws["w1_half"].append(p["w1_half"])
            ws["w2_s1"].append(p["w2_s1"])
            ws["w2_s2"].append(p["w2_s2"])

            # Fast exact L2 for M0, M1_raw, M1_blup_full, M1_blup_half, M2_raw, M2_blup via quadratic forms
            mu0 = p["mu0"]
            q_m0 = mu0 * mu0 - 2.0 * mu0 * cache["z_m1"][u][i] + cache["z_m2"][u][i]
            M1f_i = cache["M_1f"][u][i]
            M1h_i = cache["M_1h"][u][i]
            M2_i = cache["M_2"][u][i]

            q_1r = quad_form_vec(np.array([0.0, 1.0, -1.0]), M1f_i)
            q_1bf = quad_form_vec(np.array([p["b0_1f"], p["w1_full"], -1.0]), M1f_i)
            q_1bh = quad_form_vec(np.array([p["b0_1h"], p["w1_half"], -1.0]), M1h_i)
            if cross_site:
                q_2r = quad_form_vec(np.array([0.0, 0.5, 0.5, -1.0]), M2_i)
                q_2b = quad_form_vec(np.array([p["b0_2"], p["w2_s1"], p["w2_s2"], -1.0]), M2_i)
            else:
                q_2r = quad_form_vec(np.array([0.0, 1.0, -1.0]), M2_i)
                q_2b = quad_form_vec(np.array([p["b0_2"], p["w2_s1"] + p["w2_s2"], -1.0]), M2_i)

            # M2_wrong_s2 L2 + exact L1 across triples of patient i in direction u
            tris = cache["triples_info"][u][i]
            nt = len(tris)
            q_ws2r_acc = 0.0
            q_ws2b_acc = 0.0

            # Precompute training-donor averages per budget b encountered for patient i (strictly j in tr_idx)
            d_m1_cache = {}
            d_m2v_cache = {}
            d_pmf_cache = {}
            d_cdfs_cache = {}
            for rec in tris:
                b = rec[0]
                if b not in d_m1_cache:
                    key = (u, b)
                    d_m1_cache[b] = (sub_dm1_sum[key] - float(cache["donor_aux_m1"][key][i])) * inv_m1
                    d_m2v_cache[b] = (sub_dm2v_sum[key] - float(cache["donor_aux_m2v"][key][i])) * inv_m1
                    if compute_l1:
                        dpmf = (sub_dpmf_sum[key] - cache["donor_aux_pmf"][key][i]) * inv_m1
                        d_pmf_cache[b] = dpmf
                        d_cdfs_cache[b] = precompute_pmf_cdfs(dpmf, b // 2)

            if not compute_l1:
                for rec in tris:
                    b, x1f, v1f, x1h, v1h, x2h, v2h, z = rec[:8]
                    dm1 = d_m1_cache[b]
                    dm2v = d_m2v_cache[b]
                    ar = 0.5 * x1h - z
                    q_ws2r_acc += ar * ar + ar * dm1 + 0.25 * (v1h + dm2v)
                    ab = p["b0_2"] + p["w2_s1"] * x1h - z
                    q_ws2b_acc += (
                        ab * ab
                        + 2.0 * ab * p["w2_s2"] * dm1
                        + (p["w2_s1"] ** 2) * v1h
                        + (p["w2_s2"] ** 2) * dm2v
                    )
            else:
                e_acc = {a: 0.0 for a in ARM_NAMES}
                e_acc["M0_LOPO"] = float(np.abs(mu0 - cache["z_list"][u][i]).mean()) * nt
                w2_sum = p["w2_s1"] + p["w2_s2"]
                same_w2 = abs(p["w2_s1"] - p["w2_s2"]) <= 1e-14

                for rec in tris:
                    (
                        b, x1f, v1f, x1h, v1h, x2h, v2h, z,
                        pmf_1f, pmf_1h, pmf_2h, pmf_2raw, e1r_const, e2r_const, pmf2_cdfs,
                    ) = rec
                    h = b // 2
                    dm1 = d_m1_cache[b]
                    dm2v = d_m2v_cache[b]
                    dpmf = d_pmf_cache[b]
                    dcdfs = d_cdfs_cache[b]

                    ar = 0.5 * x1h - z
                    q_ws2r_acc += ar * ar + ar * dm1 + 0.25 * (v1h + dm2v)
                    ab = p["b0_2"] + p["w2_s1"] * x1h - z
                    q_ws2b_acc += (
                        ab * ab
                        + 2.0 * ab * p["w2_s2"] * dm1
                        + (p["w2_s1"] ** 2) * v1h
                        + (p["w2_s2"] ** 2) * dm2v
                    )

                    # Exact O(h) L1 MAE (zero 2D matrices, zero inner convolutions)
                    g_full = unit_grid(b)
                    g_half = unit_grid(h)
                    e_acc["M1_raw_full"] += e1r_const
                    e_acc["M1_blup_full"] += dot1d(pmf_1f, np.abs(p["b0_1f"] + p["w1_full"] * g_full - z))
                    e_acc["M1_blup_half"] += dot1d(pmf_1h, np.abs(p["b0_1h"] + p["w1_half"] * g_half - z))
                    e_acc["M2_raw_split"] += e2r_const
                    e_acc["M2_wrong_s2_raw"] += exact_l1_bilinear_hyper(
                        pmf_1h, dpmf, h, 0.0, 0.5, 0.5, z, pmf2_cdfs=dcdfs
                    )
                    if same_w2:
                        e_acc["M2_blup_split"] += dot1d(pmf_2raw, np.abs(p["b0_2"] + w2_sum * g_full - z))
                    else:
                        e_acc["M2_blup_split"] += exact_l1_bilinear_hyper(
                            pmf_1h, pmf_2h, h, p["b0_2"], p["w2_s1"], p["w2_s2"], z, pmf2_cdfs=pmf2_cdfs
                        )
                    e_acc["M2_wrong_s2_blup"] += exact_l1_bilinear_hyper(
                        pmf_1h, dpmf, h, p["b0_2"], p["w2_s1"], p["w2_s2"], z, pmf2_cdfs=dcdfs
                    )

                for arm in ARM_NAMES:
                    l1_out[arm][pos_i] += (e_acc[arm] / nt) * 100.0 / n_sites

            q_map = dict(
                M0_LOPO=q_m0,
                M1_raw_full=q_1r,
                M1_blup_full=q_1bf,
                M1_blup_half=q_1bh,
                M2_raw_split=q_2r,
                M2_blup_split=q_2b,
                M2_wrong_s2_raw=q_ws2r_acc / nt,
                M2_wrong_s2_blup=q_ws2b_acc / nt,
            )
            for arm in ARM_NAMES:
                l2_out[arm][pos_i] += q_map[arm] * 10000.0 / n_sites

    mean_w = {k: float(np.mean(v)) for k, v in ws.items()}
    return l2_out, l1_out, mean_w


def run_zero_leakage_tests() -> None:
    """Prove perturbation invariance: wildly altering held-out patient i changes fold i weights by 0.0."""
    print("[Part B] Running strict zero-leakage perturbation invariance tests...", flush=True)
    # 1. CPTAC-CCRCC same-site
    n, _, ref, F, H = load_cptac3(5, "random")
    ref_p, F_p, H_p = ref.copy(), F.copy(), H.copy()
    ref_p[0] = ref_p[0] * 100.0 + 99999.0
    F_p[0] = F_p[0] * 100.0 + 99999.0
    H_p[0] = H_p[0] * 100.0 + 99999.0
    tr = list(range(1, n))
    for mtype in ["vc_blup", "ols_lopo"]:
        p1 = fit_cptac_fold(ref, F, H, tr, mtype)
        p2 = fit_cptac_fold(ref_p, F_p, H_p, tr, mtype)
        for k in p1:
            assert p1[k] == p2[k], (mtype, k, p1[k], p2[k])

    # 2. Cross-site IMC (Zurich) & Same-site IMC (PUCH invasive)
    for df_path, sites, cross in [
        (DERIVED / "replay_Zurich.csv", ["CENTER", "PERIPHERY"], True),
        (DERIVED / "PUCH_all.csv", ["invasive"], False),
    ]:
        df = pd.read_csv(df_path)
        if not cross:
            sp = df[df.location == "invasive"].groupby("PID").size()
            df = df[(df.location == "invasive") & df.PID.isin(sp[sp >= 3].index)].copy()
        df_pert = df.copy()
        first_pid = sorted(df["PID"].unique())[0]
        # Flip patient 0's tumour counts to opposite extreme
        mask0 = df_pert["PID"] == first_pid
        df_pert.loc[mask0, "tumour"] = df_pert.loc[mask0, "n"] - df_pert.loc[mask0, "tumour"]
        c1 = build_imc_patient_cache(df, "tumour", sites, cross, cap=200)
        c2 = build_imc_patient_cache(df_pert, "tumour", sites, cross, cap=200)
        tr_imc = list(range(1, c1["n"]))
        for u in sites:
            for mtype in ["vc_blup", "ols_lopo"]:
                p1 = fit_imc_fold_dir(c1, u, tr_imc, mtype)
                p2 = fit_imc_fold_dir(c2, u, tr_imc, mtype)
                for k in p1:
                    assert p1[k] == p2[k], (df_path.name, u, mtype, k, p1[k], p2[k])
            # Also assert donor moments for held-out patient 0's training pool are bit-identical
            for key in c1["donor_aux_m1"]:
                if key[0] == u and key in c2["donor_aux_m1"]:
                    assert float(c1["donor_aux_m1"][key][tr_imc].mean()) == float(
                        c2["donor_aux_m1"][key][tr_imc].mean()
                    )
                    assert float(c1["donor_aux_m2v"][key][tr_imc].mean()) == float(
                        c2["donor_aux_m2v"][key][tr_imc].mean()
                    )
    print("  PASS zero-leakage invariance (0.0 parameter & donor drift across all models).", flush=True)


def run_imc_lopo() -> list[dict]:
    print("[Part C3] Multi-ROI IMC LOPO BLUP & OLS across NeoTRIP, FDZS-1, Zurich, PUCH...", flush=True)
    bench = pd.read_csv(EMP_DIR / "fixed_ref_role_swaps.csv")
    np_ref = pd.read_csv(DISC_RES / "no_patient.csv").set_index(["cohort", "trait", "rule"])

    neo = pd.read_csv(DERIVED / "replay_NeoTRIP.csv")
    fd = pd.read_csv(DERIVED / "replay_FDZS.csv")
    zur = pd.read_csv(DERIVED / "replay_Zurich.csv")
    puch = pd.read_csv(DERIVED / "replay_PUCH.csv")
    puch_all = pd.read_csv(DERIVED / "PUCH_all.csv")

    tc24_pids = fd[fd.location == "TC"].groupby("PID").size()
    tc24_pids = tc24_pids[tc24_pids >= 3].index

    specs = [
        # (df, cohort_id_base, dataset, design_type, lesion_stratum, site_scope, sites, cross_site, cap, spatial_csv, np_key)
        (neo, "NeoTRIP_n112_same", "NeoTRIP-IMC", "same_site_exchangeable", "all", "FOV_unlabeled", ["FOV"], False, 200, DERIVED / "spatial/NeoTRIP.csv", "NeoTRIP"),
        (fd[(fd.location == "TC") & fd.PID.isin(tc24_pids)], "FDZS_TC_same24", "FDZS-1-IMC", "same_site_exchangeable", "all24", "TC", ["TC"], False, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd[(fd.location == "TC") & fd.PID.isin(tc24_pids) & fd.single_lesion], "FDZS_TC_same_single12", "FDZS-1-IMC", "same_site_exchangeable", "single_lesion", "TC", ["TC"], False, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd[(fd.location == "TC") & fd.PID.isin(tc24_pids) & (~fd.single_lesion)], "FDZS_TC_same_multi12", "FDZS-1-IMC", "same_site_exchangeable", "multi_lesion", "TC", ["TC"], False, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd[fd.location == "IM"], "FDZS_IM_same33", "FDZS-1-IMC", "same_site_exchangeable", "all33", "IM", ["IM"], False, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd[(fd.location == "IM") & fd.single_lesion], "FDZS_IM_same_single18", "FDZS-1-IMC", "same_site_exchangeable", "single_lesion", "IM", ["IM"], False, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd[(fd.location == "IM") & (~fd.single_lesion)], "FDZS_IM_same_multi15", "FDZS-1-IMC", "same_site_exchangeable", "multi_lesion", "IM", ["IM"], False, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd, "FDZS_cross33", "FDZS-1-IMC", "cross_site_compartment", "all33", "TC_vs_IM", ["TC", "IM"], True, 200, DERIVED / "spatial/FDZS.csv", "FDZS"),
        (fd[fd.single_lesion], "FDZS_cross_single18", "FDZS-1-IMC", "cross_site_compartment", "single_lesion", "TC_vs_IM", ["TC", "IM"], True, 200, DERIVED / "spatial/FDZS.csv", None),
        (fd[~fd.single_lesion], "FDZS_cross_multi15", "FDZS-1-IMC", "cross_site_compartment", "multi_lesion", "TC_vs_IM", ["TC", "IM"], True, 200, DERIVED / "spatial/FDZS.csv", None),
        (zur, "Zurich_cross51", "Zurich-IMC", "cross_site_compartment", "all51", "CENTER_vs_PERIPHERY", ["CENTER", "PERIPHERY"], True, 200, DERIVED / "spatial/Zurich.csv", "Zurich"),
        (zur, "Zurich_cross51_uniform", "Zurich-IMC", "cross_site_compartment", "all51", "CENTER_vs_PERIPHERY", ["CENTER", "PERIPHERY"], True, 24, None, None),
        (puch, "PUCH_cross16", "PUCH-IMC", "cross_site_compartment", "all16", "tumor_vs_invasive", ["tumor", "invasive"], True, 200, DERIVED / "spatial/PUCH.csv", "PUCH"),
    ]
    for site_p in ["invasive", "tumor"]:
        sp_pids = puch_all[puch_all.location == site_p].groupby("PID").size()
        sp_pids = sp_pids[sp_pids >= 3].index
        specs.append(
            (
                puch_all[(puch_all.location == site_p) & puch_all.PID.isin(sp_pids)],
                f"PUCH_{site_p}_same{len(sp_pids)}",
                "PUCH-IMC",
                "same_site_exchangeable",
                f"all{len(sp_pids)}",
                site_p,
                [site_p],
                False,
                200,
                None,
                None,
            )
        )

    rows = []
    np_checks = 0
    for df, cid_base, dataset, design_type, stratum, site_scope, sites, cross_site, cap, sp_csv, np_key in specs:
        sp_df = pd.read_csv(sp_csv) if sp_csv is not None else None
        for trait in ["tumour", "immune"]:
            # 1) Hypergeometric L2_RawMSE + exact L1_MAE
            cache = build_imc_patient_cache(df, trait, sites, cross_site, cap=cap, spatial_look=None)
            n = cache["n"]
            all_idx = list(range(n))
            cid = f"{cid_base}_{trait}_b{cap}"
            meta = dict(
                cohort_id=cid,
                dataset=dataset,
                design_type=design_type,
                lesion_stratum=stratum,
                site_scope=site_scope,
                readout=f"{trait}_proportion",
                sampler=f"hypergeometric_b{cap}",
                budget=f"{cap}_cells",
                n_patients=n,
                ICC_eq=cache["icc_eq"],
                ICC_total_eq=cache["icc_tot_eq"],
                site_mean_diff=cache["sdiff_pp"],
            )
            ref_l2 = bench.query('cohort_id == @cid and loss_type == "L2_MSE"').iloc[0]
            ref_l1 = bench.query('cohort_id == @cid and loss_type == "L1_MAE"').iloc[0]

            for mtype in ["vc_blup", "ols_lopo"]:
                l2_full, l1_full, mean_w = eval_imc_subset(cache, all_idx, mtype, compute_l1=True)
                l2_jack = {a: np.zeros(n) for a in ARM_NAMES}
                l1_jack = {a: np.zeros(n) for a in ARM_NAMES}
                for omit in range(n):
                    sub_idx = [k for k in all_idx if k != omit]
                    l2_s, l1_s, _ = eval_imc_subset(cache, sub_idx, mtype, compute_l1=True)
                    for a in ARM_NAMES:
                        l2_jack[a][omit] = float(np.mean(l2_s[a]))
                        l1_jack[a][omit] = float(np.mean(l1_s[a]))

                # Cross-check raw arms & M0 vs Phase 1 fixed_ref_role_swaps.csv (<1e-8)
                assert abs(np.mean(l2_full["M0_LOPO"]) - ref_l2["E_pop_mean_loo"]) < 1e-8
                assert abs(np.mean(l2_full["M1_raw_full"]) - ref_l2["A_single_true"]) < 1e-8
                assert abs(np.mean(l2_full["M2_raw_split"]) - ref_l2["B_split_true"]) < 1e-8
                assert abs(np.mean(l2_full["M2_wrong_s2_raw"]) - ref_l2["C_split_mismatch_s2"]) < 1e-8
                assert abs(np.mean(l1_full["M0_LOPO"]) - ref_l1["E_pop_mean_loo"]) < 1e-8
                assert abs(np.mean(l1_full["M1_raw_full"]) - ref_l1["A_single_true"]) < 1e-8
                assert abs(np.mean(l1_full["M2_raw_split"]) - ref_l1["B_split_true"]) < 1e-8
                assert abs(np.mean(l1_full["M2_wrong_s2_raw"]) - ref_l1["C_split_mismatch_s2"]) < 1e-8

                l2_rows = summarize_lopo_rows(meta, mtype, "L2_RawMSE", "pp2", True, l2_full, l2_jack, mean_w)
                l1_rows = summarize_lopo_rows(meta, mtype, "L1_MAE", "pp", False, l1_full, l1_jack, mean_w)

                # Cross-check ols_lopo against discovery_20261215/results/no_patient.csv (<1e-7 & refit jackknife <1e-5)!
                if mtype == "ols_lopo" and np_key is not None:
                    r_map = {r["contrast"]: r for r in l2_rows}
                    for rule_np, c_key, rmse_col in [
                        ("one_cal", "M0_vs_M1_blup", "M1_blup_rmse"),
                        ("two_cal", "M0_vs_M2_blup", "M2_blup_rmse"),
                    ]:
                        exp = np_ref.loc[(np_key, trait, rule_np)]
                        got = r_map[c_key]
                        assert abs(got["M0_rmse"] - exp["rmse_0"]) < 1e-7, (np_key, trait, rule_np)
                        assert abs(got[rmse_col] - exp["rmse"]) < 1e-7, (np_key, trait, rule_np)
                        assert abs(got["est"] - exp["mse_saved"]) < 1e-6, (np_key, trait, rule_np)
                        assert abs(got["jack_refit_ci_lo"] - exp["jack_low"]) < 1e-5, (np_key, trait, rule_np)
                        assert abs(got["jack_refit_ci_hi"] - exp["jack_high"]) < 1e-5, (np_key, trait, rule_np)
                        assert int(got["pos_n"]) == int(exp["individual_gain_n"]), (np_key, trait, rule_np)
                        np_checks += 1

                rows.extend(l2_rows)
                rows.extend(l1_rows)

            # 2) Spatially local k-NN (mode=neighbors, k=200 vs 100, exact L2_RawMSE)
            if sp_df is not None and cap == 200:
                sp_sub = sp_df[(sp_df["mode"] == "neighbors") & (sp_df["readout"] == trait)]
                look = {(r.core, int(r.k)): (float(r.mu), float(r.var)) for r in sp_sub.itertuples()}
                df_sorted = df.sort_values(["PID", "location", "core"]).reset_index(drop=True)
                pids_all = sorted(df_sorted.PID.unique())
                grp_tmp = {}
                for r in df_sorted.itertuples():
                    grp_tmp.setdefault((r.PID, r.location), []).append(r.core)
                ok_pids = [
                    p
                    for p in pids_all
                    if all((c, 200) in look and (c, 100) in look for s in sites for c in grp_tmp[(p, s)])
                ]
                df_sp = df_sorted[df_sorted.PID.isin(ok_pids)].copy()
                n_sp = len(ok_pids)
                cache_sp = build_imc_patient_cache(
                    df_sp, trait, sites, cross_site, cap=200, spatial_look=look
                )
                all_sp = list(range(n_sp))
                tag_n = f"_n{n_sp}" if n_sp != len(pids_all) else ""
                cid_sp = f"{cid_base}{tag_n}_{trait}_spatial_knn200"
                meta_sp = dict(
                    cohort_id=cid_sp,
                    dataset=dataset,
                    design_type=design_type,
                    lesion_stratum=stratum,
                    site_scope=site_scope,
                    readout=f"{trait}_proportion",
                    sampler="spatial_knn_neighbors_200",
                    budget="200_cells_local_knn",
                    n_patients=n_sp,
                    ICC_eq=cache_sp["icc_eq"],
                    ICC_total_eq=cache_sp["icc_tot_eq"],
                    site_mean_diff=cache_sp["sdiff_pp"],
                )
                ref_sp = bench.query('cohort_id == @cid_sp and loss_type == "L2_MSE"').iloc[0]

                for mtype in ["vc_blup", "ols_lopo"]:
                    l2_full, _, mean_w = eval_imc_subset(cache_sp, all_sp, mtype, compute_l1=False)
                    l2_jack = {a: np.zeros(n_sp) for a in ARM_NAMES}
                    for omit in range(n_sp):
                        sub_idx = [k for k in all_sp if k != omit]
                        l2_s, _, _ = eval_imc_subset(cache_sp, sub_idx, mtype, compute_l1=False)
                        for a in ARM_NAMES:
                            l2_jack[a][omit] = float(np.mean(l2_s[a]))

                    assert abs(np.mean(l2_full["M0_LOPO"]) - ref_sp["E_pop_mean_loo"]) < 1e-8
                    assert abs(np.mean(l2_full["M1_raw_full"]) - ref_sp["A_single_true"]) < 1e-8
                    assert abs(np.mean(l2_full["M2_raw_split"]) - ref_sp["B_split_true"]) < 1e-8
                    assert abs(np.mean(l2_full["M2_wrong_s2_raw"]) - ref_sp["C_split_mismatch_s2"]) < 1e-8
                    rows.extend(
                        summarize_lopo_rows(
                            meta_sp, mtype, "L2_RawMSE", "pp2", True, l2_full, l2_jack, mean_w
                        )
                    )

    assert np_checks == 16, f"Expected 16 no_patient.csv checks (4 cohorts x 2 traits x 2 rules), got {np_checks}"
    print(
        f"  PASS IMC cohorts ({len(rows)} rows; 16/16 no_patient.csv RMSE, MSE-saved & refit-jackknife checks <1e-5).",
        flush=True,
    )
    return rows


def main() -> None:
    t0 = time.time()
    warnings.simplefilter("error", RuntimeWarning)
    verify_l1_bilinear_identity()
    run_puch_and_unbalanced_audit()
    run_zero_leakage_tests()

    all_rows = []
    all_rows.extend(run_cptac_lopo())
    all_rows.extend(run_fdzs_grid_lopo())
    all_rows.extend(run_imc_lopo())

    df = pd.DataFrame(all_rows)

    # Final integrity assertions
    req_non_nan = [
        "M0_LOPO",
        "M1_raw_full",
        "M1_blup_full",
        "M1_blup_half",
        "M2_raw_split",
        "M2_blup_split",
        "M2_wrong_s2_raw",
        "M2_wrong_s2_blup",
        "est",
        "paired_t_ci_lo",
        "paired_t_ci_hi",
        "jack_refit_ci_lo",
        "jack_refit_ci_hi",
        "boot_pct_ci_lo",
        "boot_pct_ci_hi",
    ]
    for col in req_non_nan:
        assert df[col].notna().all(), f"Unexpected NaN in required column {col}"
    l2_mask = df["loss_type"].isin(["L2_RawMSE", "L2_RelMSE"])
    for rcol in ["M0_rmse", "M1_raw_rmse", "M1_blup_rmse", "M2_raw_rmse", "M2_blup_rmse"]:
        assert df.loc[l2_mask, rcol].notna().all(), f"Unexpected NaN in {rcol}"
    # Verify algebraic decomposition (relative to arm scale: exact to float64 machine epsilon):
    # D_BLUP = raw_split_gain - cal_gain_1 + cal_gain_2
    piv = df.pivot(
        index=["cohort_id", "model_type", "loss_type"],
        columns="contrast",
        values="est",
    )
    scale = (
        df.groupby(["cohort_id", "model_type", "loss_type"])["M1_raw_full"]
        .first()
        .reindex(piv.index)
        .abs()
        .clip(lower=1.0)
    )
    abs_err = np.abs(piv["D_BLUP"] - (piv["raw_split_gain"] - piv["cal_gain_1"] + piv["cal_gain_2"]))
    max_rel_alg_err = float(np.max(abs_err / scale))
    assert max_rel_alg_err < 1e-13, f"Relative algebraic identity error: {max_rel_alg_err}"

    out_path = EMP_DIR / "lopo_blup_results.csv"
    df.to_csv(out_path, index=False)
    print(
        f"ALL TRACK B EMPIRICAL DELIVERABLES COMPLETE in {time.time() - t0:.2f}s "
        f"({len(df)} rows across {df['cohort_id'].nunique()} cohorts; max_rel_alg_err={max_rel_alg_err:.3e}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
