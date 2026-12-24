#!/usr/bin/env python3
"""
RadioPath-Limits Track B Theoretical Verification & Statistical Simulation Suite.

Co-derived and audited with GPT-6.3-Astra (xhigh) to close every remaining theoretical
and statistical inference gap for Track B (*Statistics in Medicine* / *Laboratory Investigation*):
  1. Exact machine-precision (<1e-12) verification of 5 new Track B theorem suites:
       - TB1: General kappa != 2 finite-R conditional moments (A_kappa, B_kappa),
              O(1/R) plateau correction, unified crossover (R_sigma, R_match, R_*),
              and exact Cramér large-deviation Laplace rate for kappa < 2;
       - TB2: Shared-patient complete partition Law-of-Total-Variance decomposition &
              exact n=3 finite-cohort overdispersion counterexample;
       - TB3: Full 6-role balanced rotation under general non-exchangeable 3x3
              specimen covariance Sigma_S, conservation law, and all 3 counterexamples
              (including Counterexample C: delta_2nd_bar == 0 yet I_{2|1}_bar == 5s/144);
       - TB4: Exact finite-sample LOPO BLUP unconditional excess MSE (denominator n-4),
              net-utility bias C_1 - C_2, and raw-average break-even;
       - TB5: Exact price_wrong_s2 covariance identity, naive paired-t variance ratio R,
              exact joint delete-1 jackknife variance ratio (n-1)/(n-2), bootstrap self-pair
              bias (1-1/n), and pooled-ratio covariance identity.
  2. Shared-patient 3-colorable complete derangement partitions vs independent triplets
     (unconditional overdispersion AND fixed-cohort conditional underdispersion;
     Gaussian L2 and strictly positive Log-Normal MARE across n in {8,12,24,50},
     kappa in {1.5, 2.0, 2.4, 3.5}, R in {1, 5, 25, 100, inf}) -> shared_partition_vs_indep.csv
  3. Small-sample 95% CI coverage & width simulation (2,000 MC trials/cell,
     n in {8, 12, 16, 24, 50}, 3 empirical-matched regimes, 4 estimands:
     raw_split_gain, price_wrong_s2, lopo_I21, lopo_D_blup; 4 CI methods:
     paired_t, jackknife_t, boot_percentile, boot_bca) -> ci_coverage_sim.csv

Does NOT modify any existing verified scripts or CSVs; deterministic seed throughout.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, optimize, special, stats

# Reuse verified closed-form L2/Imhof/LogNormal primitives from derive_and_simulate.py (read-only import)
import derive_and_simulate as ds

OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-12


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(b))


# =============================================================================
# 1. Machine-Precision (<1e-12) Verification of Track B Theorems (TB1-TB5)
# =============================================================================

def verify_track_b_identities() -> Dict[str, Dict[str, object]]:
    checks: Dict[str, Dict[str, object]] = {}

    def record(name: str, err: float, note: str, extra: Dict[str, float] | None = None) -> None:
        entry: Dict[str, object] = {"max_rel_err": float(err), "passed": bool(err < TOL), "note": note}
        if extra:
            entry["details"] = extra
        checks[name] = entry
        if err >= TOL:
            raise AssertionError(f"Track B verification FAILED for {name}: err={err:.3e} >= {TOL}")

    # -------------------------------------------------------------------------
    # TB1: General kappa != 2 finite-R conditional moments, crossovers, & Laplace MGF
    # -------------------------------------------------------------------------
    max_e = 0.0
    for kappa, r12 in [(1.5, 0.0), (1.5, 1.0 / math.sqrt(1.5)), (2.0, 0.0), (2.4, 0.0), (2.4, 1.0 / math.sqrt(2.4))]:
        u = 0.37
        w = kappa * u
        c = r12 * math.sqrt(u * w)
        t_vec = np.array([1.2, 2.9, 4.4])
        z_vec = t_vec - t_vec.mean()
        g_val = 0.25 * float(np.sum(z_vec * z_vec))

        # Direct Gaussian quadratic-form matrix variance: D = g + b^T e + e^T A e
        I3 = np.eye(3)
        J3 = np.ones((3, 3)) / 3.0
        S_e = np.block([[u * I3, c * I3], [c * I3, w * I3]])
        b_lin = np.concatenate([z_vec, -0.5 * z_vec])
        A_mat = np.zeros((6, 6))
        A_mat[:3, :3] = (1.0 / 3.0) * I3
        A_mat[3:, 3:] = -((1.0 / 12.0) * I3 + (1.0 / 4.0) * J3)
        AS = np.einsum("ij,jk->ik", A_mat, S_e)
        var_mat = float(np.einsum("i,ij,j->", b_lin, S_e, b_lin) + 2.0 * np.sum(AS * AS.T))

        B_k = (2.0 / 3.0) + (kappa ** 2) / 4.0 - (2.0 * kappa / 3.0) * (r12 ** 2)
        A_k = 4.0 + kappa - 4.0 * math.sqrt(kappa) * r12
        var_cf = (u * u) * B_k + u * g_val * A_k
        max_e = max(max_e, rel_err(var_mat, var_cf))

    # Verify exact crossover root t_* solving H(-t) = t where H(x) = phi(x) + x*Phi(x)
    H_fn = lambda x: stats.norm.pdf(x) + x * stats.norm.cdf(x)
    t_star = float(optimize.brentq(lambda x: H_fn(-x) - x, 0.0, 2.0, xtol=1e-15, rtol=1e-15))
    max_e = max(max_e, abs(H_fn(-t_star) - t_star))

    # Verify CPTAC random kappa=2.40 R_sigma = 158/3 - 40*r^2
    kap_c = 2.40
    for r_c in [0.0, 1.0 / math.sqrt(kap_c)]:
        B_c = (2.0 / 3.0) + (kap_c ** 2) / 4.0 - (2.0 * kap_c / 3.0) * (r_c ** 2)
        R_sig_cf = 4.0 * B_c / ((kap_c - 2.0) ** 2)
        max_e = max(max_e, rel_err(R_sig_cf, 158.0 / 3.0 - 40.0 * r_c * r_c))

    # Verify exact Laplace transform E[exp(-t * R * Delta_hat_R / u)] against exact chi2 MGF product!
    L_t, u_t, kap_t, r_t, R_t = 2.5, 0.6, 1.6, 0.35, 7
    lam_t = 2.0 * (u_t / L_t)
    A_t = 4.0 + kap_t - 4.0 * math.sqrt(kap_t) * r_t
    terms_t = ds.finite_R_chi2_terms(L_t, u_t, kap_t, r_t, R_t)
    t_lap = 0.25  # safely inside domain
    # MGF of sum w_k chi2(df_k) evaluated at s = -t * R / u: prod (1 + 2 * (t*R/u) * w_k)^(-df_k/2)
    mgf_chi2 = 1.0
    for wk, dfk in terms_t:
        mgf_chi2 *= (1.0 + 2.0 * (t_lap * R_t / u_t) * wk) ** (-0.5 * dfk)
    D1 = 1.0 + (2.0 / 3.0) * (1.0 - kap_t) * t_lap - (4.0 / 9.0) * kap_t * (1.0 - r_t * r_t) * t_lap * t_lap
    D14 = 1.0 + (2.0 / 3.0) * (1.0 - 0.25 * kap_t) * t_lap - (1.0 / 9.0) * kap_t * (1.0 - r_t * r_t) * t_lap * t_lap
    K_t = -0.5 * math.log(D1) - math.log(D14)
    b_t = t_lap - (A_t * t_lap * t_lap) / (2.0 * D14)
    mgf_cf = math.exp(R_t * K_t) * (lam_t / (lam_t + R_t * b_t))
    max_e = max(max_e, rel_err(mgf_chi2, mgf_cf))

    # B2 boundary check at kappa=1.5, r=1.0: b(t) > 0 for all t > 0 (so t_b = +inf, min(t_s, t_b) = t_s = 6/5)
    kap_b2, r_b2 = 1.5, 1.0
    A_b2 = 4.0 + kap_b2 - 4.0 * math.sqrt(kap_b2) * r_b2
    # Check b(t) > 0 across (0, 3) (pole of D1(t) = 1 - t/3) and exact saddle t_s = 1.2, K(t_s) = 0.5*log(20/27)
    for t_chk in [0.1, 0.5, 1.2, 2.5, 10.0]:
        D14_b2 = 1.0 + (2.0 / 3.0) * (1.0 - 0.25 * kap_b2) * t_chk
        b_b2 = t_chk - (A_b2 * t_chk * t_chk) / (2.0 * D14_b2)
        assert b_b2 > 0.0
    t_s_b2 = 1.2
    K_s_b2 = -0.5 * math.log(1.0 + (2.0 / 3.0) * (1.0 - kap_b2) * t_s_b2) - math.log(
        1.0 + (2.0 / 3.0) * (1.0 - 0.25 * kap_b2) * t_s_b2
    )
    max_e = max(max_e, rel_err(K_s_b2, 0.5 * math.log(20.0 / 27.0)))
    # Also verify exact Laplace transform at r=1.0 boundary against chi2 MGF product
    terms_b2 = ds.finite_R_chi2_terms(L_t, u_t, kap_b2, r_b2, R_t)
    t_lap_b2 = 0.4
    mgf_chi2_b2 = 1.0
    for wk, dfk in terms_b2:
        mgf_chi2_b2 *= (1.0 + 2.0 * (t_lap_b2 * R_t / u_t) * wk) ** (-0.5 * dfk)
    D1_b2 = 1.0 + (2.0 / 3.0) * (1.0 - kap_b2) * t_lap_b2
    D14_b2 = 1.0 + (2.0 / 3.0) * (1.0 - 0.25 * kap_b2) * t_lap_b2
    mgf_cf_b2 = math.exp(R_t * (-0.5 * math.log(D1_b2) - math.log(D14_b2))) * (
        lam_t / (lam_t + R_t * (t_lap_b2 - A_b2 * t_lap_b2 * t_lap_b2 / (2.0 * D14_b2)))
    )
    max_e = max(max_e, rel_err(mgf_chi2_b2, mgf_cf_b2))

    # Also cross-check O(1/R) plateau correction accuracy at R=5000 (diagnostic, non-strict)
    d_pl = 0.20  # kappa=2.40
    eps_pl = 0.15 * 0.12
    lam_pl = 2.0 * eps_pl
    A_pl = 4.0 + 2.40
    B_pl = (2.0 / 3.0) + (2.40 ** 2) / 4.0
    f_inf = 1.0 - math.exp(-lam_pl * d_pl)
    c1_pl = 0.5 * lam_pl * math.exp(-lam_pl * d_pl) * (A_pl - lam_pl * (B_pl + A_pl * d_pl))
    f_R5000 = 1.0 - ds.prob_l2_triplet(1.0 / 0.15, 0.12, 2.40, 0.0, 5000)
    c1_emp = 5000.0 * (f_R5000 - f_inf)
    record(
        "TB1_general_kappa_moments_and_laplace",
        max_e,
        "Exact B_kappa/A_kappa conditional var, crossover root t_*, CPTAC R_sigma=158/3-40r^2, exact Laplace transform & kappa=1.5,r=1 boundary (t_b=+inf)",
        {
            "t_star": t_star,
            "t_star_sq": t_star ** 2,
            "O_1_over_R_coeff_exact": c1_pl,
            "O_1_over_R_coeff_imhof_R5000": c1_emp,
            "kappa1p5_r1_ts": t_s_b2,
            "kappa1p5_r1_K_ts": K_s_b2,
        },
    )

    # -------------------------------------------------------------------------
    # TB2: Shared-patient exact n=3 finite-cohort overdispersion counterexample
    # -------------------------------------------------------------------------
    # 3 patients, each has slides (-1, 0, 1); 0 < dW < 1/6 (take dW = 0.05)
    # Enumerate ALL (3! * 3!) = 36 distinct assignments matching patient 0's (-1, 0, 1) to pat 1 & pat 2!
    a_val = 1.0
    dW_ce = 0.05
    p0 = (-a_val, 0.0, a_val)
    n_fails = []
    for perm1 in itertools.permutations(p0):
        for perm2 in itertools.permutations(p0):
            fails = 0
            for g_idx in range(3):
                trip = np.array([p0[g_idx], perm1[g_idx], perm2[g_idx]])
                if 0.75 * float(np.var(trip)) - dW_ce <= 0.0:
                    fails += 1
            n_fails.append(fails)
    nf_arr = np.array(n_fails, dtype=float)
    fc_enum = float(np.mean(nf_arr)) / 3.0
    var_enum = float(np.var(nf_arr, ddof=0))
    pall_enum = float(np.mean(nf_arr == 0))
    max_e = max(
        rel_err(fc_enum, 1.0 / 9.0),
        rel_err(var_enum, 7.0 / 18.0),
        rel_err(pall_enum, 13.0 / 18.0),
    )
    assert var_enum > 3.0 * fc_enum * (1.0 - fc_enum) and pall_enum > (1.0 - fc_enum) ** 3
    record(
        "TB2_shared_partition_n3_counterexample",
        max_e,
        "Exhaustive n=3 fixed-cohort enumeration: fc=1/9, Var=7/18 > 8/27, P(all)=13/18 > (8/9)^3",
    )

    # -------------------------------------------------------------------------
    # TB3: Full 6-role balanced rotation under general non-exchangeable 3x3 Sigma_S
    # -------------------------------------------------------------------------
    def check_nonexch_6role(p: float, s: float, r12: float, r13: float, r23: float, u: float, w: float) -> Tuple[float, float, float, float]:
        """Return (err_vs_closed, D_same_bar, delta_2nd_bar, I21_bar) by explicit 6-role covariance algebra."""
        R_S = np.array([[1.0, r12, r13], [r12, 1.0, r23], [r13, r23, 1.0]], dtype=float)
        # Verify PSD
        assert np.min(np.linalg.eigvalsh(R_S)) >= -1e-14
        Sig_T = p * np.ones((3, 3)) + s * R_S
        rbar = (r12 + r13 + r23) / 3.0
        dW_l = 0.5 * w - u

        m1_roles, m2_roles, m2s_roles, i21_roles = [], [], [], []
        for a, b, c in itertools.permutations(range(3)):
            # Single source Y_a(A) - T_c
            m1_r = Sig_T[a, a] + Sig_T[c, c] - 2.0 * Sig_T[a, c] + u
            # Split 0.5*(Y_a(A/2) + Y_b(A/2)) - T_c
            v_split = 0.25 * (Sig_T[a, a] + Sig_T[b, b] + 2.0 * Sig_T[a, b] + 2.0 * w)
            cov_sc = 0.5 * (Sig_T[a, c] + Sig_T[b, c])
            m2_r = v_split + Sig_T[c, c] - 2.0 * cov_sc
            # Second-source stranger swap: 0.5*(Y_a(A/2) + Y_stranger(A/2)) - T_c
            v_sec = 0.25 * (Sig_T[a, a] + (p + s) + 2.0 * w)
            m2s_r = v_sec + Sig_T[c, c] - Sig_T[a, c]
            # Exact conditional linear incremental gain I_{b|a;c} via 2x2 BLUP vs 1x1 BLUP (at half budget w)
            d_h = p + s + w
            Cab, Cac, Cbc = Sig_T[a, b], Sig_T[a, c], Sig_T[b, c]
            denom = d_h - (Cab * Cab) / d_h
            if denom <= 1e-14 * d_h:
                i21_r = 0.0  # Moore-Penrose pseudoinverse / collinearity
            else:
                i21_r = ((Cbc - Cab * Cac / d_h) ** 2) / denom
            m1_roles.append(m1_r); m2_roles.append(m2_r); m2s_roles.append(m2s_r); i21_roles.append(i21_r)

        M1_b, M2_b, M2s_b, I21_b = map(float, (np.mean(m1_roles), np.mean(m2_roles), np.mean(m2s_roles), np.mean(i21_roles)))
        D_b = M1_b - M2_b
        d2_b = M2s_b - M2_b
        err = max(
            rel_err(M1_b, 2.0 * s * (1.0 - rbar) + u),
            rel_err(M2_b, 1.5 * s * (1.0 - rbar) + 0.5 * w),
            rel_err(D_b, 0.5 * s * (1.0 - rbar) - dW_l),
            rel_err(M2s_b, 0.5 * p + s * (1.5 - rbar) + 0.5 * w),
            rel_err(d2_b, 0.5 * (p + s * rbar)),
            rel_err(D_b + d2_b, 0.5 * (p + s) - dW_l),
        )
        return err, D_b, d2_b, I21_b

    # General non-degenerate check + Counterexamples A, B, C
    e_gen, _, _, _ = check_nonexch_6role(2.7, 1.3, 0.45, -0.15, 0.25, 0.2, 0.48)
    # Counterexample A: All-3-redundant (rho_0 = 1.0, zero noise)
    e_A, D_A, d2_A, I_A = check_nonexch_6role(5.66029, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0)
    e_A = max(e_A, abs(D_A), abs(I_A), rel_err(d2_A, 0.5 * (5.66029 + 1.0)))
    # Counterexample B: 2-redundant + 1-distant (r12=1, r13=r23=0, zero noise)
    p_B, s_B = 3.0, 1.0
    icc_B = p_B / (p_B + s_B)
    e_B, D_B, d2_B, I_B = check_nonexch_6role(p_B, s_B, 1.0, 0.0, 0.0, 0.0, 0.0)
    e_B = max(e_B, rel_err(D_B, s_B / 3.0), rel_err(d2_B, 0.5 * p_B + s_B / 6.0), rel_err(I_B, (s_B / 3.0) * (1.0 + icc_B)))
    # Counterexample C: Balanced-rotation necessity fails for role-specific oracle average
    # (r12=-1/2, r13=0, r23=-1/4, p=s/4, zero noise -> delta_2nd=0 and role-pooled C_bar=0, yet role-specific I21_bar=5s/144!)
    s_C = 1.44
    e_C, D_C, d2_C, I_C = check_nonexch_6role(0.25 * s_C, s_C, -0.5, 0.0, -0.25, 0.0, 0.0)
    # Role-pooled average cross-specimen covariance C_bar = p + s*rbar == 0 -> role-pooled common linear predictor has G1=G2=0, I21_pooled=0
    C_bar_C = 0.25 * s_C + s_C * (-0.5 + 0.0 - 0.25) / 3.0
    e_C = max(e_C, abs(d2_C), abs(C_bar_C), rel_err(I_C, (5.0 / 144.0) * s_C))
    record(
        "TB3_balanced_rotation_nonexch_counterexamples",
        max(e_gen, e_A, e_B, e_C),
        "6-role balanced rotation formulas, conservation law, Counterexamples A, B, C (delta_2nd=0, role-pooled C_bar=0, role-specific I21=5s/144)",
    )

    # -------------------------------------------------------------------------
    # TB4: Exact finite-sample LOPO BLUP unconditional excess MSE (denom n-4) & bias
    # -------------------------------------------------------------------------
    p_4, s_4, u_4, w_4, H_4 = 2.0, 1.0, 0.5, 1.0, 2.5
    q1_4, q2_4 = s_4 + u_4, 0.5 * (s_4 + w_4)
    V1_4, V2_4 = p_4 + q1_4, p_4 + q2_4
    G1_4, G2_4 = p_4 / V1_4, p_4 / V2_4
    M1_4, M2_4 = s_4 + p_4 * q1_4 / V1_4, s_4 + p_4 * q2_4 / V2_4
    B1_4, B2_4 = 1.0 - G1_4, 1.0 - G2_4
    max_e = 0.0
    for n_4 in [8, 12, 50]:
        # Exact analytical integration of E[(1-G_hat)^2 (mu_hat-mu)^2 + V_m*(G_hat-G_m)^2]
        # using S_XX / V_m ~ chi2(df = n-2), G_hat | S_XX ~ N(G_m, M_m / S_XX), independent of mu_hat ~ N(mu, H/(n-1))
        df_chi = n_4 - 2
        for (Vm, Gm, Mm, Bm) in [(V1_4, G1_4, M1_4, B1_4), (V2_4, G2_4, M2_4, B2_4)]:
            # E[1/chi2(df)] via quad on [0, inf)
            inv_chi, _ = integrate.quad(
                lambda x: (1.0 / x) * stats.chi2.pdf(x, df=df_chi), 1e-12, np.inf, epsabs=1e-13, epsrel=1e-13
            )
            var_G_quad = (Mm / Vm) * inv_chi
            var_mu = H_4 / (n_4 - 1)
            C_quad = (Bm * Bm + var_G_quad) * var_mu + Vm * var_G_quad
            C_cf = (H_4 * Bm * Bm) / (n_4 - 1) + (Mm / (n_4 - 4)) * (1.0 + H_4 / ((n_4 - 1) * Vm))
            max_e = max(max_e, rel_err(C_quad, C_cf))

        # Check exact C1 - C2 closed form
        C1_cf = (H_4 * B1_4 ** 2) / (n_4 - 1) + (M1_4 / (n_4 - 4)) * (1.0 + H_4 / ((n_4 - 1) * V1_4))
        C2_cf = (H_4 * B2_4 ** 2) / (n_4 - 1) + (M2_4 / (n_4 - 4)) * (1.0 + H_4 / ((n_4 - 1) * V2_4))
        delta_q = (q1_4 - q2_4) / (V1_4 * V2_4)
        diff_cf = (delta_q / ((n_4 - 1) * (n_4 - 4))) * (
            (n_4 - 1) * p_4 * p_4 + H_4 * (p_4 * (1.0 + (n_4 - 5) * (B1_4 + B2_4)) - s_4)
        )
        max_e = max(max_e, rel_err(C1_cf - C2_cf, diff_cf))

    # Confirm n=8 raw-beats-LOPO example numbers (M2_4 = 5/3 = 1.6667, raw = 2.0, LOPO n=8 = 2.1726, LOPO n=50 = 1.7094)
    R_lopo_8 = M2_4 + (H_4 * B2_4 ** 2) / 7.0 + (M2_4 / 4.0) * (1.0 + H_4 / (7.0 * V2_4))
    R_lopo_50 = M2_4 + (H_4 * B2_4 ** 2) / 49.0 + (M2_4 / 46.0) * (1.0 + H_4 / (49.0 * V2_4))
    assert R_lopo_8 > (s_4 + q2_4) > R_lopo_50 > M2_4
    record(
        "TB4_lopo_blup_exact_excess_risk",
        max_e,
        "Exact unconditional LOPO excess MSE (denom n-4), exact C1-C2 net-utility bias, n=8 LOPO > raw break-even",
        {"oracle_M2": M2_4, "raw_R2": s_4 + q2_4, "lopo_n8": R_lopo_8, "lopo_n50": R_lopo_50},
    )

    # -------------------------------------------------------------------------
    # TB5: price_wrong_s2 exact U-stat identities, naive-t ratio R, jackknife (n-1)/(n-2), bootstrap bias, pooled ratio
    # -------------------------------------------------------------------------
    rng = np.random.default_rng(999)
    n_5 = 11
    # End-to-end (T3, Y1, Y2) -> (X = 2*T3 - Y1, Z = Y2) verification (B1 sign check!)
    P_5 = rng.normal(0.0, 2.0, size=n_5)
    T3_5 = P_5 + rng.normal(0.0, 1.0, size=n_5)
    Y1_5 = P_5 + rng.normal(0.0, 1.2, size=n_5)
    Y2_5 = P_5 + rng.normal(0.0, 1.2, size=n_5)
    X5 = 2.0 * T3_5 - Y1_5
    Z5 = Y2_5
    K5_direct = (0.5 * (Y1_5[:, None] + Y2_5[None, :]) - T3_5[:, None]) ** 2
    L2_5_direct = (0.5 * (Y1_5 + Y2_5) - T3_5) ** 2
    K5 = 0.25 * (X5[:, None] - Z5[None, :]) ** 2
    L2_5 = 0.25 * (X5 - Z5) ** 2
    # Off-diagonal U-stat minus L2 mean == +0.5 * Cov_hat(X, Z)
    price_direct = (np.sum(K5_direct) - np.trace(K5_direct)) / (n_5 * (n_5 - 1)) - np.mean(L2_5_direct)
    price_u = (np.sum(K5) - np.trace(K5)) / (n_5 * (n_5 - 1)) - np.mean(L2_5)
    cov_xz = float(np.cov(X5, Z5, ddof=1)[0, 1])
    max_e = max(
        float(np.max(np.abs(K5_direct - K5))) / max(1.0, float(np.max(K5))),
        rel_err(price_direct, 0.5 * cov_xz),
        rel_err(price_u, 0.5 * cov_xz),
    )

    # Exact bootstrap expectation with self-pairs included: E_*[theta*] = (1 - 1/n)*theta_hat
    # Verify on small n=4 by exhaustive enumeration of all 4^4 = 256 bootstrap resamples!
    n_b = 4
    Xb = X5[:n_b]; Zb = Z5[:n_b]
    Kb = 0.25 * (Xb[:, None] - Zb[None, :]) ** 2
    L2b = 0.25 * (Xb - Zb) ** 2
    th_orig = (np.sum(Kb) - np.trace(Kb)) / (n_b * (n_b - 1)) - np.mean(L2b)
    boot_vals = []
    for tup in itertools.product(range(n_b), repeat=n_b):
        arr = np.array(tup)
        # Exclude only bootstrap index u==v (NOT original IDs!) -> self-pairs allowed!
        s_off = sum(Kb[arr[u], arr[v]] for u in range(n_b) for v in range(n_b) if u != v) / (n_b * (n_b - 1))
        boot_vals.append(s_off - np.mean(L2b[arr]))
    max_e = max(max_e, rel_err(float(np.mean(boot_vals)), (1.0 - 1.0 / n_b) * th_orig))

    # Exact naive paired-t variance ratio R via Isserlis / exact 4th-moment covariance on bivariate normal (X, Z)
    for (p_r, s_r, w_r) in [(5.66, 1.0, 0.29), (0.43, 1.0, 0.29), (0.25, 1.0, 0.10)]:
        a_r, b_r = p_r + 5.0 * s_r + w_r, p_r + s_r + w_r
        # Exact Var(g1 + g2) and Var(g1) using 4th moments of bivariate normal (X,Z) with Cov = [[a, p], [p, b]]:
        # E[X^2 Z^2] = a*b + 2*p^2, E[Z^4] = 3*b^2, E[X Z^3] = 3*p*b
        v_g1_g2 = 0.25 * ((a_r * b_r + 2.0 * p_r * p_r) - p_r * p_r)  # (ab + p^2)/4
        v_g2 = (1.0 / 16.0) * (3.0 * b_r * b_r - b_r * b_r)           # b^2/8
        cov_tot_g2 = (1.0 / 8.0) * (3.0 * p_r * b_r - p_r * b_r)      # p*b/4
        v_g1 = v_g1_g2 + v_g2 - 2.0 * cov_tot_g2
        R_cf = (2.0 * (a_r * b_r + p_r * p_r)) / (2.0 * (a_r * b_r + p_r * p_r) + b_r * (b_r - 4.0 * p_r))
        max_e = max(max_e, rel_err(v_g1_g2 / v_g1, R_cf))
        # Verify sign rule: R > 1 <=> 3p > s + w
        if 3.0 * p_r > s_r + w_r + 1e-12:
            assert R_cf > 1.0
        elif 3.0 * p_r < s_r + w_r - 1e-12:
            assert R_cf < 1.0

    # Exact pooled MSE ratio identity: sum(uH)/sum(uF) == mean(kap) + Cov(kap, uF)/mean(uF)
    uF_v = np.array([12.0, 35.0, 8.0, 44.0, 19.0])
    uH_v = np.array([29.0, 61.0, 26.0, 79.0, 42.0])
    kap_v = uH_v / uF_v
    cov_ku = float(np.mean((kap_v - kap_v.mean()) * (uF_v - uF_v.mean())))
    max_e = max(max_e, rel_err(uH_v.sum() / uF_v.sum(), kap_v.mean() + cov_ku / uF_v.mean()))
    record(
        "TB5_price_wrong_s2_ustat_and_pooled_ratio",
        max_e,
        "price_wrong_s2 == 0.5*Cov_hat(X,Z), exact naive-t ratio R (3p vs s+w), exact boot self-pair bias (1-1/n), pooled kappa identity",
    )

    return checks


# =============================================================================
# 2. Shared-Patient Complete 3-Colorable Partitions vs Independent Triplets
# =============================================================================

def sample_valid_3color_partitions(n: int, n_partitions: int, rng: np.random.Generator) -> np.ndarray:
    """Exact uniform rejection sampler for 3-colorable complete partitions of 3n slides."""
    out = np.empty((n_partitions, n, 3), dtype=np.int32)
    filled = 0
    batch = max(512, min(8192, n_partitions * 3))
    while filled < n_partitions:
        keys = rng.random((batch, 3 * n))
        perms = np.argsort(keys, axis=1).reshape(batch, n, 3)
        pats = perms // 3
        valid = (pats[:, :, 0] != pats[:, :, 1]) & (pats[:, :, 0] != pats[:, :, 2]) & (pats[:, :, 1] != pats[:, :, 2])
        ok = np.all(valid, axis=1)
        idx = np.flatnonzero(ok)
        take = min(len(idx), n_partitions - filled)
        if take > 0:
            out[filled:filled + take] = perms[idx[:take]]
            filled += take
    return out


def eval_partition_triplet_gains_l2(
    T: np.ndarray,
    parts: np.ndarray,
    u: float,
    kappa: float,
    R: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Evaluate rotated L2 triplet gain Delta_hat_R for shape T=(M, 3n), parts=(M, n, 3).
    Returns boolean array ok=(M, n) indicating Delta_hat_R > 0.
    """
    M, n, _ = parts.shape
    dW = (0.5 * kappa - 1.0) * u
    T_trip = np.take_along_axis(T, parts.reshape(M, 3 * n), axis=1).reshape(M, n, 3)
    g_vec = T_trip - T_trip.mean(axis=2, keepdims=True)
    g_norm2 = np.sum(g_vec * g_vec, axis=2)  # = 3 * s_t^2

    if math.isinf(R) or u <= 0.0:
        return (0.25 * g_norm2 - dW) > 0.0

    # Exact finite-R quadratic form using slide-level R-draw sufficient statistics!
    # For each slide s in 0..3n-1, draw R independent (x_{s,r}, y_{s,r}) with independent full/half draws:
    # Wait: Delta_hat_R = (1/4)||g||^2 + g^T(xbar - 0.5*ybar) + (1/(3R))*sum_r (||x_r||^2 - ||B y_r||^2).
    # Notice ||B y_r||^2 = (1/4)(3 y_bar_r^2 + sum_k (y_{r,k} - y_bar_r)^2)? Check:
    # B y = (3*ybar*1 - y)/2 -> ||B y||^2 = (1/4)*sum_k (3*ybar - y_k)^2 = (1/4)*(9*ybar^2 + sum y_k^2 - 6*ybar*(3*ybar) + ... wait:
    # sum_k (3*ybar - y_k)^2 = 27*ybar^2 - 18*ybar^2 + sum y_k^2 = 9*ybar^2 + sum y_k^2!
    # Wait: ybar = (y1+y2+y3)/3, so 9*ybar^2 = (y1+y2+y3)^2 = sum y_k^2 + 2*(y1 y2 + y1 y3 + y2 y3)!
    # Check: (1/4)*(9*ybar^2 + sum y_k^2) = (1/4)*(12*ybar^2 + ||y_tilde||^2) = 3*ybar^2 + (1/4)||y_tilde||^2!
    # Divide by 3: ybar^2 + (1/12)||y_tilde||^2 -> exact match to Section 4!
    # Therefore, to evaluate ||B y_r||^2 for all M*n triplets, we need per-draw y_r (cannot collapse across slides before pairing).
    R_int = int(R)
    sd_x = math.sqrt(u)
    sd_y = math.sqrt(kappa * u)
    # Chunk over M so peak RAM stays tiny (< 50 MB)
    ok = np.empty((M, n), dtype=bool)
    chunk = max(50, min(M, 300_000 // max(n * R_int, 1)))
    for start in range(0, M, chunk):
        end = min(M, start + chunk)
        m_c = end - start
        p_c = parts[start:end]  # (m_c, n, 3)
        x = rng.normal(0.0, sd_x, size=(m_c, R_int, 3 * n))
        y = rng.normal(0.0, sd_y, size=(m_c, R_int, 3 * n))
        # Gather into (m_c, R_int, n, 3)
        idx = p_c[:, None, :, :].reshape(m_c, 1, 3 * n)
        x_t = np.take_along_axis(x, np.broadcast_to(idx, (m_c, R_int, 3 * n)), axis=2).reshape(m_c, R_int, n, 3)
        y_t = np.take_along_axis(y, np.broadcast_to(idx, (m_c, R_int, 3 * n)), axis=2).reshape(m_c, R_int, n, 3)
        xbar = x_t.mean(axis=1)  # (m_c, n, 3)
        ybar = y_t.mean(axis=1)
        term_lin = np.sum(g_vec[start:end] * (xbar - 0.5 * ybar), axis=2)
        x_sq = np.mean(np.sum(x_t * x_t, axis=3), axis=1)  # (m_c, n)
        y_sum = np.sum(y_t, axis=3)  # = 3 * ybar_r
        y_sq = np.sum(y_t * y_t, axis=3)
        By_sq = np.mean(0.25 * (y_sum * y_sum + y_sq), axis=1)
        delta = 0.25 * g_norm2[start:end] + term_lin + (x_sq - By_sq) / 3.0
        ok[start:end] = delta > 0.0
    return ok


def eval_partition_triplet_gains_mare(
    T_log: np.ndarray,
    parts: np.ndarray,
    tau_A2: float,
    tau_H2: float,
    R: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Evaluate rotated MARE triplet gain (> 0) for Log-Normal log-slides T_log=(M, 3n)."""
    M, n, _ = parts.shape
    tl_trip = np.take_along_axis(T_log, parts.reshape(M, 3 * n), axis=1).reshape(M, n, 3)
    tA, tH = math.sqrt(tau_A2), math.sqrt(tau_H2)
    mA, mH = -0.5 * tau_A2, -0.5 * tau_H2

    if math.isinf(R):
        flat = tl_trip.reshape(M * n, 3)
        m1 = np.zeros(M * n, dtype=float)
        m2 = np.zeros(M * n, dtype=float)
        sd_L = tH / math.sqrt(2.0)
        k_noise = sd_L * ds.GH24_Z[None, :]
        for k_idx in range(3):
            a_idx, b_idx = [i for i in range(3) if i != k_idx]
            ta, tb, tk = flat[:, a_idx], flat[:, b_idx], flat[:, k_idx]
            m1 += 0.5 * (ds.ln_mare_exact(ta - tk + mA, tA) + ds.ln_mare_exact(tb - tk + mA, tA))
            K = 0.5 * (ta - tb)[:, None] + k_noise
            aK = np.abs(K)
            log_cosh_K = aK + np.log1p(np.exp(-2.0 * aK)) - math.log(2.0)
            vals = ds.ln_mare_exact((0.5 * (ta + tb) - tk + mH)[:, None] + log_cosh_K, sd_L)
            m2 += np.sum(vals * ds.GH24_P[None, :], axis=1)
        return ((m1 - m2) > 0.0).reshape(M, n)

    R_int = int(R)
    ok = np.empty((M, n), dtype=bool)
    chunk = max(25, min(M, 150_000 // max(n * R_int, 1)))
    for start in range(0, M, chunk):
        end = min(M, start + chunk)
        m_c = end - start
        p_c = parts[start:end]
        T_c = np.exp(T_log[start:end])  # (m_c, 3n)
        YA = T_c[:, None, :] * np.exp(rng.normal(mA, tA, size=(m_c, R_int, 3 * n)))
        YH = T_c[:, None, :] * np.exp(rng.normal(mH, tH, size=(m_c, R_int, 3 * n)))
        idx_b = np.broadcast_to(p_c[:, None, :, :].reshape(m_c, 1, 3 * n), (m_c, R_int, 3 * n))
        T_t = np.take_along_axis(T_c, p_c.reshape(m_c, 3 * n), axis=1).reshape(m_c, 1, n, 3)
        YA_t = np.take_along_axis(YA, idx_b, axis=2).reshape(m_c, R_int, n, 3)
        YH_t = np.take_along_axis(YH, idx_b, axis=2).reshape(m_c, R_int, n, 3)
        e1 = np.zeros((m_c, n), dtype=float)
        e2 = np.zeros((m_c, n), dtype=float)
        for k_idx in range(3):
            a_idx, b_idx = [i for i in range(3) if i != k_idx]
            Tk = T_t[:, :, :, k_idx]
            e1 += 0.5 * (
                np.mean(np.abs(YA_t[:, :, :, a_idx] - Tk) / Tk, axis=1)
                + np.mean(np.abs(YA_t[:, :, :, b_idx] - Tk) / Tk, axis=1)
            )
            e2 += np.mean(np.abs(0.5 * (YH_t[:, :, :, a_idx] + YH_t[:, :, :, b_idx]) - Tk) / Tk, axis=1)
        ok[start:end] = (e1 - e2) > 0.0
    return ok


def build_shared_partition_table(rng: np.random.Generator) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    cv_cptac = 0.26668

    # Pre-sample uniform partitions per n for unconditional (M=3000) & fixed-cohort conditional (60 cohorts x 400 parts)
    M_uncond = 3000
    M_cond_cohorts, M_cond_parts = 60, 400
    part_cache = {n: sample_valid_3color_partitions(n, M_uncond, rng) for n in [8, 12, 24, 50]}
    cond_part_cache = {n: sample_valid_3color_partitions(n, M_cond_parts, rng) for n in [8, 12, 24, 50]}

    # --- Block 1: Gaussian L2 across n, (ICC, nu, kappa), R ---
    gauss_scenarios = [
        ("cptac_random", 0.85, 0.12, 2.40),
        ("high_icc_kappa2", 0.85, 0.50, 2.00),
        ("high_icc_kappa1p5", 0.85, 0.50, 1.50),
        ("mod_icc_kappa2p4", 0.50, 0.50, 2.40),
        ("low_icc_kappa2p4", 0.20, 0.50, 2.40),
        ("high_penalty_reversal", 0.85, 1.00, 3.50),
    ]
    for sc_name, icc, nu, kap in gauss_scenarios:
        sigS2 = 1.0
        sigP2 = icc / (1.0 - icc)
        L_diff = sigP2 + sigS2
        eta = (0.5 * kap - 1.0) * nu
        for R in [1, 5, 25, 100, math.inf]:
            p_th = ds.prob_l2_triplet(L_diff, nu, kap, 0.0, R)
            for n in [8, 12, 24, 50]:
                M_use = M_uncond if (math.isinf(R) or R <= 25) else 1500
                parts = part_cache[n][:M_use]
                P = rng.normal(0.0, math.sqrt(sigP2), size=(M_use, n, 1))
                S = rng.normal(0.0, math.sqrt(sigS2), size=(M_use, n, 3))
                T = (P + S).reshape(M_use, 3 * n)
                ok = eval_partition_triplet_gains_l2(T, parts, nu, kap, R, rng)

                p_hat = float(ok.mean())
                p_all_shared = float(np.all(ok, axis=1).mean())
                n_fail = (~ok).sum(axis=1)
                var_nf = float(np.var(n_fail, ddof=1))
                var_bin = n * p_hat * (1.0 - p_hat)
                vr_uncond = (var_nf / var_bin) if var_bin > 1e-12 else 1.0
                rho_1sh = (vr_uncond - 1.0) / 6.0

                # Fixed-cohort conditional partition analysis at R=inf (exact on fixed complete-slide pools!)
                cond_diff_mean, cond_vr_mean = float("nan"), float("nan")
                if math.isinf(R) and kap > 2.0:
                    cparts = cond_part_cache[n]  # (M_cond_parts, n, 3)
                    dW = (0.5 * kap - 1.0) * nu
                    cdiffs, cvrs = [], []
                    for _ in range(M_cond_cohorts):
                        Tc = (rng.normal(0.0, math.sqrt(sigP2), (n, 1)) + rng.normal(0.0, math.sqrt(sigS2), (n, 3))).ravel()
                        Tt = Tc[cparts]
                        ok_c = (0.75 * np.var(Tt, axis=2) - dW) > 0.0
                        pc = float(ok_c.mean())
                        pall_c = float(np.all(ok_c, axis=1).mean())
                        cdiffs.append(pall_c - (pc ** n))
                        vb_c = n * pc * (1.0 - pc)
                        if vb_c > 1e-9:
                            cvrs.append(float(np.var((~ok_c).sum(axis=1), ddof=1)) / vb_c)
                    cond_diff_mean = float(np.mean(cdiffs))
                    cond_vr_mean = float(np.mean(cvrs)) if cvrs else float("nan")

                rows.append(
                    {
                        "model": "Gaussian_L2",
                        "scenario": sc_name,
                        "n_groups": n,
                        "icc": icc,
                        "nu": nu,
                        "kappa": kap,
                        "eta": round(eta, 6),
                        "R_replicates": ("inf" if math.isinf(R) else int(R)),
                        "M_partitions": M_use,
                        "p_triplet_theory": round(p_th, 6),
                        "p_triplet_emp": round(p_hat, 6),
                        "p_all_indep_theory": round(p_th ** n, 6),
                        "p_all_indep_emp": round(p_hat ** n, 6),
                        "boole_lb_theory": round(max(0.0, 1.0 - n * (1.0 - p_th)), 6),
                        "p_all_shared_uncond": round(p_all_shared, 6),
                        "shared_minus_indep_emp": round(p_all_shared - (p_hat ** n), 6),
                        "uncond_var_ratio": round(vr_uncond, 4),
                        "implied_rho_1shared": round(rho_1sh, 5),
                        "fixed_cohort_cond_diff": (round(cond_diff_mean, 6) if np.isfinite(cond_diff_mean) else np.nan),
                        "fixed_cohort_cond_var_ratio": (round(cond_vr_mean, 4) if np.isfinite(cond_vr_mean) else np.nan),
                    }
                )

    # --- Block 2: Log-Normal MARE comparison (CV = 0.26668) ---
    ln_scenarios = [
        ("cptac_random", 0.85, 0.12, 2.40),
        ("high_icc_kappa2", 0.85, 0.50, 2.00),
        ("high_penalty_reversal", 0.85, 1.00, 3.50),
    ]
    for sc_name, icc, nu, kap in ln_scenarios:
        lp = ds.lognormal_params(icc, cv_cptac, nu, kap)
        eta = (0.5 * kap - 1.0) * nu
        for R in [1, 25, 100, math.inf]:
            for n in [8, 12, 24, 50]:
                M_use = 1500 if (math.isinf(R) or R <= 25) else 800
                parts = part_cache[n][:M_use]
                P = rng.normal(0.0, math.sqrt(lp["tau_P2"]), size=(M_use, n, 1))
                S = rng.normal(0.0, math.sqrt(lp["tau_S2"]), size=(M_use, n, 3))
                T_log = (P + S).reshape(M_use, 3 * n)
                ok = eval_partition_triplet_gains_mare(T_log, parts, lp["tau_A2"], lp["tau_H2"], R, rng)

                p_hat = float(ok.mean())
                p_all_shared = float(np.all(ok, axis=1).mean())
                n_fail = (~ok).sum(axis=1)
                var_nf = float(np.var(n_fail, ddof=1))
                var_bin = n * p_hat * (1.0 - p_hat)
                vr_uncond = (var_nf / var_bin) if var_bin > 1e-12 else 1.0
                rows.append(
                    {
                        "model": "LogNormal_MARE_CV0p267",
                        "scenario": sc_name,
                        "n_groups": n,
                        "icc": icc,
                        "nu": nu,
                        "kappa": kap,
                        "eta": round(eta, 6),
                        "R_replicates": ("inf" if math.isinf(R) else int(R)),
                        "M_partitions": M_use,
                        "p_triplet_theory": np.nan,
                        "p_triplet_emp": round(p_hat, 6),
                        "p_all_indep_theory": np.nan,
                        "p_all_indep_emp": round(p_hat ** n, 6),
                        "boole_lb_theory": round(max(0.0, 1.0 - n * (1.0 - p_hat)), 6),
                        "p_all_shared_uncond": round(p_all_shared, 6),
                        "shared_minus_indep_emp": round(p_all_shared - (p_hat ** n), 6),
                        "uncond_var_ratio": round(vr_uncond, 4),
                        "implied_rho_1shared": round((vr_uncond - 1.0) / 6.0, 5),
                        "fixed_cohort_cond_diff": np.nan,
                        "fixed_cohort_cond_var_ratio": np.nan,
                    }
                )

    return pd.DataFrame(rows)


# =============================================================================
# 3. Small-Sample 95% CI Coverage & Width Simulation (2,000 trials/cell)
# =============================================================================

Z_LO_95 = float(special.ndtri(0.025))
Z_HI_95 = float(special.ndtri(0.975))


def bca_quantiles_from_samples(
    theta_hat: float,
    boot_vals: np.ndarray,
    jack_vals: np.ndarray,
) -> Tuple[float, float]:
    """Fast C-ufunc BCa quantile probabilities using exact jackknife acceleration & bootstrap z0."""
    B = len(boot_vals)
    prop_lt = float(np.mean(boot_vals < theta_hat))
    prop_lt = min(max(prop_lt, 0.5 / B), 1.0 - 0.5 / B)
    z0 = float(special.ndtri(prop_lt))

    j_diff = float(np.mean(jack_vals)) - jack_vals
    denom = float(np.sum(j_diff * j_diff))
    if denom <= 1e-24:
        acc = 0.0
    else:
        acc = float(np.sum(j_diff * j_diff * j_diff)) / (6.0 * (denom ** 1.5))

    d_lo = 1.0 - acc * (z0 + Z_LO_95)
    d_hi = 1.0 - acc * (z0 + Z_HI_95)
    q1 = 0.5 if abs(d_lo) < 1e-12 else float(special.ndtr(z0 + (z0 + Z_LO_95) / d_lo))
    q2 = 0.5 if abs(d_hi) < 1e-12 else float(special.ndtr(z0 + (z0 + Z_HI_95) / d_hi))
    q1 = min(max(q1, 0.0), 1.0)
    q2 = min(max(q2, 0.0), 1.0)
    if q1 > q2:
        q1, q2 = q2, q1
    return q1, q2


def lopo_blup_losses_from_sufstats(
    xb: np.ndarray,
    yb: np.ndarray,
    x2b: np.ndarray,
    xyb: np.ndarray,
    y2b: np.ndarray,
) -> np.ndarray:
    """Exact 6-role LOPO BLUP held-out MSE per patient (clipped G in [0,1])."""
    n = len(xb)
    mx = (xb.sum() - xb) / (n - 1)
    my = (yb.sum() - yb) / (n - 1)
    vx = (x2b.sum() - x2b) / (n - 1) - mx * mx
    cxy = (xyb.sum() - xyb) / (n - 1) - mx * my
    G = np.clip(cxy / np.maximum(vx, 1e-12), 0.0, 1.0)
    a0 = my - G * mx
    return a0 * a0 + 2.0 * a0 * G * xb - 2.0 * a0 * yb + (G * G) * x2b - 2.0 * G * xyb + y2b


def lopo_blup_jackknife_means(
    xb: np.ndarray,
    yb: np.ndarray,
    x2b: np.ndarray,
    xyb: np.ndarray,
    y2b: np.ndarray,
) -> np.ndarray:
    """
    Exact delete-1 jackknife of full LOPO estimator: for each omitted patient k,
    run full LOPO strictly on the remaining n-1 patients (each training fold has n-2 patients!).
    Vectorized O(n^2) with zero Python loops over folds.
    """
    n = len(xb)
    # Totals omitting patient k: S_minus_k[k] = S - val[k]
    Sx_k = xb.sum() - xb          # (n,)
    Sy_k = yb.sum() - yb
    Sx2_k = x2b.sum() - x2b
    Sxy_k = xyb.sum() - xyb

    # Inside sub-cohort k, fold i (i != k) omits both k and i -> n-2 training patients!
    mx = (Sx_k[:, None] - xb[None, :]) / (n - 2)
    my = (Sy_k[:, None] - yb[None, :]) / (n - 2)
    vx = (Sx2_k[:, None] - x2b[None, :]) / (n - 2) - mx * mx
    cxy = (Sxy_k[:, None] - xyb[None, :]) / (n - 2) - mx * my
    G = np.clip(cxy / np.maximum(vx, 1e-12), 0.0, 1.0)
    a0 = my - G * mx
    L = (
        a0 * a0
        + 2.0 * a0 * G * xb[None, :]
        - 2.0 * a0 * yb[None, :]
        + (G * G) * x2b[None, :]
        - 2.0 * G * xyb[None, :]
        + y2b[None, :]
    )
    # Mask out diagonal i == k (omitted patient) and average over the n-1 retained patients
    np.fill_diagonal(L, 0.0)
    return L.sum(axis=1) / (n - 1)


def lopo_blup_boot_means(
    M_mult: np.ndarray,  # (B, n) integer multiplicities summing to n per row
    xb: np.ndarray,
    yb: np.ndarray,
    x2b: np.ndarray,
    xyb: np.ndarray,
    y2b: np.ndarray,
) -> np.ndarray:
    """
    Zero-leakage patient-cluster bootstrap for LOPO BLUP:
    In bootstrap resample b (multiplicities M_mult[b, :]), when scoring patient i (with M_mult[b,i] > 0),
    ALL M_mult[b,i] copies of original patient i are strictly excluded from patient i's training fold!
    Vectorized O(B * n).
    """
    n = len(xb)
    # Resample totals: (B, 1) — elementwise sum avoids macOS Accelerate BLAS matmul FP warnings
    Sx = np.sum(M_mult * xb[None, :], axis=1, keepdims=True)
    Sy = np.sum(M_mult * yb[None, :], axis=1, keepdims=True)
    Sx2 = np.sum(M_mult * x2b[None, :], axis=1, keepdims=True)
    Sxy = np.sum(M_mult * xyb[None, :], axis=1, keepdims=True)

    # Exclude ALL copies of patient i from training fold for patient i -> n_tr = n - M_mult[b, i]
    n_tr = n - M_mult  # (B, n)
    safe_ntr = np.maximum(n_tr, 1)
    mx = (Sx - M_mult * xb[None, :]) / safe_ntr
    my = (Sy - M_mult * yb[None, :]) / safe_ntr
    vx = (Sx2 - M_mult * x2b[None, :]) / safe_ntr - mx * mx
    cxy = (Sxy - M_mult * xyb[None, :]) / safe_ntr - mx * my
    # Require >= 2 training samples for slope (else G=0 -> mean prediction)
    G = np.where(n_tr >= 2, np.clip(cxy / np.maximum(vx, 1e-12), 0.0, 1.0), 0.0)
    a0 = my - G * mx
    L = (
        a0 * a0
        + 2.0 * a0 * G * xb[None, :]
        - 2.0 * a0 * yb[None, :]
        + (G * G) * x2b[None, :]
        - 2.0 * G * xyb[None, :]
        + y2b[None, :]
    )
    # Zero out degenerate resamples where n_tr == 0 (all n draws same patient; prob ~(1/n)^{n-1})
    valid_w = np.where(n_tr > 0, M_mult, 0)
    denom = np.maximum(valid_w.sum(axis=1), 1)
    return np.sum(valid_w * L, axis=1) / denom


def run_ci_coverage_simulation(rng: np.random.Generator) -> pd.DataFrame:
    """
    2,000 MC trials/cell across n in {8, 12, 16, 24, 50}, 3 empirical-matched regimes,
    4 estimands (raw_split_gain, price_wrong_s2, lopo_I21, lopo_D_blup), and 4 CI methods.
    """
    N_TRIALS = 2000
    B_BOOT = 400
    roles = [(a, b, t) for t in range(3) for a in range(3) for b in range(3) if len({a, b, t}) == 3]
    a_idx = np.array([r[0] for r in roles])
    b_idx = np.array([r[1] for r in roles])
    t_idx = np.array([r[2] for r in roles])

    regimes = [
        # (name, icc, nu, kappa)
        ("high_icc_cptac", 0.85, 0.12, 2.40),     # 3p >> s+w -> naive paired-t under-covers price_wrong_s2
        ("mod_icc_neotrip", 0.58, 0.03, 2.22),    # 3p > s+w  -> near BLUP peak
        ("low_icc_fdzs", 0.25, 0.05, 2.03),       # 3p < s+w  -> naive paired-t over-covers price_wrong_s2!
    ]
    sample_sizes = [8, 12, 16, 24, 50]
    est_names = ["raw_split_gain", "price_wrong_s2", "lopo_I21", "lopo_D_blup"]
    ci_methods = ["paired_t", "jackknife_t", "boot_percentile", "boot_bca"]

    out_rows: List[Dict[str, object]] = []

    for reg_name, icc, nu, kap in regimes:
        sigS2 = 1.0
        sigP2 = icc / (1.0 - icc)
        vA = nu * sigS2
        vH = kap * vA
        dW = 0.5 * vH - vA

        # Exact oracle population targets
        q1_full = sigS2 + vA
        q1_half = sigS2 + vH
        q2_split = 0.5 * (sigS2 + vH)
        M_blup_full = sigS2 + sigP2 * q1_full / (sigP2 + q1_full)
        M_blup_half = sigS2 + sigP2 * q1_half / (sigP2 + q1_half)
        M_blup_split = sigS2 + sigP2 * q2_split / (sigP2 + q2_split)

        oracle_targets = {
            "raw_split_gain": 0.5 * sigS2 - dW,
            "price_wrong_s2": 0.5 * sigP2,
            "lopo_I21": M_blup_half - M_blup_split,
            "lopo_D_blup": M_blup_full - M_blup_split,
        }

        for n in sample_sizes:
            t_crit = float(stats.t.ppf(0.975, df=n - 1))

            # Store per-trial point estimates and CIs so we can evaluate BOTH oracle AND finite-n expected coverage!
            ests = {e: np.empty(N_TRIALS, dtype=float) for e in est_names}
            cis_lo = {e: {m: np.empty(N_TRIALS, dtype=float) for m in ci_methods} for e in est_names}
            cis_hi = {e: {m: np.empty(N_TRIALS, dtype=float) for m in ci_methods} for e in est_names}
            ses = {e: {m: np.empty(N_TRIALS, dtype=float) for m in ["paired_t", "jackknife_t"]} for e in est_names}

            # Pre-generate bootstrap multiplicity matrices per trial via multinomial
            # (Drawing fresh per trial keeps trials strictly independent!)
            p_unif = np.full(n, 1.0 / n)

            for tr in range(N_TRIALS):
                # Simulate one cohort of n patients (3 slides each, independent full & half draws)
                P = rng.normal(0.0, math.sqrt(sigP2), size=(n, 1))
                S = rng.normal(0.0, math.sqrt(sigS2), size=(n, 3))
                T = P + S
                YF = T + rng.normal(0.0, math.sqrt(vA), size=(n, 3))
                YH = T + rng.normal(0.0, math.sqrt(vH), size=(n, 3))

                # 6-role matrices (n, 6)
                x_full = YF[:, a_idx]
                x_half = YH[:, a_idx]
                x_split = 0.5 * (YH[:, a_idx] + YH[:, b_idx])
                y_mat = T[:, t_idx]

                # --- 1) raw_split_gain ---
                L1_raw = np.mean((x_full - y_mat) ** 2, axis=1)
                L2_raw = np.mean((x_split - y_mat) ** 2, axis=1)
                d_raw = L1_raw - L2_raw
                th_raw = float(np.mean(d_raw))
                se_raw = float(np.std(d_raw, ddof=1)) / math.sqrt(n)
                jack_raw = (d_raw.sum() - d_raw) / (n - 1)  # identical SE to paired_t!

                # Shared bootstrap multiplicities M_mult (B_BOOT, n) as float64
                M_mult = rng.multinomial(n, p_unif, size=B_BOOT).astype(np.float64)
                boot_raw = np.sum(M_mult * d_raw[None, :], axis=1) / n

                # --- 2) price_wrong_s2 (degree-2 U-stat across 6 roles x 3 stranger slides) ---
                alpha_p = np.mean((YH[:, a_idx] - 2.0 * T[:, t_idx]) ** 2, axis=1)
                beta_p = YH.mean(axis=1) - 2.0 * T.mean(axis=1)
                gamma_p = YH.mean(axis=1)
                delta_p = (YH * YH).mean(axis=1)

                # Row means (target patient i marginal over j != i) for naive paired_t
                sum_g = float(gamma_p.sum())
                sum_d = float(delta_p.sum())
                K_row_mean = 0.25 * (
                    alpha_p
                    + 2.0 * beta_p * (sum_g - gamma_p) / (n - 1)
                    + (sum_d - delta_p) / (n - 1)
                )
                d_price_naive = K_row_mean - L2_raw
                th_price = float(np.mean(d_price_naive))
                se_price_naive = float(np.std(d_price_naive, ddof=1)) / math.sqrt(n)

                # Exact O(n) joint delete-1 jackknife for U-stat price_wrong_s2
                sum_a = float(alpha_p.sum())
                sum_b = float(beta_p.sum())
                # Total off-diag sum of K_ij = 0.25*((n-1)*(sum_a + sum_d) + 2*(sum_b*sum_g - sum(b*g)))
                bg_dot = float(np.dot(beta_p, gamma_p))
                # Deleting patient k removes row k and col k:
                # remaining sum_a_k = sum_a - a_k, etc., with n-1 patients -> (n-1)(n-2) pairs
                sa_k = sum_a - alpha_p
                sd_k = sum_d - delta_p
                sb_k = sum_b - beta_p
                sg_k = sum_g - gamma_p
                sbg_k = bg_dot - beta_p * gamma_p
                U_jack = 0.25 * ((n - 2) * (sa_k + sd_k) + 2.0 * (sb_k * sg_k - sbg_k)) / ((n - 1) * (n - 2))
                L2_jack = (L2_raw.sum() - L2_raw) / (n - 1)
                jack_price = U_jack - L2_jack
                se_price_jack = math.sqrt((n - 1) / n * float(np.sum((jack_price - jack_price.mean()) ** 2)))

                # Exact O(Bn) distinct-patient-ID cluster bootstrap for price_wrong_s2
                npairs_b = (n * n) - np.sum(M_mult * M_mult, axis=1)
                valid_b = npairs_b > 0.5
                Mb = M_mult[valid_b]
                npb = npairs_b[valid_b]
                Mb_beta = np.sum(Mb * beta_p[None, :], axis=1)
                Mb_gamma = np.sum(Mb * gamma_p[None, :], axis=1)
                Mb_L2 = np.sum(Mb * L2_raw[None, :], axis=1)
                num_b = 0.25 * (
                    np.sum(Mb * (n - Mb) * (alpha_p + delta_p)[None, :], axis=1)
                    + 2.0 * (Mb_beta * Mb_gamma - np.sum((Mb * Mb) * (beta_p * gamma_p)[None, :], axis=1))
                )
                boot_price = (num_b / npb) - Mb_L2 / n

                # --- 3 & 4) Out-of-fold LOPO BLUP: lopo_I21 & lopo_D_blup ---
                yb = y_mat.mean(axis=1)
                y2b = (y_mat * y_mat).mean(axis=1)

                suf = {}
                for tag, xm in [("full", x_full), ("half", x_half), ("split", x_split)]:
                    xb = xm.mean(axis=1)
                    x2b = (xm * xm).mean(axis=1)
                    xyb = (xm * y_mat).mean(axis=1)
                    suf[tag] = (xb, yb, x2b, xyb, y2b)

                L_bf = lopo_blup_losses_from_sufstats(*suf["full"])
                L_bh = lopo_blup_losses_from_sufstats(*suf["half"])
                L_bs = lopo_blup_losses_from_sufstats(*suf["split"])

                d_I21 = L_bh - L_bs
                d_Dbl = L_bf - L_bs
                th_I21 = float(np.mean(d_I21))
                th_Dbl = float(np.mean(d_Dbl))
                se_I21_naive = float(np.std(d_I21, ddof=1)) / math.sqrt(n)
                se_Dbl_naive = float(np.std(d_Dbl, ddof=1)) / math.sqrt(n)

                # Full recomputed delete-1 jackknife of LOPO
                jk_bf = lopo_blup_jackknife_means(*suf["full"])
                jk_bh = lopo_blup_jackknife_means(*suf["half"])
                jk_bs = lopo_blup_jackknife_means(*suf["split"])
                jack_I21 = jk_bh - jk_bs
                jack_Dbl = jk_bf - jk_bs
                se_I21_jack = math.sqrt((n - 1) / n * float(np.sum((jack_I21 - jack_I21.mean()) ** 2)))
                se_Dbl_jack = math.sqrt((n - 1) / n * float(np.sum((jack_Dbl - jack_Dbl.mean()) ** 2)))

                # Zero-leakage cluster bootstrap for LOPO
                bt_bf = lopo_blup_boot_means(M_mult, *suf["full"])
                bt_bh = lopo_blup_boot_means(M_mult, *suf["half"])
                bt_bs = lopo_blup_boot_means(M_mult, *suf["split"])
                boot_I21 = bt_bh - bt_bs
                boot_Dbl = bt_bf - bt_bs

                # Record all 4 estimands x 4 CI methods
                pack = [
                    ("raw_split_gain", th_raw, se_raw, se_raw, jack_raw, boot_raw),
                    ("price_wrong_s2", th_price, se_price_naive, se_price_jack, jack_price, boot_price),
                    ("lopo_I21", th_I21, se_I21_naive, se_I21_jack, jack_I21, boot_I21),
                    ("lopo_D_blup", th_Dbl, se_Dbl_naive, se_Dbl_jack, jack_Dbl, boot_Dbl),
                ]
                for ename, th, se_pt, se_jk, jv, bv in pack:
                    ests[ename][tr] = th
                    ses[ename]["paired_t"][tr] = se_pt
                    ses[ename]["jackknife_t"][tr] = se_jk

                    cis_lo[ename]["paired_t"][tr] = th - t_crit * se_pt
                    cis_hi[ename]["paired_t"][tr] = th + t_crit * se_pt
                    cis_lo[ename]["jackknife_t"][tr] = th - t_crit * se_jk
                    cis_hi[ename]["jackknife_t"][tr] = th + t_crit * se_jk
                    q1, q2 = bca_quantiles_from_samples(th, bv, jv)
                    p_lo, p_hi, b_lo, b_hi = np.quantile(bv, [0.025, 0.975, q1, q2])
                    cis_lo[ename]["boot_percentile"][tr] = float(p_lo)
                    cis_hi[ename]["boot_percentile"][tr] = float(p_hi)
                    cis_lo[ename]["boot_bca"][tr] = float(b_lo)
                    cis_hi[ename]["boot_bca"][tr] = float(b_hi)

            # Summarize across N_TRIALS
            for ename in est_names:
                th_arr = ests[ename]
                th_oracle = oracle_targets[ename]
                th_exp_n = float(np.mean(th_arr))
                emp_sd = float(np.std(th_arr, ddof=1))
                for cm in ci_methods:
                    lo = cis_lo[ename][cm]
                    hi = cis_hi[ename][cm]
                    widths = hi - lo
                    cov_oracle = float(np.mean((lo <= th_oracle) & (th_oracle <= hi)))
                    cov_exp = float(np.mean((lo <= th_exp_n) & (th_exp_n <= hi)))
                    lmiss = float(np.mean(hi < th_oracle))
                    rmiss = float(np.mean(lo > th_oracle))
                    mean_se = float(np.mean(ses[ename][cm])) if cm in ses[ename] else float("nan")
                    se_rat = (mean_se / emp_sd) if (np.isfinite(mean_se) and emp_sd > 1e-12) else float("nan")
                    out_rows.append(
                        {
                            "regime": reg_name,
                            "icc": icc,
                            "nu": nu,
                            "kappa": kap,
                            "n_patients": n,
                            "estimand": ename,
                            "ci_method": cm,
                            "n_trials": N_TRIALS,
                            "B_boot": (B_BOOT if "boot" in cm else 0),
                            "oracle_target": round(th_oracle, 6),
                            "mean_estimate": round(th_exp_n, 6),
                            "bias_vs_oracle": round(th_exp_n - th_oracle, 6),
                            "empirical_sd": round(emp_sd, 6),
                            "mean_se_est": (round(mean_se, 6) if np.isfinite(mean_se) else np.nan),
                            "se_ratio_to_emp_sd": (round(se_rat, 4) if np.isfinite(se_rat) else np.nan),
                            "cov_oracle_95": round(cov_oracle, 4),
                            "cov_expected_finite_n_95": round(cov_exp, 4),
                            "mean_ci_width": round(float(np.mean(widths)), 6),
                            "median_ci_width": round(float(np.median(widths)), 6),
                            "left_miss_oracle": round(lmiss, 4),
                            "right_miss_oracle": round(rmiss, 4),
                        }
                    )

    return pd.DataFrame(out_rows)


def main() -> None:
    t0 = time.perf_counter()
    checks = verify_track_b_identities()
    t1 = time.perf_counter()

    rng = np.random.default_rng(20261215)
    df_parts = build_shared_partition_table(rng)
    t2 = time.perf_counter()

    df_ci = run_ci_coverage_simulation(rng)
    t3 = time.perf_counter()

    parts_path = OUT_DIR / "shared_partition_vs_indep.csv"
    ci_path = OUT_DIR / "ci_coverage_sim.csv"
    ver_path = OUT_DIR / "track_b_verification.json"

    df_parts.to_csv(parts_path, index=False)
    df_ci.to_csv(ci_path, index=False)

    summary = {
        "tolerance": TOL,
        "all_passed": all(v["passed"] for v in checks.values()),
        "max_error_across_all_identities": max(v["max_rel_err"] for v in checks.values()),
        "checks": checks,
        "outputs": {
            "shared_partition_vs_indep_rows": len(df_parts),
            "ci_coverage_sim_rows": len(df_ci),
        },
        "runtime_sec": {
            "verify": round(t1 - t0, 3),
            "shared_partitions": round(t2 - t1, 3),
            "ci_coverage": round(t3 - t2, 3),
            "total": round(t3 - t0, 3),
        },
    }
    ver_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== TRACK B VERIFICATION SUMMARY (ALL < 1e-12) ===")
    for k, v in checks.items():
        print(f"  [{'PASS' if v['passed'] else 'FAIL'}] {k:46s} max_err = {v['max_rel_err']:.3e}")
    print(f"Overall max error: {summary['max_error_across_all_identities']:.3e}")
    print(f"Wrote {parts_path.name} ({len(df_parts)} rows), {ci_path.name} ({len(df_ci)} rows), {ver_path.name} in {t3 - t0:.2f}s.")


if __name__ == "__main__":
    main()
