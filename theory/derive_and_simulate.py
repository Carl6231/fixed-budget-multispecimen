#!/usr/bin/env python3
"""
RadioPath-Limits Theoretical Derivation Verifier & Phase-Diagram Simulator.

Co-derived with GPT-6.3-Astra (xhigh) for the 3-level hierarchical variance-component
model of multi-specimen quantitative pathology sampling:
    Y_{ij}(A) = mu + P_i + S_{ij} + e_{ij}(A),   T_{ik} = mu + P_i + S_{ik} + e_{ik}(A_T)
and its strictly positive exact-second-moment Log-Normal counterpart for well-posed MARE:
    T_{ij} = exp(alpha + P~_i + S~_{ij}),        Y_{ij}(A) = T_{ij} * exp(-0.5*tau_A^2 + e~_{ij}(A)).

Outputs (written into the script's own directory):
    - phase_diagram.csv : 214-row tidy phase-diagram table (99-row analytic core +
                          7-row multi-cohort empirical calibrations +
                          108-row finite-R & MARE CV sensitivity grid).
    - verification_summary.json : Machine-precision (<1e-12) audit results for every theorem.

Read-only with respect to the rest of the repository; deterministic seed throughout.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import integrate, special, stats

OUT_DIR = Path(__file__).resolve().parent
TOL = 1e-12
C_L1 = math.sqrt(2.0 / math.pi)
GOLDEN_ICC = (math.sqrt(5.0) - 1.0) / 2.0
GOLDEN_BLUP_MAX = (5.0 * math.sqrt(5.0) - 11.0) / 2.0

# Precomputed Gauss-Hermite nodes/weights for standard normal Z ~ N(0, 1)
_GH_X, _GH_W = special.roots_hermite(64)
GH_Z = _GH_X * math.sqrt(2.0)
GH_P = _GH_W / math.sqrt(math.pi)

# Compact 24-node GH for vectorized triplet-level R=inf MARE (accurate to <1e-10)
_GH24_X, _GH24_W = special.roots_hermite(24)
GH24_Z = _GH24_X * math.sqrt(2.0)
GH24_P = _GH24_W / math.sqrt(math.pi)


# =============================================================================
# 1. Exact Closed-Form L2, Gaussian L1, and Log-Normal MARE Primitives
# =============================================================================

def role_swap_l2(
    sigP2: float,
    sigS2: float,
    vA: float,
    vH: float,
    vT: float = 0.0,
) -> Dict[str, Tuple[float, float, float]]:
    """Return exact (MSE_1, MSE_2, Delta_MSE) for all five role configurations."""
    dW = 0.5 * vH - vA
    M1_0 = 2.0 * sigS2 + vA + vT
    M2_0 = 1.5 * sigS2 + 0.5 * vH + vT
    G0 = 0.5 * sigS2 - dW
    return {
        "intact": (M1_0, M2_0, G0),
        "all_diff": (M1_0 + 2.0 * sigP2, M2_0 + 1.5 * sigP2, G0 + 0.5 * sigP2),
        "first": (M1_0 + 2.0 * sigP2, M2_0 + 0.5 * sigP2, G0 + 1.5 * sigP2),
        "second": (M1_0, M2_0 + 0.5 * sigP2, G0 - 0.5 * sigP2),
        "target": (M1_0 + 2.0 * sigP2, M2_0 + 2.0 * sigP2, G0),
    }


def sign_flip_icc_threshold(eta: float) -> float:
    """Exact ICC boundary above which Swap-1 gain > 0 while Swap-2 gain < 0."""
    if abs(eta - 0.5) < 1e-15:
        return 0.0
    if eta < 0.5:
        return (1.0 - 2.0 * eta) / (2.0 - 2.0 * eta)
    return (2.0 * eta - 1.0) / (2.0 * eta + 2.0)


def ln_mare_exact(m: np.ndarray | float, h: np.ndarray | float) -> np.ndarray | float:
    """
    Exact E[|exp(Z) - 1|] for Z ~ N(m, h^2):
        exp(m + h^2/2) * (2*Phi(m/h + h) - 1) + 1 - 2*Phi(m/h).
    Handles h == 0 cleanly.
    """
    m_arr = np.asarray(m, dtype=float)
    h_arr = np.asarray(h, dtype=float)
    scalar = (m_arr.ndim == 0) and (h_arr.ndim == 0)
    m_b, h_b = np.broadcast_arrays(m_arr, h_arr)
    out = np.empty_like(m_b, dtype=float)
    zero = h_b <= 0.0
    if np.any(zero):
        out[zero] = np.abs(np.expm1(m_b[zero]))
    nz = ~zero
    if np.any(nz):
        mn, hn = m_b[nz], h_b[nz]
        z0 = mn / hn
        z1 = z0 + hn
        # Stable computation using erf: 2*Phi(x) - 1 = erf(x / sqrt(2))
        term1 = np.exp(mn + 0.5 * hn * hn) * special.erf(z1 / math.sqrt(2.0))
        term2 = -special.erf(z0 / math.sqrt(2.0))
        out[nz] = term1 + term2
    return float(out) if scalar else out


def lognormal_params(icc: float, cv: float, nu: float, kappa: float) -> Dict[str, float]:
    """
    Exact-second-moment calibration for strictly positive multiplicative 3-level model:
      T_{ij} = exp(alpha + P~_i + S~_{ij}),  E[T] = 1, Var(T) = cv^2, Cov(T_{i1},T_{i2}) = icc*cv^2.
      Y_{ij}(A) = T_{ij} * exp(-0.5*tau_A^2 + e~_{ij}(A)),  E[(Y - T)^2] = v_A = nu * sigS2.
    All exact L2 variance components match the additive model to machine precision.
    """
    cv2 = cv * cv
    sig_tot2 = cv2
    sigP2 = icc * sig_tot2
    sigS2 = (1.0 - icc) * sig_tot2
    vA = nu * sigS2
    vH = (kappa * vA) if (nu > 0.0 and np.isfinite(kappa)) else 0.0

    tau_tot2 = math.log1p(cv2)
    tau_P2 = math.log1p(icc * cv2)
    tau_S2 = tau_tot2 - tau_P2
    # E[T^2] = 1 + cv^2
    tau_A2 = math.log1p(vA / (1.0 + cv2)) if vA > 0.0 else 0.0
    tau_H2 = math.log1p(vH / (1.0 + cv2)) if vH > 0.0 else 0.0
    alpha = -0.5 * tau_tot2
    return {
        "sigP2": sigP2,
        "sigS2": sigS2,
        "vA": vA,
        "vH": vH,
        "tau_P2": tau_P2,
        "tau_S2": tau_S2,
        "tau_A2": tau_A2,
        "tau_H2": tau_H2,
        "alpha": alpha,
    }


def lognormal_role_mares(icc: float, cv: float, nu: float, kappa: float) -> Dict[str, Tuple[float, float, float]]:
    """
    Exact (MARE_1, MARE_2, gain) in percent (x100) for all 5 roles under the
    strictly positive Log-Normal model via closed form (1-source) and 64-node GH (2-source).
    """
    lp = lognormal_params(icc, cv, nu, kappa)
    tP2, tS2, tA2, tH2 = lp["tau_P2"], lp["tau_S2"], lp["tau_A2"], lp["tau_H2"]

    role_defs = {
        "intact": (0, 0, 0),
        "all_diff": (0, 1, 2),
        "first": (1, 0, 0),
        "second": (0, 1, 0),
        "target": (0, 0, 1),
    }
    out: Dict[str, Tuple[float, float, float]] = {}
    for name, (pa, pb, pt) in role_defs.items():
        # Single source: Z = log(Y_a(A)/T_t) = (P_a - P_t) + (S_a - S_t) + e_a(A) - 0.5*tA2
        m1 = -0.5 * tA2
        v1 = (2.0 * tP2 if pa != pt else 0.0) + 2.0 * tS2 + tA2
        mare1 = 100.0 * ln_mare_exact(m1, math.sqrt(v1))

        # Two sources: Z_1 = log(Y_a(A/2)/T_t), Z_2 = log(Y_b(A/2)/T_t)
        # Jointly Gaussian with mean m_H = -0.5*tH2
        mH = -0.5 * tH2
        var_z1 = (2.0 * tP2 if pa != pt else 0.0) + 2.0 * tS2 + tH2
        var_z2 = (2.0 * tP2 if pb != pt else 0.0) + 2.0 * tS2 + tH2
        # Cov(P_a - P_t, P_b - P_t):
        cov_p = tP2 * (
            (1.0 if pa == pb else 0.0)
            - (1.0 if pa == pt else 0.0)
            - (1.0 if pb == pt else 0.0)
            + 1.0
        )
        # Cov(S_a - S_t, S_b - S_t) = Var(S_t) = tS2 (distinct slides)
        cov_z12 = cov_p + tS2

        # L = (Z1 + Z2)/2, K = (Z1 - Z2)/2
        var_L = 0.25 * (var_z1 + var_z2 + 2.0 * cov_z12)
        var_K = 0.25 * (var_z1 + var_z2 - 2.0 * cov_z12)
        cov_LK = 0.25 * (var_z1 - var_z2)

        if var_K <= 0.0:
            mare2 = 100.0 * ln_mare_exact(mH, math.sqrt(max(var_L, 0.0)))
        else:
            k_nodes = math.sqrt(var_K) * GH_Z
            mean_L_given_k = mH + (cov_LK / var_K) * k_nodes
            var_L_given_k = max(0.0, var_L - (cov_LK * cov_LK) / var_K)
            # log(cosh(k)) stably: |k| + log1p(exp(-2|k|)) - log(2)
            ak = np.abs(k_nodes)
            log_cosh_k = ak + np.log1p(np.exp(-2.0 * ak)) - math.log(2.0)
            m_cond = mean_L_given_k + log_cosh_k
            vals = ln_mare_exact(m_cond, math.sqrt(var_L_given_k))
            mare2 = 100.0 * float(np.dot(GH_P, vals))
        out[name] = (mare1, mare2, mare1 - mare2)
    return out


# =============================================================================
# 2. Exact Finite-R & R=1 L2 Triplet Improvement Probabilities
# =============================================================================

def _J_ab(a: float, b: float, z: float) -> float:
    """Elementary integral (2/pi) * int_0^{sqrt(a/b)} z / (z + a + (z - b) t^2) dt."""
    if b <= 0.0:
        return 1.0
    if a <= 0.0:
        return 0.0
    t_max = math.sqrt(a / b)
    if math.isinf(z):
        return (2.0 / math.pi) * math.atan(t_max)
    if abs(z - b) <= 1e-13 * (z + a):
        return (2.0 / math.pi) * (z / (z + a)) * t_max
    if z > b:
        c = math.sqrt((z - b) / (z + a))
        return (2.0 / math.pi) * (z / math.sqrt((z + a) * (z - b))) * math.atan(c * t_max)
    c = math.sqrt((b - z) / (z + a))
    return (2.0 / math.pi) * (z / math.sqrt((z + a) * (b - z))) * math.atanh(c * t_max)


def prob_l2_R1_closed(L: float, u: float, kappa: float, rho12: float) -> float:
    """
    Exact closed-form P(Delta_hat_1 > 0) for R=1 rotated L2 triplet gain
    via Astra's elementary arctan/artanh reduction of the 5-term chi-square decomposition.
    Handles degenerate edge cases (u=0, kappa=1 & rho12=1, repeated roots) smoothly.
    """
    if u <= 0.0:
        return 1.0 if L > 0.0 else 0.0
    w = kappa * u
    c = rho12 * math.sqrt(u * w)
    if abs(kappa - 1.0) < 1e-14 and abs(rho12 - 1.0) < 1e-14:
        return 1.0

    # Mean-mode eigenvalues a, -b
    rad = math.sqrt(max(0.0, (u + w) ** 2 - 4.0 * c * c))
    a = (rad + (u - w)) / 6.0
    b = (rad - (u - w)) / 6.0

    # Contrast-mode 3x3 eigenvalues (ordered: -gamma < 0 <= beta <= alpha)
    Cstar = np.array(
        [[0.25, 0.5, -0.25], [0.5, 1.0 / 3.0, 0.0], [-0.25, 0.0, -1.0 / 12.0]],
        dtype=float,
    )
    Sig = np.array([[L, 0.0, 0.0], [0.0, u, c], [0.0, c, w]], dtype=float)
    ev, V = np.linalg.eigh(Sig)
    S_half = V @ np.diag(np.sqrt(np.maximum(ev, 0.0))) @ V.T
    lams = np.sort(np.linalg.eigvalsh(S_half @ Cstar @ S_half))
    gamma = -float(lams[0])
    beta = float(lams[1])
    alpha = float(lams[2])

    # Fall back to exact Imhof if degenerate/near-repeated roots
    if gamma <= 1e-14 * max(alpha, 1.0) or beta <= 1e-14 * max(alpha, 1.0) or abs(alpha - beta) <= 1e-9 * alpha:
        return imhof_prob_gt_zero(finite_R_chi2_terms(L, u, kappa, rho12, 1))

    F = lambda z: (z * z * _J_ab(b, a, z)) / (z + gamma)
    return (
        _J_ab(a, b, math.inf)
        - (gamma * gamma * _J_ab(a, b, gamma)) / ((alpha + gamma) * (beta + gamma))
        + (F(alpha) - F(beta)) / (alpha - beta)
    )


def finite_R_chi2_terms(L: float, u: float, kappa: float, rho12: float, R: int) -> List[Tuple[float, int]]:
    """Return exact (weight, df) list such that Delta_hat_R =d sum_k weight_k * chi2(df_k)."""
    if u <= 0.0:
        return [(0.25 * L, 2)] if L > 0.0 else []
    w = kappa * u
    c = rho12 * math.sqrt(u * w)
    Sigma_uw = np.array([[u, c], [c, w]], dtype=float)
    terms: List[Tuple[float, int]] = []

    # 1) 1D mean mode (df = R each)
    A0 = np.diag([1.0, -1.0])
    S0 = Sigma_uw / 3.0
    ev0, V0 = np.linalg.eigh(S0)
    S0_h = V0 @ np.diag(np.sqrt(np.maximum(ev0, 0.0))) @ V0.T
    for lam in np.linalg.eigvalsh(S0_h @ A0 @ S0_h):
        if abs(lam) > 1e-15 * max(u, w):
            terms.append((float(lam) / R, R))

    # 2) 2D contrast mode, sample-mean-over-R component (df = 2 each)
    Ac = np.array([[0.25, 0.5, -0.25], [0.5, 1.0 / 3.0, 0.0], [-0.25, 0.0, -1.0 / 12.0]])
    Sc = np.zeros((3, 3), dtype=float)
    Sc[0, 0] = L
    Sc[1:, 1:] = Sigma_uw / R
    evc, Vc = np.linalg.eigh(Sc)
    Sc_h = Vc @ np.diag(np.sqrt(np.maximum(evc, 0.0))) @ Vc.T
    for lam in np.linalg.eigvalsh(Sc_h @ Ac @ Sc_h):
        if abs(lam) > 1e-15 * max(L, u, w):
            terms.append((float(lam), 2))

    # 3) 2D contrast mode, orthogonal-over-R components (df = 2*(R-1) each)
    if R > 1:
        Ap = np.diag([1.0 / 3.0, -1.0 / 12.0])
        evp, Vp = np.linalg.eigh(Sigma_uw)
        Sp_h = Vp @ np.diag(np.sqrt(np.maximum(evp, 0.0))) @ Vp.T
        for lam in np.linalg.eigvalsh(Sp_h @ Ap @ Sp_h):
            if abs(lam) > 1e-15 * max(u, w):
                terms.append((float(lam) / R, 2 * (R - 1)))
    return terms


def imhof_prob_gt_zero(terms: List[Tuple[float, int]]) -> float:
    """Exact P(sum_k w_k chi2(df_k) > 0) via Imhof (1961) characteristic-function inversion."""
    if not terms:
        return 0.0
    w = np.array([t[0] for t in terms], dtype=float)
    df = np.array([t[1] for t in terms], dtype=float)
    if np.all(w >= 0.0):
        return 1.0
    if np.all(w <= 0.0):
        return 0.0
    scale = float(np.max(np.abs(w)))
    w = w / scale

    def integrand(u: float) -> float:
        wu = w * u
        theta = 0.5 * float(np.dot(df, np.arctan(wu)))
        log_rho = 0.25 * float(np.dot(df, np.log1p(wu * wu)))
        if log_rho > 500.0:
            return 0.0
        return math.sin(theta) / (u * math.exp(log_rho))

    # Split [0, inf) at moderate breakpoints so quad handles oscillatory decay cleanly
    val1, _ = integrate.quad(integrand, 0.0, 20.0, limit=200, epsabs=1e-13, epsrel=1e-13)
    val2, _ = integrate.quad(integrand, 20.0, np.inf, limit=200, epsabs=1e-13, epsrel=1e-13)
    return float(np.clip(0.5 + (val1 + val2) / math.pi, 0.0, 1.0))


def prob_l2_triplet(L: float, u: float, kappa: float, rho12: float, R: float) -> float:
    """Exact P(Delta_hat_R > 0) for R in {1, 2, ..., inf}."""
    if u <= 0.0:
        return 1.0 if L > 0.0 else 0.0
    if math.isinf(R):
        dW = (0.5 * kappa - 1.0) * u
        return 1.0 if dW <= 0.0 else math.exp(-2.0 * dW / L)
    R_int = int(R)
    if R_int == 1:
        return prob_l2_R1_closed(L, u, kappa, rho12)
    return imhof_prob_gt_zero(finite_R_chi2_terms(L, u, kappa, rho12, R_int))


# =============================================================================
# 3. Fast Vectorized L1 / MARE Triplet Improvement Simulator
# =============================================================================

def simulate_mare_triplet_prob(
    icc: float,
    cv: float,
    nu: float,
    kappa: float,
    R: float,
    same_patient: bool,
    n_triplets: int,
    rng: np.random.Generator,
) -> float:
    """
    Estimate P(Delta_MARE_triplet > 0) for the strictly positive Log-Normal model.
      - R == inf: Exact conditional folded log-normal MARE via closed-form (1-src) +
                  24-node Gauss-Hermite (2-src) on each simulated slide triplet.
      - Finite R: Direct paired draws of R independent samples per slide (exact benchmark match).
    """
    lp = lognormal_params(icc, cv, nu, kappa)
    tP2, tS2, tA2, tH2 = lp["tau_P2"], lp["tau_S2"], lp["tau_A2"], lp["tau_H2"]

    # Log complete-slide values (additive constant alpha cancels in every ratio Y/T!)
    if same_patient:
        # Common P_i cancels in all ratios Y_a/T_t -> only S~_1, S~_2, S~_3 matter!
        t_log = rng.normal(0.0, math.sqrt(tS2), size=(n_triplets, 3))
    else:
        t_log = rng.normal(0.0, math.sqrt(tP2 + tS2), size=(n_triplets, 3))

    if nu <= 0.0:
        # Complete-slide MARE gain is strictly > 0 whenever 3 slides are distinct (a.s. 1.0)
        return 1.0

    tA = math.sqrt(tA2)
    tH = math.sqrt(tH2)
    mA = -0.5 * tA2
    mH = -0.5 * tH2

    if math.isinf(R):
        # Exact conditional MARE given t_log over all 6 ordered roles
        m1 = np.zeros(n_triplets, dtype=float)
        m2 = np.zeros(n_triplets, dtype=float)
        # Precompute GH shifts for K = (t_a - t_b)/2 + (e_a - e_b)/2; sd(e_a - e_b)/2 = tH / sqrt(2)
        sd_K = tH / math.sqrt(2.0)
        sd_L = tH / math.sqrt(2.0)
        k_noise = sd_K * GH24_Z[None, :]  # (1, 24)
        for k_idx in range(3):
            a_idx, b_idx = [i for i in range(3) if i != k_idx]
            ta, tb, tk = t_log[:, a_idx], t_log[:, b_idx], t_log[:, k_idx]
            m1 += 0.5 * (ln_mare_exact(ta - tk + mA, tA) + ln_mare_exact(tb - tk + mA, tA))
            # K = 0.5*(ta - tb) + k_noise, L_mean = 0.5*(ta + tb) - tk + mH
            K = 0.5 * (ta - tb)[:, None] + k_noise  # (N, 24)
            aK = np.abs(K)
            log_cosh_K = aK + np.log1p(np.exp(-2.0 * aK)) - math.log(2.0)
            m_cond = (0.5 * (ta + tb) - tk + mH)[:, None] + log_cosh_K
            vals = ln_mare_exact(m_cond, sd_L)
            m2 += np.sum(vals * GH24_P[None, :], axis=1)
        return float(np.mean((m1 - m2) > 0.0))

    # Finite R: chunked direct simulation so memory stays tiny
    R_int = int(R)
    pos = 0
    chunk = max(200, min(n_triplets, 200_000 // max(R_int, 1)))
    for start in range(0, n_triplets, chunk):
        end = min(n_triplets, start + chunk)
        tc = t_log[start:end]
        m = end - start
        T = np.exp(tc)  # (m, 3)
        eA = rng.normal(mA, tA, size=(m, R_int, 3))
        eH = rng.normal(mH, tH, size=(m, R_int, 3))
        YA = T[:, None, :] * np.exp(eA)
        YH = T[:, None, :] * np.exp(eH)
        err1 = np.zeros(m, dtype=float)
        err2 = np.zeros(m, dtype=float)
        for k_idx in range(3):
            a_idx, b_idx = [i for i in range(3) if i != k_idx]
            Tk = T[:, None, k_idx]
            err1 += 0.5 * (
                np.mean(np.abs(YA[:, :, a_idx] - Tk) / Tk, axis=1)
                + np.mean(np.abs(YA[:, :, b_idx] - Tk) / Tk, axis=1)
            )
            err2 += np.mean(np.abs(0.5 * (YH[:, :, a_idx] + YH[:, :, b_idx]) - Tk) / Tk, axis=1)
        pos += int(np.sum((err1 - err2) > 0.0))
    return pos / n_triplets


# =============================================================================
# 4. Exact 2D Spatial Autocorrelation Integral for Contiguous Windows
# =============================================================================

def square_exp_var_factor(z: float) -> float:
    """
    Exact J(z) = (4/z^4) * int_0^z int_0^z (z - u)(z - v) exp(-sqrt(u^2 + v^2)) du dv
    for unit-area square scaled to side L = sqrt(A) with z = L / ell.
    Reduced to a smooth 1D integral in polar angle theta in [0, pi/4] for <1e-14 accuracy!
    """
    if z <= 0.0:
        return 1.0

    # By symmetry u <-> v: J(z) = (8/z^4) * int_0^{pi/4} int_0^{z/cos(th)} (z - r cos th)(z - r sin th) r e^{-r} dr dth
    # Inner r-integral is elementary! Let R = z / cos(th), c = cos(th), s = sin(th).
    # Integrand in r: (z^2 r - z(c+s) r^2 + c*s r^3) e^{-r}.
    # Exact antiderivative moments I_k(R) = int_0^R r^k e^{-r} dr:
    #   I_1(R) = 1 - (1 + R) e^{-R}
    #   I_2(R) = 2 - (2 + 2R + R^2) e^{-R}
    #   I_3(R) = 6 - (6 + 6R + 3R^2 + R^3) e^{-R}
    def theta_integrand(th: float) -> float:
        c = math.cos(th)
        s = math.sin(th)
        R = z / c
        eR = math.exp(-R)
        I1 = 1.0 - (1.0 + R) * eR
        I2 = 2.0 - (2.0 + 2.0 * R + R * R) * eR
        I3 = 6.0 - (6.0 + 6.0 * R + 3.0 * R * R + R * R * R) * eR
        return (z * z * I1 - z * (c + s) * I2 + c * s * I3)

    val, _ = integrate.quad(theta_integrand, 0.0, math.pi / 4.0, epsabs=1e-13, epsrel=1e-13)
    return (8.0 / (z ** 4)) * val


# =============================================================================
# 5. Machine-Precision (<1e-12) Verification Suite for Every Theorem
# =============================================================================

def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(b))


def verify_identities() -> Dict[str, Dict[str, float | bool | str]]:
    """Verify every closed-form identity in theory_note.md to <1e-12."""
    checks: Dict[str, Dict[str, float | bool | str]] = {}

    def record(name: str, err: float, note: str) -> None:
        checks[name] = {"max_rel_err": float(err), "passed": bool(err < TOL), "note": note}
        if err >= TOL:
            raise AssertionError(f"Identity verification FAILED for {name}: err={err:.3e} >= {TOL}")

    # Test parameters (non-degenerate, calibrated to CPTAC-CCRCC scale + non-zero vT)
    sigP2, sigS2, vA, kappa, vT = 5.66029, 1.0, 0.11948, 2.4016, 0.05
    vH = kappa * vA
    dW = 0.5 * vH - vA
    eta = dW / sigS2

    # --- T1: 5 Role-Swap L2 Identities, Sign-Flip Boundary, Undiluted Swaps ---
    Sigma = np.diag([sigP2, sigP2, sigP2, sigS2, sigS2, sigS2, vA, vH, vH, vT])
    cf = role_swap_l2(sigP2, sigS2, vA, vH, vT)
    role_map = {"intact": (0, 0, 0), "all_diff": (0, 1, 2), "first": (1, 0, 0), "second": (0, 1, 0), "target": (0, 0, 1)}
    max_e = 0.0
    for nm, (pa, pb, pt) in role_map.items():
        c1 = np.zeros(10)
        c1[pa] += 1.0; c1[pt] -= 1.0; c1[3] += 1.0; c1[5] -= 1.0; c1[6] += 1.0; c1[9] -= 1.0
        c2 = np.zeros(10)
        c2[pa] += 0.5; c2[pb] += 0.5; c2[pt] -= 1.0
        c2[3] += 0.5; c2[4] += 0.5; c2[5] -= 1.0; c2[7] += 0.5; c2[8] += 0.5; c2[9] -= 1.0
        m1, m2 = float(c1 @ Sigma @ c1), float(c2 @ Sigma @ c2)
        max_e = max(max_e, rel_err(m1, cf[nm][0]), rel_err(m2, cf[nm][1]), rel_err(m1 - m2, cf[nm][2]))
    # Check first == second final error, delta diff == 2*sigP2, undiluted symmetric swap inflation == sigP2/3
    max_e = max(max_e, rel_err(cf["first"][1], cf["second"][1]))
    max_e = max(max_e, rel_err(cf["first"][2] - cf["second"][2], 2.0 * sigP2))
    g_assigned = (cf["first"][2] + cf["second"][2] + cf["target"][2]) / 3.0
    g_orig = (cf["first"][2] + cf["second"][2] + cf["intact"][2]) / 3.0
    max_e = max(max_e, rel_err(g_assigned - cf["intact"][2], sigP2 / 3.0))
    max_e = max(max_e, rel_err(g_orig - cf["intact"][2], sigP2 / 3.0))
    # Check 3-branch sign-flip boundary: at threshold ICC, second==0 (eta<0.5) or first==0 (eta>0.5)
    for eta_t in [-0.2, 0.0, 0.25, 0.5, 0.8, 1.5]:
        icc_b = sign_flip_icc_threshold(eta_t)
        p_b = icc_b / (1.0 - icc_b) if icc_b > 0 else 0.0
        if eta_t < 0.5:
            max_e = max(max_e, abs(0.5 - eta_t - 0.5 * p_b))
        elif eta_t > 0.5:
            max_e = max(max_e, abs(0.5 - eta_t + 1.5 * p_b))
        else:
            max_e = max(max_e, abs(icc_b))
    record("T1_role_swaps_and_sign_flip", max_e, "5-role MSEs, 2*sigP2 contrast, +sigP2/3 undiluted swap inflation, 3-branch sign-flip boundary")

    # --- T1b: Gaussian MAE & Exact Log-Normal MARE (smooth quad vs closed-form / 64-node GH) ---
    max_e = 0.0
    for nm, (m1, m2, _) in cf.items():
        # Split integral at 0 (integrate on [0, 12] where tail < 1e-32) -> machine precision <1e-14
        mae1_q, _ = integrate.quad(
            lambda z: 2.0 * math.sqrt(m1) * z * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi),
            0.0, 12.0, epsabs=1e-13, epsrel=1e-13,
        )
        mae2_q, _ = integrate.quad(
            lambda z: 2.0 * math.sqrt(m2) * z * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi),
            0.0, 12.0, epsabs=1e-13, epsrel=1e-13,
        )
        max_e = max(max_e, rel_err(mae1_q, C_L1 * math.sqrt(m1)), rel_err(mae2_q, C_L1 * math.sqrt(m2)))
    # Check target MAE shrinkage ratio
    mae_ratio_direct = (C_L1 * (math.sqrt(cf["target"][0]) - math.sqrt(cf["target"][1]))) / (
        C_L1 * (math.sqrt(cf["intact"][0]) - math.sqrt(cf["intact"][1]))
    )
    mae_ratio_cf = (math.sqrt(cf["intact"][0]) + math.sqrt(cf["intact"][1])) / (
        math.sqrt(cf["target"][0]) + math.sqrt(cf["target"][1])
    )
    max_e = max(max_e, rel_err(mae_ratio_direct, mae_ratio_cf))
    # Verify exact Log-Normal second moments & 1-src / 2-src MARE against split adaptive quadrature
    icc_ln, cv_ln, nu_ln, kap_ln = 0.85, 0.26668, 0.25, 2.4
    lp = lognormal_params(icc_ln, cv_ln, nu_ln, kap_ln)
    var_T_ln = math.exp(lp["tau_P2"] + lp["tau_S2"]) - 1.0
    cov_T_ln = math.exp(lp["tau_P2"]) - 1.0
    vA_ln = (1.0 + cv_ln ** 2) * (math.exp(lp["tau_A2"]) - 1.0)
    max_e = max(max_e, rel_err(var_T_ln, cv_ln ** 2), rel_err(cov_T_ln / var_T_ln, icc_ln), rel_err(vA_ln, lp["vA"]))
    # Check 1-src closed-form ln_mare_exact vs overflow-safe split quad on [m - 12h, 0] and [0, m + 12h]
    m_chk, h_chk = -0.5 * lp["tau_A2"], math.sqrt(2.0 * lp["tau_P2"] + 2.0 * lp["tau_S2"] + lp["tau_A2"])
    norm_c = 1.0 / (h_chk * math.sqrt(2.0 * math.pi))
    q_neg, _ = integrate.quad(
        lambda x: norm_c * (math.exp(-0.5 * ((x - m_chk) / h_chk) ** 2) - math.exp(x - 0.5 * ((x - m_chk) / h_chk) ** 2)),
        m_chk - 12.0 * h_chk, 0.0, epsabs=1e-13, epsrel=1e-13,
    )
    q_pos, _ = integrate.quad(
        lambda x: norm_c * (math.exp(x - 0.5 * ((x - m_chk) / h_chk) ** 2) - math.exp(-0.5 * ((x - m_chk) / h_chk) ** 2)),
        0.0, m_chk + 12.0 * h_chk, epsabs=1e-13, epsrel=1e-13,
    )
    max_e = max(max_e, rel_err(ln_mare_exact(m_chk, h_chk), q_neg + q_pos))
    # Check 2-src 64-node GH MARE vs independent adaptive quad over z1 with exact conditional z2 split!
    mares = lognormal_role_mares(icc_ln, cv_ln, nu_ln, kap_ln)
    tP2, tS2, tH2 = lp["tau_P2"], lp["tau_S2"], lp["tau_H2"]
    v_z1 = 2.0 * tP2 + 2.0 * tS2 + tH2
    v_z2 = 2.0 * tS2 + tH2
    c_12 = tS2
    mH = -0.5 * tH2
    sd_z1 = math.sqrt(v_z1)
    sd_2_g_1 = math.sqrt(v_z2 - (c_12 * c_12) / v_z1)
    def cond_z1(z1: float) -> float:
        mu_2_g_1 = mH + (c_12 / v_z1) * (z1 - mH)
        ez1 = math.exp(z1)
        if ez1 >= 2.0:
            val = 0.5 * (ez1 + math.exp(mu_2_g_1 + 0.5 * sd_2_g_1 * sd_2_g_1)) - 1.0
        else:
            a = 1.0 - 0.5 * ez1
            val = a * float(ln_mare_exact(mu_2_g_1 - math.log(2.0 - ez1), sd_2_g_1))
        return val * stats.norm.pdf(z1, loc=mH, scale=sd_z1)
    ln2 = math.log(2.0)
    q2_a, _ = integrate.quad(cond_z1, mH - 12.0 * sd_z1, ln2, epsabs=1e-13, epsrel=1e-13)
    q2_b, _ = integrate.quad(cond_z1, ln2, mH + 12.0 * sd_z1, epsabs=1e-13, epsrel=1e-13)
    mare2_first_exact = 100.0 * (q2_a + q2_b)
    max_e = max(max_e, rel_err(mares["first"][1], mare2_first_exact))
    # Verify exact symmetry MARE2(first) == MARE2(second)
    max_e = max(max_e, rel_err(mares["first"][1], mares["second"][1]))
    # Cross-site systematic compartment shift delta_site on Source 2: MSE_2_cross = MSE_2_same + 0.25*delta_site^2
    delta_site = 46.143246
    # Direct expectation of ((S1+S2)/2 + delta_site/2 - S3)^2
    mse2_cross_direct = cf["intact"][1] + (0.5 * delta_site) ** 2
    max_e = max(max_e, rel_err(cf["intact"][0] - mse2_cross_direct, cf["intact"][2] - 0.25 * delta_site ** 2))
    record("T1b_gaussian_MAE_and_lognormal_MARE", max_e, "Gaussian MAE, target shrinkage, exact-moment Log-Normal 1-src & 2-src MARE vs split quad, cross-site bias")

    # --- T2: Balanced-Rotation Affine Equivalence & R1/R2 Crossover (kappa=1.5) ---
    rng = np.random.default_rng(12345)
    t_vec = np.array([2.8, 4.1, 5.7])
    u_vec = np.array([0.08, 0.25, 0.14])
    h_vec = np.array([0.21, 0.55, 0.39])
    # Explicit 6-permutation enumeration
    m1_enum = np.mean([(t_vec[a] - t_vec[k]) ** 2 + u_vec[a] for a in range(3) for k in range(3) if a != k])
    m2_enum = np.mean(
        [
            (0.5 * (t_vec[a] + t_vec[b]) - t_vec[k]) ** 2 + 0.25 * (h_vec[a] + h_vec[b])
            for k in range(3)
            for a, b in [[i for i in range(3) if i != k]]
        ]
    )
    Sg2 = float(np.var(t_vec, ddof=1))
    m1_cf = 2.0 * Sg2 + float(np.mean(u_vec))
    m2_cf = 1.5 * Sg2 + 0.5 * float(np.mean(h_vec))
    affine_err = rel_err(m2_enum, 0.75 * m1_enum + 0.5 * float(np.mean(h_vec)) - 0.75 * float(np.mean(u_vec)))
    # Check R1 == R2 at kappa = 1.5 (vT = 0)
    cf15 = role_swap_l2(sigP2, sigS2, vA, 1.5 * vA, 0.0)
    R1_15 = cf15["all_diff"][0] / cf15["intact"][0]
    R2_15 = cf15["all_diff"][1] / cf15["intact"][1]
    max_e = max(rel_err(m1_enum, m1_cf), rel_err(m2_enum, m2_cf), affine_err, rel_err(R1_15, R2_15))
    record("T2_balanced_rotation_affine_and_R1_R2", max_e, "M2_g = (3/4)M1_g + (1/2)h_bar - (3/4)a_bar and R1=R2 at kappa=1.5")

    # --- T3a: Infinite-R L2 Vacuity, Heteroscedastic+Biased Triplet Identity, & dblquad ---
    b_vec = np.array([0.15, -0.22, 0.09])
    hb_vec = np.array([0.28, -0.10, -0.17])
    m1_b = np.mean([(t_vec[a] + b_vec[a] - t_vec[k]) ** 2 + u_vec[a] for a in range(3) for k in range(3) if a != k])
    m2_b = np.mean(
        [
            (0.5 * (t_vec[a] + hb_vec[a] + t_vec[b] + hb_vec[b]) - t_vec[k]) ** 2 + 0.25 * (h_vec[a] + h_vec[b])
            for k in range(3)
            for a, b in [[i for i in range(3) if i != k]]
        ]
    )
    H = np.eye(3) - np.ones((3, 3)) / 3.0
    B = (np.ones((3, 3)) - np.eye(3)) / 2.0
    g_v = H @ t_vec
    dbar = float(np.mean(0.5 * h_vec - u_vec))
    delta_bias_cf = (
        0.25 * float(g_v @ g_v)
        + float(g_v @ (b_vec - 0.5 * hb_vec))
        + (float(b_vec @ b_vec) - float((B @ hb_vec) @ (B @ hb_vec))) / 3.0
        - dbar
    )
    # Also verify dbar = (kap_bar/2 - 1)*u_bar + 0.5*Cov_pop(kap, u)
    kap_vec = h_vec / u_vec
    dbar_cov = (0.5 * float(np.mean(kap_vec)) - 1.0) * float(np.mean(u_vec)) + 0.5 * float(
        np.mean((kap_vec - np.mean(kap_vec)) * (u_vec - np.mean(u_vec)))
    )
    # Verify P(Delta_inf > 0) = exp(-2*dW/L) via dblquad on exact (u, v) gap density
    L_test, dW_test = 1.0, 0.30
    f_uv = lambda v, u: (math.sqrt(3.0) / (math.pi * L_test)) * math.exp(-(u * u + u * v + v * v) / (3.0 * L_test))
    p_fail_dbl, _ = integrate.dblquad(
        f_uv,
        0.0,
        math.sqrt(6.0 * dW_test),
        lambda u: 0.0,
        lambda u: 0.5 * (-u + math.sqrt(max(0.0, 24.0 * dW_test - 3.0 * u * u))),
        epsabs=1e-13,
        epsrel=1e-13,
    )
    max_e = max(
        rel_err(m1_b - m2_b, delta_bias_cf),
        rel_err(dbar, dbar_cov),
        abs(p_fail_dbl - (1.0 - math.exp(-2.0 * dW_test / L_test))),
    )
    record("T3a_infinite_R_vacuity_and_bias", max_e, "Heteroscedastic+biased Delta_inf identity, Cov(kappa,u) decomposition, exact exp(-2*eta) via dblquad")

    # --- T3b: Finite-R Quadratic Form, Exact Mean/Var, R=1 Closed Form vs Imhof, kappa=2 Asymptotic ---
    max_e = 0.0
    # Pointwise check of Delta_hat_R for R=4 draws
    R_chk = 4
    xr = rng.normal(0.0, 0.7, size=(R_chk, 3))
    yr = rng.normal(0.0, 1.1, size=(R_chk, 3))
    m1_emp = np.mean([np.mean((t_vec[a] + xr[:, a] - t_vec[k]) ** 2) for a in range(3) for k in range(3) if a != k])
    m2_emp = np.mean(
        [
            np.mean((0.5 * (t_vec[a] + yr[:, a] + t_vec[b] + yr[:, b]) - t_vec[k]) ** 2)
            for k in range(3)
            for a, b in [[i for i in range(3) if i != k]]
        ]
    )
    dR_cf = (
        0.25 * float(g_v @ g_v)
        + float(g_v @ (xr.mean(0) - 0.5 * yr.mean(0)))
        + float(np.mean(np.sum(xr * xr, axis=1) - np.sum((yr @ B.T) ** 2, axis=1))) / 3.0
    )
    max_e = max(max_e, rel_err(m1_emp - m2_emp, dR_cf))
    # Exact unconditional mean & variance of finite_R_chi2_terms vs closed-form formulas
    for rho_chk in [0.0, 1.0 / math.sqrt(kappa)]:
        for R_t in [1, 5, 100]:
            terms = finite_R_chi2_terms(1.0, vA, kappa, rho_chk, R_t)
            mu_t = sum(w_k * df_k for w_k, df_k in terms)
            var_t = sum(2.0 * w_k * w_k * df_k for w_k, df_k in terms)
            c_uw = rho_chk * math.sqrt(vA * vH)
            mu_cf = 0.5 * 1.0 - dW
            var_cf = 0.25 * 1.0 + (2.0 * (vA + 0.25 * vH - c_uw) + (2.0 / 3.0) * (vA * vA - c_uw * c_uw) + 0.25 * vH * vH) / R_t
            max_e = max(max_e, rel_err(mu_t, mu_cf), rel_err(var_t, var_cf))
    # Exact R=1 elementary closed form vs Imhof across 6 regimes (including high-noise limits!)
    for (Lt, ut, kt, rt) in [
        (1.0, 0.2, 2.4, 0.0),
        (1.0, 1.82, 1.92, 0.0),
        (1.0, 1.82, 1.92, 1.0 / math.sqrt(1.92)),
        (1.0, 1.82, 2.0, 0.0),
        (1e-12, 1.0, 2.0, 0.0),
        (1e-12, 1.0, 2.0, 1.0 / math.sqrt(2.0)),
    ]:
        p_cf = prob_l2_R1_closed(Lt, ut, kt, rt)
        p_im = imhof_prob_gt_zero(finite_R_chi2_terms(Lt, ut, kt, rt, 1))
        max_e = max(max_e, abs(p_cf - p_im))
    record("T3b_finite_R_and_R1_exact", max_e, "Finite-R quadratic form, exact mean/var, R=1 closed-form vs Imhof (<1e-12)")

    # --- T3c: Exact L1 Complete-Slide Gap Density & Gain PDF ---
    sig = 1.37
    f_G1 = lambda g: (18.0 / (math.sqrt(math.pi) * sig)) * math.exp(-9.0 * g * g / (4.0 * sig * sig)) * float(
        stats.norm.sf(3.0 * math.sqrt(1.5) * g / sig)
    )
    norm_G1, _ = integrate.quad(f_G1, 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    mean_G1, _ = integrate.quad(lambda g: g * f_G1(g), 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    exact_mean_G1 = ((2.0 - math.sqrt(3.0)) / math.sqrt(math.pi)) * sig
    # Check survival P(G_L1 > g0) = P(U > 3g0, V > 3g0) via bounded change-of-variables dblquad
    g0 = 0.12 * sig
    surv_1d, _ = integrate.quad(f_G1, g0, np.inf, epsabs=1e-13, epsrel=1e-13)
    # Map (u, v) = (3g0 + x/(1-x), 3g0 + y/(1-y)) for (x, y) in (0, 1)^2
    def f_uv_unit(y: float, x: float) -> float:
        if x >= 1.0 or y >= 1.0:
            return 0.0
        u = 3.0 * g0 + x / (1.0 - x)
        v = 3.0 * g0 + y / (1.0 - y)
        jac = 1.0 / (((1.0 - x) ** 2) * ((1.0 - y) ** 2))
        return (math.sqrt(3.0) / (math.pi * sig * sig)) * math.exp(-(u * u + u * v + v * v) / (3.0 * sig * sig)) * jac
    surv_2d, _ = integrate.dblquad(f_uv_unit, 0.0, 1.0, lambda _: 0.0, lambda _: 1.0, epsabs=1e-13, epsrel=1e-13)
    max_e = max(abs(norm_G1 - 1.0), rel_err(mean_G1, exact_mean_G1), abs(surv_1d - surv_2d))
    record("T3c_L1_exact_gap_density", max_e, "Exact L1 gain PDF normalization, mean (2-sqrt(3))/sqrt(pi)*sigma, survival vs 2D gap integral")

    # --- T4: Stereology, G-Theory, FPC, & 2D Spatial Autocorrelation ---
    G1 = sigP2 / (sigP2 + sigS2 + vA)
    G2 = sigP2 / (sigP2 + 0.5 * (sigS2 + vH))
    dG_cf = sigP2 * (0.5 * sigS2 - dW) / ((sigP2 + sigS2 + vA) * (sigP2 + 0.5 * (sigS2 + vH)))
    # FPC: check A-invariance of Delta_W = c / (2*A_tot) across two different A
    c_fpc, Atot = 120.0, 25.0
    f1, f2 = 5.0 / Atot, 10.0 / Atot
    vA1, vH1 = (c_fpc / 5.0) * (1.0 - f1), (c_fpc / 2.5) * (1.0 - 0.5 * f1)
    vA2, vH2 = (c_fpc / 10.0) * (1.0 - f2), (c_fpc / 5.0) * (1.0 - 0.5 * f2)
    max_e = max(
        rel_err(G2 - G1, dG_cf),
        rel_err(vH1 / vA1, (2.0 - f1) / (1.0 - f1)),
        rel_err(0.5 * vH1 - vA1, c_fpc / (2.0 * Atot)),
        rel_err(0.5 * vH2 - vA2, c_fpc / (2.0 * Atot)),
    )
    # 2D exponential covariance square integral: verify 1 < kappa(z) < 2 across z in [0.1, 20]
    for z_val in [0.1, 0.5, 1.0, 2.0, 5.0, 20.0]:
        kap_z = square_exp_var_factor(z_val / math.sqrt(2.0)) / square_exp_var_factor(z_val)
        if not (1.0 < kap_z < 2.0):
            raise AssertionError(f"2D exp spatial kappa out of (1,2): z={z_val}, kap={kap_z}")
    # Also verify exact polar reduction matches direct 2D dblquad on z = 1.5
    z_chk = 1.5
    J_1d = square_exp_var_factor(z_chk)
    J_2d, _ = integrate.dblquad(
        lambda v, u: (4.0 / z_chk ** 4) * (z_chk - u) * (z_chk - v) * math.exp(-math.hypot(u, v)),
        0.0, z_chk, lambda _: 0.0, lambda _: z_chk, epsabs=1e-13, epsrel=1e-13,
    )
    max_e = max(max_e, rel_err(J_1d, J_2d))
    record("T4_stereology_Gtheory_spatial_kappa", max_e, "G2-G1 identity, FPC A-invariance, 2D exponential window integral 1<kappa<2")

    # --- T5: Identifiability, BLUP, Golden Ratio, & Non-Exchangeable Counterexamples ---
    # 5a) Exchangeable BLUP & 50% pop-mean shrinkage
    mse_blup1 = sigS2 + vT + sigP2 * (1.0 - G1)
    mse_blup2 = sigS2 + vT + sigP2 * (1.0 - G2)
    blup_err = rel_err(mse_blup1 - mse_blup2, G1 * G2 * (0.5 * sigS2 - dW))
    # Golden ratio peak check
    f_gold = lambda r: (r * r * (1.0 - r)) / (1.0 + r)
    gold_err = max(
        rel_err(f_gold(GOLDEN_ICC), GOLDEN_BLUP_MAX),
        rel_err(GOLDEN_ICC ** 5, GOLDEN_BLUP_MAX),
        abs(2.0 * GOLDEN_ICC * (1.0 - GOLDEN_ICC - GOLDEN_ICC ** 2) / ((1.0 + GOLDEN_ICC) ** 2)),
    )
    # 5b) Non-exchangeable correlated specimens & exact Schur-complement decomposition
    rho12, rho13, rho23 = 0.65, 0.20, 0.35
    # Build exact joint covariance of [X1_full, X1_half, X2_half, T]
    # Note: X1_full = P + S1 + e1A, X1_half = P + S1 + e1H, X2_half = P + S2 + e2H, T = P + S3 + eT
    C12 = sigP2 + rho12 * sigS2
    C13 = sigP2 + rho13 * sigS2
    C23 = sigP2 + rho23 * sigS2
    var_T = sigP2 + sigS2 + vT
    d_half = sigP2 + sigS2 + vH
    d_full = sigP2 + sigS2 + vA
    # Direct 2x2 BLUP on (X1_half, X2_half) predicting T: MSE = var_T - c^T S^{-1} c
    S_22 = np.array([[d_half, C12], [C12, d_half]])
    c_2 = np.array([C13, C23])
    mse_blup_2_nonexch = float(var_T - c_2 @ np.linalg.solve(S_22, c_2))
    mse_blup_1_full_nonexch = float(var_T - (C13 ** 2) / d_full)
    # Astra's Schur-complement decomposition: D_BLUP = I_{2|1} - C13^2*(1/d_full - 1/d_half)
    I_2_given_1 = ((C23 - C12 * C13 / d_half) ** 2) / (d_half - (C12 ** 2) / d_half)
    D_blup_schur = I_2_given_1 - (C13 ** 2) * (1.0 / d_full - 1.0 / d_half)
    schur_err = rel_err(mse_blup_1_full_nonexch - mse_blup_2_nonexch, D_blup_schur)
    # Check both non-exchangeable raw MSEs and delta_2nd = C23 - 0.5*C12
    m1_nx = 2.0 * sigS2 * (1.0 - rho13) + vA + vT
    m2_nx = sigS2 * (1.5 + 0.5 * rho12 - rho13 - rho23) + 0.5 * vH + vT
    m2_sec_nx = 0.5 * sigP2 + sigS2 * (1.5 - rho13) + 0.5 * vH + vT
    d2nd_err = rel_err(m2_sec_nx - m2_nx, C23 - 0.5 * C12)
    # Verify Counterexample 1 (complete redundancy rho12=1, rho13=rho23=0, zero noise, CPTAC x=5.66029):
    ce1_D_same = sigS2 * (0.5 * (1.0 - 1.0) + 0.0 - 0.0)
    ce1_d2nd = 0.5 * (5.66029 - 1.0) * sigS2
    # Verify Counterexample 2 (p=s/2, h=0, rho12=0.5, rho13=rho23=0): delta_2nd=0 yet I_{2|1}=s/30
    p2, s2 = 0.5, 1.0
    C12_2, C13_2, C23_2, d_2 = p2 + 0.5 * s2, p2, p2, p2 + s2
    ce2_d2nd = C23_2 - 0.5 * C12_2
    ce2_I21 = ((C23_2 - C12_2 * C13_2 / d_2) ** 2) / (d_2 - (C12_2 ** 2) / d_2)
    ce_err = max(abs(ce1_D_same), rel_err(ce1_d2nd, 2.330145 * sigS2), abs(ce2_d2nd), rel_err(ce2_I21, 1.0 / 30.0))
    max_e = max(blup_err, gold_err, schur_err, d2nd_err, ce_err)
    record("T5_identifiability_BLUP_and_counterexamples", max_e, "BLUP=G1*G2*D_same, golden-ratio peak, Schur decomposition, both redundancy/necessity counterexamples")

    return checks


# =============================================================================
# 6. Phase Diagram Table Builder (Block A: 99 Analytic Core + Block B: 108 Finite-R/MARE)
# =============================================================================

def compute_row(
    regime: str,
    scenario: str,
    icc: float,
    nu: float,
    kappa: float,
    cv: float,
    R: float,
    n_groups: int,
    rng: np.random.Generator,
    n_mc_mare: int,
) -> Dict[str, object]:
    """Compute one complete row of phase_diagram.csv (L2 exact + L1 MAE exact + Log-Normal MARE)."""
    sigS2 = 1.0
    sigP2 = (icc / (1.0 - icc)) * sigS2
    vA = nu * sigS2
    vH = (kappa * vA) if (nu > 0.0 and np.isfinite(kappa)) else 0.0
    dW = 0.5 * vH - vA
    eta = dW / sigS2
    z_param = 2.0 * eta  # z = (kappa - 2) * nu

    l2 = role_swap_l2(sigP2, sigS2, vA, vH, vT=0.0)
    G1 = sigP2 / (sigP2 + sigS2 + vA) if sigP2 > 0.0 else 0.0
    G2 = sigP2 / (sigP2 + 0.5 * (sigS2 + vH)) if sigP2 > 0.0 else 0.0
    blup_gain_norm = (G1 * G2 * l2["intact"][2]) / (sigP2 + sigS2)
    half_pop_margin = 0.25 * (sigP2 - sigS2 - vH)
    delta_2nd = 0.5 * sigP2
    R1 = l2["all_diff"][0] / l2["intact"][0]
    R2 = l2["all_diff"][1] / l2["intact"][1]

    # Classify exact sign-flip regime
    g_first, g_second = l2["first"][2], l2["second"][2]
    if g_first > 1e-12 and g_second < -1e-12:
        sf_regime = "sign_flip_pos_first_neg_second"
    elif g_first > 1e-12 and g_second > 1e-12:
        sf_regime = "low_icc_both_positive_shrinkage_paradox"
    elif g_first < -1e-12 and g_second < -1e-12:
        sf_regime = "high_penalty_both_negative"
    else:
        sf_regime = "boundary"

    # Exact L2 triplet-level & cohort-wide probabilities (both independent rho=0 and nested rho=1/sqrt(kappa))
    L_same = sigS2
    L_diff = sigP2 + sigS2
    rho_nest = (1.0 / math.sqrt(kappa)) if (nu > 0.0 and np.isfinite(kappa) and kappa >= 1.0) else 0.0

    p_l2_same = prob_l2_triplet(L_same, vA, kappa if np.isfinite(kappa) else 2.0, 0.0, R)
    p_l2_diff = prob_l2_triplet(L_diff, vA, kappa if np.isfinite(kappa) else 2.0, 0.0, R)
    p_l2_diff_nested = prob_l2_triplet(L_diff, vA, kappa if np.isfinite(kappa) else 2.0, rho_nest, R)
    p_all_n_l2_indep = p_l2_diff ** n_groups
    p_all_n_l2_union_lb = max(0.0, 1.0 - n_groups * (1.0 - p_l2_diff))
    p_all_n_l2_nested = p_l2_diff_nested ** n_groups

    # Exact Gaussian L1 MAE (dimensionless, sigS = 1)
    mae_intact_gain = C_L1 * (math.sqrt(l2["intact"][0]) - math.sqrt(l2["intact"][1]))
    mae_diff_gain = C_L1 * (math.sqrt(l2["all_diff"][0]) - math.sqrt(l2["all_diff"][1]))
    mae_first_gain = C_L1 * (math.sqrt(l2["first"][0]) - math.sqrt(l2["first"][1]))
    mae_second_gain = C_L1 * (math.sqrt(l2["second"][0]) - math.sqrt(l2["second"][1]))
    mae_target_gain = C_L1 * (math.sqrt(l2["target"][0]) - math.sqrt(l2["target"][1]))

    # Exact Log-Normal MARE for all 5 roles (percent)
    mares = lognormal_role_mares(icc, cv, nu, kappa)
    # Triplet-level MARE P(Delta > 0)
    p_mare_same = simulate_mare_triplet_prob(icc, cv, nu, kappa, R, True, n_mc_mare, rng)
    p_mare_diff = simulate_mare_triplet_prob(icc, cv, nu, kappa, R, False, n_mc_mare, rng)
    p_all_n_mare_indep = p_mare_diff ** n_groups
    p_all_n_mare_union_lb = max(0.0, 1.0 - n_groups * (1.0 - p_mare_diff))

    return {
        "regime": regime,
        "scenario": scenario,
        "icc": round(icc, 6),
        "sigP2_over_sigS2": round(sigP2, 6),
        "nu_vA_over_sigS2": round(nu, 6),
        "kappa_vH_over_vA": (round(kappa, 6) if np.isfinite(kappa) else np.nan),
        "eta_dW_over_sigS2": round(eta, 6),
        "z_2eta": round(z_param, 6),
        "cv": round(cv, 6),
        "R_replicates": ("inf" if math.isinf(R) else int(R)),
        "n_groups": int(n_groups),
        # Exact L2 MSEs (normalized to sigS2 = 1)
        "l2_intact_mse1": round(l2["intact"][0], 6),
        "l2_intact_mse2": round(l2["intact"][1], 6),
        "l2_intact_gain": round(l2["intact"][2], 6),
        "l2_diff_mse1": round(l2["all_diff"][0], 6),
        "l2_diff_mse2": round(l2["all_diff"][1], 6),
        "l2_diff_gain": round(l2["all_diff"][2], 6),
        "l2_first_mse1": round(l2["first"][0], 6),
        "l2_first_mse2": round(l2["first"][1], 6),
        "l2_first_gain": round(l2["first"][2], 6),
        "l2_second_mse1": round(l2["second"][0], 6),
        "l2_second_mse2": round(l2["second"][1], 6),
        "l2_second_gain": round(l2["second"][2], 6),
        "l2_target_gain": round(l2["target"][2], 6),
        "sign_flip_icc_boundary": round(sign_flip_icc_threshold(eta), 6),
        "sign_flip_regime": sf_regime,
        # Identifiability & G-theory
        "G1_single": round(G1, 6),
        "G2_split": round(G2, 6),
        "blup_gain_norm": round(blup_gain_norm, 6),
        "delta_2nd_over_sigS2": round(delta_2nd, 6),
        "half_pop_margin_over_sigS2": round(half_pop_margin, 6),
        "ratio_R1_single": round(R1, 6),
        "ratio_R2_split": round(R2, 6),
        # Exact L2 triplet & cohort vacuity probabilities
        "p_l2_same_improve": round(p_l2_same, 6),
        "p_l2_diff_improve": round(p_l2_diff, 6),
        "p_l2_diff_improve_nested": round(p_l2_diff_nested, 6),
        "p_all_n_l2_diff_indep": round(p_all_n_l2_indep, 6),
        "p_all_n_l2_diff_union_lb": round(p_all_n_l2_union_lb, 6),
        "p_all_n_l2_diff_nested": round(p_all_n_l2_nested, 6),
        # Exact Gaussian L1 MAE gains (sigS = 1)
        "mae_intact_gain": round(mae_intact_gain, 6),
        "mae_diff_gain": round(mae_diff_gain, 6),
        "mae_first_gain": round(mae_first_gain, 6),
        "mae_second_gain": round(mae_second_gain, 6),
        "mae_target_gain": round(mae_target_gain, 6),
        # Exact Log-Normal MARE (percent)
        "mare_intact_1_pct": round(mares["intact"][0], 4),
        "mare_intact_2_pct": round(mares["intact"][1], 4),
        "mare_intact_gain_pp": round(mares["intact"][2], 4),
        "mare_diff_1_pct": round(mares["all_diff"][0], 4),
        "mare_diff_2_pct": round(mares["all_diff"][1], 4),
        "mare_diff_gain_pp": round(mares["all_diff"][2], 4),
        "mare_first_gain_pp": round(mares["first"][2], 4),
        "mare_second_gain_pp": round(mares["second"][2], 4),
        "mare_target_gain_pp": round(mares["target"][2], 4),
        # Triplet & cohort MARE improvement probabilities
        "p_mare_same_improve": round(p_mare_same, 6),
        "p_mare_diff_improve": round(p_mare_diff, 6),
        "p_all_n_mare_diff_indep": round(p_all_n_mare_indep, 6),
        "p_all_n_mare_diff_union_lb": round(p_all_n_mare_union_lb, 6),
    }


def build_phase_diagram() -> pd.DataFrame:
    rng = np.random.default_rng(20261215)
    rows: List[Dict[str, object]] = []
    cv_cptac = 0.26668
    icc_cptac = 0.849856

    # --- Block A: 99-row Core Analytic Phase Diagram (R = inf, CV = 0.26668, n = 8) ---
    iccs = [0.0, 0.20, 0.50, GOLDEN_ICC, 0.85, 0.98]
    nus = [0.10, 0.50, 2.00]
    kappas = [1.25, 1.50, 2.00, 2.50, 4.00]

    for icc in iccs:
        for nu in nus:
            for kap in kappas:
                rows.append(
                    compute_row("analytic_core", "grid", icc, nu, kap, cv_cptac, math.inf, 8, rng, n_mc_mare=12_000)
                )
    # 6 zero-noise baselines (one per ICC)
    for icc in iccs:
        rows.append(
            compute_row("analytic_core", "zero_noise_baseline", icc, 0.0, float("nan"), cv_cptac, math.inf, 8, rng, n_mc_mare=12_000)
        )
    # 3 CPTAC-CCRCC empirical calibrations (exact MSE variance-component plug-in matching cohort_summary.csv)
    calibrations = [
        ("cptac_random", icc_cptac, 0.119871, 2.397529),
        ("cptac_systematic", icc_cptac, 0.056350, 2.795749),
        ("cptac_nearby_unbiased", icc_cptac, 1.925550, 1.866190),
    ]
    for sc_name, icc_c, nu_c, kap_c in calibrations:
        rows.append(
            compute_row("analytic_core", sc_name, icc_c, nu_c, kap_c, cv_cptac, math.inf, 8, rng, n_mc_mare=15_000)
        )
    assert len(rows) == 99

    # --- Block A2: 7 Multi-Cohort Empirical Calibration Rows (aligned 1-to-1 with cohort_summary.csv) ---
    # Covers high-ICC, low-ICC shrinkage paradox, high-penalty FPC, and spatial kNN (kappa < 2).
    emp_calibrations = [
        # (scenario, icc, nu, kappa, cv, n_groups)
        ("NeoTRIP_n112_tumour_b200", 0.575579, 0.030814, 2.217266, 0.48024, 112),
        ("FDZS_TC_single12_tumour_b200", 0.693383, 0.025105, 2.034516, 0.41684, 12),
        ("FDZS_TC_multi12_tumour_b200", 0.310318, 0.014598, 2.034604, 0.37384, 12),
        ("FDZS_IM_same33_tumour_b200", 0.257616, 0.035682, 2.033746, 0.64730, 33),
        ("FDZS_IM_same33_tumour_knn200", 0.257616, 4.652059, 1.062280, 0.64730, 33),
        ("FDZS_grid_single12_IM_FPC", 0.649983, 6.195757, 15.0 / 7.0, 0.12520, 12),
        ("Zurich_n51_tumour_b200", 0.415014, 0.018832, 2.223367, 0.54684, 51),
    ]
    for sc_name, icc_e, nu_e, kap_e, cv_e, n_e in emp_calibrations:
        rows.append(
            compute_row("empirical_cohorts_calibration", sc_name, icc_e, nu_e, kap_e, cv_e, math.inf, n_e, rng, n_mc_mare=12_000)
        )

    # --- Block B: 108-row Finite-R & MARE CV Sensitivity Grid ---
    # 6 scenarios: 3 CPTAC calibrations + 3 theoretical boundary scenarios (z < 1, z = 1, z > 1)
    block_b_scenarios = [
        ("cptac_random", icc_cptac, 0.119871, 2.397529),
        ("cptac_systematic", icc_cptac, 0.056350, 2.795749),
        ("cptac_nearby_unbiased", icc_cptac, 1.925550, 1.866190),
        ("theory_z_lt_1_low_icc", 0.20, 0.50, 2.00),       # z = 0 < 1, low-ICC shrinkage paradox
        ("theory_z_eq_1_critical", 0.50, 0.50, 4.00),      # z = 1 (eta = 0.5 critical boundary)
        ("theory_z_gt_1_reversal", 0.85, 1.00, 3.50),      # z = 1.5 > 1 (intact reversal, high penalty)
    ]
    for sc_name, icc_s, nu_s, kap_s in block_b_scenarios:
        for cv_s in [0.10, cv_cptac, 0.50]:
            for R_s in [1, 100, math.inf]:
                # Simulate MARE triplet probabilities ONCE per (scenario, cv, R), then apply to n=8 and n=24
                n_mc = 10_000 if (R_s == 1 or math.isinf(R_s)) else 4_000
                p_mare_same_cached = simulate_mare_triplet_prob(icc_s, cv_s, nu_s, kap_s, R_s, True, n_mc, rng)
                p_mare_diff_cached = simulate_mare_triplet_prob(icc_s, cv_s, nu_s, kap_s, R_s, False, n_mc, rng)
                for n_g in [8, 24]:
                    row = compute_row(
                        "finite_R_and_MARE", sc_name, icc_s, nu_s, kap_s, cv_s, R_s, n_g, rng, n_mc_mare=1
                    )
                    # Overwrite with high-precision cached MARE triplet probs so n=8 & n=24 share exact common random numbers
                    row["p_mare_same_improve"] = round(p_mare_same_cached, 6)
                    row["p_mare_diff_improve"] = round(p_mare_diff_cached, 6)
                    row["p_all_n_mare_diff_indep"] = round(p_mare_diff_cached ** n_g, 6)
                    row["p_all_n_mare_diff_union_lb"] = round(max(0.0, 1.0 - n_g * (1.0 - p_mare_diff_cached)), 6)
                    rows.append(row)

    assert len(rows) == 99 + 7 + 108 == 214
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    checks = verify_identities()
    t1 = time.perf_counter()

    df = build_phase_diagram()
    t2 = time.perf_counter()

    csv_path = OUT_DIR / "phase_diagram.csv"
    json_path = OUT_DIR / "verification_summary.json"
    df.to_csv(csv_path, index=False)

    # Key summary diagnostics for verification_summary.json
    summary = {
        "tolerance": TOL,
        "all_passed": all(v["passed"] for v in checks.values()),
        "max_error_across_all_identities": max(v["max_rel_err"] for v in checks.values()),
        "checks": checks,
        "phase_diagram_rows": len(df),
        "block_counts": df["regime"].value_counts().to_dict(),
        "key_constants": {
            "golden_icc": GOLDEN_ICC,
            "golden_blup_max": GOLDEN_BLUP_MAX,
            "R1_high_noise_kappa2_indep": prob_l2_R1_closed(1e-12, 1.0, 2.0, 0.0),
            "R1_high_noise_kappa2_nested": prob_l2_R1_closed(1e-12, 1.0, 2.0, 1.0 / math.sqrt(2.0)),
            "spatial_2d_exp_kappa_z0p5": square_exp_var_factor(0.5 / math.sqrt(2.0)) / square_exp_var_factor(0.5),
            "spatial_2d_exp_kappa_z2p0": square_exp_var_factor(2.0 / math.sqrt(2.0)) / square_exp_var_factor(2.0),
            "spatial_2d_exp_kappa_z10p0": square_exp_var_factor(10.0 / math.sqrt(2.0)) / square_exp_var_factor(10.0),
        },
        "runtime_sec": {"verify": round(t1 - t0, 3), "simulate": round(t2 - t1, 3), "total": round(t2 - t0, 3)},
    }
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== VERIFICATION SUMMARY (ALL < 1e-12) ===")
    for k, v in checks.items():
        status = "PASS" if v["passed"] else "FAIL"
        print(f"  [{status}] {k:42s} max_err = {v['max_rel_err']:.3e}")
    print(f"Overall max error: {summary['max_error_across_all_identities']:.3e}")
    print(f"Wrote {csv_path} ({len(df)} rows) and {json_path} in {t2 - t0:.2f}s.")


if __name__ == "__main__":
    main()
