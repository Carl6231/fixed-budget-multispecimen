#!/usr/bin/env python3
"""Coverage of the empirical vc_blup L2 contrasts on independent synthetic cohorts.

Run with python -B -W error theory/run_vc_blup_coverage_sim.py. Only the empirical
Python source is needed. Each batch axis holds independent cohorts. Training,
role averaging, donor pools and all deletions operate within each cohort.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import os
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter

sys.dont_write_bytecode = True
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.special import expit, roots_hermitenorm

HERE = Path(__file__).resolve().parent
SEED, M, B = 20261224, 500, 400
N, CAP, CELL_VAR = 1000, 200, 40.
LOGIT = -2.5, 1.0, 0.8
REGIMES = ("unbalanced_same_site", "cross_site_bivariate",
           "near_zero_boundary", "bounded_skewed_prop")
COUNTS = ((3, 4, 6, 8), (2,), (4,), (3, 4, 6))
NAMES = ("D_BLUP", "I_2_given_1", "price_wrong_s2_blup")
METHODS = ("jack_refit", "paired_t", "fixed_oof_boot_pct", "fixed_oof_boot_bca")
SAME, CROSS, ZERO, PROP = REGIMES
COUNTS = dict(zip(REGIMES, COUNTS))
P_CROSS = np.array([[.5, .35], [.35, .5]])
SHIFT = np.array([0., 1.])

# A private module instance keeps the benchmark's usual B=5000 and cache untouched.
spec = importlib.util.spec_from_file_location("benchmark", HERE.parent / "empirical/run_lopo_blup.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
ref.N_BOOT = B
ref.CONTRAST_SPECS = [s for s in ref.CONTRAST_SPECS if s[0] in NAMES]
assert {s[0] for s in ref.CONTRAST_SPECS} == set(NAMES)
ARMS = ref.ARM_NAMES


def sample_var(s2, b):
    return s2 / b * (1 - b / N)


def cell_moments(y, total=N):
    """Exact full/half sampling variances given the observed reference count."""
    p = y / float(total)

    def variance(b):
        return p * (1.0 - p) / float(b) * float(total - b) / float(total - 1)

    return p, variance(CAP), variance(CAP // 2)


def generate(regime, n, seeds):
    """Return sites x (reference, W_full, W_half) x cohorts x patients x specimens."""
    counts = np.resize(COUNTS[regime], n)
    m = max(counts)
    data = np.empty((2 if regime == CROSS else 1, 3, len(seeds), n, m))
    if regime != PROP:
        p = .05 if regime == ZERO else .5
        mu, P = (SHIFT, P_CROSS) if regime == CROSS else (np.zeros(1), np.array([[p]]))
        S = 1.0 - P.diagonal()
        root = np.linalg.cholesky(P)
    for t0, child in enumerate(seeds):
        rng = np.random.default_rng(child)
        if regime == PROP:
            a, sp, ss = LOGIT
            eta = a + rng.normal(0., sp, (n, 1))
            prob = expit(eta + rng.normal(0., ss, (n, m)))
            # Marginally binomial. Conditional on the reference count, the
            # exact role-averaged L2 loss uses hypergeometric sampling moments.
            sampled = rng.binomial(CAP, prob)
            y = sampled + rng.binomial(N - CAP, prob)
            data[0, :, t0] = cell_moments(y)
        else:
            patient = np.einsum("ij,jn->in", root, rng.standard_normal((len(mu), n)))
            for u in range(len(mu)):
                y = mu[u] + patient[u, :, None] + rng.normal(0., np.sqrt(S[u]), (n, m))
                # Gaussian cell residuals centered on each reference mean. The
                # benchmark multiplies L2 by 10000, so express inputs in hundredths.
                s2 = CELL_VAR * rng.chisquare(N - 1, (n, m)) / (N - 1)
                data[u, 0, t0] = y / 100.
                data[u, 1, t0] = sample_var(s2, CAP) / 10000.
                data[u, 2, t0] = sample_var(s2, CAP // 2) / 10000.
    return counts, data


def ordered_mean(x):
    """Preserve the benchmark's sequential summation over ordered triples."""
    return np.add.accumulate(x, axis=1)[:, -1] / x.shape[1]


def matrix(cols, noise):
    a = np.stack(cols, axis=-1)
    outer = a[..., :, None] * a[..., None, :]
    for j, variance in enumerate(noise, 1):
        outer[..., j, j] += variance
    np.add.accumulate(outer, axis=1, out=outer)
    return outer[:, -1] / outer.shape[1]


def patient_cache(data, counts):
    """Batched build_imc_patient_cache for unbiased sampling at constant budget."""
    cache = []
    cross = len(data) == 2
    for u, (Y, F, H) in enumerate(data):
        V, _, HV = data[1-u if cross else u]
        patients, triples = [], []
        for i, m in enumerate(counts):
            y, yv = Y[:, i, :m], V[:, i, :m]
            a, b, t = np.array([(a, b, t) for a, t in permutations(range(m), 2)
                                for b in range(m) if cross or b not in (a, t)]).T
            x, x2, z = y[:, a], yv[:, b], y[:, t]
            vf, vh, v2 = F[:, i, a], H[:, i, a], HV[:, i, b]
            one = np.ones_like(x)
            m2 = (matrix((one, x, x2, z), (vh, v2)) if cross else
                  matrix((one, 0.5 * (x + x2), z), (0.25 * (vh + v2),)))
            patients.append(dict(
                bar_y=y.mean(1), s2_y=y.var(1, ddof=1),
                W_1f=ordered_mean(vf), W_1h=ordered_mean(vh), W_2h=ordered_mean(v2),
                M_1f=matrix((one, x, z), (vf,)), M_1h=matrix((one, x, z), (vh,)),
                M_2=m2, z_m1=ordered_mean(z), z_m2=ordered_mean(z*z),
                dm1=yv.mean(1), dm2v=(yv*yv + HV[:, i, :m]).mean(1)))
            triples.append((x, vh, z))
        c = {key: np.stack([p[key] for p in patients], axis=1) for key in patients[0]}
        c.update(m_cnt=counts, triples=triples)
        cache.append(c)
    return cache


def fit(cache, u, train):
    """fit_imc_fold_dir(..., 'vc_blup') over all cohorts and held-out patients."""
    U, V = cache[u], cache[1-u] if len(cache) == 2 else cache[u]

    def take(site, field):
        return np.ascontiguousarray(site[field][:, train])

    def components(site):
        y, s = take(site, "bar_y"), take(site, "s2_y")
        raw = y.var(-1, ddof=1) - (s / site["m_cnt"][train]).mean(-1)
        return y, y.mean(-1), s.mean(-1), raw

    def ratio(a, d):
        return np.divide(a, d, out=np.zeros_like(a), where=d > 1e-15)

    y, mu, s, raw = components(U)
    wf, wh = take(U, "W_1f").mean(-1), take(U, "W_1h").mean(-1)
    if len(cache) == 1:
        clipped = raw <= 0.
        p = np.maximum(0., raw)
        w2 = ratio(p, p + 0.5 * (s + wh))
        w21 = w22 = 0.5 * w2
        b2 = mu * (1.0 - w2)
    else:
        v, mv, sv, rv = components(V)
        # Both diagonals are raw at projection. Only the diagonals have an
        # s_i^2/m_i correction. The cross term is the sample covariance.
        xy = np.stack((y - mu[..., None], v - mv[..., None]), -2)
        uv = (xy @ xy.swapaxes(-2, -1))[..., 0, 1] * (1. / (train.shape[1] - 1))
        mat = np.stack((raw, uv, uv, rv), -1).reshape(raw.shape + (2, 2))
        lam, vec = np.linalg.eigh(mat)
        clipped = lam[..., 0] < 0.
        lam = np.maximum(lam, 0.)

        def term(j):
            col = vec[..., j]
            return lam[..., j, None, None] * (col[..., :, None] * col[..., None, :])

        rec = term(0) + term(1)
        p, pv = rec[..., 0, 0], rec[..., 1, 1]
        c = 0.5 * (rec[..., 0, 1] + rec[..., 1, 0])
        s11 = p + s + wh
        s22 = pv + sv + take(U, "W_2h").mean(-1)
        det = s11 * s22 - c * c
        good = det > 1e-14 * np.maximum(abs(s11 * s22), 1.)
        w21 = np.divide(s22*p - c*c, det, out=np.zeros_like(p), where=good)
        w22 = np.divide(-c*p + s11*c, det, out=np.zeros_like(p), where=good)
        for k in zip(*np.nonzero(~good)):
            w21[k], w22[k] = ref.solve_2x2_safe(s11[k], c[k], s22[k], p[k], c[k])
        b2 = mu - w21 * mu - w22 * mv
    wf1, wh1 = ratio(p, p + s + wf), ratio(p, p + s + wh)
    return dict(mu0=mu, b0_1f=mu*(1.-wf1), w1_full=wf1, b0_1h=mu*(1.-wh1),
                w1_half=wh1, b0_2=b2, w2_s1=w21, w2_s2=w22), clipped


def training_sets(n):
    ids = np.arange(n)
    i, j = np.triu_indices(n, 1)
    single = np.array([ids[ids != k] for k in ids])
    pairs = np.array([ids[(ids != a) & (ids != b)] for a, b in zip(i, j)])
    key = np.zeros((n, n), int)
    key[i, j] = key[j, i] = np.arange(len(i))
    return single, pairs, key


def evaluate(m, data, design, check=None):
    """Axes of each loss: cohort, outer deletion (0 means none), held-out patient."""
    single, pairs, key = design
    cache = patient_cache(data, m)
    n = len(m)
    losses = np.zeros((len(ARMS), data.shape[2], n + 1, n))
    weights = {k: [] for k in ("w1_full", "w1_half", "w2_s1", "w2_s2")}
    flags = []
    for u, site in enumerate(cache):
        full, edge = fit(cache, u, single)
        deleted, _ = fit(cache, u, pairs)
        flags.append(edge)
        for k in weights:
            weights[k].append(full[k])
        if check is not None:
            check(u, single, full)
            check(u, pairs, deleted)
        # Excluding i,j and j,i gives identical training sets. Ignore padded diagonals.
        param = {k: np.concatenate((full[k][:, None], deleted[k][:, key]), axis=1) for k in full}
        b, w1, w2 = (param[k] for k in ("b0_2", "w2_s1", "w2_s2"))

        def quad(name, *coef):
            r = np.stack((*coef, -np.ones_like(b)), -1)
            terms = (r[..., :, None] * r[..., None, :]) * site[name][:, None]
            return terms.reshape(*b.shape, -1).sum(-1)

        split = quad("M_2", b, w1, w2) if len(cache) == 2 else quad("M_2", b, w1 + w2)

        def donor_mean(arr):
            totals = np.column_stack((arr.sum(-1), np.ascontiguousarray(arr[:, single]).sum(-1)))
            inv = np.r_[1. / (n - 1), np.full(n, 1. / (n - 2))]
            return (totals[..., None] - arr[:, None]) * inv[None, :, None]

        d1, d2 = donor_mean(site["dm1"]), donor_mean(site["dm2v"])
        wrong, raw_wrong = np.empty_like(split), np.empty_like(split)
        for i, (x, vh, z) in enumerate(site["triples"]):
            a, c = w1[..., i, None], w2[..., i, None]
            ab = b[..., i, None] + a * x[:, None] - z[:, None]
            loss = (ab * ab + 2. * ab * c * d1[..., i, None] +
                    a ** 2 * vh[:, None] + c ** 2 * d2[..., i, None])
            np.add.accumulate(loss, axis=-1, out=loss)
            wrong[..., i] = loss[..., -1] / x.shape[1]
            ar = 0.5 * x[:, None] - z[:, None]
            raw = ar*ar + ar*d1[..., i, None] + 0.25*(vh[:, None] + d2[..., i, None])
            np.add.accumulate(raw, axis=-1, out=raw)
            raw_wrong[..., i] = raw[..., -1] / x.shape[1]
        one = quad("M_1f", param["b0_1f"], param["w1_full"])
        half = quad("M_1h", param["b0_1h"], param["w1_half"])
        mu = param["mu0"]
        zero, unit = np.zeros_like(b), np.ones_like(b)
        raw_split = (quad("M_2", zero, 0.5 * unit, 0.5 * unit) if len(cache) == 2
                     else quad("M_2", zero, unit))
        q = dict(M0_LOPO=mu*mu - 2.*mu*site["z_m1"][:, None] + site["z_m2"][:, None],
                 M1_raw_full=quad("M_1f", zero, unit), M1_blup_full=one,
                 M1_blup_half=half, M2_raw_split=raw_split, M2_blup_split=split,
                 M2_wrong_s2_raw=raw_wrong, M2_wrong_s2_blup=wrong)
        for arm, dest in zip(ARMS, losses):
            dest += q[arm] * 10000. / len(cache)
    oof = losses[:, :, 0]
    jack = np.ascontiguousarray(losses[:, :, 1:, :][:, :, np.arange(n)[:, None], single]).mean(-1)
    mw = {k: np.stack(v, -1).reshape(data.shape[2], -1).mean(-1) for k, v in weights.items()}
    return oof, jack, np.stack(flags, axis=1), mw


def infer(oof, jack, weights):
    """Run the empirical intervals unchanged, using the benchmark's shared index matrix."""
    _, trials, n = oof.shape
    idx = ref.get_boot_indices(n)
    est = np.empty((len(NAMES), trials))
    ses = np.empty((len(METHODS), len(NAMES), trials))
    cis = np.empty((len(METHODS), 2, len(NAMES), trials))
    for i in range(trials):
        full = dict(zip(ARMS, oof[:, i]))
        deleted = dict(zip(ARMS, jack[:, i]))
        mw = {k: v[i] for k, v in weights.items()}
        rows = ref.summarize_lopo_rows({}, "vc_blup", "L2_RawMSE", "raw2", True,
                                        full, deleted, mw)
        for row, (name, a, b, _) in zip(rows, ref.CONTRAST_SPECS):
            assert row["contrast"] == name
            j = NAMES.index(name)
            est[j, i] = row["est"]
            # The benchmark reports bootstrap limits only. Add the bootstrap SD.
            bs = (full[a] - full[b])[idx].mean(axis=1).std(ddof=1)
            ses[:, j, i] = row["jack_refit_se"], row["paired_t_se"], bs, bs
            for k, method in enumerate(("jack_refit", "paired_t", "boot_pct", "boot_bca")):
                cis[k, :, j, i] = row[method + "_ci_lo"], row[method + "_ci_hi"]
            assert bool(row["bca_valid"]) == np.isfinite(cis[3, :, j, i]).all()
    return est, ses, cis


def verify():
    """Exact comparisons against the unmodified empirical functions on synthetic counts."""
    rng = np.random.default_rng(801)
    checks = {}
    for label, counts, labels in [
        (SAME, [3, 4, 6, 8, 3, 4, 6, 8], ["A"]),
        (CROSS, [2] * 6, ["A", "B"]),
        (PROP, [3, 4, 6, 3, 4, 6], ["A"]),
        (ZERO, [4] * 8, ["A"]),
    ]:
        m = np.array(counts)
        n = len(m)
        total = 1024 if label == CROSS else N
        records = []
        data = np.zeros((len(labels), 3, 1, n, max(m)))
        for i, k in enumerate(m):
            base = rng.integers(40, 230)
            for u, name in enumerate(labels):
                for j in range(k):
                    count = int(base + 65 * u + rng.integers(-38, 39))
                    if label == CROSS:  # Force a negative eigenvalue before projection.
                        count = 200 + 150*u + (40 + 5*u)*i + (60 + 20*u)*(2*j - 1)
                    if label == ZERO:
                        count = 80 + 40*j
                    records.append((i, name, f"{i}_{name}_{j}", count, total))
                    data[u, :, 0, i, j] = cell_moments(count, total)
        df = ref.pd.DataFrame(records, columns=["PID", "location", "core", "pos", "n"])
        cache = ref.build_imc_patient_cache(df, "pos", labels, len(labels) == 2, cap=CAP)
        design = training_sets(n)
        diffs = []

        def exact(tag, actual, expected):
            np.testing.assert_array_equal(actual, expected, err_msg=label + " " + tag)
            diffs.append(float(np.max(np.abs(np.asarray(actual) - expected))))

        def compare(u, train, params):
            expected = [ref.fit_imc_fold_dir(cache, labels[u], tr.tolist(), "vc_blup") for tr in train]
            for key, arr in params.items():
                exact(key, arr[0], np.array([p[key] for p in expected]))

        for u, site in enumerate(patient_cache(data, m)):
            for field in ("bar_y", "s2_y", "W_1f", "W_1h", "W_2h", "M_1f", "M_1h", "M_2"):
                exact(field, site[field][0], cache[field][labels[u]])
        oof, jack, flags, mw = evaluate(m, data, design, compare)
        hits = int(flags.sum())
        if label in (CROSS, ZERO):
            assert hits > 0
        raw, _, weights = ref.eval_imc_subset(cache, list(range(n)), "vc_blup", False)
        deleted = [ref.eval_imc_subset(cache, tr.tolist(), "vc_blup", False)[0] for tr in design[0]]
        jk = {a: np.array([r[a].mean() for r in deleted]) for a in raw}
        for j, arm in enumerate(ARMS):
            exact(arm, oof[j, 0], raw[arm])
            exact("refit " + arm, jack[j, 0], jk[arm])
        rows = ref.summarize_lopo_rows({}, "vc_blup", "L2_RawMSE", "pp2", True, raw, jk, weights)
        for k in weights:
            exact(k, mw[k][0], weights[k])
        est, se, ci = infer(oof, jack, mw)
        for row in rows:
            j = NAMES.index(row["contrast"])
            exact("estimate", est[j, 0], row["est"])
            for h, method in enumerate(("jack_refit", "paired_t", "boot_pct", "boot_bca")):
                if h < 2:
                    exact(method, se[h, j, 0], row[method + "_se"])
                if h == 3 and not row["bca_valid"]:
                    assert np.isnan(ci[h, :, j, 0]).all()
                    continue
                exact(method, ci[h, :, j, 0], np.array([row[method + "_ci_" + k] for k in ("lo", "hi")]))
        assert max(diffs) == 0.0
        checks[label] = dict(n=n, max_abs_diff=max(diffs), comparisons=len(diffs), boundary_hits=hits)
    return checks


def oracle(P, S, wf, wh):
    """Population best linear risks, with an independent wrong-patient donor."""
    P = np.atleast_2d(P)
    diag = P.diagonal()
    full, half = diag + S + wf, diag + S + wh
    gain = []
    for u, p in enumerate(diag):
        v = 1-u if len(diag) == 2 else u
        c = P[u, v]
        w1, w2 = np.linalg.solve([[half[u], c], [c, half[v]]], [p, c])
        explained = w1 * p + w2 * c
        # Independent replacement removes Cov(X2,Z) and Cov(X1,X2) only.
        gain.append((explained - p**2 / full[u], explained - p**2 / half[u],
                     2. * w2 * c * (1. - w1)))
    return np.mean(gain, axis=0)


def prop_moments(mean, square, paired):
    # q is the latent cell probability. Distinct specimens share only the patient effect.
    cell = mean - square
    p = paired - mean ** 2
    s = square - paired + cell / N
    return 10000 * np.array([p, s, sample_var(cell, CAP), sample_var(cell, CAP // 2)])


def prop_oracle(seed):
    """Integrate conditional Bernoulli moments and check with 200,000 independent pairs."""
    a, sp, ss = LOGIT

    def integrate(order):
        x, w = roots_hermitenorm(order)
        w = w / np.sqrt(2 * np.pi)
        q = expit(a + sp * x[:, None] + ss * x)
        cond = (q * w).sum(-1)
        return prop_moments((cond * w).sum(), ((q ** 2 * w).sum(-1) * w).sum(), (cond ** 2 * w).sum())

    moments = integrate(96)
    vals = oracle(*moments)
    delta = float(np.max(abs(vals - oracle(*integrate(64)))))
    assert delta < 1e-8
    rng = np.random.default_rng(seed)
    u, e1, e2 = rng.standard_normal((3, 200_000))
    q1, q2 = (expit(a + sp * u + ss * e) for e in (e1, e2))
    mc = oracle(*prop_moments((q1 + q2).mean() / 2, (q1 ** 2 + q2 ** 2).mean() / 2, (q1 * q2).mean()))
    return moments, dict(gauss_hermite_order=96, max_abs_change_vs_order_64=delta,
                         independent_mc_pairs=200_000, mc_oracle=dict(zip(NAMES, mc)))


def simulate(regime, n, seed, truth):
    design = training_sets(n)
    seeds = seed.spawn(M)
    runs = []
    hits = all_hits = 0
    for start in range(0, M, 40):
        m, data = generate(regime, n, seeds[start:start + 40])
        oof, jack, flags, weights = evaluate(m, data, design)
        hits += int(flags.sum())
        all_hits += int(flags.all(axis=(1, 2)).sum())
        runs.append(infer(oof, jack, weights))
    est, ses, cis = (np.concatenate(x, axis=-1) for x in zip(*runs))
    assert est.shape == (3, M) and np.isfinite(est).all() and np.isfinite(ses).all()
    assert np.isfinite(cis[:3]).all()
    folds = M * n * (2 if regime == CROSS else 1)
    info = dict(regime=regime, n_patients=n, seed_spawn_key=list(seed.spawn_key),
                boundary_event="negative eigenvalue" if regime == CROSS else "raw patient variance <= 0",
                boundary_count=hits, lopo_direction_folds=folds, boundary_rate=hits / folds,
                cohorts_all_folds_at_boundary=all_hits)
    rows = []
    for j, name in enumerate(NAMES):
        finite, sd = est[j].mean(), est[j].std(ddof=1)
        assert sd > 0
        for k, method in enumerate(METHODS):
            lo, hi = cis[k, :, j]
            valid = np.isfinite(lo) & np.isfinite(hi)
            num = int(valid.sum())
            assert num and (lo[valid] <= hi[valid]).all()
            mean_se = ses[k, j].mean()
            row = dict(regime=regime, n_patients=n, estimand=name, ci_method=method,
                       unit="pp^2" if regime == PROP else "outcome^2",
                       n_trials=M, B_boot=B if k >= 2 else 0, n_valid=num, n_invalid=M - num,
                       n_zero_width=int((valid & (lo == hi)).sum()),
                       oracle_target=truth[j], finite_n_target=finite, mcse_finite_n=sd / np.sqrt(M),
                       bias_vs_oracle=finite - truth[j], empirical_sd=sd, mean_se_est=mean_se,
                       se_ratio_to_emp_sd=mean_se / sd, mean_ci_width=(hi[valid] - lo[valid]).mean())
            for label, target in (("oracle", truth[j]), ("finite_n", finite)):
                covered = int(np.sum(valid & (lo <= target) & (target <= hi)))
                row[f"n_covered_{label}"] = covered
                row[f"cov_{label}_95"] = covered / M
                row[f"cov_{label}_95_valid"] = covered / num
            rows.append(row)
    return rows, info


def main():
    start = perf_counter()
    checks = verify()
    streams = np.random.SeedSequence(SEED).spawn(9)
    prop, validation = prop_oracle(streams[0])
    results, cells, targets = [], [], {}
    for regime in REGIMES:
        if regime == PROP:
            moments = prop
        else:
            p = .05 if regime == ZERO else .5
            moments = [p, 1 - p, sample_var(CELL_VAR, CAP), sample_var(CELL_VAR, CAP // 2)]
        truth = oracle(P_CROSS, *moments[1:]) if regime == CROSS else oracle(*moments)
        targets[regime] = dict(m_cycle=COUNTS[regime], patient_var=moments[0], specimen_var=moments[1],
                               icc=moments[0] / (moments[0] + moments[1]),
                               W_full=moments[2], W_half=moments[3], oracle=dict(zip(NAMES, truth)))
        for n in (16, 32):
            rows, info = simulate(regime, n, streams[1 + len(cells)], truth)
            results.extend(rows)
            cells.append(info)
            print(f"{regime} n={n} completed at {perf_counter()-start:.1f}s", flush=True)
    assert len(results) == 96
    summary = dict(
        seed=SEED, rng="SeedSequence child 0 for oracle check, children 1..8 for cells, one child per cohort",
        cohorts_per_cell=M, n_cohorts=M * len(cells), boot_resamples=B, exact_reference_tests=checks,
        benchmark="empirical/run_lopo_blup.py, IMC vc_blup L2_RawMSE, equal patients and directions",
        design=dict(reference_cells=N, full_cells=CAP, half_cells=CAP // 2,
                    gaussian="Reference means have variance 1. Conditional sampling variance is S^2 (1/b - 1/N).",
                    gaussian_cell_variance=CELL_VAR, gaussian_variance_estimator="40 chi2(N-1)/(N-1) per specimen",
                    cross_means=SHIFT.tolist(), cross_patient_cov=P_CROSS.tolist(), cross_m_per_site=2,
                    logit_intercept_patient_sd_specimen_sd=list(LOGIT),
                    proportion="Binomial(200,q) plus Binomial(800,q) reference. Hypergeometric subsets are marginally Binomial(b,q)."),
        oracle_definition="Population linear projection, independent replacement donor, average both cross-site directions. Proportion contrasts use 96-point Gaussian quadrature in squared percentage points.",
        oracle_moments=targets, proportion_oracle_check=validation,
        finite_n_definition=f"MC mean of LOPO estimates over these same {M} cohorts. Training size n-1. Plug-in coverage.",
        jack_refit="For each deletion, refit every remaining LOPO fold on n-2 patients and rebuild the training-only donor pool. Both t methods use n-1 degrees of freedom.",
        bootstrap=f"Fixed OOF. Patient index matrix shared for n, default_rng({ref.SEED}+n). SE is bootstrap SD (ddof=1).",
        denominators="Primary coverage counts invalid CIs as failures. Suffix _valid and widths use valid CIs only. Empirical SD and mean SE use all cohorts.",
        diagnostics=cells, results=results)
    payload = json.dumps(summary, indent=2, allow_nan=False)
    with (HERE / "vc_blup_coverage_sim.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (HERE / "vc_blup_coverage_summary.json").write_text(payload + "\n", encoding="utf-8")
    print(f"{len(results)} rows, {M * len(cells)} cohorts. Reference tests {checks}. Elapsed {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    main()
