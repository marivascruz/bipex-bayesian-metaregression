#!/usr/bin/env python3
"""
Step 2: BipEx v2 (64,435 Bipolar Disorder Cases vs. 168,101 Controls)
Bayesian Beta-Binomial Meta-Regression with Greedy Within-Gene LD Pruning (|r| <= 0.05)

Self-contained implementation mathematically identical to the IBD & Epi25 Bayesian Beta-Binomial
framework:
  - Strictly protein-altering germline coding variants at unified AF <= 0.001 (plus AF <= 0.0001 sensitivity).
  - Synonymous & splice-region variants 100% excluded.
  - Ephemeral chr1..chrX within-gene genotype correlation streaming (|r| > 0.05 pruned; 0 B LD retained on disk).
  - Explicit IGLL5 exclusion & cohort audit (B-cell AID somatic hypermutation / IGLL1 paralog).
  - Exact pseudocount-free Beta-Binomial likelihood with discrete (AN_case, AN_ctrl) Empirical-Bayes ridge
    exposure strata, exact Bernoulli singleton reduction (m=1), cohort concentration phi_c, gene-level
    overdispersion safeguard phi_g, Empirical-Bayes null intercept SD tau0, and exact Laplace marginal
    likelihoods across M1..M7 x {0.25, 0.50, 1.00}.
  - Computes frequentist IVW/Firth meta-regression p-values on the same coding universe for direct
    Frequentist vs. Bayesian calibration comparison, and cross-references official BipEx v2 browser
    gene-burden results (https://bipex.broadinstitute.org/results).
"""
import os
import sys
import json
import time
import math
import pickle
import shutil
import tarfile
import subprocess
import collections
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import gammaln, digamma, polygamma, expit, logsumexp
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

BIPEX_DIR = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression"
DATA_DIR = f"{BIPEX_DIR}/data"
OUT_DIR = f"{BIPEX_DIR}/results"
os.makedirs(OUT_DIR, exist_ok=True)

FOLDER_ID = "1yf1TlzIn61nREJmxS72K4B9QdLHFDdFH"
TMP_DIR = "/tmp/ephemeral_ld_r005_bipex"
R_THRESH = 0.05

PLOF_SET = {"stop_gained", "splice_acceptor_variant", "splice_donor_variant", "frameshift_variant"}
SHM_PARALOG_EXCLUSION_GENES = {"IGLL5"}

MOD_SPECS = [
    ("M1_LoF_only", (2,)),
    ("M2_AM_only", (1,)),
    ("M3_Constraint_only", (0,)),
    ("M4_LoF_Constraint", (0, 2)),
    ("M5_AM_LoF", (1, 2)),
    ("M6_AM_Constraint", (0, 1)),
    ("M7_AM_LoF_Constraint", (0, 1, 2)),
]
PRIOR_SCALES = (0.25, 0.50, 1.00)


def build_ephemeral_r005_gt_adjacency(target_vids: set) -> dict:
    """Stream chr1..chrX LD tarballs, extract |r| > 0.05 edges on target_vids, delete every tarball immediately."""
    t0 = time.time()
    os.makedirs(TMP_DIR, exist_ok=True)
    adj = collections.defaultdict(set)
    try:
        env = os.environ.copy()
        env["AGY_ACCOUNT"] = "mrivas@stanford.edu"
        out = subprocess.check_output(["gdrive", "readonly", "ls", FOLDER_ID, "--max", "50", "--json"], text=True, env=env)
        tars = [x for x in json.loads(out) if x["name"].endswith(".tar.gz")]
        tars.sort(key=lambda x: int(x.get("size", 0)))

        def dl_one(item):
            p = os.path.join(TMP_DIR, item["name"])
            for _ in range(4):
                try:
                    subprocess.check_call(["gdrive", "readonly", "download", item["id"], "--out", p], env=env)
                    if os.path.exists(p) and os.path.getsize(p) > 0:
                        return p
                except Exception:
                    time.sleep(2)
            raise RuntimeError(f"Download failed for {item['name']}")

        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {}
            for k in range(min(3, len(tars))):
                futs[k] = pool.submit(dl_one, tars[k])

            for idx, item in enumerate(tars):
                tar_path = futs.pop(idx).result()
                if idx + 3 < len(tars):
                    futs[idx + 3] = pool.submit(dl_one, tars[idx + 3])

                vs, bs = {}, {}
                with np.errstate(invalid="ignore"), tarfile.open(tar_path, "r:gz") as tf:
                    for m in tf:
                        if not m.isfile():
                            continue
                        bn = m.name.split("/")[-1]
                        if bn.endswith(".unphased.vcor1.bin.vars"):
                            gk = bn[: -len(".unphased.vcor1.bin.vars")]
                            vs[gk] = tf.extractfile(m).read().decode("utf-8").splitlines()
                        elif bn.endswith(".unphased.vcor1.bin"):
                            gk = bn[: -len(".unphased.vcor1.bin")]
                            b = tf.extractfile(m).read()
                            if gk in vs:
                                vl = vs.pop(gk)
                                keep_i = [i for i, v in enumerate(vl) if v in target_vids]
                                if len(keep_i) > 1:
                                    n = math.isqrt(len(b) // 4)
                                    rm = np.frombuffer(b, dtype=np.float32).reshape((n, n))
                                    ki = np.asarray(keep_i, dtype=np.int32)
                                    sub_r = rm[np.ix_(ki, ki)]
                                    ri, ci = np.where((sub_r > R_THRESH) | (sub_r < -R_THRESH))
                                    up = ri < ci
                                    for a, c_idx in zip(ri[up], ci[up]):
                                        u, v = vl[ki[a]], vl[ki[c_idx]]
                                        if u != v:
                                            adj[u].add(v)
                                            adj[v].add(u)
                                    del rm, sub_r
                            else:
                                n = math.isqrt(len(b) // 4)
                                if n > 1:
                                    rm = np.frombuffer(b, dtype=np.float32).reshape((n, n))
                                    ri, ci = np.where((rm > R_THRESH) | (rm < -R_THRESH))
                                    up = ri < ci
                                    bs[gk] = (ri[up].astype(np.int32), ci[up].astype(np.int32))
                                    del rm
                                else:
                                    bs[gk] = (np.empty(0, np.int32), np.empty(0, np.int32))
                            del b
                        else:
                            continue

                        if gk in vs and gk in bs:
                            vl = vs.pop(gk)
                            ri, ci = bs.pop(gk)
                            if len(ri) > 0:
                                in_t = np.fromiter((v in target_vids for v in vl), dtype=bool, count=len(vl))
                                if in_t.sum() > 1:
                                    mk = in_t[ri] & in_t[ci]
                                    for a, c_idx in zip(ri[mk], ci[mk]):
                                        u, v = vl[a], vl[c_idx]
                                        if u != v:
                                            adj[u].add(v)
                                            adj[v].add(u)

                if os.path.exists(tar_path):
                    os.remove(tar_path)
                print(f"  [LD |r|>0.05 {idx+1:2d}/23] {item['name']:12s} done ({time.time()-t0:5.1f}s), coupled vars={len(adj):,}", flush=True)
    finally:
        if os.path.exists(TMP_DIR):
            shutil.rmtree(TMP_DIR, ignore_errors=True)
        print(f"Cleaned {TMP_DIR}; 0 LD files remain on disk. Coupled coding variants (|r|>{R_THRESH}): {len(adj):,} in {time.time()-t0:.1f}s!", flush=True)
    return adj


def greedy_prune_dataframe(df: pd.DataFrame, adj: dict) -> pd.DataFrame:
    """MAC-ordered greedy within-gene LD pruning matching ld_r02.greedy_prune_dataframe."""
    t0 = time.time()
    n = len(df)
    keep_mask = np.ones(n, dtype=bool)
    vids = df["variantID"].to_numpy()
    macs = (df["ac_case"].to_numpy(np.int64) + df["ac_ctrl"].to_numpy(np.int64))
    in_adj = np.fromiter((v in adj for v in vids), dtype=bool, count=n)
    if np.any(in_adj):
        sub_idx = np.flatnonzero(in_adj)
        gids = df["gene_id"].to_numpy()[sub_idx]
        grps = df["group"].to_numpy()[sub_idx]
        by_gg = collections.defaultdict(list)
        for pos_i, orig_i in enumerate(sub_idx):
            by_gg[(gids[pos_i], grps[pos_i])].append(orig_i)
        for _, idxs in by_gg.items():
            if len(idxs) <= 1:
                continue
            idxs.sort(key=lambda k: (-macs[k], vids[k]))
            pruned_vids = set()
            for k in idxs:
                v = vids[k]
                if v in pruned_vids:
                    keep_mask[k] = False
                else:
                    pruned_vids.update(adj[v])
    removed = int((~keep_mask).sum())
    print(f"    Greedy LD pruning removed {removed:,} / {n:,} rows ({100.0 * removed / max(n, 1):.2f}%) in {time.time()-t0:.1f}s", flush=True)
    return df.loc[keep_mask].copy().reset_index(drop=True)


def hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, theta_vec, phi):
    ll = np.empty_like(theta_vec)
    g_th = np.empty_like(theta_vec)
    w_neg = np.empty_like(theta_vec)

    if np.any(is_m):
        diff = b_m[is_m] - theta_vec[is_m]
        wm = w_m[is_m]
        ll[is_m] = -0.5 * wm * (diff ** 2)
        g_th[is_m] = wm * diff
        w_neg[is_m] = wm

    if np.any(m1_fb):
        e1 = off[m1_fb] + theta_vec[m1_fb]
        y1 = y[m1_fb]
        mu1 = np.clip(expit(e1), 1e-12, 1.0 - 1e-12)
        ll[m1_fb] = y1 * e1 - np.logaddexp(0.0, e1)
        g_th[m1_fb] = y1 - mu1
        w_neg[m1_fb] = mu1 * (1.0 - mu1)

    if np.any(ge2_fb):
        eg = off[ge2_fb] + theta_vec[ge2_fb]
        yg = y[ge2_fb]
        cg = c[ge2_fb]
        mug = np.clip(expit(eg), 1e-12, 1.0 - 1e-12)
        a = phi * mug
        b = phi * (1.0 - mug)
        ll[ge2_fb] = gammaln(yg + a) - gammaln(a) + gammaln(cg + b) - gammaln(b)
        g_mu = phi * (digamma(yg + a) - digamma(a) - digamma(cg + b) + digamma(b))
        h_mumu = (phi ** 2) * (polygamma(1, yg + a) - polygamma(1, a) + polygamma(1, cg + b) - polygamma(1, b))
        mup = mug * (1.0 - mug)
        mupp = mup * (1.0 - 2.0 * mug)
        g_th[ge2_fb] = g_mu * mup
        w_neg[ge2_fb] = np.maximum(-(h_mumu * (mup ** 2) + g_mu * mupp), 1e-12)

    return ll, g_th, w_neg


def fit_hybrid_laplace(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X, prior_sd, phi, th_init=None):
    d = X.shape[1]
    prior_prec = 1.0 / (prior_sd ** 2)
    theta = np.zeros(d, dtype=np.float64) if th_init is None else th_init.copy()
    P0 = np.diag(prior_prec)
    for _ in range(15):
        th_v = X @ theta
        ll, g_th, w_neg = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, th_v, phi)
        grad = X.T @ g_th - prior_prec * theta
        J = (X * w_neg[:, None]).T @ X + P0
        step = np.linalg.solve(J, grad)
        if np.max(np.abs(step)) < 1e-5:
            theta += step
            break
        cur_obj = float(np.sum(ll) - 0.5 * np.sum(prior_prec * (theta ** 2)))
        als = 1.0
        while als > 1e-3:
            th_n = theta + als * step
            if np.max(np.abs(th_n)) < 15.0:
                ll_n, _, _ = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X @ th_n, phi)
                if float(np.sum(ll_n) - 0.5 * np.sum(prior_prec * (th_n ** 2))) >= cur_obj - 1e-9:
                    theta = th_n
                    break
            als *= 0.5

    ll, _, w_neg = hybrid_bb_kernel(y, c, is_m, b_m, w_m, m1_fb, ge2_fb, off, X @ theta, phi)
    H_lik = (X * w_neg[:, None]).T @ X
    M_mat = np.eye(d) + (H_lik * prior_sd[:, None]) * prior_sd[None, :]
    _, logdet = np.linalg.slogdet(M_mat)
    post_cov = np.linalg.inv(H_lik + P0)
    return (
        float(np.sum(ll) - 0.5 * np.sum(prior_prec * (theta ** 2)) - 0.5 * logdet),
        theta,
        np.sqrt(np.maximum(np.diag(post_cov), 0.0)),
    )


def calibrate_cohort_hybrid_bb(sub_df: pd.DataFrame):
    y_all = sub_df["ac_case"].to_numpy(np.float64)
    c_all = sub_df["ac_ctrl"].to_numpy(np.float64)
    m_all = y_all + c_all
    n1 = np.clip(sub_df["an_case"].to_numpy(np.float64), 1.0, None)
    n0 = np.clip(sub_df["an_ctrl"].to_numpy(np.float64), 1.0, None)
    lr = np.log(n1 / n0)

    used_fb = sub_df["used_firth_fallback"].to_numpy(dtype=bool)
    b_hyb = sub_df["beta_hybrid"].to_numpy(np.float64)
    v_hyb = np.clip(sub_df["var_hybrid"].to_numpy(np.float64), 1e-6, None)
    is_meta = (~used_fb) & np.isfinite(b_hyb) & np.isfinite(v_hyb)

    if int(is_meta.sum()) >= 50:
        z_m = b_hyb[is_meta] / np.sqrt(v_hyb[is_meta])
        med_zm = float(np.median(z_m))
        lam_meta = max(1.0, float((np.median(np.abs(z_m - med_zm)) * 1.4826) ** 2))
        w_raw = 1.0 / (lam_meta * v_hyb[is_meta])
        keep_bulk = np.abs(z_m - med_zm) <= 5.0
        mu_meta = float(np.average(b_hyb[is_meta][keep_bulk], weights=w_raw[keep_bulk])) if int(keep_bulk.sum()) >= 20 else float(np.average(b_hyb[is_meta], weights=w_raw))
        b_meta_adj = np.where(is_meta, b_hyb - mu_meta, 0.0)
    else:
        lam_meta = 1.0
        b_meta_adj = np.where(is_meta, b_hyb, 0.0)
    w_meta_all = np.where(is_meta, 1.0 / (lam_meta * v_hyb), 0.0)

    fb = ~is_meta
    fb_fit = fb if int(fb.sum()) >= 50 else np.ones(len(y_all), dtype=bool)
    d0 = 0.0
    for _ in range(6):
        p = np.clip(expit(lr[fb_fit] + d0), 1e-9, 1.0 - 1e-9)
        d0 += float((y_all[fb_fit] - m_all[fb_fit] * p).sum() / max((m_all[fb_fit] * p * (1.0 - p)).sum(), 1e-9))

    s1 = np.round(np.log(n1) * 10.0).astype(np.int64)
    s0 = np.round(np.log(n0) * 10.0).astype(np.int64)
    strat_id = s1 * 10000 + s0
    d_strat = pd.Series(0.0, index=np.unique(strat_id[fb_fit]))
    for _ in range(4):
        off_cur = lr[fb_fit] + d0 + pd.Series(strat_id[fb_fit]).map(d_strat).to_numpy(np.float64)
        p = np.clip(expit(off_cur), 1e-9, 1.0 - 1e-9)
        st = pd.DataFrame({
            "strat": strat_id[fb_fit],
            "res": y_all[fb_fit] - m_all[fb_fit] * p,
            "v": m_all[fb_fit] * p * (1.0 - p),
        }).groupby("strat", observed=True).agg(R=("res", "sum"), V=("v", "sum"))
        step_d = (st["R"] - 25.0 * d_strat.reindex(st.index).fillna(0.0)) / (st["V"] + 25.0)
        d_strat = d_strat + step_d.reindex(d_strat.index).fillna(0.0)

    off_fb = lr + d0 + pd.Series(strat_id).map(d_strat).fillna(0.0).to_numpy(np.float64)

    fb_ge2 = fb & (m_all >= 2.0)
    if int(fb_ge2.sum()) >= 50:
        idx_s = np.linspace(0, int(fb_ge2.sum()) - 1, min(150000, int(fb_ge2.sum())), dtype=int)
        y2s, c2s, m2s, o2s = y_all[fb_ge2][idx_s], c_all[fb_ge2][idx_s], m_all[fb_ge2][idx_s], off_fb[fb_ge2][idx_s]
        mu2s = np.clip(expit(o2s), 1e-12, 1.0 - 1e-12)
        def neg_bb(lp):
            pv = np.exp(lp)
            a, b = pv * mu2s, pv * (1.0 - mu2s)
            return -float(np.sum(gammaln(y2s + a) - gammaln(a) + gammaln(c2s + b) - gammaln(b) - gammaln(m2s + pv) + gammaln(pv)))
        phi_c = float(np.exp(minimize_scalar(neg_bb, bounds=(0.5, 9.0), method="bounded").x))
    else:
        phi_c = 80.0

    m1_fb_all = fb & (m_all == 1.0)
    ge2_fb_all = fb & (m_all >= 2.0)

    if int(fb.sum()) >= 200:
        _, g_fb, i_fb = hybrid_bb_kernel(
            y_all[fb], c_all[fb],
            np.zeros(int(fb.sum()), dtype=bool), np.zeros(int(fb.sum())), np.zeros(int(fb.sum())),
            m_all[fb] == 1.0, m_all[fb] >= 2.0, off_fb[fb], np.zeros(int(fb.sum())), phi_c
        )
        gfb_df = pd.DataFrame({"gene_id": sub_df["gene_id"].to_numpy()[fb], "g": g_fb, "I": i_fb}).groupby("gene_id", observed=True).agg(
            S=("g", "sum"), I=("I", "sum")
        )
        gfb_df = gfb_df[gfb_df["I"] > 0.25]
        if len(gfb_df) >= 50:
            z_fb = gfb_df["S"].to_numpy() / np.sqrt(gfb_df["I"].to_numpy())
            ql, qh = np.quantile(z_fb, [0.005, 0.995])
            bk = (z_fb >= ql) & (z_fb <= qh)
            if np.any(bk):
                off_fb += float(gfb_df["S"].to_numpy()[bk].sum() / max(gfb_df["I"].to_numpy()[bk].sum(), 1e-9))

    _, g0, i0 = hybrid_bb_kernel(y_all, c_all, is_meta, b_meta_adj, w_meta_all, m1_fb_all, ge2_fb_all, off_fb, np.zeros_like(y_all), phi_c)
    gg = pd.DataFrame({"gene_id": sub_df["gene_id"].to_numpy(), "g": g0, "I": i0}).groupby("gene_id", observed=True).agg(
        n=("I", "size"), S=("g", "sum"), I=("I", "sum")
    )
    gg = gg[(gg["n"] >= 25) & (gg["I"] > 0.5)]
    if len(gg) >= 50:
        z0 = gg["S"].to_numpy() / np.sqrt(gg["I"].to_numpy())
        q_lo, q_hi = np.quantile(z0, [0.005, 0.995])
        sub_eb = gg[(z0 >= q_lo) & (z0 <= q_hi)]
        S_eb = sub_eb["S"].to_numpy(np.float64)
        I_eb = sub_eb["I"].to_numpy(np.float64)
        ahat2_eb = (S_eb / I_eb) ** 2
        invI_eb = 1.0 / I_eb
        def nll_tau(lt):
            v_tot = invI_eb + np.exp(2.0 * lt)
            return 0.5 * float(np.sum(np.log(v_tot) + ahat2_eb / v_tot))
        tau0 = max(float(np.exp(minimize_scalar(nll_tau, bounds=(np.log(0.025), np.log(0.50)), method="bounded").x)), 0.025)
    else:
        tau0 = 0.04

    return is_meta, b_meta_adj, w_meta_all, off_fb, lam_meta, phi_c, tau0, len(d_strat)


def _fit_gene_chunk(args):
    gene_packets, phi_c, tau0, center_mods = args
    tau_nuis = math.hypot(tau0, 0.50)
    ln10 = math.log(10.0)
    ln3 = math.log(3.0)
    ln7 = math.log(7.0)
    out = []

    for gid, gname, grp, y, c, is_m, b_m, w_m, off, X_raw, n_plof, n_meta in gene_packets:
        n = len(y)
        m = y + c
        fb = ~is_m
        m1_fb = fb & (m == 1.0)
        ge2_fb = fb & (m >= 2.0)

        w_m_eff = w_m
        if n_meta >= 10:
            zm_g = b_m[is_m] * np.sqrt(w_m[is_m])
            mad_zm = float(np.median(np.abs(zm_g - np.median(zm_g))) * 1.4826)
            if mad_zm > 1.25:
                w_m_eff = w_m / (mad_zm ** 2)

        phi_g = phi_c
        if int(np.sum(ge2_fb)) >= 5:
            mu0 = np.clip(expit(off[ge2_fb]), 1e-9, 1.0 - 1e-9)
            mg = m[ge2_fb]
            chi2_g = float(np.sum(((y[ge2_fb] - mg * mu0) ** 2) / (mg * mu0 * (1.0 - mu0)))) / max(int(np.sum(ge2_fb)) - 1, 1)
            exp_chi2 = 1.0 + float(np.mean(mg - 1.0)) / (phi_c + 1.0)
            if chi2_g > 1.5 * exp_chi2 and float(np.mean(mg - 1.0)) > 0.5:
                rho_g = min(0.25, max(0.0, (chi2_g - 1.0) / float(np.mean(mg - 1.0))))
                if rho_g > 1.0 / (phi_c + 1.0):
                    phi_g = max(2.0, (1.0 - rho_g) / rho_g)

        _, _, w0 = hybrid_bb_kernel(y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, np.zeros(n, dtype=np.float64), phi_g)
        W0 = float(np.sum(w0))
        if W0 <= 1e-9:
            continue

        ones = np.ones((n, 1), dtype=np.float64)
        lm00, th00, se00 = fit_hybrid_laplace(y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones, np.array([tau0]), phi_g)

        lm10_list = []
        th_int_05, se_int_05 = th00, se00
        th_prev = th00
        for s in PRIOR_SCALES:
            lm_s, th_prev, se_prev = fit_hybrid_laplace(y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, ones, np.array([math.hypot(tau0, s)]), phi_g, th_prev)
            lm10_list.append(lm_s)
            if s == 0.50:
                th_int_05, se_int_05 = th_prev, se_prev
        lm10 = float(logsumexp(lm10_list) - ln3)
        l10_bf_int = (lm10 - lm00) / ln10

        Xc = X_raw - (w0 @ X_raw) / W0 if center_mods else X_raw

        lmb0 = lm10_list[1]
        mod_bf = {}
        mod_lms = []
        m7_map = np.zeros(4, dtype=np.float64)

        for m_name, cols_idx in MOD_SPECS:
            act = [j for j in cols_idx if np.ptp(Xc[:, j]) > 1e-8]
            if not act:
                mod_bf[m_name] = 0.0
                mod_lms.append(lmb0)
                continue
            Xf = np.hstack([ones, Xc[:, act]])
            th_b = np.zeros(1 + len(act), dtype=np.float64)
            th_b[0] = th_int_05[0]
            lms_m = []
            for s in PRIOR_SCALES:
                lm_b, th_b, _ = fit_hybrid_laplace(
                    y, c, is_m, b_m, w_m_eff, m1_fb, ge2_fb, off, Xf, np.array([tau_nuis] + [s] * len(act)), phi_g, th_b
                )
                lms_m.append(lm_b)
                if m_name == "M7_AM_LoF_Constraint" and s == 0.50:
                    m7_map[0] = th_b[0]
                    for k_pos, orig_j in enumerate(act):
                        m7_map[1 + orig_j] = th_b[1 + k_pos]
            lm_m = float(logsumexp(lms_m) - ln3)
            mod_lms.append(lm_m)
            mod_bf[m_name] = (lm_m - lmb0) / ln10

        lm_bma = float(logsumexp(mod_lms) - ln7)
        l10_bf_bma = (lm_bma - lmb0) / ln10
        lm_slope_only = lm00 + (lm_bma - lmb0)
        lm_joint = float(logsumexp([lm10, lm_slope_only, lm_bma]) - ln3)
        l10_bf_joint = (lm_joint - lm00) / ln10

        rec = {
            "gene_id": gid,
            "gene_name": gname,
            "group": grp,
            "n_variants": n,
            "n_pLoF": n_plof,
            "n_cov_meta": n_meta,
            "phi_gene": round(phi_g, 3),
            "alpha_map": round(float(th_int_05[0]), 5),
            "alpha_se": round(float(se_int_05[0]), 5),
            "beta_con_map": round(float(m7_map[1]), 5),
            "beta_am_map": round(float(m7_map[2]), 5),
            "beta_plof_map": round(float(m7_map[3]), 5),
            "log10_BF_intercept": round(l10_bf_int, 5),
            "log10_BF_beta_BMA": round(l10_bf_bma, 5),
            "log10_BF_beta_M7": round(mod_bf["M7_AM_LoF_Constraint"], 5),
            "log10_BF_joint": round(l10_bf_joint, 5),
        }
        for m_name, _ in MOD_SPECS:
            rec[f"log10_BF_beta_{m_name}"] = round(mod_bf[m_name], 5)
        out.append(rec)
    return out


def fit_dataset_bb(df_in: pd.DataFrame, plof_set: set, min_variants: int = 25, n_workers: int = 8):
    t0 = time.time()
    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    eps = 0.01
    p_con = np.clip(df["prob_0"].fillna(df["prob_0"].mean()).to_numpy(np.float64), eps, 1.0 - eps)
    p_am = np.clip(df["am_pathogenicity"].fillna(df["am_pathogenicity"].mean()).to_numpy(np.float64), eps, 1.0 - eps)

    df["x_con"] = -np.log1p(-p_con)
    df["x_am"] = -np.log1p(-p_am)
    df["x_lof"] = df["consequence"].isin(plof_set).to_numpy(np.float64)

    all_rows, cal_logs = [], []
    for grp, g_idx in df.groupby("group", observed=True, sort=False).groups.items():
        sub = df.iloc[np.asarray(g_idx, dtype=np.int64)].reset_index(drop=True)
        is_m, b_m, w_m, off_fb, lam_meta, phi_c, tau0, n_strata = calibrate_cohort_hybrid_bb(sub)
        cal_logs.append({
            "group": str(grp),
            "n_variants_total": len(sub),
            "n_cov_meta_variants": int(is_m.sum()),
            "n_an_strata": int(n_strata),
            "lam_meta": round(lam_meta, 4),
            "phi_fallback": round(phi_c, 3),
            "rho_fallback": round(1.0 / (phi_c + 1.0), 5),
            "tau0_null_sd": round(tau0, 5),
        })

        y_arr = sub["ac_case"].to_numpy(np.float64)
        c_arr = sub["ac_ctrl"].to_numpy(np.float64)
        X_arr = sub[["x_con", "x_am", "x_lof"]].to_numpy(np.float64)
        lof_int = (sub["x_lof"].to_numpy() > 0.5).astype(np.int32)

        packets = []
        for (gid, gname), ii_raw in sub.groupby(["gene_id", "gene_name"], observed=True, sort=False).groups.items():
            ii = np.asarray(ii_raw, dtype=np.int64)
            if len(ii) < min_variants:
                continue
            packets.append((
                str(gid), str(gname), str(grp),
                y_arr[ii], c_arr[ii], is_m[ii], b_m[ii], w_m[ii], off_fb[ii], X_arr[ii],
                int(np.sum(lof_int[ii])), int(np.sum(is_m[ii]))
            ))

        chunk_sz = max(1, (len(packets) + n_workers * 4 - 1) // (n_workers * 4))
        chunks = [(packets[k: k + chunk_sz], phi_c, tau0, True) for k in range(0, len(packets), chunk_sz)]
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res_chunk in ex.map(_fit_gene_chunk, chunks):
                all_rows.extend(res_chunk)

    res_df = pd.DataFrame(all_rows)
    print(f"    Fitted {len(res_df):,} gene-groups (Bayesian BB) in {time.time()-t0:.1f}s", flush=True)
    return res_df, cal_logs


def _freq_gene_chunk(packets):
    rows = []
    for gid, gname, grp, b, w, X_raw in packets:
        n = len(b)
        if n < 25:
            continue
        W = float(np.sum(w))
        if W <= 1e-12:
            continue
        b0 = float(np.sum(w * b) / W)
        p_int = float(chi2.sf((b0 ** 2) * W, df=1))

        act = [j for j in range(X_raw.shape[1]) if np.ptp(X_raw[:, j]) > 1e-8]
        ones = np.ones((n, 1), dtype=np.float64)
        if act:
            X = np.hstack([ones, X_raw[:, act]])
            XtWX = (X * w[:, None]).T @ X
            XtWb = (X * w[:, None]).T @ b
            try:
                XtWX_inv = np.linalg.pinv(XtWX)
                th = XtWX_inv @ XtWb
                p_all = float(chi2.sf(max(float(th.T @ XtWX @ th), 0.0), df=len(th)))
                th_s = th[1:]
                p_sl = float(chi2.sf(max(float(th_s.T @ np.linalg.pinv(XtWX_inv[1:, 1:]) @ th_s), 0.0), df=len(th_s)))
            except Exception:
                p_all, p_sl = p_int, 1.0
        else:
            p_all, p_sl = p_int, 1.0

        p_min = max(min(p_int, p_all, p_sl), 1e-300)
        rows.append({
            "gene_id": gid,
            "gene_name": gname,
            "group": grp,
            "n_var_freq": n,
            "p_freq_best": p_min,
            "nl10_freq_best": round(-math.log10(p_min), 4),
        })
    return rows


def run_frequentist_firth_benchmark(df_in: pd.DataFrame, plof_set: set, n_workers: int = 8) -> pd.DataFrame:
    df = df_in[(df_in["ac_case"] + df_in["ac_ctrl"]) >= 1].copy().reset_index(drop=True)
    eps = 0.01
    p_con = np.clip(df["prob_0"].fillna(df["prob_0"].mean()).to_numpy(np.float64), eps, 1.0 - eps)
    p_am = np.clip(df["am_pathogenicity"].fillna(df["am_pathogenicity"].mean()).to_numpy(np.float64), eps, 1.0 - eps)
    X_arr = np.column_stack([
        -np.log1p(-p_con),
        -np.log1p(-p_am),
        df["consequence"].isin(plof_set).to_numpy(np.float64),
    ])
    b_arr = df["beta_firth"].to_numpy(np.float64)
    w_arr = 1.0 / np.clip(df["var_firth"].to_numpy(np.float64), 1e-6, None)

    packets = []
    for (gid, gname, grp), ii_raw in df.groupby(["gene_id", "gene_name", "group"], observed=True, sort=False).groups.items():
        ii = np.asarray(ii_raw, dtype=np.int64)
        if len(ii) < 25:
            continue
        packets.append((str(gid), str(gname), str(grp), b_arr[ii], w_arr[ii], X_arr[ii]))

    chunk_sz = max(1, (len(packets) + n_workers * 4 - 1) // (n_workers * 4))
    chunks = [packets[k: k + chunk_sz] for k in range(0, len(packets), chunk_sz)]
    out = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for res in ex.map(_freq_gene_chunk, chunks):
            out.extend(res)
    return pd.DataFrame(out)


def main():
    t0 = time.time()
    # Pre-flight pickle check so ProcessPoolExecutor cannot fail after LD streaming!
    pickle.dumps(_fit_gene_chunk)
    pickle.dumps(_freq_gene_chunk)
    print("[Pre-flight] Multiprocessing pickle checks passed.", flush=True)

    pruned_cache_af001 = f"{DATA_DIR}/bipex_coding_af001_ldpruned_r005.parquet"
    igll5_cache_af001 = f"{DATA_DIR}/bipex_igll5_af001_ldpruned_r005.parquet"

    print("[1/5] Loading annotated BipEx v2 rare coding variants (AF <= 0.001)...", flush=True)
    df_all = pd.read_parquet(f"{DATA_DIR}/bipex_coding_af001.parquet")
    for c in ["variantID", "group", "consequence", "gene_id", "gene_name"]:
        if hasattr(df_all[c], "cat"):
            df_all[c] = df_all[c].astype(str)
    print(f"      Loaded {len(df_all):,} rare coding rows across {df_all['gene_id'].nunique():,} genes", flush=True)

    df_igll5_raw = df_all[df_all["gene_name"].isin(SHM_PARALOG_EXCLUSION_GENES)].copy()
    df_clean_raw = df_all[~df_all["gene_name"].isin(SHM_PARALOG_EXCLUSION_GENES)].copy()
    del df_all

    if os.path.exists(pruned_cache_af001) and os.path.exists(igll5_cache_af001):
        print("[2/5] Loading cached LD-pruned BipEx variant table (0 B LD matrices stored)...", flush=True)
        pruned_af001 = pd.read_parquet(pruned_cache_af001)
        ig_pruned_af001 = pd.read_parquet(igll5_cache_af001)
    else:
        print("[2/5] Streaming chr1..chrX LD tarballs ephemerally for |r| > 0.05 within-gene pruning...", flush=True)
        target_vids = set(df_clean_raw["variantID"].unique()) | set(df_igll5_raw["variantID"].unique())
        adj = build_ephemeral_r005_gt_adjacency(target_vids)
        del target_vids
        pruned_af001 = greedy_prune_dataframe(df_clean_raw, adj)
        ig_pruned_af001 = greedy_prune_dataframe(df_igll5_raw, adj)
        del adj
        pruned_af001.to_parquet(pruned_cache_af001, index=False)
        ig_pruned_af001.to_parquet(igll5_cache_af001, index=False)
        print(f"      Saved pruned BipEx tables ({len(pruned_af001):,} clean + {len(ig_pruned_af001):,} IGLL5 rows; 0 B LD stored)", flush=True)

    # Load official BipEx v2 gene-burden browser results
    bipex_portal = pd.read_csv(f"{DATA_DIR}/BipEx_v2_gene_results.tsv.bgz", sep="\t", compression="gzip")
    pcols = [c for c in ["ptv_p_value", "mis_p_value", "ptv_mis_p_value"] if c in bipex_portal.columns]
    bipex_portal["portal_min_p"] = bipex_portal[pcols].min(axis=1)
    bipex_portal["portal_best_mask"] = bipex_portal[pcols].fillna(2.0).idxmin(axis=1)
    bipex_portal.loc[bipex_portal["portal_min_p"].isna(), "portal_best_mask"] = None
    portal_keep = [
        "gene_id", "group", "syn_p_value", "mis_p_value", "ptv_p_value", "ptv_mis_p_value",
        "portal_min_p", "portal_best_mask", "ptv_odds_ratio", "mis_odds_ratio", "ptv_mis_odds_ratio",
        "ptv_case_carrier", "ptv_ctrl_carrier", "mis_case_carrier", "mis_ctrl_carrier", "flags",
        "n_cases", "n_controls",
    ]
    portal_keep = [c for c in portal_keep if c in bipex_portal.columns]

    cal_records = []
    igll5_audit_rows = []
    all_merged_parts = []

    for af_thresh, af_tag in [(0.001, "af001"), (0.0001, "af0001")]:
        print(f"\n=== [4/5] Running BipEx {af_tag} (AF <= {af_thresh}, Strictly Coding, Greedy |r| <= 0.05) ===", flush=True)
        sub_pre = df_clean_raw[df_clean_raw["af_pooled"] <= af_thresh].copy()
        pruned = pruned_af001[pruned_af001["af_pooled"] <= af_thresh].copy().reset_index(drop=True)
        n_pre_vars, n_post_vars = len(sub_pre), len(pruned)

        freq_pre = run_frequentist_firth_benchmark(sub_pre, PLOF_SET, n_workers=8).rename(
            columns={"n_var_freq": "n_var_pre", "p_freq_best": "p_freq_pre", "nl10_freq_best": "nl10_freq_pre"}
        )[["gene_id", "group", "n_var_pre", "p_freq_pre", "nl10_freq_pre"]]
        del sub_pre

        freq_post = run_frequentist_firth_benchmark(pruned, PLOF_SET, n_workers=8).rename(
            columns={"n_var_freq": "n_var_post", "p_freq_best": "p_freq_post", "nl10_freq_best": "nl10_freq_post"}
        )[["gene_id", "group", "n_var_post", "p_freq_post", "nl10_freq_post"]]

        res_bb, cal_bb = fit_dataset_bb(pruned, PLOF_SET, min_variants=25, n_workers=8)
        for rec in cal_bb:
            rec["dataset"] = "BipEx"
            rec["af_tag"] = af_tag
            rec["n_variants_pre_ld"] = n_pre_vars
            rec["n_variants_post_ld"] = n_post_vars
            cal_records.append(rec)

        # IGLL5 audit under identical cohort calibration
        ig_sub = ig_pruned_af001[ig_pruned_af001["af_pooled"] <= af_thresh].copy()
        if len(ig_sub) >= 5:
            comb = pd.concat([pruned, ig_sub], ignore_index=True)
            is_m, b_m, w_m, off_fb, _, phi_c2, tau02, _ = calibrate_cohort_hybrid_bb(comb)
            ig_mask = comb["gene_name"].isin(SHM_PARALOG_EXCLUSION_GENES).to_numpy()
            eps = 0.01
            p_con = np.clip(comb["prob_0"].fillna(comb["prob_0"].mean()).to_numpy(np.float64), eps, 1.0 - eps)
            p_am = np.clip(comb["am_pathogenicity"].fillna(comb["am_pathogenicity"].mean()).to_numpy(np.float64), eps, 1.0 - eps)
            X_ig = np.column_stack([
                -np.log1p(-p_con[ig_mask]),
                -np.log1p(-p_am[ig_mask]),
                comb.loc[ig_mask, "consequence"].isin(PLOF_SET).to_numpy(np.float64),
            ])
            pkt = [(
                str(comb.loc[ig_mask, "gene_id"].iloc[0]),
                "IGLL5",
                "meta",
                comb.loc[ig_mask, "ac_case"].to_numpy(np.float64),
                comb.loc[ig_mask, "ac_ctrl"].to_numpy(np.float64),
                is_m[ig_mask], b_m[ig_mask], w_m[ig_mask], off_fb[ig_mask], X_ig,
                int(X_ig[:, 2].sum()), int(is_m[ig_mask].sum()),
            )]
            for r in _fit_gene_chunk((pkt, phi_c2, tau02, True)):
                r["af_tag"] = af_tag
                igll5_audit_rows.append(r)
            del comb

        m_df = pd.merge(res_bb, freq_pre, on=["gene_id", "group"], how="left")
        m_df = pd.merge(m_df, freq_post, on=["gene_id", "group"], how="left")
        m_df = pd.merge(m_df, bipex_portal[portal_keep], on=["gene_id", "group"], how="left")
        m_df["dataset"] = "BipEx"
        m_df["af_tag"] = af_tag

        m_df.to_csv(f"{OUT_DIR}/bipex_bayesian_betabinom_ldpruned_r005_{af_tag}.tsv.gz", sep="\t", index=False, compression="gzip")
        all_merged_parts.append(m_df)

        giants_pre = int(((m_df["n_variants"] >= 1500) & (m_df["nl10_freq_pre"] >= 5.602)).sum())
        giants_post_f = int(((m_df["n_variants"] >= 1500) & (m_df["nl10_freq_post"] >= 5.602)).sum())
        giants_bf2 = int(((m_df["n_variants"] >= 1500) & (m_df["log10_BF_joint"] >= 2.0)).sum())
        ttn_row = m_df[m_df["gene_name"] == "TTN"]
        ttn_s = f"freq_pre={ttn_row['nl10_freq_pre'].iloc[0]:.2f}, BF_joint={ttn_row['log10_BF_joint'].iloc[0]:+.2f}" if len(ttn_row) else "NA"
        print(f"      Genes tested: {len(m_df):,} | Freq>=5.6 pre/post: {(m_df['nl10_freq_pre']>=5.602).sum()}/{(m_df['nl10_freq_post']>=5.602).sum()}", flush=True)
        print(f"      Bayesian BF_joint >= 2 / 3 / 4: {(m_df['log10_BF_joint']>=2).sum()} / {(m_df['log10_BF_joint']>=3).sum()} / {(m_df['log10_BF_joint']>=4).sum()}", flush=True)
        print(f"      Giant genes (n>=1500) Freq pre/post -> BF>=2: {giants_pre}/{giants_post_f} -> {giants_bf2} | TTN: {ttn_s}", flush=True)
        hits = m_df[m_df["log10_BF_joint"] >= 2.0].sort_values("log10_BF_joint", ascending=False)
        print(f"\n      Top discoveries ({af_tag}, log10_BF_joint >= 2.0, n={len(hits)}):")
        cols_show = [
            "gene_name", "n_variants", "n_pLoF", "log10_BF_joint", "log10_BF_intercept",
            "log10_BF_beta_M1_LoF_only", "log10_BF_beta_M2_AM_only", "log10_BF_beta_M3_Constraint_only",
            "alpha_map", "beta_plof_map", "beta_am_map", "beta_con_map", "portal_min_p"
        ]
        print(hits[cols_show].head(50).to_string(index=False), flush=True)
        del pruned, res_bb

    pd.concat(all_merged_parts, ignore_index=True).to_csv(f"{OUT_DIR}/bipex_bayesian_betabinom_vs_freq_r005.tsv", sep="\t", index=False)
    pd.DataFrame(cal_records).to_csv(f"{OUT_DIR}/bipex_calibration_summary.tsv", sep="\t", index=False)
    if igll5_audit_rows:
        pd.DataFrame(igll5_audit_rows).to_csv(f"{OUT_DIR}/bipex_igll5_excluded_audit.tsv", sep="\t", index=False)
        print("\n=== IGLL5 EXCLUDED AUDIT ===")
        print(pd.DataFrame(igll5_audit_rows)[["af_tag", "gene_name", "n_variants", "log10_BF_intercept", "log10_BF_beta_BMA", "log10_BF_joint"]].to_string(index=False))

    print(f"\n[5/5] COMPLETED BIPEX v2 BAYESIAN BETA-BINOMIAL PIPELINE IN {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
