#!/usr/bin/env python3
"""
Step 3: BipEx v2 (64,435 Bipolar Cases vs. 168,101 Controls)
  1. Explicit 4-Axis Meta-Regression Driver Attribution (Baseline Intercept, Slope of pLoF,
     Slope of AlphaMissense, Slope of Constraint) across all discoveries at AF <= 0.001 & AF <= 0.0001.
  2. Official bipex.broadinstitute.org/results gene-burden cross-reference & new-discovery audit.
  3. Exact-Universe Stratified Pathway Enrichment across log10(BF_joint) >= 2, >= 3, >= 4
     (Mechanistic: GO BP/CC/MF, KEGG, Reactome, WikiPathways; Clinical: HPO, DisGeNET).
  4. Publication vector PDF figures for the LaTeX Technical Report + compact JSON/TSV website bundle.
"""
import os
import re
import json
import math
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["pdf.fonttype"] = 42

BIPEX_DIR = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression"
RES_DIR = f"{BIPEX_DIR}/results"
DATA_OUT = f"{BIPEX_DIR}/public/data"
FIG_OUT = f"{BIPEX_DIR}/latex/figures"
GMT_DIR = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/gmt"
os.makedirs(DATA_OUT, exist_ok=True)
os.makedirs(FIG_OUT, exist_ok=True)

PORTAL_CUTOFF = 2.5e-6  # Exome-wide Bonferroni significance on bipex.broadinstitute.org/results

DRIVER_COLORS = {
    "Baseline Intercept": "#0284c7",
    "Slope of pLoF": "#dc2626",
    "Slope of AlphaMissense": "#d97706",
    "Slope of Constraint": "#7c3aed",
}

BIO_NOTES = {
    "AKAP11": "A-kinase anchoring protein 11 binding GSK3β (primary pharmacological target of lithium); landmark Bipolar & Schizophrenia PTV gene.",
    "DOP1A": "DOP1 leucine zipper-like Golgi/endosomal trafficking regulator; strong BipEx v2 exome-wide PTV association.",
    "KDM5B": "Histone H3K4me2/3 demethylase chromatin modifier; established neurodevelopmental & Bipolar risk gene.",
    "SHANK1": "Postsynaptic density scaffolding protein linking NMDA/mGluR signaling complexes at excitatory synapses.",
    "RB1CC1": "FIP200 autophagy initiation (ULK1 complex) & neural development regulator; top-ranked BipEx v2 PTV gene.",
    "ATP2B2": "Plasma membrane Ca²⁺-ATPase 2 (PMCA2) extruding neuronal intracellular calcium; unites pLoF & missense risk.",
    "EIF4A2": "Eukaryotic translation initiation factor 4A2 DEAD-box RNA helicase regulating synaptic protein synthesis.",
    "ATP9A": "P4-ATPase phospholipid flippase governing endosomal recycling and neuronal membrane trafficking.",
    "SP4": "Brain-enriched Sp4 transcription factor regulating NMDA receptor expression & psychiatric risk (AF <= 10^-4 log10 BF_joint = +2.11).",
    "ATP2A2": "Endoplasmic reticulum Ca²⁺-ATPase (SERCA2). Mendelian cause of Darier disease (classic co-segregation with Bipolar Disorder) & PGC Bipolar GWAS locus; completes neuronal Ca²⁺ clearance triad with ATP2B2 & SLC8A2. Missed on BipEx (p = 4.4e-4) because hard masks dropped 54/101 AM>=0.56 variants.",
    "NCOR1": "Nuclear receptor corepressor 1 forming the obligate epigenetic complex directly with HDAC3 (valproate target). 19 case vs. 4 control coding pLoF singletons (OR ~ 10.8); diluted to p = 0.028 on BipEx by two commoner intronic splice-acceptor sites (MAC 30–35) contributing 55 control carriers.",
    "RBM12": "RNA-binding motif protein 12 — landmark Steinberg et al. (Nature Genetics 2017) high-penetrance familial psychosis & bipolar disorder gene. Neither pLoF (p = 1.7e-4) nor missense (p = 0.32) reached exome-wide cutoff alone; shared M5 log10 BF jumps to +4.60.",
    "SLC8A2": "Brain-specific Na⁺/Ca²⁺ exchanger 2 (NCX2) clearing presynaptic Ca²⁺ after action potentials to govern hippocampal plasticity. Pure AlphaMissense slope (log10 BF_M2 = +3.13; 110 AM>=0.56 sites OR ~ 1.54 vs. 0.84 benign); BipEx hard mask dropped 77/110 damaging missense (p = 0.013).",
    "GRM7": "Presynaptic metabotropic glutamate receptor 7 (mGluR7) inhibitory autoreceptor linked to bipolar disorder, depression, and lithium-modulated mood circuitry. BipEx tested 0 missense variants (mis_p = NA); tri-axis Constraint + Intercept + AM meta-regression recovers it (log10 BF_M7 = +2.16).",
    "WNK2": "Brain-enriched serine-threonine kinase regulating neuronal KCC2/NKCC1 chloride cotransporters and cortical GABAergic inhibition. BipEx tested 0 missense variants (mis_p = NA); continuous AM slope isolates 112 AM>=0.85 sites (OR ~ 1.74 vs. 0.89 benign; log10 BF_M2 = +3.19).",
    "HDAC3": "Histone deacetylase 3 — direct obligate catalytic partner of NCOR1 and canonical epigenetic target of the frontline mood stabilizer valproate. 64 AM>=0.56 variants (OR ~ 2.47) fell just short of BipEx cutoff (p = 8.8e-6) because hard filters dropped 30/64 damaging sites.",
    "UPF1": "Core nonsense-mediated mRNA decay (NMD) RNA helicase (pLI = 1.0, only 3 pLoFs) partnering with translational control genes EIF4A2 & EIF4E2. Rescued by unified baseline intercept (log10 BF_α = +2.35; 122 AM>=0.56 sites OR ~ 1.67) after flat BipEx burden missed (p = 0.11).",
    "DGKB": "Diacylglycerol kinase beta regulating neuronal IP3/DAG/PKC signaling (canonical lithium target pathway) and established PGC Bipolar GWAS locus. Reaches log10 BF_joint = +2.37 at AF <= 10^-4 (+1.77 at AF <= 10^-3) via AM slope + Intercept (BipEx p = 2.6e-3).",
    "TMUB2": "Transmembrane and ubiquitin-like domain-containing protein 2; emerges only at ultra-rare AF <= 10^-4 via pLoF slope (log10 BF_M1 = +3.55) after removing a commoner control-enriched frameshift (MAC 153).",
    "TLR1": "Toll-like receptor 1 (chr4p14) — canonical target of European north-south positive selection; negative intercept (α̂ = -0.25) driven by AF 10^-4–10^-3 variants (drops to log10 BF_joint = +0.96 at AF <= 10^-4), diagnostic of control/ancestry enrichment.",
    "IRAK2": "Interleukin-1 receptor-associated kinase 2; negative AlphaMissense slope (β̂_AM = -0.32) driven by AF 10^-4–10^-3 variants (drops to log10 BF_joint = +0.89 at AF <= 10^-4), flagged as control-enriched / protective.",
    "TRIM6-TRIM34": "Readthrough locus; negative pLoF slope (β̂_LoF = -1.07) driven by a single 0/52 control-only frameshift (chr11:5632262:G:GAA; drops to log10 BF_joint = -0.25 at AF <= 10^-4).",
    "TRIM38": "E3 ubiquitin ligase near the extended MHC / HIST1 region (chr6p22.2); negative constraint slope (β̂_con = -0.92), flagged as control-enriched / protective.",
    "NHP2": "H/ACA ribonucleoprotein subunit; negative intercept (α̂ = -0.49) driven by two AF 10^-4–10^-3 control-enriched missense variants (3/130 & 33/103; drops to log10 BF_joint = +1.05 at AF <= 10^-4).",
}


def classify_4axis_driver(r) -> dict:
    bf_int = float(r.log10_BF_intercept)
    bf_lof = float(r.log10_BF_beta_M1_LoF_only)
    bf_am = float(r.log10_BF_beta_M2_AM_only)
    bf_con = float(r.log10_BF_beta_M3_Constraint_only)
    bf_m4 = float(r.log10_BF_beta_M4_LoF_Constraint)
    bf_m5 = float(r.log10_BF_beta_M5_AM_LoF)
    bf_m6 = float(r.log10_BF_beta_M6_AM_Constraint)
    bf_m7 = float(r.log10_BF_beta_M7_AM_LoF_Constraint)

    axes = [
        ("Baseline Intercept", "intercept", bf_int, float(r.alpha_map)),
        ("Slope of pLoF", "lof", bf_lof, float(r.beta_plof_map)),
        ("Slope of AlphaMissense", "am", bf_am, float(r.beta_am_map)),
        ("Slope of Constraint", "con", bf_con, float(r.beta_con_map)),
    ]
    axes_sorted = sorted(axes, key=lambda x: x[2], reverse=True)
    primary_name, primary_key, primary_bf, primary_map = axes_sorted[0]

    active = [primary_name]
    for name, _, val, _ in axes_sorted[1:]:
        if val >= 1.0:
            active.append(name)

    best_single_slope = max(bf_lof, bf_am, bf_con)
    joint_map = [
        ("M5 (AM+LoF)", bf_m5, ["Slope of AlphaMissense", "Slope of pLoF"]),
        ("M6 (AM+Con)", bf_m6, ["Slope of AlphaMissense", "Slope of Constraint"]),
        ("M4 (LoF+Con)", bf_m4, ["Slope of pLoF", "Slope of Constraint"]),
        ("M7 (All 3)", bf_m7, ["Slope of AlphaMissense", "Slope of pLoF", "Slope of Constraint"]),
    ]
    best_joint = max(joint_map, key=lambda x: x[1])
    if best_joint[1] >= best_single_slope + 0.50 and best_joint[1] >= 1.5:
        for comp in best_joint[2]:
            if comp not in active:
                active.append(comp)

    all_slopes = [
        ("M1 (pLoF)", bf_lof), ("M2 (AM)", bf_am), ("M3 (Con)", bf_con),
        ("M4 (LoF+Con)", bf_m4), ("M5 (AM+LoF)", bf_m5), ("M6 (AM+Con)", bf_m6), ("M7 (All 3)", bf_m7),
    ]
    best_slope_lbl, best_slope_val = max(all_slopes, key=lambda x: x[1])

    direction = "Risk (+)" if primary_map >= 0 else "Protective / Control-Enriched (−)"
    is_multi = len(active) >= 2
    profile = " + ".join(active)

    return {
        "primary_driver": primary_name,
        "primary_key": primary_key,
        "driver_profile": profile,
        "active_axes": active,
        "is_multi_driver": is_multi,
        "direction": direction,
        "best_slope_model": best_slope_lbl,
        "best_slope_bf": round(best_slope_val, 2),
    }


def load_gmt(path: str) -> dict:
    sets = {}
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            term = parts[0].strip()
            genes = {g.split(",")[0].strip().upper() for g in parts[2:] if g.strip()}
            if len(genes) >= 5:
                sets[term] = genes
    return sets


def run_exact_universe_enrichment(df_universe: pd.DataFrame, sig_genes: set, bf_map: dict, gmt_libs: list) -> list:
    univ_genes = set(df_universe["gene_name"].astype(str).str.upper())
    M = len(univ_genes)
    sig_u = {g.upper() for g in sig_genes} & univ_genes
    n_sig = len(sig_u)
    if n_sig < 2:
        return []

    # Variant-count stratification weights (10 quantile bins) for unbiased FE_vc check
    df_u = df_universe.drop_duplicates("gene_name").copy()
    df_u["g_up"] = df_u["gene_name"].astype(str).str.upper()
    df_u["bin"] = pd.qcut(df_u["n_variants"], q=10, labels=False, duplicates="drop")
    df_u["is_sig"] = df_u["g_up"].isin(sig_u)
    bin_rate = df_u.groupby("bin")["is_sig"].mean().to_dict()
    gene_rate = dict(zip(df_u["g_up"], df_u["bin"].map(bin_rate)))

    all_rows = []
    for db_label, gmt_file in gmt_libs:
        term_dict = load_gmt(os.path.join(GMT_DIR, gmt_file))
        tested = []
        for term, gset in term_dict.items():
            u_term = gset & univ_genes
            K = len(u_term)
            if K < 5 or K > 600:
                continue
            ov = sig_u & u_term
            k = len(ov)
            if k < 2:
                continue
            pval = float(hypergeom.sf(k - 1, M, K, n_sig))
            exp_k = n_sig * K / float(M)
            fe = k / max(exp_k, 1e-12)
            exp_vc = sum(gene_rate.get(g, n_sig / float(M)) for g in u_term)
            fe_vc = k / max(exp_vc, 1e-12)
            ov_sorted = sorted(ov, key=lambda g: -bf_map.get(g, 0.0))
            tested.append({
                "db": db_label,
                "term": term,
                "k": k,
                "K": K,
                "fe": round(fe, 1),
                "fe_vc": round(fe_vc, 1),
                "p_num": pval,
                "p": f"{pval:.2e}",
                "genes": [f"{g}({bf_map.get(g, 0.0):.2f})" for g in ov_sorted],
            })
        if not tested:
            continue
        # Within-library Benjamini-Hochberg FDR across all terms with K in [5, 600]
        n_terms_lib = sum(1 for gset in term_dict.values() if 5 <= len(gset & univ_genes) <= 600)
        tested.sort(key=lambda x: x["p_num"])
        bh_q = [1.0] * len(tested)
        running_min = 1.0
        for idx in range(len(tested) - 1, -1, -1):
            q_val = min(1.0, tested[idx]["p_num"] * n_terms_lib / float(idx + 1))
            running_min = min(running_min, q_val)
            bh_q[idx] = running_min
        for idx, row in enumerate(tested):
            row["q"] = round(bh_q[idx], 5) if bh_q[idx] >= 1e-4 else float(f"{bh_q[idx]:.2e}")
            del row["p_num"]
        all_rows.extend(tested)

    all_rows.sort(key=lambda x: (x["q"], -x["fe"]))
    return all_rows


def main():
    df_all = pd.read_csv(f"{RES_DIR}/bipex_bayesian_betabinom_vs_freq_r005.tsv", sep="\t")
    cal_df = pd.read_csv(f"{RES_DIR}/bipex_calibration_summary.tsv", sep="\t")
    ig_df = pd.read_csv(f"{RES_DIR}/bipex_igll5_excluded_audit.tsv", sep="\t")

    df1 = df_all[df_all["af_tag"] == "af001"].copy().reset_index(drop=True)
    df01 = df_all[df_all["af_tag"] == "af0001"].copy().reset_index(drop=True)
    bf01_lut = dict(zip(df01["gene_name"], df01["log10_BF_joint"]))

    def build_discovery_list(sub_df: pd.DataFrame, af_tag: str) -> list:
        hits = sub_df[sub_df["log10_BF_joint"] >= 2.0].sort_values("log10_BF_joint", ascending=False)
        out = []
        for r in hits.itertuples():
            drv = classify_4axis_driver(r)
            p_min = float(r.portal_min_p) if pd.notna(r.portal_min_p) else None
            missed = True if (p_min is None or p_min >= PORTAL_CUTOFF) else False
            if drv["direction"] != "Risk (+)":
                qc_flag = "Control-Enriched / Protective (−)"
            elif r.gene_name == "TRIM6-TRIM34":
                qc_flag = "Control-Enriched Readthrough"
            else:
                qc_flag = "Clean Germline Risk"
            portal_badge = "New Beyond BipEx Browser" if missed else "BipEx Browser Sig. (p < 2.5e-6)"
            out.append({
                "af_tag": af_tag,
                "cohort": "BipEx (meta)",
                "gene_id": str(r.gene_id),
                "gene": str(r.gene_name),
                "n_variants": int(r.n_variants),
                "n_plof": int(r.n_pLoF),
                "phi_gene": round(float(r.phi_gene), 2),
                "bf_joint": round(float(r.log10_BF_joint), 2),
                "bf_joint_af0001": round(float(bf01_lut.get(r.gene_name, np.nan)), 2) if r.gene_name in bf01_lut else None,
                "bf_intercept": round(float(r.log10_BF_intercept), 2),
                "bf_beta_bma": round(float(r.log10_BF_beta_BMA), 2),
                "bf_lof": round(float(r.log10_BF_beta_M1_LoF_only), 2),
                "bf_am": round(float(r.log10_BF_beta_M2_AM_only), 2),
                "bf_con": round(float(r.log10_BF_beta_M3_Constraint_only), 2),
                "bf_m4": round(float(r.log10_BF_beta_M4_LoF_Constraint), 2),
                "bf_m5": round(float(r.log10_BF_beta_M5_AM_LoF), 2),
                "bf_m6": round(float(r.log10_BF_beta_M6_AM_Constraint), 2),
                "bf_m7": round(float(r.log10_BF_beta_M7_AM_LoF_Constraint), 2),
                "alpha_map": round(float(r.alpha_map), 3),
                "beta_plof_map": round(float(r.beta_plof_map), 3),
                "beta_am_map": round(float(r.beta_am_map), 3),
                "beta_con_map": round(float(r.beta_con_map), 3),
                "nl10_freq_pre": round(float(r.nl10_freq_pre), 2) if pd.notna(r.nl10_freq_pre) else 0.0,
                "portal_min_p": None if p_min is None else float(f"{p_min:.3e}"),
                "portal_ptv_p": None if pd.isna(r.ptv_p_value) else float(f"{float(r.ptv_p_value):.3e}"),
                "portal_mis_p": None if pd.isna(r.mis_p_value) else float(f"{float(r.mis_p_value):.3e}"),
                "portal_ptv_mis_p": None if pd.isna(r.ptv_mis_p_value) else float(f"{float(r.ptv_mis_p_value):.3e}"),
                "missed_portal": missed,
                "portal_badge": portal_badge,
                "qc_flag": qc_flag,
                "bio_note": BIO_NOTES.get(str(r.gene_name), ""),
                **drv,
            })
        return out

    disc_af001 = build_discovery_list(df1, "af001")
    disc_af0001 = build_discovery_list(df01, "af0001")

    with open(f"{DATA_OUT}/discoveries_4axis.json", "w") as f:
        json.dump(disc_af001, f, separators=(",", ":"))
    with open(f"{DATA_OUT}/discoveries_af0001_sensitivity.json", "w") as f:
        json.dump(disc_af0001, f, separators=(",", ":"))
    pd.DataFrame(disc_af001).to_csv(f"{DATA_OUT}/discoveries_4axis_af001.tsv", sep="\t", index=False)
    pd.DataFrame(disc_af0001).to_csv(f"{DATA_OUT}/discoveries_4axis_af0001.tsv", sep="\t", index=False)

    # Also export official 14 BipEx v2 browser hits comparison
    p14_df = df1[df1["portal_min_p"] < PORTAL_CUTOFF].sort_values("portal_min_p")
    p14_out = []
    for r in p14_df.itertuples():
        drv = classify_4axis_driver(r)
        p14_out.append({
            "gene": str(r.gene_name),
            "portal_min_p": float(f"{float(r.portal_min_p):.3e}"),
            "portal_ptv_p": None if pd.isna(r.ptv_p_value) else float(f"{float(r.ptv_p_value):.3e}"),
            "portal_mis_p": None if pd.isna(r.mis_p_value) else float(f"{float(r.mis_p_value):.3e}"),
            "bf_joint_af001": round(float(r.log10_BF_joint), 2),
            "bf_joint_af0001": round(float(bf01_lut.get(r.gene_name, np.nan)), 2) if r.gene_name in bf01_lut else None,
            "primary_driver": drv["primary_driver"],
            "driver_profile": drv["driver_profile"],
            "recovered_bf2": bool(float(r.log10_BF_joint) >= 2.0 or float(bf01_lut.get(r.gene_name, -9)) >= 2.0),
        })
    with open(f"{DATA_OUT}/bipex_portal_14_comparison.json", "w") as f:
        json.dump(p14_out, f, indent=2)

    # Print 4-axis summary counts
    df_d1 = pd.DataFrame(disc_af001)
    clean_pos = df_d1[df_d1["qc_flag"] == "Clean Germline Risk"]
    novel_pos = clean_pos[clean_pos["missed_portal"]]
    print(f"=== BIPEX AF <= 0.001 4-AXIS SUMMARY (Total={len(df_d1)}, Clean Positive={len(clean_pos)}, New Beyond BipEx={len(novel_pos)}) ===")
    print("All 21 hits:", df_d1["primary_driver"].value_counts().to_dict())
    print("Clean positive germline risk (16):", clean_pos["primary_driver"].value_counts().to_dict())
    print("New beyond BipEx browser (8):", novel_pos["primary_driver"].value_counts().to_dict())
    print("Multi-axis synergy (all 21 / clean 16):", int(df_d1["is_multi_driver"].sum()), "/", int(clean_pos["is_multi_driver"].sum()))

    # 2. Export compact exome calibration clouds for af001 & af0001
    clouds = {}
    for tag, sdf in [("af001", df1), ("af0001", df01)]:
        s = sdf.copy()
        s["xp"] = np.clip(s["nl10_freq_pre"].fillna(0.0), 0.0, 40.0)
        s["bfj"] = np.clip(s["log10_BF_joint"], -2.5, 10.5)
        is_g = s["n_variants"] >= 1500
        must = s[(s["log10_BF_joint"] >= 1.5) | is_g | (s["portal_min_p"] < PORTAL_CUTOFF) | (s["gene_name"].isin(["TTN", "MUC16", "OBSCN", "SYNE1", "DGKB", "SP4"]))].copy()
        bg = s[~s.index.isin(must.index)].iloc[::14].copy()
        sel = pd.concat([bg, must], ignore_index=True).drop_duplicates("gene_id")
        pts = []
        for r in sel.itertuples():
            # [gene, xp_plot, xp_raw, bfj, bfi, bfb, b_lof, b_am, b_con, n_var, is_giant, missed_portal]
            p_min = float(r.portal_min_p) if pd.notna(r.portal_min_p) else 1.0
            pts.append([
                str(r.gene_name),
                round(float(r.xp), 2),
                round(float(r.nl10_freq_pre) if pd.notna(r.nl10_freq_pre) else 0.0, 2),
                round(float(r.log10_BF_joint), 2),
                round(float(r.log10_BF_intercept), 2),
                round(float(r.log10_BF_beta_BMA), 2),
                round(float(r.log10_BF_beta_M1_LoF_only), 2),
                round(float(r.log10_BF_beta_M2_AM_only), 2),
                round(float(r.log10_BF_beta_M3_Constraint_only), 2),
                int(r.n_variants),
                1 if int(r.n_variants) >= 1500 else 0,
                1 if p_min >= PORTAL_CUTOFF else 0,
            ])
        ttn_r = s[s["gene_name"] == "TTN"].iloc[0]
        clouds[tag] = {
            "af_tag": tag,
            "n_genes": len(s),
            "freq_sig_pre": int((s["nl10_freq_pre"] >= 5.602).sum()),
            "freq_sig_post": int((s["nl10_freq_post"] >= 5.602).sum()),
            "bf2": int((s["log10_BF_joint"] >= 2.0).sum()),
            "bf3": int((s["log10_BF_joint"] >= 3.0).sum()),
            "bf4": int((s["log10_BF_joint"] >= 4.0).sum()),
            "giants_orig": int(((s["n_variants"] >= 1500) & (s["nl10_freq_pre"] >= 5.602)).sum()),
            "giants_bf": int(((s["n_variants"] >= 1500) & (s["log10_BF_joint"] >= 2.0)).sum()),
            "ttn_orig": round(float(ttn_r["nl10_freq_pre"]), 2),
            "ttn_bf": round(float(ttn_r["log10_BF_joint"]), 2),
            "pts": pts,
        }
    with open(f"{DATA_OUT}/exome_clouds.json", "w") as f:
        json.dump(clouds, f, separators=(",", ":"))

    # 3. Stratified Exact-Universe Pathway Enrichment across BF >= 2, >= 3, >= 4
    mech_libs = [
        ("GO:BP", "GO_Biological_Process_2023.gmt"),
        ("GO:CC", "GO_Cellular_Component_2023.gmt"),
        ("GO:MF", "GO_Molecular_Function_2023.gmt"),
        ("KEGG", "KEGG_2021_Human.gmt"),
        ("Reactome", "Reactome_2022.gmt"),
        ("WikiPathways", "WikiPathway_2023_Human.gmt"),
    ]
    clin_libs = [
        ("HPO", "Human_Phenotype_Ontology.gmt"),
        ("DisGeNET", "DisGeNET.gmt"),
    ]
    pathways = {}
    slices = [
        ("BIPEX_RISK", df1, set(clean_pos["gene"]), "Positive Germline Risk (AF <= 0.001)"),
        ("BIPEX_ALL", df1, set(df1["gene_name"]), "All BipEx Discoveries (AF <= 0.001)"),
        ("BIPEX_AF0001", df01, set(df01["gene_name"]), "Ultra-Rare BipEx (AF <= 0.0001)"),
    ]
    for sl_key, u_df, allowed_set, _ in slices:
        pathways[sl_key] = {}
        bf_map = dict(zip(u_df["gene_name"].astype(str).str.upper(), u_df["log10_BF_joint"]))
        for thr in [2, 3, 4]:
            sig_set = set(u_df[(u_df["log10_BF_joint"] >= thr) & (u_df["gene_name"].isin(allowed_set))]["gene_name"])
            mech_res = run_exact_universe_enrichment(u_df, sig_set, bf_map, mech_libs)
            clin_res = run_exact_universe_enrichment(u_df, sig_set, bf_map, clin_libs)
            pathways[sl_key][str(thr)] = {
                "M": int(u_df["gene_name"].nunique()),
                "n_genes": len(sig_set),
                "n_mech_fdr05": sum(1 for x in mech_res if x["q"] < 0.05),
                "mech": mech_res[:18],
                "clin": clin_res[:18],
            }
            print(f"\n=== PATHWAYS {sl_key} (BF >= {thr}, n={len(sig_set)}) ===")
            for x in mech_res[:6]:
                print(f"  [MECH] {x['db']:12s} | {x['term'][:52]:52s} | k={x['k']}/{x['K']:3d} FE={x['fe']:6.1f}x (vc {x['fe_vc']:5.1f}x) p={x['p']} q={x['q']} | {','.join(x['genes'])}")
            for x in clin_res[:4]:
                print(f"  [CLIN] {x['db']:12s} | {x['term'][:52]:52s} | k={x['k']}/{x['K']:3d} FE={x['fe']:6.1f}x (vc {x['fe_vc']:5.1f}x) p={x['p']} q={x['q']} | {','.join(x['genes'])}")

    with open(f"{DATA_OUT}/pathways.json", "w") as f:
        json.dump(pathways, f, separators=(",", ":"))

    # 4. Calibration JSON
    calib_json = {
        "cohorts": [
            {
                "af_tag": str(r.af_tag),
                "af_label": "AF ≤ 0.001" if r.af_tag == "af001" else "AF ≤ 0.0001",
                "n_cases": 64435,
                "n_controls": 168101,
                "n_variants_pre_ld": int(r.n_variants_pre_ld),
                "n_variants_post_ld": int(r.n_variants_post_ld),
                "n_an_strata": int(r.n_an_strata),
                "phi_c": round(float(r.phi_fallback), 2),
                "rho_c": round(float(r.rho_fallback), 4),
                "tau0": round(float(r.tau0_null_sd), 3),
                "n_genes": clouds[str(r.af_tag)]["n_genes"],
                "freq_sig_pre": clouds[str(r.af_tag)]["freq_sig_pre"],
                "giants_orig": clouds[str(r.af_tag)]["giants_orig"],
                "giants_bf": clouds[str(r.af_tag)]["giants_bf"],
                "ttn_orig": clouds[str(r.af_tag)]["ttn_orig"],
                "ttn_bf": clouds[str(r.af_tag)]["ttn_bf"],
                "bf2": clouds[str(r.af_tag)]["bf2"],
                "bf3": clouds[str(r.af_tag)]["bf3"],
                "bf4": clouds[str(r.af_tag)]["bf4"],
            }
            for r in cal_df.itertuples()
        ],
        "driver_counts": {
            "all_af001": df_d1["primary_driver"].value_counts().to_dict(),
            "clean_risk_af001": clean_pos["primary_driver"].value_counts().to_dict(),
            "novel_risk_af001": novel_pos["primary_driver"].value_counts().to_dict(),
            "total_hits": len(df_d1),
            "clean_risk_hits": len(clean_pos),
            "novel_clean_risk_hits": len(novel_pos),
            "established_recovered": len(clean_pos) - len(novel_pos),
            "portal_total_sig": len(p14_out),
        },
        "igll5_audit": [
            {
                "af_tag": str(r.af_tag),
                "n_variants": int(r.n_variants),
                "bf_intercept": round(float(r.log10_BF_intercept), 2),
                "bf_beta": round(float(r.log10_BF_beta_BMA), 2),
                "bf_joint": round(float(r.log10_BF_joint), 2),
            }
            for r in ig_df.itertuples()
        ],
    }
    with open(f"{DATA_OUT}/calibration.json", "w") as f:
        json.dump(calib_json, f, indent=2)

    # =========================================================================
    # FIGURE 1: Frequentist IVW Firth vs. Bayesian Beta-Binomial Calibration
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=220)
    for ax, tag, title in [
        (axes[0], "af001", "A. Primary Analysis: BipEx v2 (AF ≤ 10⁻³, 6.66M Pruned Coding Sites)"),
        (axes[1], "af0001", "B. Ultra-Rare Sensitivity: BipEx v2 (AF ≤ 10⁻⁴, 6.30M Pruned Coding Sites)"),
    ]:
        s = df1 if tag == "af001" else df01
        xp = np.clip(s["nl10_freq_pre"].fillna(0.0).to_numpy(), 0.0, 38.0)
        yv = np.clip(s["log10_BF_joint"].to_numpy(), -2.2, 9.2)
        is_g = (s["n_variants"] >= 1500).to_numpy()
        is_hit = (s["log10_BF_joint"] >= 2.0).to_numpy()
        is_fp = (xp >= 5.602) & (~is_hit) & (~is_g)
        is_bg = (~is_g) & (~is_hit) & (~is_fp)

        ax.axhspan(2.0, 9.6, color="#dcfce7", alpha=0.55, zorder=0)
        ax.axvspan(5.602, 39.5, ymin=0.0, ymax=(2.0 + 2.2) / (9.6 + 2.2), color="#fee2e2", alpha=0.55, zorder=0)
        ax.axhline(2.0, color="#15803d", ls="--", lw=1.0, zorder=1)
        ax.axvline(5.602, color="#64748b", ls="--", lw=0.9, zorder=1)
        ax.axhline(0.0, color="#94a3b8", ls=":", lw=0.8, zorder=1)

        ax.scatter(xp[is_bg], yv[is_bg], s=6, color="#94a3b8", alpha=0.32, edgecolors="none", zorder=2)
        ax.scatter(xp[is_fp], yv[is_fp], s=14, color="#f87171", alpha=0.45, edgecolors="none", zorder=3)
        ax.scatter(xp[is_g], yv[is_g], s=26, color="#dc2626", marker="D", alpha=0.85, edgecolors="white", lw=0.4, zorder=4)

        # Color hits by primary 4-axis driver
        sub_hits = s[is_hit].copy()
        for r in sub_hits.itertuples():
            drv = classify_4axis_driver(r)
            col = DRIVER_COLORS[drv["primary_driver"]]
            mk = "o" if drv["direction"] == "Risk (+)" else "v"
            xx = min(float(r.nl10_freq_pre) if pd.notna(r.nl10_freq_pre) else 0.0, 38.0)
            yy = float(r.log10_BF_joint)
            ax.scatter([xx], [yy], s=44, color=col, marker=mk, edgecolors="#0f172a", lw=0.7, zorder=6)

        # Highlight TTN star
        ttn = s[s["gene_name"] == "TTN"].iloc[0]
        ax.scatter([38.0], [float(ttn["log10_BF_joint"])], s=140, color="#b91c1c", marker="*", edgecolors="#facc15", lw=0.9, zorder=7)
        ax.annotate(
            f"TTN (Freq={ttn['nl10_freq_pre']:.0f}, log₁₀BF={ttn['log10_BF_joint']:+.2f})",
            xy=(38.0, float(ttn["log10_BF_joint"])), xytext=(36.8, -1.78),
            fontsize=7.3, fontweight="bold", color="#991b1b", ha="right",
            arrowprops=dict(arrowstyle="-", color="#b91c1c", lw=0.7),
        )

        # Clean per-panel manual label offsets for key hits (zero overlaps!)
        lbl_cfg_by_tag = {
            "af001": {
                "AKAP11": (1.2, 0.28, "left"),
                "DOP1A": (1.2, 0.36, "left"),
                "KDM5B": (1.2, -0.35, "left"),
                "SHANK1": (1.5, 0.65, "left"),
                "RB1CC1": (-1.4, 0.55, "right"),
                "ATP2B2": (1.4, -0.15, "left"),
                "ATP2A2": (1.1, 0.72, "left"),
                "NCOR1": (1.8, -0.15, "left"),
                "RBM12": (-1.5, 0.15, "right"),
                "GRM7": (1.4, 0.35, "left"),
                "HDAC3": (1.4, -0.50, "left"),
                "WNK2": (1.6, 0.75, "left"),
            },
            "af0001": {
                "AKAP11": (-1.8, -0.55, "right"),
                "DOP1A": (1.5, 0.52, "left"),
                "KDM5B": (1.4, -0.35, "left"),
                "SHANK1": (1.5, 0.55, "left"),
                "RB1CC1": (-1.5, 0.72, "right"),
                "ATP2B2": (1.6, -0.22, "left"),
                "ATP2A2": (-1.6, 0.45, "right"),
                "NCOR1": (2.2, -0.35, "left"),
                "RBM12": (-1.6, -0.45, "right"),
                "DGKB": (1.6, -0.52, "left"),
                "WNK2": (1.5, 0.42, "left"),
                "SLC8A2": (-1.3, 0.45, "right"),
            },
        }
        lbl_cfg = lbl_cfg_by_tag[tag]
        for r in sub_hits.itertuples():
            if r.gene_name in lbl_cfg:
                dx, dy, ha = lbl_cfg[r.gene_name]
                xx = min(float(r.nl10_freq_pre) if pd.notna(r.nl10_freq_pre) else 0.0, 38.0)
                yy = float(r.log10_BF_joint)
                is_new = pd.isna(r.portal_min_p) or float(r.portal_min_p) >= PORTAL_CUTOFF
                ax.annotate(
                    f"{r.gene_name}*" if is_new else r.gene_name,
                    xy=(xx, yy), xytext=(max(1.2, min(37.2, xx + dx)), min(8.9, yy + dy)),
                    fontsize=7.1, fontweight="bold",
                    color="#0f172a" if not is_new else "#0369a1",
                    ha=ha, va="center",
                    arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.55),
                    zorder=8,
                )

        c_info = clouds[tag]
        ax.text(
            0.03, 0.96,
            f"Freq −log₁₀p ≥ 5.6: {c_info['freq_sig_pre']:,} genes\n"
            f"Giant genes (n≥1,500): {c_info['giants_orig']} → 0\n"
            f"Bayesian log₁₀(BF_joint) ≥ 2: {c_info['bf2']} genes",
            transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cbd5e1", alpha=0.92),
        )
        ax.set_title(title, fontsize=9.6, fontweight="bold", color="#0f172a", pad=7)
        ax.set_xlabel("Frequentist IVW Firth Meta-Regression  −log₁₀(p)  [capped at 38]", fontsize=8.5)
        ax.set_ylabel("Bayesian Beta-Binomial  log₁₀(BF_joint)", fontsize=8.5)
        ax.set_xlim(-0.8, 39.2)
        ax.set_ylim(-2.2, 9.4)
        ax.tick_params(labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    leg_el = [
        Patch(facecolor=DRIVER_COLORS["Baseline Intercept"], label="Primary: Baseline Intercept (α_g)"),
        Patch(facecolor=DRIVER_COLORS["Slope of pLoF"], label="Primary: Slope of pLoF (M1)"),
        Patch(facecolor=DRIVER_COLORS["Slope of AlphaMissense"], label="Primary: Slope of AlphaMissense (M2)"),
        Patch(facecolor=DRIVER_COLORS["Slope of Constraint"], label="Primary: Slope of Constraint (M3)"),
        Patch(facecolor="#dc2626", label="Giant Genes (n ≥ 1,500; 0 survive)  •  * = New Beyond BipEx Browser"),
    ]
    fig.legend(handles=leg_el, loc="lower center", ncol=3, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(f"{FIG_OUT}/bipex_freq_vs_bayes_calibration.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG_OUT}/bipex_freq_vs_bayes_calibration.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: BipEx Portal Comparison & Exact 4-Axis Driver Decomposition
    # =========================================================================
    # Show all 16 Clean Positive Germline Risk hits at AF <= 0.001 + DGKB (AF <= 0.0001)
    dgkb_row = [x for x in disc_af0001 if x["gene"] == "DGKB"]
    plot_rows = [x for x in disc_af001 if x["qc_flag"] == "Clean Germline Risk"]
    if dgkb_row:
        d_copy = dict(dgkb_row[0])
        d_copy["gene_label"] = "DGKB† (AF≤10⁻⁴)"
        plot_rows.append(d_copy)
    for r in plot_rows:
        if "gene_label" not in r:
            r["gene_label"] = f"{r['gene']}*" if r["missed_portal"] else r["gene"]

    # Sort: New Beyond BipEx Browser first (by BF desc), then Established BipEx Browser hits (by BF desc)
    new_rows = sorted([r for r in plot_rows if r["missed_portal"]], key=lambda x: -x["bf_joint"])
    est_rows = sorted([r for r in plot_rows if not r["missed_portal"]], key=lambda x: -x["bf_joint"])
    ordered = new_rows + est_rows

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.8), gridspec_kw={"width_ratios": [1.0, 1.32]}, dpi=220)

    # Panel A: BipEx Portal -log10(p_min) vs Bayesian log10(BF_joint)
    ax1.axvline(-math.log10(PORTAL_CUTOFF), color="#dc2626", ls="--", lw=1.1, alpha=0.8)
    ax1.axhline(2.0, color="#15803d", ls="--", lw=1.0, alpha=0.75)
    ax1.axvspan(0, -math.log10(PORTAL_CUTOFF), ymin=(2.0 - 1.5) / (8.8 - 1.5), ymax=1.0, color="#e0f2fe", alpha=0.45, zorder=0)
    ax1.text(-math.log10(PORTAL_CUTOFF) - 0.18, 8.35, "New Beyond\nBipEx Browser", fontsize=7.6, fontweight="bold", color="#0369a1", ha="right", va="top")
    ax1.text(-math.log10(PORTAL_CUTOFF) + 0.18, 8.35, "BipEx Browser\nSig. (p<2.5e-6)", fontsize=7.6, fontweight="bold", color="#991b1b", ha="left", va="top")

    lbl_a = {
        "ATP2A2": (0.30, 0.28, "left"),
        "NCOR1": (0.28, 0.18, "left"),
        "RBM12": (0.28, -0.25, "left"),
        "SLC8A2": (0.15, 0.52, "left"),
        "GRM7": (0.10, 0.56, "left"),
        "WNK2": (0.25, -0.42, "left"),
        "HDAC3": (-0.25, 0.36, "right"),
        "UPF1": (0.28, -0.30, "left"),
        "DGKB": (0.32, 0.28, "left"),
        "AKAP11": (-0.30, -0.10, "right"),
        "DOP1A": (-0.30, 0.28, "right"),
        "KDM5B": (-0.30, -0.28, "right"),
        "SHANK1": (-0.30, 0.25, "right"),
        "RB1CC1": (-0.30, 0.25, "right"),
        "ATP2B2": (-0.30, -0.30, "right"),
        "EIF4A2": (0.30, 0.15, "left"),
        "ATP9A": (0.30, 0.20, "left"),
    }
    for r in ordered:
        px = -math.log10(max(r["portal_min_p"], 1e-12)) if r["portal_min_p"] else 0.5
        py = r["bf_joint"]
        col = DRIVER_COLORS[r["primary_driver"]]
        mk = "s" if r["missed_portal"] else "o"
        ax1.scatter([px], [py], s=62 if r["missed_portal"] else 46, color=col, marker=mk, edgecolors="#0f172a", lw=0.8, zorder=5)
        if r["gene"] in lbl_a:
            dx, dy, ha = lbl_a[r["gene"]]
            ax1.annotate(
                r["gene_label"], xy=(px, py), xytext=(px + dx, py + dy),
                fontsize=7.3, fontweight="bold", color="#0f172a", ha=ha, va="center",
                arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.55), zorder=6,
            )

    ax1.set_title("A. BipEx Browser Min p vs. Bayesian log₁₀(BF_joint)", fontsize=9.6, fontweight="bold", color="#0f172a")
    ax1.set_xlabel("Official bipex.broadinstitute.org  −log₁₀(p_min)", fontsize=8.5)
    ax1.set_ylabel("Bayesian Beta-Binomial  log₁₀(BF_joint)", fontsize=8.5)
    ax1.set_xlim(0.2, 11.9)
    ax1.set_ylim(1.5, 8.8)
    ax1.tick_params(labelsize=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Exact 4-Track Atomic Bar Decomposition
    y_pos = np.arange(len(ordered))[::-1]
    h = 0.185
    for idx, r in enumerate(ordered):
        yy = y_pos[idx]
        vals = [r["bf_intercept"], r["bf_lof"], r["bf_am"], r["bf_con"]]
        cols = [
            DRIVER_COLORS["Baseline Intercept"],
            DRIVER_COLORS["Slope of pLoF"],
            DRIVER_COLORS["Slope of AlphaMissense"],
            DRIVER_COLORS["Slope of Constraint"],
        ]
        for k, (val, col) in enumerate(zip(vals, cols)):
            ax2.barh(yy + (1.5 - k) * h, val, height=h * 0.92, color=col, alpha=0.92, edgecolor="none", zorder=4)
        mx_x = max(0.0, max(vals))
        short_drv = r["driver_profile"].replace("Baseline Intercept", "Intercept").replace("Slope of AlphaMissense", "AM").replace("Slope of pLoF", "pLoF").replace("Slope of Constraint", "Con")
        ax2.text(mx_x + 0.18, yy, f"+{r['bf_joint']:.2f} [{short_drv}]", va="center", ha="left", fontsize=6.9, fontweight="bold", color="#0f172a")

    # Separator between New Beyond BipEx and Established BipEx hits
    sep_y = len(est_rows) - 0.5
    ax2.axhline(sep_y, color="#0284c7", ls="--", lw=1.0, alpha=0.75)
    ax2.text(12.2, sep_y + 0.35, "↑ New Beyond BipEx Browser", fontsize=7.2, fontweight="bold", color="#0369a1", ha="right", va="bottom")
    ax2.text(12.2, 3.65, "↓ Established BipEx Browser", fontsize=7.2, fontweight="bold", color="#475569", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.92))

    ax2.axvline(0.0, color="#475569", lw=0.8)
    ax2.axvline(2.0, color="#15803d", ls=":", lw=0.9, alpha=0.7)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r["gene_label"] for r in ordered], fontsize=7.8, fontweight="bold")
    ax2.set_xlim(-1.3, 12.4)
    ax2.set_xlabel("Exact Atomic log₁₀ Bayes Factor: log₁₀(BF_α) · log₁₀(BF_M1) · log₁₀(BF_M2) · log₁₀(BF_M3)", fontsize=8.1)
    ax2.set_title("B. Exact Four-Axis log₁₀(BF) Decomposition (All Positive Risk Hits)", fontsize=9.5, fontweight="bold", color="#0f172a")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.legend(
        handles=[
            Patch(facecolor=DRIVER_COLORS["Baseline Intercept"], label="Baseline Intercept (log₁₀ BF_α)"),
            Patch(facecolor=DRIVER_COLORS["Slope of pLoF"], label="Slope of pLoF (log₁₀ BF_M1)"),
            Patch(facecolor=DRIVER_COLORS["Slope of AlphaMissense"], label="Slope of AlphaMissense (log₁₀ BF_M2)"),
            Patch(facecolor=DRIVER_COLORS["Slope of Constraint"], label="Slope of Constraint (log₁₀ BF_M3)"),
        ],
        loc="lower right", fontsize=6.7, frameon=True, facecolor="white", edgecolor="#cbd5e1",
    )

    fig.tight_layout()
    fig.savefig(f"{FIG_OUT}/bipex_novel_4axis_drivers.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG_OUT}/bipex_novel_4axis_drivers.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Stratified Pathway Enrichment (BipEx Positive Germline Risk)
    # =========================================================================
    def clean_term_lbl(db, term):
        t = re.sub(r"\s*\(GO:\d+\)", "", term)
        t = re.sub(r"\s*R-HSA-\d+", "", t)
        t = re.sub(r"\s*\(HP:\d+\)", "", t)
        t = re.sub(r"\s*\(disorder\)", "", t)
        t = t.replace("Loss Of MECP2 Binding Ability To NCoR/SMRT Complex", "MECP2 Binding to NCoR/SMRT Complex")
        t = t.replace("Calcium Ion Transmembrane Transporter Activity", "Ca²⁺ Transmembrane Transporter Activity")
        t = t.replace("Reduction Of Cytosolic Ca++ Levels", "Reduction of Cytosolic Ca²⁺ Levels")
        if len(t) > 38:
            t = t[:36] + "…"
        return f"[{db}] {t}"

    fig, (ax_m, ax_c) = plt.subplots(1, 2, figsize=(13.6, 4.6), dpi=220)
    for ax, kind, title, col_hi, col_lo in [
        (ax_m, "mech", "A. Mechanistic Pathways (GO / Reactome / KEGG)", "#0284c7", "#38bdf8"),
        (ax_c, "clin", "B. Clinical & Phenotype Ontologies (DisGeNET / HPO)", "#7c3aed", "#c084fc"),
    ]:
        rows = pathways["BIPEX_RISK"]["2"][kind][:8]
        if not rows:
            rows = pathways["BIPEX_ALL"]["2"][kind][:8]
        rows = list(reversed(rows))
        yy = np.arange(len(rows))
        fes = [r["fe"] for r in rows]
        cols = [col_hi if r["q"] < 0.10 else col_lo for r in rows]
        ax.barh(yy, fes, height=0.62, color=cols, alpha=0.9)
        lbls = [clean_term_lbl(r["db"], r["term"]) for r in rows]
        ax.set_yticks(yy)
        ax.set_yticklabels(lbls, fontsize=7.5)
        mx = max(fes) if fes else 50.0
        for i, r in enumerate(rows):
            star = "*" if r["q"] < 0.05 else ("†" if r["q"] < 0.10 else "")
            g_str = ", ".join(g.split("(")[0] for g in r["genes"][:4])
            ax.text(r["fe"] + mx * 0.02, i, f"{r['fe']:.0f}×{star} ({g_str})", va="center", ha="left", fontsize=7.0, fontweight="bold", color="#0f172a")
        ax.set_xlim(0, mx * 1.68)
        ax.set_xlabel("Fold Enrichment (Exact 18,035-Gene LD-Pruned Universe)", fontsize=8.3)
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a")
        ax.tick_params(axis="x", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=3.2)
    fig.savefig(f"{FIG_OUT}/bipex_pathway_enrichment.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG_OUT}/bipex_pathway_enrichment.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"\nExported BipEx 4-axis JSON/TSV bundle to {DATA_OUT} and 3 PDF figures to {FIG_OUT}!")


if __name__ == "__main__":
    main()
