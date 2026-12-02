#!/usr/bin/env python3
"""
Generate Publication Figures 4 and 5 for the Bipolar Disorder Bayesian
Beta-Binomial Meta-Regression Manuscript (BipEx v2).
"""
import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse
from matplotlib.gridspec import GridSpec

ROOT = pathlib.Path("/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression")
FIG_DIR = ROOT / "manuscript/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.0,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#334155",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#0F172A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "mathtext.default": "regular",
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
})

COL_NAVY = "#0F2942"
COL_INT = "#0284C7"
COL_LOF = "#DC2626"
COL_AM = "#D97706"
COL_CON = "#7C3AED"
COL_GREEN = "#059669"
COL_SLATE = "#64748B"


def panel_tag(ax, letter, x=-0.12, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="top", ha="left", color="#0F172A")


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.75)


def or_and_ci(ac_case, ac_ctrl, r0):
    """Exact log-OR and 95% Wald/Haldane CI relative to exposure ratio r0 = AN_case/AN_ctrl."""
    cc = max(float(ac_case), 0.5)
    ct = max(float(ac_ctrl), 0.5)
    or_v = (cc / ct) / r0
    se = np.sqrt(1.0 / cc + 1.0 / ct)
    lo = np.exp(np.log(or_v) - 1.96 * se)
    hi = np.exp(np.log(or_v) + 1.96 * se)
    return or_v, lo, hi


# =========================================================================
# FIGURE 4: Variant-Level Anatomy of the Three BipEx Portal Blind Spots
# =========================================================================
def build_fig4():
    df = pd.read_parquet(ROOT / "data/bipex_coding_af001_ldpruned_r005.parquet")
    target_genes = ["ATP2A2", "HDAC3", "SLC8A2", "RBM12", "DGKB", "WNK2", "GRM7", "NCOR1", "TMUB2"]
    sub = df[df["gene_name"].isin(target_genes)].copy()
    sub["is_plof"] = sub["consequence"].isin(
        ["stop_gained", "frameshift_variant", "splice_donor_variant", "splice_acceptor_variant"]
    )
    sub["mp"] = sub["missense_passing"].astype(str).str.lower().isin(["true", "1", "yes"])
    sub["am"] = pd.to_numeric(sub["am_pathogenicity"], errors="coerce").fillna(
        pd.to_numeric(sub["alpha_missense"], errors="coerce")
    )

    fig = plt.figure(figsize=(11.4, 7.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.02], width_ratios=[1.12, 1.0],
                  wspace=0.28, hspace=0.40, left=0.068, right=0.98, top=0.935, bottom=0.085)

    # --- Panel a: Blind Spot 1 — Continuous AlphaMissense OR Gradients ---
    ax_a = fig.add_subplot(gs[0, 0])
    clean_axes(ax_a)
    panel_tag(ax_a, "a", x=-0.13, y=1.09)

    bins = [(-0.1, 0.34, "Benign\n(<0.34)"), (0.34, 0.56, "Ambig.\n(0.34–0.56)"),
            (0.56, 0.85, "Pathog.\n(0.56–0.85)"), (0.85, 1.01, "High-path.\n(≥0.85)")]
    grad_genes = [
        ("HDAC3", COL_LOF, "o", -0.14),
        ("ATP2A2", COL_AM, "s", -0.07),
        ("SLC8A2", COL_INT, "^", 0.00),
        ("DGKB", COL_GREEN, "D", 0.07),
        ("RBM12", COL_CON, "P", 0.14),
    ]

    ax_a.axhline(1.0, color="#64748B", ls="--", lw=0.9, zorder=1)
    ax_a.axvspan(1.55, 3.45, color="#FFFBEB", alpha=0.8, zorder=0)
    ax_a.text(2.5, 4.78, "Pathogenic missense gradient (AM ≥ 0.56)", ha="center", va="top",
              fontsize=7.0, fontweight="bold", color="#92400E")

    for g, col, mk, dx in grad_genes:
        sg = sub[sub["gene_name"] == g]
        mis = sg[~sg["is_plof"]]
        r0 = sg["an_case"].mean() / sg["an_ctrl"].mean()
        xs, ys, ylo, yhi = [], [], [], []
        for bi, (lo, hi, _) in enumerate(bins):
            b = mis[(mis["am"] > lo) & (mis["am"] <= hi)]
            ov, lv, hv = or_and_ci(b["ac_case"].sum(), b["ac_ctrl"].sum(), r0)
            xs.append(bi + dx)
            ys.append(ov)
            ylo.append(ov - lv)
            yhi.append(hv - ov)
        lbl = f"{g}†" if g == "DGKB" else f"{g}*"
        ax_a.errorbar(xs, ys, yerr=[ylo, yhi], fmt=f"-{mk}", color=col, lw=1.6, ms=5.2,
                      capsize=2.2, elinewidth=0.95, alpha=0.92, label=lbl, zorder=4)

    ax_a.set_xticks(range(4))
    ax_a.set_xticklabels([b[2] for b in bins], fontsize=7.5, fontweight="bold")
    ax_a.set_ylim(0.35, 5.05)
    ax_a.set_ylabel("Empirical case-enrichment OR (95% CI)")
    ax_a.set_title("Blind spot 1: stepwise AlphaMissense risk gradients", pad=8)
    ax_a.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_a.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.0)

    # --- Panel b: Fraction of Pathogenic Missense Sites (AM >= 0.56) Discarded by BipEx Masks ---
    ax_b = fig.add_subplot(gs[0, 1])
    clean_axes(ax_b)
    panel_tag(ax_b, "b", x=-0.14, y=1.09)

    drop_genes = ["WNK2", "GRM7", "RBM12", "DGKB", "SLC8A2", "UPF1", "ATP2A2", "HDAC3"]
    # Need UPF1 too
    upf1 = df[df["gene_name"] == "UPF1"].copy()
    upf1["is_plof"] = upf1["consequence"].isin(["stop_gained", "frameshift_variant", "splice_donor_variant", "splice_acceptor_variant"])
    upf1["mp"] = upf1["missense_passing"].astype(str).str.lower().isin(["true", "1", "yes"])
    upf1["am"] = pd.to_numeric(upf1["am_pathogenicity"], errors="coerce").fillna(pd.to_numeric(upf1["alpha_missense"], errors="coerce"))
    sub_all = pd.concat([sub, upf1], ignore_index=True)

    kept_pcts, drop_pcts, ann_txt = [], [], []
    for g in drop_genes:
        sg = sub_all[(sub_all["gene_name"] == g) & (~sub_all["is_plof"]) & (sub_all["am"] >= 0.56)]
        tot = len(sg)
        kept = int(sg["mp"].sum())
        dropped = tot - kept
        kp = 100.0 * kept / max(tot, 1)
        dp = 100.0 * dropped / max(tot, 1)
        kept_pcts.append(kp)
        drop_pcts.append(dp)
        tag = " (mis_p=NA)" if kept == 0 else ""
        ann_txt.append(f"{dropped}/{tot} dropped ({dp:.0f}%){tag}")

    y_pos = np.arange(len(drop_genes))[::-1]
    ax_b.barh(y_pos, kept_pcts, height=0.62, color="#10B981", edgecolor="white", label="Kept in BipEx missense mask")
    ax_b.barh(y_pos, drop_pcts, left=kept_pcts, height=0.62, color="#FB7185", alpha=0.88, edgecolor="white",
              label="Discarded by BipEx MPC cutoff")

    for yi, kp, dp, txt in zip(y_pos, kept_pcts, drop_pcts, ann_txt):
        ax_b.text(101.5, yi, txt, va="center", ha="left", fontsize=6.8, fontweight="bold",
                  color="#BE123C" if dp >= 90 else "#334155")

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([f"{g}†" if g == "DGKB" else f"{g}*" for g in drop_genes],
                         fontsize=7.6, fontweight="bold", color=COL_INT)
    ax_b.set_xlim(0, 182)
    ax_b.set_ylim(-1.65, 7.65)
    ax_b.set_xticks([0, 25, 50, 75, 100])
    ax_b.set_xlabel("Share of pathogenic missense sites (AM ≥ 0.56, %)")
    ax_b.set_title("Pathogenic missense variants dropped by BipEx masks", pad=8)
    ax_b.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
                fontsize=6.4, bbox_to_anchor=(0.48, 0.01))

    # --- Panel c: Blind Spot 2 — Empty Missense Masks (WNK2 & GRM7) ---
    ax_c = fig.add_subplot(gs[1, 0])
    clean_axes(ax_c)
    panel_tag(ax_c, "c", x=-0.13, y=1.09)

    # Dual gradient trajectories for WNK2 (AM bins) and GRM7 (HMM Constraint prob_0 bins)
    sg_wnk = sub[(sub["gene_name"] == "WNK2") & (~sub["is_plof"])]
    r0_wnk = sg_wnk["an_case"].mean() / sg_wnk["an_ctrl"].mean()
    wnk_y, wnk_lo, wnk_hi = [], [], []
    for lo, hi, _ in bins:
        b = sg_wnk[(sg_wnk["am"] > lo) & (sg_wnk["am"] <= hi)]
        ov, lv, hv = or_and_ci(b["ac_case"].sum(), b["ac_ctrl"].sum(), r0_wnk)
        wnk_y.append(ov); wnk_lo.append(ov - lv); wnk_hi.append(hv - ov)

    sg_grm = sub[sub["gene_name"] == "GRM7"]
    r0_grm = sg_grm["an_case"].mean() / sg_grm["an_ctrl"].mean()
    con_bins = [(-0.1, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01)]
    grm_y, grm_lo, grm_hi = [], [], []
    for lo, hi in con_bins:
        b = sg_grm[(sg_grm["prob_0"] > lo) & (sg_grm["prob_0"] <= hi)]
        ov, lv, hv = or_and_ci(b["ac_case"].sum(), b["ac_ctrl"].sum(), r0_grm)
        grm_y.append(ov); grm_lo.append(ov - lv); grm_hi.append(hv - ov)

    x_q = np.arange(4)
    ax_c.axhline(1.0, color="#64748B", ls="--", lw=0.9)
    ax_c.errorbar(x_q - 0.08, wnk_y, yerr=[wnk_lo, wnk_hi], fmt="-o", color=COL_AM, lw=2.0, ms=6.0,
                  capsize=2.8, label="WNK2* — AlphaMissense gradient ($\\log_{10}M_2 = +3.19$)")
    ax_c.errorbar(x_q + 0.08, grm_y, yerr=[grm_lo, grm_hi], fmt="-s", color=COL_CON, lw=2.0, ms=5.8,
                  capsize=2.8, label="GRM7* — HMM constraint prob_0 ($\\log_{10}M_3 = +1.34$)")

    # Value callouts on peak bins
    ax_c.annotate("WNK2 AM ≥ 0.85:\nOR = 1.65 (98/144)\nBipEx mis_p = NA",
                  xy=(3 - 0.08, wnk_y[3]), xytext=(0.70, 0.42),
                  fontsize=6.5, fontweight="bold", color="#92400E",
                  bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFFBEB", edgecolor=COL_AM, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=COL_AM, lw=0.95, connectionstyle="arc3,rad=0.14"))
    ax_c.annotate("GRM7 prob_0 ≥ 0.50:\nOR = 2.45 (33/33)\nBipEx mis_p = NA",
                  xy=(2 + 0.08, grm_y[2]), xytext=(0.05, 3.35),
                  fontsize=6.5, fontweight="bold", color="#5B21B6",
                  bbox=dict(boxstyle="round,pad=0.24", facecolor="#FAF5FF", edgecolor=COL_CON, lw=0.7),
                  arrowprops=dict(arrowstyle="->", color=COL_CON, lw=0.95))

    ax_c.set_xticks(x_q)
    ax_c.set_xticklabels(["Tier 1\n(Benign / Low)", "Tier 2\n(Moderate)", "Tier 3\n(Pathog. / High)", "Tier 4\n(Extreme)"],
                         fontsize=7.3, fontweight="bold")
    ax_c.set_ylim(0.28, 5.15)
    ax_c.set_ylabel("Empirical case-enrichment OR (95% CI)")
    ax_c.set_title("Blind spot 2: zero missense tested on BipEx (WNK2 & GRM7)", pad=8)
    ax_c.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.0, 1.00), frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.7)

    # --- Panel d: Blind Spot 3 — Mask Dilution in NCOR1 (Intronic Splice) & TMUB2 (AF Masking) ---
    ax_d = fig.add_subplot(gs[1, 1])
    clean_axes(ax_d)
    panel_tag(ax_d, "d", x=-0.14, y=1.09)

    # Grouped horizontal odds-ratio bars comparing Dilute BipEx PTV mask vs Clean Exonic / Ultra-Rare pLoF!
    cats = [
        "NCOR1*\nBipEx PTV mask\n(32 case / 69 ctrl)",
        "NCOR1*\nStrictly exonic pLoF\n(19 case / 4 ctrl)",
        "TMUB2†\nAll AF ≤ 10⁻³ pLoF\n(61 case / 142 ctrl)",
        "TMUB2†\nUltra-rare AF ≤ 10⁻⁴\n(31 case / 19 ctrl)",
    ]
    # Exact ORs computed with r0 = 0.4107 (NCOR1) and 0.4110 (TMUB2)
    ors = [
        (32.0 / 69.0) / 0.4107,   # 1.13
        (19.0 / 4.0) / 0.4107,    # 11.56
        (61.0 / 142.0) / 0.4110,  # 1.05
        (31.0 / 19.0) / 0.4110,   # 3.97
    ]
    colors_d = ["#94A3B8", COL_LOF, "#94A3B8", COL_INT]
    y_d = np.array([3.3, 2.35, 1.0, 0.05])

    bars = ax_d.barh(y_d, ors, height=0.62, color=colors_d, edgecolor="#0F172A", lw=0.65)
    ax_d.axvline(1.0, color="#64748B", ls="--", lw=0.9)

    notes_d = [
        "OR = 1.13  (BipEx p = 0.028;\n+55 ctrl from 2 intronic splices)",
        "OR = 11.6  ($\\log_{10}M_1 = +4.71$;\n$\\log_{10}\\mathrm{BF}_{\\mathrm{joint}} = +3.54$)",
        "OR = 1.05  ($\\log_{10}\\mathrm{BF} = +0.70$;\n1 frameshift 30/123 at AF 3.6e-4)",
        "OR = 3.97  ($\\log_{10}M_1 = +3.55$;\n$\\log_{10}\\mathrm{BF}_{\\mathrm{joint}} = +2.58$)",
    ]
    for yi, ov, nt, col in zip(y_d, ors, notes_d, colors_d):
        tx = ov + 0.35 if ov < 8 else ov - 0.35
        ha = "left" if ov < 8 else "right"
        tc = "white" if ov >= 8 else ("#0F172A" if col != "#94A3B8" else "#475569")
        ax_d.text(tx, yi, nt, va="center", ha=ha, fontsize=6.6, fontweight="bold" if col != "#94A3B8" else "normal", color=tc)

    ax_d.axhline(1.68, color="#CBD5E1", ls="-", lw=0.8)
    ax_d.set_yticks(y_d)
    ax_d.set_yticklabels(cats, fontsize=7.0, fontweight="bold")
    ax_d.set_xlim(0, 12.8)
    ax_d.set_xlabel("Empirical pLoF case-enrichment odds ratio (OR)")
    ax_d.set_title("Blind spot 3: intronic splice dilution & frequency masking", pad=8)
    ax_d.grid(True, axis="x", color="#E2E8F0", lw=0.6)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_blindspot_anatomy.{ext}", dpi=260)
    plt.close(fig)
    print("Saved fig4_blindspot_anatomy.pdf/png")


# =========================================================================
# FIGURE 5: Pathway Convergence + Integrated Biological & Pharmacological Model
# =========================================================================
def build_fig5():
    pw = json.loads((ROOT / "public/data/pathways.json").read_text())

    fig = plt.figure(figsize=(11.4, 7.6))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[0.92, 1.38], hspace=0.30,
                  left=0.055, right=0.985, top=0.955, bottom=0.03)

    # --- Panel a: Stratified Exact-Universe + Variant-Count-Matched Pathway Enrichment ---
    gs_top = gs[0].subgridspec(1, 2, width_ratios=[1.48, 0.92], wspace=0.28)
    ax_a = fig.add_subplot(gs_top[0, 0])
    clean_axes(ax_a)
    ax_a.text(-0.56, 1.09, "a", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold", va="top")

    # Selected top mechanistic pathways across log10 BF >= 2 and >= 3
    rows_pw = [
        ("GO:MF  P-type Ca²⁺ transporter (log₁₀BF ≥ 3)", 515.3, 240.3, 0.0055, "ATP2B2, ATP2A2*", COL_AM, True),
        ("Reactome  MECP2–NCoR/SMRT complex",           450.8, 200.5, 0.0131, "NCOR1*, HDAC3* (100% new)", COL_LOF, True),
        ("GO:MF  P-type Ca²⁺ transporter (log₁₀BF ≥ 2)", 322.0, 128.7, 0.0097, "ATP2B2, ATP2A2*", COL_AM, True),
        ("Reactome  Reduction of cytosolic Ca²⁺",        250.5, 124.2, 0.0157, "ATP2A2*, SLC8A2* (100% new)", COL_INT, True),
        ("GO:BP  Excitable / cardiac conduction",        169.1,  84.5, 0.0034, "ATP2B2, ATP2A2*, SLC8A2*", COL_AM, True),
        ("GO:MF  Ca²⁺ transmembrane transporter",         52.0,  23.9, 0.0097, "ATP2B2, ATP2A2*, SLC8A2*", COL_AM, True),
        ("KEGG  Thyroid hormone signaling",               29.4,  20.7, 0.0348, "ATP2A2*, NCOR1*, HDAC3* (100% new)", COL_CON, True),
        ("GO:CC  Asymmetric synapse",                     27.3,  20.2, 0.0567, "SHANK1, SLC8A2*, GRM7*", COL_GREEN, False),
    ]
    y_pw = np.arange(len(rows_pw))[::-1]

    for yi, (lbl, fe, fe_vc, qv, gstr, col, fdr05) in zip(y_pw, rows_pw):
        ax_a.plot([fe_vc, fe], [yi, yi], color=col, lw=2.2, alpha=0.8, zorder=2)
        ax_a.scatter([fe_vc], [yi], s=36, facecolor="white", edgecolors=col, lw=1.3, zorder=3,
                     label="Variant-count-matched FE" if yi == y_pw[0] else None)
        ax_a.scatter([fe], [yi], s=58, color=col, edgecolor="#0F172A", lw=0.6, zorder=4,
                     label="Exact-universe FE (M = 18,034)" if yi == y_pw[0] else None)
        star = "*" if fdr05 else ""
        ax_a.text(fe * 1.13, yi, f"{fe:.0f}× (q={qv:.3f}{star})  ·  {gstr}",
                  va="center", ha="left", fontsize=6.5, fontweight="bold" if fdr05 else "normal",
                  color="#0F172A" if fdr05 else "#475569")

    ax_a.set_xscale("log")
    ax_a.set_xlim(12, 24000)
    ax_a.set_yticks(y_pw)
    ax_a.set_yticklabels([r[0] for r in rows_pw], fontsize=7.0, fontweight="bold")
    ax_a.set_xlabel("Fold enrichment (log scale; exact-universe & variant-count-matched)")
    ax_a.set_title("Exact-universe pathway convergence (10 pathways at FDR < 0.05)", pad=8)
    ax_a.grid(True, axis="x", color="#E2E8F0", lw=0.6)
    ax_a.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.6)
    ax_a.set_position([0.315, 0.59, 0.43, 0.345])

    # --- Panel b (top-right): Threshold Tightening Across log10 BF >= 2, 3, 4 ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    clean_axes(ax_b)
    ax_b.set_position([0.795, 0.59, 0.185, 0.345])
    ax_b.text(-0.24, 1.09, "b", transform=ax_b.transAxes, fontsize=12.5, fontweight="bold", va="top")

    # Show enrichment tightening as threshold increases:
    # P-type Ca2+ pump: 322x (BF>=2) -> 515.3x (BF>=3)
    # Postsynaptic density: 27.3x (BF>=2) -> 42.0x (BF>=4, 50.4x at 10^-4)
    # Thyroid hormone: 29.4x (BF>=2) -> 31.4x (BF>=3)
    x_t = np.array([2, 3, 4])
    ax_b.plot([2, 3], [322.0, 515.3], "-o", color=COL_AM, lw=2.2, ms=6.2, label="P-type Ca²⁺ pumps\n(ATP2B2, ATP2A2*)")
    ax_b.plot([2, 3], [29.4, 31.4], "-s", color=COL_CON, lw=1.9, ms=5.5, label="Thyroid hormone\n(ATP2A2*, NCOR1*, HDAC3*)")
    ax_b.plot([2, 4], [27.3, 42.0], "-^", color=COL_GREEN, lw=1.9, ms=5.8, label="Postsynaptic density\n(SHANK1, ATP2B2, GRM7*)")
    ax_b.scatter([2], [450.8], s=64, marker="D", color=COL_LOF, edgecolors="#0F172A", lw=0.7, zorder=5,
                 label="NCoR1*–HDAC3*\n(451×, q = 0.013)")

    ax_b.text(3.04, 545, "515×\n(q=0.0055)", fontsize=6.4, fontweight="bold", color=COL_AM, va="center")
    ax_b.text(2.12, 468, "451×", fontsize=6.4, fontweight="bold", color=COL_LOF, va="center")
    ax_b.text(3.92, 49, "42× (50× at 10⁻⁴)", fontsize=6.1, fontweight="bold", color=COL_GREEN, ha="right")

    ax_b.set_yscale("log")
    ax_b.set_xlim(1.7, 4.35)
    ax_b.set_ylim(14, 1150)
    ax_b.set_xticks([2, 3, 4])
    ax_b.set_xticklabels(["≥ 2\n(n=16)", "≥ 3\n(n=10)", "≥ 4\n(n=6)"], fontsize=7.1, fontweight="bold")
    ax_b.set_xlabel(r"$\log_{10}(\mathrm{BF}_{\mathrm{joint}})$ stratum")
    ax_b.set_ylabel("Fold enrichment (log)")
    ax_b.set_title("Stratum tightening", pad=8)
    ax_b.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_b.legend(loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True,
                facecolor="white", edgecolor="#CBD5E1", fontsize=5.7, labelspacing=0.45)

    # --- Panel c (full bottom): Integrated Cortical Neuron & Pharmacological Convergence Model ---
    ax_c = fig.add_subplot(gs[1])
    ax_c.set_position([0.025, 0.02, 0.955, 0.495])
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(0, 48)
    ax_c.axis("off")
    ax_c.text(0.0, 1.03, "c", transform=ax_c.transAxes, fontsize=12.5, fontweight="bold", va="top")
    ax_c.text(2.4, 46.8,
              "Integrated neurobiological and pharmacological convergence of new (*) and established BipEx v2 Bipolar Disorder risk genes",
              fontsize=9.4, fontweight="bold", color=COL_NAVY, va="top")

    # Background compartment containers (4 crisp biological zones spanning synapse -> cytoplasm/ER -> nucleus)
    zones = [
        (0.6, 3.4, 23.2, 40.2, "#F0FDF4", "#10B981", "1. PRESYNAPTIC & SYNAPTIC E/I"),
        (25.2, 3.4, 24.4, 40.2, "#FFFBEB", "#D97706", "2. NEURONAL Ca²⁺ CLEARANCE TRIAD"),
        (51.0, 3.4, 23.4, 40.2, "#EFF6FF", "#0284C7", "3. LITHIUM & mRNA SURVEILLANCE"),
        (75.8, 3.4, 23.6, 40.2, "#FFF1F2", "#BE123C", "4. NUCLEAR VALPROATE COMPLEX"),
    ]
    for x, y, w, h, bg, ec, title in zones:
        ax_c.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.3",
            facecolor=bg, edgecolor=ec, lw=1.2
        ))
        ax_c.add_patch(FancyBboxPatch(
            (x, y + h - 4.4), w, 4.4, boxstyle="round,pad=0.25,rounding_size=1.0",
            facecolor=ec, edgecolor=ec, lw=0.4
        ))
        ax_c.text(x + w / 2.0, y + h - 2.2, title, ha="center", va="center",
                  fontsize=7.2, fontweight="bold", color="white")

    def gene_pill(ax, cx, cy, w, h, name, subtxt, is_new=True, accent=COL_INT):
        fc = "#FFFFFF" if not is_new else "#F0F9FF"
        ec = accent if is_new else "#475569"
        lw = 1.45 if is_new else 0.95
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2.0, cy - h / 2.0), w, h, boxstyle="round,pad=0.18,rounding_size=0.8",
            facecolor=fc, edgecolor=ec, lw=lw, zorder=3
        ))
        ax.text(cx, cy + h * 0.16, name, ha="center", va="center", fontsize=7.6,
                fontweight="bold", color=accent if is_new else "#1E293B", zorder=4)
        ax.text(cx, cy - h * 0.21, subtxt, ha="center", va="center", fontsize=6.15,
                color="#334155", zorder=4)

    def drug_badge(ax, cx, cy, w, h, text, bg="#1E293B", fg="white"):
        ax.add_patch(FancyBboxPatch(
            (cx - w / 2.0, cy - h / 2.0), w, h, boxstyle="round,pad=0.18,rounding_size=1.1",
            facecolor=bg, edgecolor=bg, lw=0.8, zorder=5
        ))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=6.8, fontweight="bold", color=fg, zorder=6)

    # --- Zone 1: Presynaptic & Synaptic E/I ---
    gene_pill(ax_c, 12.2, 33.5, 20.6, 6.4, "GRM7*  (mGluR7 · +2.39)",
              "Presynaptic autoreceptor; constrains\nglutamate release (mis_p = NA)", True, COL_CON)
    gene_pill(ax_c, 12.2, 23.8, 20.6, 6.6, "WNK2*  (Cl⁻ Kinase · +2.33)",
              "Phosphorylates SPAK/OSR1 → KCC2/NKCC1\nSets cortical $\\mathrm{GABA}_\\mathrm{A}$ E/I polarity", True, COL_AM)
    gene_pill(ax_c, 12.2, 14.0, 20.6, 6.2, "SHANK1  (PSD Scaffold · +4.32)",
              "Postsynaptic density organizer\n(Asymmetric synapse 27× w/ GRM7, SLC8A2)", False, "#475569")
    ax_c.text(12.2, 5.8, "Cortical E/I balance &\nsynaptic plasticity", ha="center", va="center",
              fontsize=6.6, style="italic", fontweight="bold", color="#065F46")

    # --- Zone 2: Neuronal Ca2+ Clearance Triad ---
    gene_pill(ax_c, 37.4, 33.5, 21.8, 6.6, "ATP2B2  (PMCA2 · +4.19)",
              "Plasma membrane high-affinity Ca²⁺ pump\nEstablished BipEx hit (p = 1.3×10⁻¹¹)", False, COL_AM)
    gene_pill(ax_c, 37.4, 23.6, 21.8, 6.8, "SLC8A2*  (NCX2 · +2.43)",
              "Brain Na⁺/Ca²⁺ exchanger; high-capacity\npresynaptic Ca²⁺ extrusion (AM +3.13)", True, COL_INT)
    gene_pill(ax_c, 37.4, 13.5, 21.8, 6.8, "ATP2A2*  (SERCA2 · +3.92)",
              "ER Ca²⁺ sequestration; Darier disease &\nPGC GWAS locus (AM +2.89, Int +1.49)", True, COL_AM)
    drug_badge(ax_c, 37.4, 5.4, 21.4, 3.8, "169×–515× Ca²⁺ Triad (FDR q = 0.0034)", bg="#B45309")

    # --- Zone 3: Lithium Signaling & mRNA Surveillance ---
    gene_pill(ax_c, 62.7, 34.0, 20.8, 6.2, "DGKB†  (DAG Kinase β · +2.37)",
              "Terminates IP₃/DAG/PKC signaling;\nKO mice: lithium-responsive mania", True, COL_GREEN)
    gene_pill(ax_c, 62.7, 25.0, 20.8, 5.6, "AKAP11  (GSK3β Anchor · +8.08)",
              "Binds GSK3β (established PTV hit)", False, "#475569")
    drug_badge(ax_c, 62.7, 19.2, 18.0, 3.2, "THERAPY: LITHIUM  (IP₃/DAG & GSK3β)", bg="#0369A1")
    gene_pill(ax_c, 62.7, 11.4, 20.8, 6.2, "RBM12* (+3.45)  &  UPF1* (+2.02)",
              "Familial psychosis RNA-binding & NMD\n(+ EIF4A2 +3.18 mRNA translation)", True, COL_INT)
    ax_c.text(62.7, 4.9, "Post-transcriptional mRNA QC &\nER homeostasis (TMUB2† +2.58)", ha="center", va="center",
              fontsize=6.2, style="italic", fontweight="bold", color="#075985")

    # --- Zone 4: Nuclear Valproate & Thyroid Hormone Epigenetic Complex ---
    gene_pill(ax_c, 87.6, 33.8, 21.0, 6.4, "NCOR1*  (Corepressor · +3.54)",
              "Pure exonic pLoF (19 vs 4, OR = 11.6;\nlog₁₀M1 = +4.71; DAD activates HDAC3)", True, COL_LOF)
    gene_pill(ax_c, 87.6, 24.3, 21.0, 6.4, "HDAC3*  (Deacetylase · +2.15)",
              "Obligate catalytic partner of NCOR1\n(AM ≥ 0.85 OR = 3.28; InsP₄ glued)", True, COL_LOF)
    drug_badge(ax_c, 87.6, 17.5, 20.4, 3.3, "THERAPY: VALPROATE  (HDAC3 Inhibitor)", bg="#9F1239")
    drug_badge(ax_c, 87.6, 12.6, 20.4, 3.2, "AXIS: THYROID HORMONE T₃/T₄  (29×)", bg="#6D28D9")
    ax_c.text(87.6, 6.2, "451× NCoR/SMRT complex (q = 0.013)\n100% NEW · pairs w/ KDM5B (+6.55)",
              ha="center", va="center", fontsize=6.4, fontweight="bold", color="#881337")

    # Cross-module mechanistic arrows connecting pathways!
    # 1. Presynaptic GRM7/WNK2 -> Ca2+ Triad (depolarization / excitability)
    ax_c.add_patch(FancyArrowPatch((23.9, 28.0), (25.4, 28.0), arrowstyle="-|>,head_length=5,head_width=3",
                                   color="#475569", lw=1.4, zorder=6))
    # 2. Ca2+ Triad (ATP2A2) <-> IP3/DAG/DGKB (ER Ca2+ release)
    ax_c.add_patch(FancyArrowPatch((49.6, 33.5), (51.8, 33.5), arrowstyle="<|-|>,head_length=4.5,head_width=2.8",
                                   color="#047857", lw=1.3, zorder=6))
    # 3. IP3/InsP4 bridge from DGKB/Lithium -> HDAC3-NCOR1 (Ins(1,4,5,6)P4 intermolecular glue!)
    ax_c.add_patch(FancyArrowPatch((73.4, 33.0), (76.5, 27.0), arrowstyle="-|>,head_length=5,head_width=3",
                                   color="#9F1239", lw=1.35, ls="--", connectionstyle="arc3,rad=-0.15", zorder=6))
    ax_c.text(75.0, 34.4, "InsP₄", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#9F1239",
              bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="#FECDD3", lw=0.5), zorder=8)
    # 4. Thyroid hormone axis routed cleanly ALONG BOTTOM CORRIDOR (never crossing text!)
    ax_c.plot([87.6, 87.6, 37.4, 37.4], [3.3, 2.05, 2.05, 3.3],
              color="#6D28D9", lw=1.35, ls=":", zorder=6)
    ax_c.add_patch(FancyArrowPatch((37.4, 2.2), (37.4, 3.65), arrowstyle="-|>,head_length=4.5,head_width=2.8",
                                   color="#6D28D9", lw=1.35, zorder=7))
    ax_c.text(62.7, 2.05, "Thyroid hormone T₃/T₄ transcriptional & SERCA2 axis (29×, q = 0.035)",
              ha="center", va="center", fontsize=6.0, fontweight="bold", color="#6D28D9",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#DDD6FE", lw=0.65), zorder=8)

    # Compact key at bottom
    ax_c.text(50.0, 0.05,
              "Accent-bordered cards (*) = 8 NEW primary BipEx hits (AF ≤ 10⁻³);  † = ultra-rare sensitivity (AF ≤ 10⁻⁴);  gray = established;  all scores are log₁₀(BF_joint).",
              ha="center", va="bottom", fontsize=6.4, color="#475569")

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig5_pathway_and_biology_model.{ext}", dpi=260)
    plt.close(fig)
    print("Saved fig5_pathway_and_biology_model.pdf/png")


if __name__ == "__main__":
    build_fig4()
    build_fig5()
