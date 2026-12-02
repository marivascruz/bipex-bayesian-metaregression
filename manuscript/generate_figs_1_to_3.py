#!/usr/bin/env python3
"""
Generate Publication Figures 1, 2, and 3 for the Bipolar Disorder Bayesian
Beta-Binomial Meta-Regression Manuscript (BipEx v2).
100% focused on Bayesian Beta-Binomial Meta-Regression and comparison with BipEx v2.
"""
import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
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
    "axes.labelsize": 8.3,
    "axes.labelweight": "bold",
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.0,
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
COL_INT = "#0284C7"     # Baseline Intercept (cerulean)
COL_LOF = "#DC2626"     # Slope of pLoF (crimson)
COL_AM = "#D97706"      # Slope of AlphaMissense (amber)
COL_CON = "#7C3AED"     # Slope of Constraint (violet)
COL_CTRL = "#64748B"    # Control-enriched / neutral
COL_GREEN = "#059669"   # Accent emerald
COL_NEWBG = "#F0F9FF"   # Soft sky highlight

DRIVER_COLORS = {
    "Baseline Intercept": COL_INT,
    "Slope of pLoF": COL_LOF,
    "Slope of AlphaMissense": COL_AM,
    "Slope of Constraint": COL_CON,
}

DRIVER_SHORT = {
    "Baseline Intercept": "Baseline intercept",
    "Slope of pLoF": "Slope of pLoF",
    "Slope of AlphaMissense": "Slope of AlphaMissense",
    "Slope of Constraint": "Slope of constraint",
}


def panel_tag(ax, letter, x=-0.11, y=1.08):
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=12, fontweight="bold", va="top", ha="left", color="#0F172A"
    )


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=3.5, width=0.75)


def load_data():
    res = pd.read_csv(ROOT / "results/bipex_bayesian_betabinom_vs_freq_r005.tsv", sep="\t")
    disc1 = json.loads((ROOT / "public/data/discoveries_4axis.json").read_text())
    disc4 = json.loads((ROOT / "public/data/discoveries_af0001_sensitivity.json").read_text())
    portal14 = json.loads((ROOT / "public/data/bipex_portal_14_comparison.json").read_text())
    gpos = pd.read_csv(ROOT / "manuscript/gene_positions.tsv", sep="\t")
    return res, disc1, disc4, portal14, gpos


# =========================================================================
# FIGURE 1: Workflow Schematic + Length-Invariant Bayesian Calibration + Severity Geometry
# =========================================================================
def build_fig1(res, disc1):
    fig = plt.figure(figsize=(11.2, 6.95))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.94, 1.18], hspace=0.38, wspace=0.27,
                  left=0.065, right=0.975, top=0.95, bottom=0.085)

    # --- Panel a: Full-width Analytical Workflow Schematic ---
    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 32)
    ax_a.axis("off")
    ax_a.text(-0.025, 1.07, "a", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold", va="top")
    ax_a.text(0.5, 30.6, "Pseudocount-free Bayesian Beta-Binomial Meta-Regression workflow on BipEx v2 (64,435 cases vs. 168,101 controls)",
              fontsize=9.5, fontweight="bold", color=COL_NAVY, va="top")

    steps = [
        (0.5, 17.8, "#EFF6FF", "#1D4ED8", "1. Strictly Coding Universe",
         "32.13M BipEx v2 meta rows\n→ 6.73M coding (AF ≤ 10⁻³)\n• Synonymous & splice_region\n  100% excluded; IGLL5 audited"),
        (20.6, 17.8, "#F0FDF4", "#047857", "2. Within-Gene LD Pruning",
         "Ephemeral UKB exome |r| > 0.05\nMAC-ordered greedy pruning\n→ 6,657,621 independent sites\n• 18,035 genes ($n_g \\geq 25$)"),
        (40.7, 17.8, "#FFFBEB", "#B45309", "3. Exposure & Overdispersion",
         "646 ($\\mathrm{AN}_{1}, \\mathrm{AN}_{0}$) strata\nEmpirical-Bayes ridge ($\\kappa = 25$)\n• Exact Bernoulli at $m_i = 1$\n• Cohort $\\hat{\\phi}_c = 18.72$ ($\\hat{\\rho} = 0.051$)"),
        (60.8, 17.8, "#FAF5FF", "#6D28D9", "4. Laplace BMA & log₁₀ BF",
         "$\\theta_i = \\alpha_g + \\beta_{\\mathrm{LoF}}x_{\\mathrm{LoF}}$\n     $+ \\beta_{\\mathrm{AM}}x_{\\mathrm{AM}} + \\beta_{\\mathrm{con}}x_{\\mathrm{con}}$\n• $M_1$–$M_7 \\times \\sigma \\in \\{0.25, 0.5, 1.0\\}$\n• Omnibus $\\log_{10}\\mathrm{BF}_{\\mathrm{joint}} \\geq 2.0$"),
        (80.9, 18.6, "#FFF1F2", "#BE123C", "5. 4-Axis Driver Attribution",
         "Atomic $\\log_{10}\\mathrm{BF}$ decomposition:\n($\\log_{10}\\mathrm{BF}_\\alpha, M_1, M_2, M_3$)\n• 0 / 291 giant genes survive\n• 8 NEW Bipolar hits + DGKB†"),
    ]

    y0, bh = 3.2, 23.0
    for idx, (x0, bw, bg, ec, title, body) in enumerate(steps):
        box = FancyBboxPatch(
            (x0, y0), bw, bh, boxstyle="round,pad=0.35,rounding_size=1.2",
            facecolor=bg, edgecolor=ec, linewidth=1.25
        )
        ax_a.add_patch(box)
        hdr = FancyBboxPatch(
            (x0, y0 + bh - 5.3), bw, 5.3, boxstyle="round,pad=0.35,rounding_size=1.0",
            facecolor=ec, edgecolor=ec, linewidth=0.5
        )
        ax_a.add_patch(hdr)
        ax_a.text(x0 + bw / 2.0, y0 + bh - 2.65, title, ha="center", va="center",
                  fontsize=7.6, fontweight="bold", color="white")
        ax_a.text(x0 + 0.75, y0 + bh - 6.7, body, ha="left", va="top",
                  fontsize=6.9, linespacing=1.42, color="#1E293B")
        if idx < len(steps) - 1:
            nx0 = steps[idx + 1][0]
            arr = FancyArrowPatch(
                (x0 + bw + 0.45, y0 + bh * 0.48), (nx0 - 0.45, y0 + bh * 0.48),
                arrowstyle="-|>,head_length=5,head_width=3.2",
                color="#475569", linewidth=1.35, mutation_scale=1.0
            )
            ax_a.add_patch(arr)

    ax_a.text(
        50, 0.4,
        r"Exact Beta-Binomial likelihood:   $y_i \mid m_i \sim \mathrm{BetaBinomial}(m_i, \mu_i, \phi_c)$,   "
        r"$\mathrm{logit}(\mu_i) = \ln(\mathrm{AN}_{1,i}/\mathrm{AN}_{0,i}) + d_0 + d_{\mathrm{strat}(i)} + \theta_i$"
        r"   ($\equiv \mathrm{Bernoulli}(\mu_i)$ when $m_i=1$, eliminating singleton bias)",
        ha="center", va="bottom", fontsize=7.5, color="#334155",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.75)
    )

    # --- Panel b: Gene-Length-Invariant Bayesian Calibration across 18,035 genes ---
    ax_b = fig.add_subplot(gs[1, 0])
    clean_axes(ax_b)
    panel_tag(ax_b, "b", x=-0.12, y=1.08)

    s1 = res[res["af_tag"] == "af001"].copy()
    s4 = res[res["af_tag"] == "af0001"].copy()
    edges = [25, 80, 150, 250, 400, 650, 1000, 1500, 2500, 5000, 25000]

    def bin_stats(df_in):
        d = df_in.copy()
        d["ng_bin"] = pd.cut(d["n_variants"], bins=edges)
        return d.groupby("ng_bin", observed=True).agg(
            x_med=("n_variants", "median"),
            med=("log10_BF_joint", "median"),
            q25=("log10_BF_joint", lambda v: np.quantile(v, 0.25)),
            q75=("log10_BF_joint", lambda v: np.quantile(v, 0.75)),
            q95=("log10_BF_joint", lambda v: np.quantile(v, 0.95)),
            q05=("log10_BF_joint", lambda v: np.quantile(v, 0.05)),
        ).reset_index()

    g1 = bin_stats(s1)
    g4 = bin_stats(s4)

    ax_b.set_xscale("log")
    # Background genes lightly plotted
    bg = s1[s1["log10_BF_joint"] < 2.0]
    ax_b.scatter(bg["n_variants"], bg["log10_BF_joint"], s=4.5, color="#CBD5E1", alpha=0.35,
                 edgecolors="none", rasterized=True, zorder=1)
    # Giant gene zone shading (n_g >= 1500)
    ax_b.axvspan(1500, 28000, color="#F8FAFC", alpha=0.85, zorder=0)
    ax_b.axvline(1500, color="#94A3B8", ls=":", lw=0.95, zorder=1)
    ax_b.text(1700, 8.65, "Giant coding genes\n($n_g \\geq 1{,}500$; 0 / 291)",
              fontsize=6.5, fontweight="bold", color="#475569", va="top")

    # 5-95% band and median curves for AF<=1e-3 and AF<=1e-4
    ax_b.fill_between(g1["x_med"], g1["q05"], g1["q95"], color=COL_INT, alpha=0.14, zorder=2,
                      label="5th–95th pct null envelope ($\\mathrm{AF} \\leq 10^{-3}$)")
    ax_b.plot(g1["x_med"], g1["med"], "-o", color=COL_INT, lw=2.0, ms=4.2, zorder=3,
              label="Median $\\log_{10}\\mathrm{BF}_{\\mathrm{joint}}$ ($\\mathrm{AF} \\leq 10^{-3}$)")
    ax_b.plot(g4["x_med"], g4["med"], "--s", color="#0F766E", lw=1.6, ms=3.5, zorder=3,
              label="Median $\\log_{10}\\mathrm{BF}_{\\mathrm{joint}}$ ($\\mathrm{AF} \\leq 10^{-4}$)")

    ax_b.axhline(2.0, color=COL_NAVY, ls="--", lw=1.0, zorder=2)
    ax_b.text(1750, 2.20, r"Discovery cutoff: $\log_{10}\mathrm{BF}_{\mathrm{joint}} \geq 2.0$" + "\n(raw BF ≥ 100)",
              fontsize=6.3, fontweight="bold", color=COL_NAVY, va="bottom")

    # Overlay the 16 positive germline risk discoveries!
    for d in disc1:
        if d["qc_flag"] != "Clean Germline Risk":
            continue
        col = DRIVER_COLORS[d["primary_driver"]]
        mk = "s" if d["missed_portal"] else "o"
        ec = "#0F172A" if d["missed_portal"] else "white"
        ax_b.scatter([d["n_variants"]], [d["bf_joint"]], s=44 if d["missed_portal"] else 36,
                     marker=mk, color=col, edgecolors=ec, lw=0.85, zorder=5)

    # Selective labels on discoveries + TTN
    disc_map = {d["gene"]: d for d in disc1}
    for lbl, (lx, ly, ha) in [
        ("AKAP11", (1120, 8.22, "right")),
        ("DOP1A",  (1450, 7.05, "left")),
        ("KDM5B",  (780,  6.15, "right")),
        ("ATP2A2*", (270, 4.55, "right")),
        ("NCOR1*",  (1600, 4.10, "left")),
        ("RBM12*",  (520,  2.95, "right")),
        ("WNK2*",   (1650, 3.25, "left")),
    ]:
        g = lbl.replace("*", "")
        r = disc_map[g]
        is_new = r["missed_portal"]
        ax_b.annotate(lbl, xy=(r["n_variants"], r["bf_joint"]), xytext=(lx, ly),
                      ha=ha, va="center", fontsize=6.4, fontweight="bold" if is_new else "normal",
                      color=COL_INT if is_new else "#1E293B",
                      arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55))

    ttn = s1[s1["gene_name"] == "TTN"].iloc[0]
    ax_b.scatter([ttn["n_variants"]], [ttn["log10_BF_joint"]], s=76, marker="*",
                 color="#0F2942", edgecolors="white", lw=0.5, zorder=6)
    ax_b.annotate("TTN ($n_g$=21,250)\n$\\log_{10}\\mathrm{BF} = -1.07$",
                  xy=(ttn["n_variants"], ttn["log10_BF_joint"]), xytext=(7500, 0.72),
                  ha="center", fontsize=6.3, fontweight="bold", color=COL_NAVY,
                  bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CBD5E1", lw=0.6),
                  arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=0.85))

    ax_b.set_xlim(22, 28500)
    ax_b.set_ylim(-2.1, 9.0)
    ax_b.set_xlabel(r"LD-pruned rare coding variants per gene, $n_g$ (log scale)")
    ax_b.set_ylabel(r"Bayesian $\log_{10}(\mathrm{BF}_{\mathrm{joint}})$")
    ax_b.set_title("Length-invariant Bayesian null across 18,035 genes", pad=8)
    ax_b.grid(True, which="major", axis="x", color="#E2E8F0", lw=0.6)
    ax_b.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                framealpha=0.95, fontsize=6.3)

    # --- Panel c: Continuous Meta-Regression Geometry vs Discrete BipEx Mask ---
    ax_c = fig.add_subplot(gs[1, 1])
    clean_axes(ax_c)
    panel_tag(ax_c, "c", x=-0.12, y=1.08)

    am_grid = np.linspace(0.01, 0.99, 250)
    x_am = -np.log(1.0 - am_grid)

    ax_c.axvspan(0.56, 0.85, color="#FEF3C7", alpha=0.55, zorder=0)
    ax_c.axvspan(0.85, 0.995, color="#DCFCE7", alpha=0.45, zorder=0)
    ax_c.axvline(0.56, color="#B45309", ls="--", lw=0.9, alpha=0.8)
    ax_c.axvline(0.85, color="#047857", ls="--", lw=0.9, alpha=0.8)

    or_atp2a2 = np.exp(0.262 + 0.248 * (x_am - 0.85))
    or_hdac3 = np.exp(0.407 + 0.307 * (x_am - 1.10))
    or_slc8a2 = np.exp(0.132 + 0.313 * (x_am - 0.95))

    ax_c.plot(am_grid, or_hdac3, color=COL_LOF, lw=2.1, label="HDAC3*  ($\\hat{\\beta}_{\\mathrm{AM}}=+0.31$, $\\hat{\\alpha}=+0.41$)")
    ax_c.plot(am_grid, or_atp2a2, color=COL_AM, lw=2.3, label="ATP2A2* ($\\hat{\\beta}_{\\mathrm{AM}}=+0.25$, $\\hat{\\alpha}=+0.26$)")
    ax_c.plot(am_grid, or_slc8a2, color=COL_INT, lw=2.0, label="SLC8A2* ($\\hat{\\beta}_{\\mathrm{AM}}=+0.31$, pure AM slope)")

    ax_c.scatter([0.17, 0.45, 0.70, 0.93], [1.11, 0.84, 1.24, 2.61], color=COL_AM, edgecolor="white", s=44, zorder=5)
    ax_c.scatter([0.17, 0.45, 0.70, 0.93], [1.07, 1.02, 1.54, 3.28], color=COL_LOF, edgecolor="white", s=44, zorder=5)
    ax_c.scatter([0.17, 0.45, 0.70, 0.93], [0.77, 1.12, 1.12, 2.00], color=COL_INT, edgecolor="white", s=40, zorder=5)

    ax_c.axhline(1.0, color="#64748B", ls=":", lw=0.9)
    ax_c.text(0.28, 3.74, "Benign reference\n(anchors $\\alpha_g$)", ha="center", va="top", fontsize=6.7, color="#475569")
    ax_c.text(0.705, 3.74, "Pathogenic zone\n48–92% dropped\nby BipEx MPC", ha="center", va="top",
              fontsize=6.6, fontweight="bold", color="#92400E")
    ax_c.text(0.92, 0.48, "High-path.\nAM ≥ 0.85", ha="center", va="bottom",
              fontsize=6.5, fontweight="bold", color="#065F46")

    ax_c.set_xlim(0.0, 1.01)
    ax_c.set_ylim(0.35, 3.95)
    ax_c.set_xlabel(r"AlphaMissense pathogenicity score, $p_{\mathrm{AM}}$ ($x_{\mathrm{AM}} = -\ln(1-\tilde{p}_{\mathrm{AM}})$)")
    ax_c.set_ylabel("Case-enrichment odds ratio (OR)")
    ax_c.set_title("Continuous severity slope captures risk missed by hard masks", pad=8)
    ax_c.grid(True, axis="y", color="#E2E8F0", lw=0.6)
    ax_c.legend(loc="upper left", bbox_to_anchor=(0.01, 0.78), frameon=True,
                facecolor="white", edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.6)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_workflow_and_model.{ext}", dpi=260)
    plt.close(fig)
    print("Saved fig1_workflow_and_model.pdf/png")


# =========================================================================
# FIGURE 2: Exome-Wide Manhattan Scan (chr1-chrX) + Direct BipEx v2 Comparison + AF Stability
# =========================================================================
def build_fig2(res, disc1, disc4, portal14, gpos):
    fig = plt.figure(figsize=(11.4, 7.25))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[0.95, 1.15], width_ratios=[1.22, 0.96],
                  wspace=0.25, hspace=0.36, left=0.062, right=0.985, top=0.945, bottom=0.095)

    s1 = res[res["af_tag"] == "af001"].copy()
    s4 = res[res["af_tag"] == "af0001"].copy()
    disc_map = {d["gene"]: d for d in disc1}
    disc4_map = {d["gene"]: d for d in disc4}

    # --- Panel a (Top full-width): Exome-Wide Chromosomal Manhattan Plot of log10(BF_joint) ---
    ax_a = fig.add_subplot(gs[0, :])
    clean_axes(ax_a)
    ax_a.text(-0.048, 1.09, "a", transform=ax_a.transAxes, fontsize=12.5, fontweight="bold", va="top")

    m = s1.merge(gpos[["gene_id", "chr", "pos_mid"]], on="gene_id", how="left")
    chr_order = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
    m = m[m["chr"].isin(chr_order)].copy()
    m["chr_num"] = m["chr"].map({c: i for i, c in enumerate(chr_order)})
    m = m.sort_values(["chr_num", "pos_mid"]).reset_index(drop=True)

    # Compute cumulative genomic coordinate with small inter-chromosome gap
    offsets = {}
    ticks = []
    tick_labels = []
    cur = 0.0
    gap = 2.8e7
    for c in chr_order:
        sub_c = m[m["chr"] == c]
        if len(sub_c) == 0:
            continue
        cmax = float(sub_c["pos_mid"].max())
        offsets[c] = cur
        ticks.append(cur + cmax / 2.0)
        tick_labels.append(c.replace("chr", ""))
        cur += cmax + gap
    m["x_cum"] = m["chr"].map(offsets) + m["pos_mid"]

    # Background points alternating two crisp slate tones
    bg = m[m["log10_BF_joint"] < 2.0]
    for ci, c in enumerate(chr_order):
        bc = bg[bg["chr"] == c]
        col_bg = "#94A3B8" if ci % 2 == 0 else "#CBD5E1"
        ax_a.scatter(bc["x_cum"], bc["log10_BF_joint"], s=5.0, color=col_bg, alpha=0.55,
                     edgecolors="none", rasterized=True, zorder=1)

    ax_a.axhline(2.0, color=COL_NAVY, ls="--", lw=1.0, zorder=2)
    ax_a.axhline(3.0, color="#94A3B8", ls=":", lw=0.75, zorder=1)
    ax_a.text(cur * 0.002, 2.22, r"$\log_{10}\mathrm{BF} = 2.0$ (BF = 100)",
              ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=COL_NAVY)

    # Plot discoveries on Manhattan!
    m_idx = m.set_index("gene_name")
    for d in disc1:
        g = d["gene"]
        if g not in m_idx.index:
            continue
        xv = float(m_idx.loc[g, "x_cum"]) if not isinstance(m_idx.loc[g, "x_cum"], pd.Series) else float(m_idx.loc[g, "x_cum"].iloc[0])
        yv = d["bf_joint"]
        col = DRIVER_COLORS[d["primary_driver"]]
        if d["qc_flag"] == "Clean Germline Risk":
            mk = "s" if d["missed_portal"] else "o"
            ec = "#0F172A" if d["missed_portal"] else "white"
            ax_a.scatter([xv], [yv], s=50 if d["missed_portal"] else 42, marker=mk,
                         color=col, edgecolors=ec, lw=0.95, zorder=5)
        else:
            ax_a.scatter([xv], [yv], s=36, marker="v", facecolor="white", edgecolors=COL_CTRL, lw=1.0, zorder=4)

    # Also plot ultra-rare DGKB† (chr7) and TMUB2† (chr17) at their AF<=1e-4 log10BF as diamonds
    for g_u in ("DGKB", "TMUB2"):
        du = disc4_map[g_u]
        xv = float(m_idx.loc[g_u, "x_cum"]) if not isinstance(m_idx.loc[g_u, "x_cum"], pd.Series) else float(m_idx.loc[g_u, "x_cum"].iloc[0])
        yv = du["bf_joint"]
        col = DRIVER_COLORS[du["primary_driver"]]
        ax_a.scatter([xv], [yv], s=48, marker="D", color=col, edgecolors="#0F172A", lw=0.9, zorder=6)

    # Crisp non-overlapping Manhattan labels for all 16 positive hits + DGKB† + TMUB2†!
    def gx(g):
        v = m_idx.loc[g, "x_cum"]
        return float(v.iloc[0]) if isinstance(v, pd.Series) else float(v)

    man_labels = [
        ("KDM5B",  gx("KDM5B"),  6.55, (gx("KDM5B") + 8e7,   7.15), "left", False),
        ("ATP2B2", gx("ATP2B2"), 4.19, (gx("ATP2B2") - 7e7,  5.05), "right", False),
        ("GRM7*",  gx("GRM7"),   2.39, (gx("GRM7") - 9e7,    3.55), "right", True),
        ("EIF4A2", gx("EIF4A2"), 3.18, (gx("EIF4A2") + 7e7,  3.95), "left", False),
        ("HDAC3*", gx("HDAC3"),  2.15, (gx("HDAC3") + 4e7,   3.30), "left", True),
        ("DOP1A",  gx("DOP1A"),  6.58, (gx("DOP1A") + 7e7,   7.25), "left", False),
        ("DGKB†",  gx("DGKB"),   2.37, (gx("DGKB") + 5e7,    4.30), "left", True),
        ("RB1CC1", gx("RB1CC1"), 4.23, (gx("RB1CC1") + 7e7,  5.35), "left", False),
        ("WNK2*",  gx("WNK2"),   2.33, (gx("WNK2") + 5e7,    3.35), "left", True),
        ("ATP2A2*",gx("ATP2A2"), 3.92, (gx("ATP2A2") - 4e7,  5.55), "right", True),
        ("AKAP11", gx("AKAP11"), 8.08, (gx("AKAP11") + 7e7,  8.15), "left", False),
        ("NCOR1*", gx("NCOR1"),  3.54, (gx("NCOR1") - 9e7,   5.15), "right", True),
        ("TMUB2†", gx("TMUB2"),  2.58, (gx("TMUB2") + 4e7,   6.05), "left", True),
        ("UPF1*",  gx("UPF1"),   2.02, (gx("UPF1") - 3.5e7,  4.05), "right", True),
        ("SHANK1", gx("SHANK1"), 4.32, (gx("SHANK1") + 6e7,  5.70), "left", False),
        ("SLC8A2*",gx("SLC8A2"), 2.43, (gx("SLC8A2") + 8e7,  4.45), "left", True),
        ("RBM12*", gx("RBM12"),  3.45, (gx("RBM12") + 7e7,   3.45), "left", True),
        ("ATP9A",  gx("ATP9A"),  2.18, (gx("ATP9A") + 7e7,   2.25), "left", False),
    ]
    for lbl, px, py, (tx, ty), ha, is_new in man_labels:
        ax_a.annotate(
            lbl, xy=(px, py), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.5, fontweight="bold" if is_new else "normal",
            color=COL_INT if is_new else "#1E293B",
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55)
        )

    ax_a.set_xticks(ticks)
    ax_a.set_xticklabels(tick_labels, fontsize=6.9, fontweight="bold")
    ax_a.set_xlim(-2e7, cur + 1.5e8)
    ax_a.set_ylim(-1.6, 8.95)
    ax_a.set_xlabel("Chromosome")
    ax_a.set_ylabel(r"Bayesian $\log_{10}(\mathrm{BF}_{\mathrm{joint}})$")
    ax_a.set_title("Exome-wide Bayesian Beta-Binomial Meta-Regression scan of BipEx v2 (18,035 protein-coding genes, AF ≤ 10⁻³)", pad=7)

    # --- Panel b (Bottom-left): Direct Head-to-Head Comparison with Official BipEx v2 Browser ---
    ax_b = fig.add_subplot(gs[1, 0])
    clean_axes(ax_b)
    panel_tag(ax_b, "b", x=-0.11, y=1.08)

    ax_b.axvspan(0, 5.602, ymin=(2.0 - (-1.4)) / (9.0 - (-1.4)), ymax=1.0,
                 color=COL_NEWBG, alpha=0.92, zorder=0)
    ax_b.axvline(5.602, color="#475569", ls="--", lw=1.0, zorder=1)
    ax_b.axhline(2.0, color=COL_NAVY, ls="--", lw=1.0, zorder=1)
    ax_b.text(0.22, 8.72, "NEW BEYOND BIPEX v2 BROWSER\n8 primary risk hits + DGKB†, TMUB2†",
              fontsize=6.7, fontweight="bold", color=COL_INT, va="top")
    ax_b.text(5.88, 8.72, "ESTABLISHED BIPEX v2\n9 / 14 recovered at log₁₀BF ≥ 2",
              fontsize=6.6, fontweight="bold", color="#334155", va="top")

    for d in disc1:
        if d["qc_flag"] != "Clean Germline Risk":
            continue
        px = -np.log10(max(d["portal_min_p"], 1e-13))
        py = d["bf_joint"]
        col = DRIVER_COLORS[d["primary_driver"]]
        mk = "s" if d["missed_portal"] else "o"
        ec = "#0F172A" if d["missed_portal"] else "white"
        ax_b.scatter([px], [py], s=50 if d["missed_portal"] else 44, marker=mk,
                     color=col, edgecolors=ec, lw=0.9, zorder=5)

    for g_u in ("DGKB", "TMUB2", "SP4"):
        du = disc4_map[g_u]
        px = -np.log10(max(du["portal_min_p"], 1e-13))
        py = du["bf_joint"]
        col = DRIVER_COLORS[du["primary_driver"]]
        ax_b.scatter([px], [py], s=52, marker="D", color=col, edgecolors="#0F172A", lw=0.95, zorder=6)

    for p in portal14:
        if not p["recovered_bf2"]:
            px = -np.log10(max(p["portal_min_p"], 1e-13))
            py = p["bf_joint_af001"]
            ax_b.scatter([px], [py], s=32, marker="o", facecolor="#E2E8F0", edgecolors="#64748B", lw=0.9, zorder=3)

    pts_b = [
        ("AKAP11", -np.log10(2.333e-11), 8.08, (10.35, 7.35), "center", False),
        ("DOP1A",  -np.log10(9.536e-9),  6.58, (8.65, 7.05), "left", False),
        ("KDM5B",  -np.log10(1.919e-8),  6.55, (7.25, 5.95), "right", False),
        ("SHANK1", -np.log10(1.225e-8),  4.32, (8.30, 5.20), "left", False),
        ("RB1CC1", -np.log10(8.906e-12), 4.23, (11.45, 5.05), "right", False),
        ("ATP2B2", -np.log10(1.340e-11), 4.19, (10.65, 3.25), "right", False),
        ("EIF4A2", -np.log10(3.072e-7),  3.18, (7.05, 3.20), "left", False),
        ("ATP9A",  -np.log10(7.247e-8),  2.18, (7.65, 2.38), "left", False),
        ("SP4†",   -np.log10(1.156e-6),  2.11, (5.92, 1.50), "left", False),
        ("ATP2A2*", -np.log10(4.412e-4), 3.92, (3.45, 4.65), "center", True),
        ("NCOR1*",  -np.log10(0.02803),  3.54, (1.45, 4.38), "center", True),
        ("RBM12*",  -np.log10(1.155e-4), 3.45, (4.35, 3.55), "left", True),
        ("TMUB2†",  -np.log10(0.01099),  2.58, (2.30, 3.22), "center", True),
        ("SLC8A2*", -np.log10(0.01343),  2.43, (1.15, 2.95), "right", True),
        ("GRM7*",   -np.log10(0.1458),   2.39, (0.25, 3.52), "left", True),
        ("WNK2*",   -np.log10(0.06355),  2.33, (0.35, 1.40), "left", True),
        ("DGKB†",   -np.log10(2.558e-3), 2.37, (3.25, 2.55), "left", True),
        ("HDAC3*",  -np.log10(8.775e-6), 2.15, (4.60, 1.40), "center", True),
        ("UPF1*",   -np.log10(0.1055),   2.02, (2.15, 1.38), "center", True),
        ("CUL1",    -np.log10(1.193e-7), 1.30, (7.60, 1.28), "left", False),
        ("TERF2",   -np.log10(6.622e-8), 0.96, (7.80, 0.72), "left", False),
        ("CRACDL",  -np.log10(1.836e-6), 0.15, (6.50, 0.15), "left", False),
        ("EIF4E2",  -np.log10(5.138e-7), -0.55,(6.85, -0.55), "left", False),
        ("FRYL",    -np.log10(1.447e-6), -0.69,(6.00, -1.15), "left", False),
    ]
    for lbl, px, py, (tx, ty), ha, is_new in pts_b:
        is_att = lbl in ("CUL1", "TERF2", "CRACDL", "EIF4E2", "FRYL")
        ax_b.annotate(
            lbl, xy=(px, py), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.5 if not is_att else 6.0,
            fontweight="bold" if is_new else "normal",
            color=COL_INT if is_new else ("#64748B" if is_att else "#1E293B"),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55)
        )

    ax_b.set_xlim(0.0, 11.7)
    ax_b.set_ylim(-1.4, 9.0)
    ax_b.set_xlabel(r"Official BipEx v2 browser $-\log_{10}(p_{\min})$")
    ax_b.set_ylabel(r"Bayesian $\log_{10}(\mathrm{BF}_{\mathrm{joint}})$")
    ax_b.set_title("Head-to-head comparison with BipEx v2 browser (p < 2.5×10⁻⁶)", pad=8)

    # --- Panel c (Bottom-right): AF <= 10^-3 vs AF <= 10^-4 Stability ---
    ax_c = fig.add_subplot(gs[1, 1])
    clean_axes(ax_c)
    panel_tag(ax_c, "c", x=-0.14, y=1.08)

    ax_c.plot([-1.0, 8.8], [-1.0, 8.8], color="#94A3B8", ls=":", lw=1.0, zorder=1)
    ax_c.axhline(2.0, color=COL_NAVY, ls="--", lw=0.85, alpha=0.65, zorder=1)
    ax_c.axvline(2.0, color=COL_NAVY, ls="--", lw=0.85, alpha=0.65, zorder=1)

    ax_c.fill_between([2.0, 4.2], -1.0, 2.0, color="#F1F5F9", alpha=0.85, zorder=0)
    ax_c.text(6.60, 0.72, "Control-enriched (−)\ncollapse at 10⁻⁴\n(all 5 drop < 2.0)", ha="center", va="center",
              fontsize=6.3, fontweight="bold", color=COL_CTRL,
              bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6))

    s1_idx = s1.set_index("gene_name")
    s4_idx = s4.set_index("gene_name")
    shown = list(disc1)
    for extra in ("DGKB", "TMUB2", "SP4"):
        d_ex = dict(disc4_map[extra])
        d_ex["bf_joint_af001_true"] = float(s1_idx.loc[extra, "log10_BF_joint"])
        shown.append(d_ex)

    for d in shown:
        g = d["gene"]
        xv = d.get("bf_joint_af001_true", d["bf_joint"])
        yv = float(s4_idx.loc[g, "log10_BF_joint"])
        col = DRIVER_COLORS[d["primary_driver"]]
        if d["qc_flag"] == "Clean Germline Risk":
            mk = "D" if g in ("DGKB", "TMUB2", "SP4") else ("s" if d["missed_portal"] else "o")
            ec = "#0F172A" if (d["missed_portal"] or g in ("DGKB", "TMUB2")) else "white"
            ax_c.scatter([xv], [yv], s=46 if d["missed_portal"] else 38, marker=mk,
                         color=col, edgecolors=ec, lw=0.85, zorder=5)
        else:
            ax_c.scatter([xv], [yv], s=40, marker="v", facecolor="white", edgecolors=COL_CTRL, lw=1.15, zorder=4)

    ann_c = [
        ("AKAP11", (7.8, 8.2), "right", False),
        ("DOP1A",  (6.0, 8.0), "right", False),
        ("KDM5B",  (7.1, 6.5), "left", False),
        ("ATP2A2*", (4.55, 3.45), "left", True),
        ("NCOR1*",  (2.75, 4.55), "right", True),
        ("TMUB2†",  (0.55, 3.25), "left", True),
        ("DGKB†",   (0.75, 2.25), "center", True),
        ("HDAC3*",  (3.85, 2.15), "left", True),
        ("TLR1 (−)", (3.40, 1.15), "left", False),
        ("IRAK2 (−)", (3.10, 0.45), "left", False),
        ("TRIM6-34 (−)", (2.80, -0.25), "left", False),
        ("NHP2 (−)", (1.45, 0.95), "right", False),
    ]
    for lbl, (tx, ty), ha, is_new in ann_c:
        g = lbl.replace("*", "").replace("†", "").replace(" (−)", "").replace("TRIM6-34", "TRIM6-TRIM34")
        xv = float(s1_idx.loc[g, "log10_BF_joint"])
        yv = float(s4_idx.loc[g, "log10_BF_joint"])
        is_neg = "(−)" in lbl
        ax_c.annotate(
            lbl, xy=(xv, yv), xytext=(tx, ty), ha=ha, va="center",
            fontsize=6.4, fontweight="bold" if is_new else "normal",
            color=COL_INT if is_new else (COL_CTRL if is_neg else "#1E293B"),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55)
        )

    ax_c.set_xlim(-0.2, 8.8)
    ax_c.set_ylim(-0.95, 8.75)
    ax_c.set_xlabel(r"Primary $\log_{10}(\mathrm{BF}_{\mathrm{joint}})$ ($\mathrm{AF} \leq 10^{-3}$)")
    ax_c.set_ylabel(r"Ultra-rare $\log_{10}(\mathrm{BF}_{\mathrm{joint}})$ ($\mathrm{AF} \leq 10^{-4}$)")
    ax_c.set_title("Directional stability across AF ≤ 10⁻³ and AF ≤ 10⁻⁴", pad=8)

    handles = [
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=COL_AM, markeredgecolor="#0F172A", ms=6.2, label="New hit (AM slope)"),
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=COL_LOF, markeredgecolor="#0F172A", ms=6.2, label="New hit (pLoF slope)"),
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=COL_CON, markeredgecolor="#0F172A", ms=6.2, label="New hit (Constraint)"),
        plt.Line2D([], [], marker="s", color="w", markerfacecolor=COL_INT, markeredgecolor="#0F172A", ms=6.2, label="New hit (Intercept)"),
        plt.Line2D([], [], marker="o", color="w", markerfacecolor="#475569", markeredgecolor="white", ms=6.2, label="Established BipEx v2 hit"),
        plt.Line2D([], [], marker="D", color="w", markerfacecolor=COL_AM, markeredgecolor="#0F172A", ms=5.8, label="Ultra-rare AF ≤ 10⁻⁴ (†)"),
        plt.Line2D([], [], marker="v", color="w", markerfacecolor="white", markeredgecolor=COL_CTRL, ms=6.0, label="Control-enriched (−)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=6.9,
               columnspacing=0.9, handletextpad=0.35, bbox_to_anchor=(0.52, 0.008))

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_exome_scan_and_bipex2.{ext}", dpi=260)
    plt.close(fig)
    print("Saved fig2_exome_scan_and_bipex2.pdf/png")


# =========================================================================
# FIGURE 3: Four-Axis Atomic log10(BF) Attribution & Architectural Contrast
# =========================================================================
def build_fig3(disc1, disc4):
    fig = plt.figure(figsize=(11.2, 6.45))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.60, 1.02], height_ratios=[0.95, 1.05],
                  wspace=0.28, hspace=0.58, left=0.115, right=0.975, top=0.92, bottom=0.085)

    new_rows = [d for d in disc1 if d["qc_flag"] == "Clean Germline Risk" and d["missed_portal"]]
    est_rows = [d for d in disc1 if d["qc_flag"] == "Clean Germline Risk" and not d["missed_portal"]]
    d4_map = {d["gene"]: d for d in disc4}
    new_rows_all = new_rows + [d4_map["TMUB2"], d4_map["DGKB"]]
    est_rows_all = est_rows + [d4_map["SP4"]]
    ordered = new_rows_all + est_rows_all

    ax_a = fig.add_subplot(gs[:, 0])
    clean_axes(ax_a)
    panel_tag(ax_a, "a", x=-0.19, y=1.045)

    n_rows = len(ordered)
    mat = np.zeros((n_rows, 6))
    for i, r in enumerate(ordered):
        best_multi = max(r["bf_m4"], r["bf_m5"], r["bf_m6"], r["bf_m7"])
        mat[i] = [r["bf_intercept"], r["bf_lof"], r["bf_am"], r["bf_con"], best_multi, r["bf_joint"]]

    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "bf_map", ["#E2E8F0", "#F8FAFC", "#FEF3C7", "#F59E0B", "#EA580C", "#B91C1C"]
    )
    norm = matplotlib.colors.Normalize(vmin=-1.0, vmax=5.5)

    y_coords = [(n_rows - i) + (0.65 if i < len(new_rows_all) else 0.0) for i in range(n_rows)]

    ax_a.add_patch(FancyBboxPatch(
        (-0.55, y_coords[len(new_rows_all) - 1] - 0.48), 6.1, len(new_rows_all),
        boxstyle="round,pad=0.02,rounding_size=0.12", facecolor="#F0F9FF", edgecolor=COL_INT, lw=0.9, zorder=0
    ))

    for i, r in enumerate(ordered):
        y = y_coords[i]
        for j in range(6):
            val = mat[i, j]
            if j == 5:
                cval = np.clip((val - 1.5) / 6.5, 0, 1)
                fc = matplotlib.colors.to_hex(plt.cm.YlGnBu(0.22 + 0.72 * cval))
                tc = "white" if cval > 0.50 else "#0F172A"
            else:
                fc = cmap(norm(np.clip(val, -1.0, 5.5))) if val > 0.0 else "#F1F5F9"
                tc = "white" if val >= 3.2 else ("#0F172A" if val >= 0.8 else "#64748B")
            rect = mpatches.Rectangle((j - 0.44, y - 0.40), 0.88, 0.80, facecolor=fc,
                                      edgecolor="#CBD5E1" if j < 5 else "#0F2942",
                                      lw=0.45 if j < 5 else 0.85, zorder=2)
            ax_a.add_patch(rect)
            txt = f"{val:+.2f}" if val >= 0 else f"−{abs(val):.2f}"
            fw = "bold" if (j == 5 or val >= 1.0) else "normal"
            ax_a.text(j, y, txt, ha="center", va="center", fontsize=6.9, fontweight=fw, color=tc, zorder=3)

        dcol = DRIVER_COLORS[r["primary_driver"]]
        ax_a.scatter([-0.70], [y], s=32, color=dcol, edgecolor="white", lw=0.4, zorder=4, clip_on=False)

    ax_a.text(-0.5, y_coords[0] + 0.72, "NEW BEYOND BIPEX v2 BROWSER  (8 primary AF ≤ 10⁻³  +  TMUB2†, DGKB† at 10⁻⁴)",
              fontsize=7.1, fontweight="bold", color=COL_INT, va="bottom")
    ax_a.text(-0.5, y_coords[len(new_rows_all)] + 0.62, "ESTABLISHED BIPEX v2 BROWSER RECOVERED  (8 primary  +  SP4† at 10⁻⁴)",
              fontsize=7.1, fontweight="bold", color="#334155", va="bottom")

    ylabels = [f"{r['gene']}{'†' if r['gene'] in ('DGKB', 'TMUB2', 'SP4') else ('*' if r['missed_portal'] else '')}" for r in ordered]
    ax_a.set_yticks(y_coords)
    ax_a.set_yticklabels(ylabels, fontsize=7.8)
    for tick, r in zip(ax_a.get_yticklabels(), ordered):
        tick.set_color(COL_INT if r["missed_portal"] else "#1E293B")
        tick.set_fontweight("bold")
    ax_a.tick_params(axis="y", pad=12, length=0)

    col_labels = [
        "Baseline\n$\\log_{10}\\mathrm{BF}_\\alpha$",
        "pLoF\n$\\log_{10}M_1$",
        "AlphaMis.\n$\\log_{10}M_2$",
        "Constraint\n$\\log_{10}M_3$",
        "Best multi\n$\\log_{10}M_{4\\text{–}7}$",
        "Omnibus\n$\\log_{10}\\mathrm{BF}_{\\mathrm{joint}}$",
    ]
    ax_a.set_xticks(range(6))
    ax_a.set_xticklabels(col_labels, fontsize=7.3, fontweight="bold")
    ax_a.xaxis.tick_top()
    ax_a.set_xlim(-0.60, 5.58)
    ax_a.set_ylim(0.35, y_coords[0] + 1.15)
    ax_a.spines["bottom"].set_visible(False)
    ax_a.spines["left"].set_visible(False)
    ax_a.tick_params(axis="x", length=0, pad=5)

    ax_b = fig.add_subplot(gs[0, 1])
    clean_axes(ax_b)
    panel_tag(ax_b, "b", x=-0.16, y=1.12)

    groups = ["Established\nBipEx v2 (n = 8)", "New beyond\nBipEx v2 (n = 8)"]
    order_drv = ["Slope of pLoF", "Slope of AlphaMissense", "Slope of Constraint", "Baseline Intercept"]
    counts = {
        "Slope of pLoF": [6, 1],
        "Slope of AlphaMissense": [1, 5],
        "Slope of Constraint": [0, 1],
        "Baseline Intercept": [1, 1],
    }
    bottom = np.zeros(2)
    x_pos = np.array([0, 1])
    for drv in order_drv:
        pcts = np.array(counts[drv]) / 8.0 * 100.0
        ax_b.bar(x_pos, pcts, bottom=bottom, width=0.52, color=DRIVER_COLORS[drv],
                 edgecolor="white", lw=1.0, label=DRIVER_SHORT[drv])
        for xi, (p, c) in enumerate(zip(pcts, counts[drv])):
            if c > 0:
                ax_b.text(xi, bottom[xi] + p / 2.0, f"{c}/8\n({p:.0f}%)" if p >= 20 else f"{c}/8",
                          ha="center", va="center", fontsize=7.0, fontweight="bold", color="white")
        bottom += pcts

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(groups, fontsize=7.6, fontweight="bold")
    ax_b.set_ylabel("Share of positive risk genes (%)")
    ax_b.set_ylim(0, 114)
    ax_b.set_title("Structural shift in primary discovery drivers", pad=8)
    ax_b.text(0, 103.5, "75% pLoF-led", ha="center", fontsize=7.1, fontweight="bold", color=COL_LOF)
    ax_b.text(1, 103.5, "62.5% AM-led (87.5% β)", ha="center", fontsize=7.1, fontweight="bold", color=COL_AM)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=False, fontsize=6.7,
                columnspacing=0.7, handletextpad=0.32)

    ax_c = fig.add_subplot(gs[1, 1])
    clean_axes(ax_c)
    panel_tag(ax_c, "c", x=-0.16, y=1.10)

    syn_genes = ["RBM12", "ATP2B2", "KDM5B", "GRM7", "SP4", "ATP2A2"]
    syn_data = []
    for g in syn_genes:
        r = next((x for x in disc1 if x["gene"] == g), None) or d4_map[g]
        best_single = max(r["bf_lof"], r["bf_am"], r["bf_con"])
        best_multi = max(r["bf_m4"], r["bf_m5"], r["bf_m6"], r["bf_m7"])
        syn_data.append((g, best_single, best_multi, r["missed_portal"], r["best_slope_model"]))

    y_s = np.arange(len(syn_data))[::-1]
    for yi, (g, bs, bm, is_new, mname) in zip(y_s, syn_data):
        gain = bm - bs
        ax_c.plot([bs, bm], [yi, yi], color=COL_INT if is_new else "#475569", lw=2.3, zorder=2)
        ax_c.scatter([bs], [yi], s=44, facecolor="white", edgecolors="#475569", lw=1.3, zorder=3,
                     label="Best single slope ($M_1$–$M_3$)" if yi == y_s[0] else None)
        ax_c.scatter([bm], [yi], s=54, color=COL_INT if is_new else COL_NAVY, edgecolors="white", lw=0.6, zorder=4,
                     label="Joint multi-slope ($M_4$–$M_7$)" if yi == y_s[0] else None)
        ax_c.text(bm + 0.14, yi, f"+{gain:.2f} ({mname.split()[0]})", va="center", ha="left",
                  fontsize=6.7, fontweight="bold", color=COL_INT if is_new else "#334155")

    ax_c.set_yticks(y_s)
    ax_c.set_yticklabels([f"{g}*" if n else (f"{g}†" if g == "SP4" else g) for g, _, _, n, _ in syn_data],
                         fontsize=7.7, fontweight="bold")
    for tick, (_, _, _, is_new, _) in zip(ax_c.get_yticklabels(), syn_data):
        if is_new:
            tick.set_color(COL_INT)
    ax_c.set_xlim(0.7, 7.15)
    ax_c.set_ylim(-0.6, 5.7)
    ax_c.set_xlabel(r"Slope model $\log_{10}(\mathrm{BF}_\beta)$")
    ax_c.set_title("Multi-axis synergy lifts new & established loci", pad=8)
    ax_c.grid(True, axis="x", color="#E2E8F0", lw=0.6)
    ax_c.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), frameon=True,
                facecolor="white", edgecolor="#CBD5E1", fontsize=6.3)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_four_axis_drivers.{ext}", dpi=260)
    plt.close(fig)
    print("Saved fig3_four_axis_drivers.pdf/png")


if __name__ == "__main__":
    res, disc1, disc4, portal14, gpos = load_data()
    build_fig1(res, disc1)
    build_fig2(res, disc1, disc4, portal14, gpos)
    build_fig3(disc1, disc4)
