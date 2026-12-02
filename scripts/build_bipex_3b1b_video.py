#!/usr/bin/env python3
"""
3Blue1Brown-Style Mathematical Animation & Neural Voiceover Generator for BipEx v2:
"Bayesian Beta-Binomial Meta-Regression Uncovers New Bipolar Disorder Risk Genes
 Missed by the BipEx Browser"

Methodology-First Narrative Arc (8 Scenes, 1920x1080 @ 24 fps H.264 + AAC):
  Part 1: The Meta-Regression Intuition — continuous functional severity vs. discrete BipEx masks
  Part 2: Why Bayesian > Frequentist — pseudocount drift (3,340 FP), sparse MLEs & null heterogeneity
  Part 3: The BipEx v2 Framework — AF <= 0.001 QC, greedy |r| <= 0.05 pruning, 646 AN strata & Beta-Binomial
  Part 4: Exact Laplace Evidence & Four-Axis Attribution — Occam's razor, BMA & atomic drivers
  Part 5: Frequentist vs. Bayesian Exome Calibration — live morph on BipEx v2 (AF <= 10^-3 & AF <= 10^-4)
  Part 6: New BipEx Discoveries I — Neuronal Ca2+ Clearance Triad & NCoR1–HDAC3 Valproate Complex
  Part 7: New BipEx Discoveries II — Familial Psychosis, Glutamate/GABA Polarity, NMD & Lithium Signaling
  Part 8: Biological & Pharmacological Convergence — 451x NCoR/SMRT, 515x Ca2+ Pumps & Mood Stabilizers

Strictly never speaks alphanumeric gene symbols out loud while rendering exact symbols,
parameters, and four-axis driver meters visually on screen.
"""
import os
import re
import sys
import json
import subprocess
import tempfile
import shutil
import math
import asyncio
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

REPO_DIR = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression"
ART_DIR = "/Users/bonanza/.gemini/antigravity/brain/2469b714-7d0e-430c-8918-b79c0c957ef5"
OUT_MP4 = f"{ART_DIR}/bipex_bayesian_betabinom_3b1b_explainer.mp4"
SITE_MP4 = f"{REPO_DIR}/public/video/bipex_bayesian_betabinom_3b1b_explainer.mp4"
CHAPTERS_JSON = f"{REPO_DIR}/public/data/video_chapters.json"

FPS = 24
W_PX, H_PX, DPI = 1920, 1080, 120
VOICE = "en-US-AndrewNeural"
VOICE_RATE = "+3%"

BG_DARK   = "#0b0f19"
BG_PANEL  = "#111827"
BG_CARD   = "#0f172a"
GRID_COL  = "#1e293b"
FG_WHITE  = "#f8fafc"
FG_MUTED  = "#94a3b8"
C_CYAN    = "#58C4DD"   # Baseline Intercept (alpha_g)
C_CORAL   = "#FC6255"   # Slope of pLoF (M1) / Frequentist warnings
C_GOLD    = "#FACC15"   # Slope of AlphaMissense (M2)
C_PURPLE  = "#c084fc"   # Slope of Constraint (M3)
C_EMERALD = "#83C167"   # Bayesian calibration & discovery pass


def smooth(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def ramp(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return smooth((t - t0) / (t1 - t0))


def probe_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ], text=True).strip()
    return float(out)


def fmt_mmss(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 60}:{s % 60:02d}"


def synth_subbeat(text: str, out_wav: str, pad_after: float = 0.30) -> float:
    # Safety assertion: ensure zero alphanumeric gene symbols are ever spoken aloud
    forbidden = re.findall(
        r"\b(?:ATP2A2|ATP2B2|NCOR1|HDAC3|RBM12|SLC8A2|GRM7|WNK2|UPF1|DGKB|AKAP11|DOP1A|"
        r"KDM5B|SHANK1|RB1CC1|EIF4A2|EIF4E2|ATP9A|SP4|TTN|IGLL5|TLR1|IRAK2|TRIM6|TRIM34|"
        r"TRIM38|NHP2|TMUB2|TERF2|CUL1|FRYL|CRACDL|SERCA2|PMCA2|NCX2|KCC2|NKCC1|GSK3B|mGluR7)\b",
        text,
    )
    if forbidden:
        raise ValueError(f"Voiceover contains forbidden spoken gene/protein symbol(s): {forbidden}")

    raw_mp3 = out_wav + ".mp3"
    async def _run():
        comm = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE)
        await comm.save(raw_mp3)

    last_err = None
    for attempt in range(5):
        try:
            asyncio.run(_run())
            if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 100:
                break
        except Exception as e:
            last_err = e
            time.sleep(1.0 + attempt * 0.8)
    else:
        raise RuntimeError(f"edge_tts failed after 5 attempts: {last_err}")

    subprocess.check_call([
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", f"apad=pad_dur={pad_after:.3f}",
        "-ar", "44100", "-ac", "2", out_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_mp3)
    return probe_duration(out_wav)


def concat_wavs(wav_list: list[str], out_wav: str, lead_in: float = 0.20, tail_out: float = 0.45) -> float:
    lead_wav = out_wav + ".lead.wav"
    tail_wav = out_wav + ".tail.wav"
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={lead_in:.3f}", lead_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={tail_out:.3f}", tail_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lst_txt = out_wav + ".txt"
    all_parts = [lead_wav] + wav_list + [tail_wav]
    with open(lst_txt, "w") as f:
        for p in all_parts:
            f.write(f"file '{p}'\n")
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst_txt, "-c", "copy", out_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for p in [lead_wav, tail_wav, lst_txt]:
        if os.path.exists(p):
            os.remove(p)
    return probe_duration(out_wav)


def load_bipex_summary_stats() -> dict:
    with open(f"{REPO_DIR}/public/data/exome_clouds.json") as f:
        clouds = json.load(f)
    with open(f"{REPO_DIR}/public/data/discoveries_4axis.json") as f:
        disc1 = json.load(f)
    with open(f"{REPO_DIR}/public/data/discoveries_af0001_sensitivity.json") as f:
        disc01 = json.load(f)

    drv1 = {d["gene"]: (d["primary_key"], d["direction"] == "Risk (+)") for d in disc1}
    drv01 = {d["gene"]: (d["primary_key"], d["direction"] == "Risk (+)") for d in disc01}

    def pack_pts(tag, drv_lut):
        out = []
        # [gene, xp_plot, xp_raw, bfj, bfi, bfb, b_lof, b_am, b_con, n_var, is_giant, missed_portal]
        for row in clouds[tag]["pts"]:
            g = row[0]
            xp = float(row[1])
            bfj = float(row[3])
            is_g = bool(row[10])
            is_new = bool(row[11])
            pkey, is_pos = drv_lut.get(g, ("none", True))
            out.append((g, min(xp, 35.0), max(min(bfj, 9.2), -2.2), is_g, pkey, is_pos, is_new))
        return out

    return {
        "pts_001": pack_pts("af001", drv1),
        "pts_0001": pack_pts("af0001", drv01),
        "c001": clouds["af001"],
        "c0001": clouds["af0001"],
    }


def new_canvas():
    fig = plt.figure(figsize=(16, 9), dpi=DPI, facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_DARK)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    for gx in range(1, 16):
        ax.plot([gx, gx], [0, 9], color=GRID_COL, lw=0.6, alpha=0.32, zorder=0)
    for gy in range(1, 9):
        ax.plot([0, 16], [gy, gy], color=GRID_COL, lw=0.6, alpha=0.32, zorder=0)
    return fig, ax


def draw_card(ax, x, y, w, h, edge=C_CYAN, fill=BG_PANEL, alpha=0.92, lw=1.8, z=2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor=fill, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=z
    )
    ax.add_patch(p)
    return p


def draw_pill(ax, x, y, txt, edge_col, fill_col="#1e293b", fs=8.8, alpha=1.0, ha="right", z=6):
    ax.text(
        x, y, txt, fontsize=fs, fontweight="bold", color=edge_col,
        ha=ha, va="center", alpha=alpha, zorder=z,
        bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.25", facecolor=fill_col,
                  edgecolor=edge_col, linewidth=1.0, alpha=0.92 * alpha)
    )


def draw_header(ax, step_tag: str, title: str, a: float = 1.0):
    if a <= 0.01:
        return
    fs = 18.8 if len(title) > 72 else (20.4 if len(title) > 62 else 22.8)
    ax.text(0.65, 8.44, step_tag, fontsize=12.4, fontweight="bold", color=C_CYAN, alpha=a, va="center")
    ax.text(0.65, 7.97, title, fontsize=fs, fontweight="bold", color=FG_WHITE, alpha=a, va="center")
    ax.plot([0.65, 15.35], [7.60, 7.60], color=GRID_COL, lw=1.4, alpha=a)


def fig_to_rgb(fig) -> bytes:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    rgb = np.ascontiguousarray(buf[:, :, :3]).tobytes()
    plt.close(fig)
    return rgb


# =========================================================================
# SCENE 1: THE META-REGRESSION INTUITION (Continuous Severity vs Flat Masks)
# =========================================================================
def render_scene_1(t: float, beats: list[float], S: dict) -> bytes:
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.75)
    draw_header(
        ax,
        "PART 1  •  THE GENE-LEVEL META-REGRESSION INTUITION  (BIPEX v2: 64,435 CASES / 168,101 CONTROLS)",
        "From Split Binary Burden Masks to a Continuous Four-Axis Dose-Response Model",
        a0,
    )

    rng = np.random.default_rng(2026)
    n_miss = 40
    x_miss = np.sort(rng.uniform(0.06, 4.45, n_miss))
    y_miss = 0.18 + 0.56 * x_miss + rng.normal(0.0, 0.34, n_miss)
    x_lof = np.array([4.76, 4.90, 5.04, 5.17])
    y_lof = np.array([2.45, 2.95, 2.75, 3.15])

    # LEFT CARD: Discrete Portal Masks (Beat 1)
    a1 = ramp(t, 0.25, 1.25)
    if a1 > 0.01:
        draw_card(ax, 0.60, 2.30, 7.05, 5.02, edge="#475569", alpha=0.92 * a1)
        ax.text(0.95, 6.92, "Discrete Portal Burden Masks (e.g. BipEx Browser)", fontsize=14.6, fontweight="bold", color=C_CORAL, alpha=a1)
        ax.text(0.95, 6.54, "Hard binary cutoffs drop damaging missense or test 0 missense sites", fontsize=10.8, color=FG_MUTED, alpha=a1)

        px0, py0, pw, ph = 1.25, 3.18, 6.05, 3.05
        def sx1(v): return px0 + (v / 5.45) * pw
        def sy1(v): return py0 + ((v + 0.8) / 4.6) * ph

        ax.plot([px0, px0 + pw], [sy1(0.0), sy1(0.0)], color="#475569", ls=":", lw=1.1, alpha=a1)
        ax.plot([px0, px0 + pw], [py0, py0], color="#64748b", lw=1.2, alpha=a1)
        ax.plot([px0, px0], [py0, py0 + ph], color="#64748b", lw=1.2, alpha=a1)

        cut_x = sx1(2.85)
        lof_cut = sx1(4.60)
        ax.add_patch(FancyBboxPatch((px0, py0), cut_x - px0, ph, boxstyle="square,pad=0", facecolor="#475569", edgecolor="none", alpha=0.16 * a1, zorder=2))
        ax.plot([cut_x, cut_x], [py0, py0 + ph], color=C_CORAL, ls="--", lw=1.5, alpha=0.85 * a1, zorder=3)
        ax.plot([lof_cut, lof_cut], [py0, py0 + ph], color=C_CORAL, ls="--", lw=1.5, alpha=0.85 * a1, zorder=3)

        ax.text(px0 + (cut_x - px0) * 0.5, sy1(2.85), "50–92% of AM ≥ 0.56\ndropped by hard masks", fontsize=9.6, fontweight="bold", color=C_CORAL, ha="center", va="center", alpha=a1)

        flat_mean = float(np.mean(y_miss))
        ax.plot([px0 + 0.05, lof_cut - 0.05], [sy1(flat_mean), sy1(flat_mean)], color=C_CORAL, lw=2.4, ls="-", alpha=0.85 * a1, zorder=5)
        ax.text(px0 + 0.14, sy1(flat_mean) - 0.34, "Flat average diluted by benign sites", fontsize=9.4, fontweight="bold", color=C_CORAL, alpha=a1)

        ax.scatter([sx1(v) for v in x_miss], [sy1(v) for v in y_miss], s=42, color="#94a3b8", alpha=0.72 * a1, edgecolors=BG_DARK, linewidths=0.5, zorder=4)
        ax.scatter([sx1(v) for v in x_lof], [sy1(v) for v in y_lof], s=58, color=C_CORAL, marker="s", alpha=0.88 * a1, edgecolors=FG_WHITE, linewidths=0.5, zorder=5)

        ax.text(px0 + (lof_cut - px0) * 0.5, py0 - 0.28, "Truncated Missense Bins (or mis_p = NA)", fontsize=10.0, color=FG_MUTED, ha="center", va="center", alpha=a1)
        ax.text(lof_cut + (px0 + pw - lof_cut) * 0.5, py0 - 0.28, "PTV", fontsize=10.0, fontweight="bold", color=C_CORAL, ha="center", va="center", alpha=a1)
        ax.text(0.88, py0 + ph * 0.5, "Variant Log-Odds", fontsize=10.5, color=FG_MUTED, rotation=90, va="center", ha="center", alpha=a1)

        ax.text(4.12, 2.50, "✕  Discards continuous gradients   •   Vulnerable to intronic splice dilution", fontsize=10.0, fontweight="bold", color=C_CORAL, ha="center", alpha=a1)

    # RIGHT CARD: Continuous 4-Axis Meta-Regression (Beat 2)
    a2 = ramp(t, t1, t1 + 1.1)
    if a2 > 0.01:
        draw_card(ax, 8.05, 2.30, 7.35, 5.02, edge=C_GOLD, alpha=0.92 * a2)
        ax.text(8.40, 6.92, "Gene-Level Meta-Regression: Continuous Severity", fontsize=14.8, fontweight="bold", color=C_GOLD, alpha=a2)
        ax.text(8.40, 6.54, "Every protein-altering coding allele informs one shared log-odds surface", fontsize=10.8, color=FG_MUTED, alpha=a2)

        px0, py0, pw, ph = 8.70, 3.18, 6.35, 3.05
        def sx2(v): return px0 + (v / 5.45) * pw
        def sy2(v): return py0 + ((v + 0.8) / 4.6) * ph

        ax.plot([px0, px0 + pw], [sy2(0.0), sy2(0.0)], color="#475569", ls=":", lw=1.1, alpha=a2)
        ax.plot([px0, px0 + pw], [py0, py0], color="#64748b", lw=1.2, alpha=a2)
        ax.plot([px0, px0], [py0, py0 + ph], color="#64748b", lw=1.2, alpha=a2)

        p_line = ramp(t, t1 + 0.4, t1 + 1.9)
        cols_m = [C_GOLD if xv > 2.2 else C_CYAN for xv in x_miss]
        ax.scatter([sx2(v) for v in x_miss], [sy2(v) for v in y_miss], s=48, c=cols_m, alpha=0.88 * a2, edgecolors=BG_DARK, linewidths=0.5, zorder=4)
        ax.scatter([sx2(v) for v in x_lof], [sy2(v) for v in y_lof], s=64, color=C_CORAL, marker="s", alpha=0.95 * a2, edgecolors=FG_WHITE, linewidths=0.6, zorder=5)

        x_end = 4.50 * p_line
        if x_end > 0.05:
            xs_l = np.linspace(0.0, x_end, 60)
            ys_l = 0.18 + 0.56 * xs_l
            ax.plot([sx2(v) for v in xs_l], [sy2(v) for v in ys_l], color=C_GOLD, lw=3.2, alpha=a2, zorder=6)
            ax.plot([sx2(0.0), sx2(x_end)], [sy2(0.18), sy2(0.18)], color=C_CYAN, ls="--", lw=1.5, alpha=0.75 * a2, zorder=5)
        ax.scatter([sx2(0.0)], [sy2(0.18)], s=70, color=C_CYAN, edgecolors=FG_WHITE, lw=1.0, alpha=a2, zorder=7)
        ax.text(sx2(0.14), sy2(0.18) - 0.26, "Baseline α_g", fontsize=10.2, fontweight="bold", color=C_CYAN, alpha=a2)

        if p_line > 0.7:
            a_lbl = ramp(t, t1 + 1.3, t1 + 2.0)
            ax.text(sx2(2.55), sy2(2.20), "Slope β_AM / β_con", fontsize=10.8, fontweight="bold", color=C_GOLD, rotation=24, alpha=a_lbl)
            ax.plot([sx2(4.96), sx2(4.96)], [sy2(0.18), sy2(2.85)], color=C_CORAL, lw=2.4, alpha=a_lbl, zorder=6)
            ax.text(sx2(4.96), sy2(3.38), "+ β_LoF", fontsize=10.8, fontweight="bold", color=C_CORAL, ha="center", alpha=a_lbl)

        ax.text(px0 + pw * 0.44, py0 - 0.28, "Functional Severity  x_AM, x_con = −ln(1 − p)", fontsize=10.0, color=FG_MUTED, ha="center", va="center", alpha=a2)
        ax.text(sx2(4.96), py0 - 0.28, "pLoF", fontsize=10.0, fontweight="bold", color=C_CORAL, ha="center", va="center", alpha=a2)
        ax.text(11.72, 2.50, "✓  Jointly pools pLoF + continuous AlphaMissense + constraint", fontsize=10.2, fontweight="bold", color=C_EMERALD, ha="center", alpha=a2)

    # BOTTOM SHARED EQUATION BAR (Beat 3)
    a3 = ramp(t, t2, t2 + 1.0)
    if a3 > 0.01:
        draw_card(ax, 0.60, 0.62, 14.80, 1.38, edge=C_CYAN, fill=BG_CARD, alpha=0.95 * a3)
        ax.text(
            8.0, 1.50,
            r"$\theta_i \;=\; \alpha_g \;+\; \beta_{\mathrm{LoF}}\,\mathrm{I}_{\mathrm{pLoF},i} \;+\; \beta_{\mathrm{AM}}\,x_{\mathrm{AM},i} \;+\; \beta_{\mathrm{con}}\,x_{\mathrm{con},i}$",
            fontsize=23.5, color=FG_WHITE, ha="center", va="center", alpha=a3,
        )
        pills = [
            (2.45, "Baseline Intercept (α_g)", C_CYAN),
            (6.00, "Slope of pLoF (β_LoF)", C_CORAL),
            (9.75, "Slope of AlphaMissense (β_AM)", C_GOLD),
            (13.55, "Slope of Constraint (β_con)", C_PURPLE),
        ]
        for bx, blbl, bcol in pills:
            draw_pill(ax, bx, 0.90, blbl, bcol, fill_col=BG_PANEL, fs=9.8, alpha=a3, ha="center", z=5)

    return fig_to_rgb(fig)


# =========================================================================
# SCENE 2: FREQUENTIST vs. BAYESIAN META-REGRESSION (Why Bayesian Is Essential)
# =========================================================================
def render_scene_2(t: float, beats: list[float], S: dict) -> bytes:
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.75)
    draw_header(
        ax,
        "PART 2  •  WHY BAYESIAN METHODOLOGY IS ESSENTIAL IN BIPOLAR EXOMES",
        "Frequentist vs. Bayesian Rare-Variant Meta-Regression: Three Structural Divides",
        a0,
    )

    a_f = ramp(t, 0.25, 1.1)
    draw_card(ax, 0.55, 0.62, 7.20, 6.70, edge=C_CORAL, alpha=0.92 * a_f)
    ax.text(0.90, 6.94, "Frequentist IVW Firth Meta-Regression", fontsize=15.4, fontweight="bold", color=C_CORAL, alpha=a_f)
    ax.text(0.90, 6.58, "Fails catastrophically on BipEx v2 (3,340 false-positive genes at p < 2.5e-6)", fontsize=10.4, color=FG_MUTED, alpha=a_f)

    a_b = ramp(t, t1, t1 + 1.0)
    draw_card(ax, 8.25, 0.62, 7.20, 6.70, edge=C_EMERALD if t >= t1 - 0.1 else "#334155", alpha=0.92 * a_f)
    ax.text(8.60, 6.94, "Bayesian Beta-Binomial Meta-Regression", fontsize=15.4, fontweight="bold", color=C_EMERALD, alpha=max(0.25, a_b))
    ax.text(8.60, 6.58, "Exact discrete counts, prior shrinkage & Laplace marginal likelihoods", fontsize=10.4, color=FG_MUTED, alpha=max(0.25, a_b))

    freq_rows = [
        (4.65, "1. Singleton Pseudocount Drift (+0.5 / Firth)",
         "Millions of singletons (m = 1) have 0 case or 0 control alleles; adding\n"
         "pseudocounts under 1:2.6 case-control imbalance creates bias E[ε] ≠ 0.",
         r"$Z_g \propto \sqrt{n_g}\,\mathrm{E}[\epsilon_{\mathrm{Firth}}]$   →   3,340 inflated genes (245 / 247 giants)",
         0.35),
        (2.74, "2. Sparse-Class Divergence & Model Selection Tax",
         "When a gene carries 0–5 pLoFs or correlated predictors, frequentist MLEs\n"
         "diverge (β̂ → ±∞), and testing 7 subsets forces conservative Bonferroni cuts.",
         "Unstable Wald p-values  •  No principled averaging across M1–M7",
         0.95),
        (0.84, "3. Rigid Point Null (α_g = 0) & Unmodeled Clustering",
         "Assumes zero background gene dispersion and treats coupled coding sites\n"
         "(|r| > 0.05) and multi-biobank sub-cohort clustering as pure binomial noise.",
         "Severe genomic inflation across unrelated complex traits",
         1.55),
    ]

    for yy, h_txt, desc_txt, math_txt, dly in freq_rows:
        ca = ramp(t, dly, dly + 0.85)
        if ca > 0.01:
            draw_card(ax, 0.84, yy, 6.62, 1.72, edge="#7f1d1d", fill=BG_CARD, alpha=0.93 * ca, lw=1.35, z=3)
            ax.text(1.08, yy + 1.40, h_txt, fontsize=11.8, fontweight="bold", color=C_CORAL, va="center", alpha=ca)
            ax.text(1.08, yy + 0.86, desc_txt, fontsize=9.7, color=FG_WHITE, va="center", alpha=ca)
            ax.text(1.08, yy + 0.28, math_txt, fontsize=10.2, fontweight="bold", color=C_GOLD, va="center", alpha=ca)

    bayes_rows = [
        (4.65, "1. Pseudocount-Free Exact Bernoulli Singletons",
         "Exact allele counts (y_i, c_i) enter a Beta-Binomial likelihood directly.\n"
         "For m = 1, Beta-Binomial reduces identically to exact Bernoulli trials.",
         "Zero Firth drift  •  Calibrated across 646 discrete (AN₁, AN₀) strata",
         0.0),
        (2.74, "2. Prior Regularization & Bayesian Model Averaging",
         "Gaussian priors β ~ N(0, σ²) guarantee a strictly concave posterior and\n"
         "finite MAP even with few pLoFs; Laplace BMA averages smoothly over M1–M7.",
         "Automatic Occam's razor  •  Direct 4-axis driver attribution",
         0.55),
        (0.84, "3. Empirical-Bayes Null τ₀² & Overdispersion ϕ_c",
         "Estimates background intercept variance τ₀² across the central 99% of\n"
         "genes, absorbs multi-carrier clustering (ϕ_c = 18.72), prunes |r| > 0.05.",
         "0 / 247 giant genes survive  •  21 sharp BipEx discoveries",
         1.10),
    ]

    for yy, h_txt, desc_txt, math_txt, dly in bayes_rows:
        ca = ramp(t, t1 + dly, t1 + dly + 0.85)
        if ca > 0.01:
            draw_card(ax, 8.54, yy, 6.62, 1.72, edge="#14532d", fill=BG_CARD, alpha=0.93 * ca, lw=1.35, z=3)
            ax.text(8.78, yy + 1.40, h_txt, fontsize=11.8, fontweight="bold", color=C_EMERALD, va="center", alpha=ca)
            ax.text(8.78, yy + 0.86, desc_txt, fontsize=9.7, color=FG_WHITE, va="center", alpha=ca)
            ax.text(8.78, yy + 0.28, math_txt, fontsize=10.2, fontweight="bold", color=C_CYAN, va="center", alpha=ca)

    a_vs = ramp(t, t2, t2 + 0.8)
    if a_vs > 0.01:
        for yy in [5.51, 3.60, 1.70]:
            ax.annotate(
                "", xy=(8.22, yy), xytext=(7.78, yy),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", color=C_GOLD, lw=2.2, alpha=a_vs),
                zorder=6,
            )

    return fig_to_rgb(fig)


# =========================================================================
# SCENE 3: FRAMEWORK — BIPEX v2 QC, LD PRUNING & BETA-BINOMIAL LIKELIHOOD
# =========================================================================
def render_scene_3(t: float, beats: list[float], S: dict) -> bytes:
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    draw_header(
        ax,
        "PART 3  •  THE BIPEX v2 STATISTICAL FRAMEWORK",
        "Strict Coding QC, Greedy |r| ≤ 0.05 LD Pruning, 646 Exposure Strata & Exact Beta-Binomial",
        ramp(t, 0.0, 0.7),
    )

    # Top Architecture Strip: Germline QC + Greedy LD Pruning (Beat 1)
    a1 = ramp(t, 0.25, 1.1)
    draw_card(ax, 0.60, 5.20, 14.80, 2.15, edge=C_GOLD, alpha=0.92 * a1)
    ax.text(0.95, 6.96, "Stage 1: BipEx v2 Coding QC (32.1M → 6.66M Pruned Sites)",
            fontsize=13.4, fontweight="bold", color=C_GOLD, alpha=a1)

    qc_lines = [
        ("✓  64,435 Bipolar cases vs. 168,101 controls across 18,035 genes (AF ≤ 10⁻³ & 10⁻⁴)", C_EMERALD, 6.46),
        ("✕  100% synonymous & non-coding splice_region sites excluded prior to calibration", C_CORAL, 6.02),
        ("✕  IGLL5 (chr22q11.22) excluded & audited (log₁₀BF = −0.15; zero hypermutation drift)", C_CORAL, 5.58),
    ]
    for txt, col, yy in qc_lines:
        ax.text(0.95, yy, txt, fontsize=10.3, fontweight="bold", color=col, alpha=a1)

    # Right half: Compact animated LD pruning diagram
    ax.plot([9.05, 9.05], [5.38, 7.15], color=GRID_COL, lw=1.2, alpha=a1)
    ax.text(9.35, 6.96, "MAC-Ordered Greedy |r| > 0.05 Pruning", fontsize=12.6, fontweight="bold", color=C_CYAN, alpha=a1)
    p_pr = ramp(t, 1.8, 3.8)
    nodes = [
        (10.20, 6.54, 175, "MAC 42", True),
        (9.62,  5.96,  80, "MAC 7",  False),
        (10.88, 5.96,  90, "MAC 11", False),
        (12.45, 6.56, 160, "MAC 19", True),
        (11.96, 5.96,  75, "MAC 4",  False),
        (13.10, 5.96,  70, "MAC 3",  False),
        (14.52, 6.32, 130, "MAC 9",  True),
    ]
    edges = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5)]
    for u, v in edges:
        ea = max(0.08, 1.0 - 0.88 * p_pr) * a1
        ax.plot([nodes[u][0], nodes[v][0]], [nodes[u][1], nodes[v][1]], color=C_CORAL, lw=2.0, ls="--" if p_pr > 0.5 else "-", alpha=ea, zorder=3)
    for nx, ny, sz, lbl, keep in nodes:
        na = (1.0 if keep else max(0.16, 1.0 - 0.82 * p_pr)) * a1
        col = C_CYAN if (keep and p_pr > 0.2) else (FG_WHITE if keep else C_CORAL)
        ax.scatter([nx], [ny], s=sz, color=col, alpha=na, edgecolors=FG_WHITE, lw=1.2, zorder=5)
        ax.text(nx, ny - 0.20, lbl, fontsize=8.1, fontweight="bold", color=col if keep else FG_MUTED, ha="center", va="top", alpha=na)
    ax.text(12.18, 5.36, "71,178 coupled coding variants pruned (1.06%)  •  0 B LD kept on disk", fontsize=8.6, color=FG_MUTED, ha="center", alpha=a1)

    # Bottom Left: Exact Pseudocount-Free Beta-Binomial Likelihood (Beat 2)
    a2 = ramp(t, t1, t1 + 1.0)
    if a2 > 0.01:
        draw_card(ax, 0.60, 0.68, 7.20, 4.18, edge=C_EMERALD, alpha=0.92 * a2)
        ax.text(0.98, 4.44, "Exact Pseudocount-Free Beta-Binomial Likelihood", fontsize=14.6, fontweight="bold", color=C_EMERALD, alpha=a2)
        ax.text(0.98, 4.06, "Models exact case/control allele counts (y_i, c_i) without +0.5 Firth bias", fontsize=10.5, color=FG_MUTED, alpha=a2)
        ax.text(4.20, 3.30, r"$y_i \mid m_i \;\sim\; \mathrm{BetaBinomial}\!\left(m_i,\; \mathrm{logit}^{-1}(\eta_{0,s(i)} + \theta_i),\; \phi_c\right)$",
                fontsize=16.6, color=FG_WHITE, ha="center", va="center", alpha=a2)
        ax.text(4.20, 2.58, r"$\mathrm{Singletons}\;(m_i = 1):\;\; \mathrm{BetaBinomial}(1,\mu_i,\phi_c) \equiv \mathrm{Bernoulli}(\mu_i)$",
                fontsize=14.2, color=C_GOLD, ha="center", va="center", alpha=a2)
        ax.text(0.98, 1.84, "•  Exact Bernoulli reduction guarantees zero singleton pseudocount drift", fontsize=10.8, color=FG_WHITE, alpha=a2)
        ax.text(0.98, 1.40, "•  Cohort concentration ϕ_c = 18.72 (ρ_c = 0.0507) absorbs m_i ≥ 2 clustering", fontsize=10.8, color=FG_WHITE, alpha=a2)
        ax.text(0.98, 0.96, "•  Two-equation unified architecture handles count-only & cov-meta seamlessly", fontsize=10.6, fontweight="bold", color=C_EMERALD, alpha=a2)

    # Bottom Right: 646 Discrete (AN_case, AN_ctrl) Strata & Directional QC (Beat 3)
    a3 = ramp(t, t2, t2 + 1.0)
    if a3 > 0.01:
        draw_card(ax, 8.20, 0.68, 7.20, 4.18, edge=C_CYAN, alpha=0.92 * a3)
        ax.text(8.58, 4.44, "646 Multi-Biobank Exposure Strata & Directional Audit", fontsize=14.4, fontweight="bold", color=C_CYAN, alpha=a3)
        ax.text(8.58, 4.06, "Calibrates variable cohort coverage across BipEx sequencing sites", fontsize=10.5, color=FG_MUTED, alpha=a3)
        ax.text(11.80, 3.30, r"$\eta_{0,s(i)} \;=\; \ln\!\left(\frac{\mathrm{AN}_{1,i}}{\mathrm{AN}_{0,i}}\right) + d_0 + d_{\mathrm{strat}(i)},\qquad d_{\mathrm{strat}} \sim \mathcal{N}(0,\kappa^{-1})$",
                fontsize=15.0, color=FG_WHITE, ha="center", va="center", alpha=a3)
        # Compact visual bar illustration of ridge-calibrated strata
        bar_xs = np.linspace(9.1, 14.5, 14)
        bar_hs = [0.28, 0.52, 0.72, 0.44, 0.85, 0.60, 0.36, 0.92, 0.66, 0.48, 0.78, 0.42, 0.56, 0.34]
        for bx, bh in zip(bar_xs, bar_hs):
            ax.add_patch(FancyBboxPatch((bx - 0.12, 1.88), 0.24, bh * 0.92, boxstyle="round,pad=0,rounding_size=0.04",
                                        facecolor=C_CYAN, edgecolor="none", alpha=0.35 * a3, zorder=3))
        ax.plot([8.85, 14.80], [2.25, 2.25], color=C_GOLD, ls="--", lw=1.6, alpha=0.9 * a3, zorder=4)
        ax.text(11.80, 1.56, "Bulk score centered: Σ (y_i − m_i μ₀,i) = 0  across 646 (AN₁, AN₀) strata", fontsize=10.2, fontweight="bold", color=C_GOLD, ha="center", alpha=a3)
        ax.text(11.80, 1.04, "Signed MAP + AF ≤ 10⁻⁴ separates risk (+) from 5 control-enriched (−) loci", fontsize=9.8, fontweight="bold", color=C_CYAN, ha="center", alpha=a3)

    return fig_to_rgb(fig)


# =========================================================================
# SCENE 4: BAYESIAN EVIDENCE — LAPLACE INTEGRAL, BMA & 4-AXIS ATTRIBUTION
# =========================================================================
def render_scene_4(t: float, beats: list[float], S: dict) -> bytes:
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    draw_header(
        ax,
        "PART 4  •  LAPLACE MARGINAL LIKELIHOODS & FOUR-AXIS ATTRIBUTION",
        "Bayesian Model Averaging, Automatic Occam's Razor & Exact Driver Decomposition",
        ramp(t, 0.0, 0.7),
    )

    # Top Left: Geometric Laplace Approximation Curve (Beat 1)
    a1 = ramp(t, 0.25, 1.1)
    if a1 > 0.01:
        draw_card(ax, 0.60, 4.18, 6.75, 3.16, edge=C_CYAN, alpha=0.92 * a1)
        ax.text(0.95, 6.96, "Exact Laplace Evidence Integral (Automatic Occam's Razor)", fontsize=13.2, fontweight="bold", color=C_CYAN, alpha=a1)

        px0, py0, pw, ph = 1.05, 5.15, 5.85, 1.50
        xs = np.linspace(-3.0, 3.0, 180)
        post_y = np.exp(-0.5 * ((xs - 0.55) / 0.52) ** 2)
        prior_y = 0.42 * np.exp(-0.5 * (xs / 1.45) ** 2)
        def sx(v): return px0 + ((v + 3.0) / 6.0) * pw
        def sy(v): return py0 + v * ph

        ax.plot([px0, px0 + pw], [py0, py0], color="#475569", lw=1.2, alpha=a1)
        ax.plot([sx(v) for v in xs], [sy(v) for v in prior_y], color=FG_MUTED, ls="--", lw=1.6, alpha=0.8 * a1)
        ax.fill_between([sx(v) for v in xs], py0, [sy(v) for v in post_y], color=C_CYAN, alpha=0.22 * a1)
        ax.plot([sx(v) for v in xs], [sy(v) for v in post_y], color=C_CYAN, lw=2.6, alpha=a1)
        ax.plot([sx(0.55), sx(0.55)], [py0, sy(1.0)], color=C_GOLD, ls=":", lw=1.6, alpha=a1)
        ax.scatter([sx(0.55)], [sy(1.0)], s=55, color=C_GOLD, zorder=6, alpha=a1)
        ax.text(sx(0.95), sy(0.88), "Unique MAP θ̂", fontsize=9.8, fontweight="bold", color=C_GOLD, alpha=a1)
        ax.text(sx(-2.70), sy(0.44), "Prior N(0, Σ₀)", fontsize=9.4, color=FG_MUTED, alpha=a1)
        ax.text(sx(1.25), sy(0.40), "H = −∇²L + Σ₀⁻¹", fontsize=9.4, color=C_CYAN, alpha=a1)

        ax.text(3.98, 4.58, r"$\ln p(\mathbf{D}_g \mid m, \sigma) = \mathcal{L}_g(\hat{\boldsymbol{\vartheta}}) - \frac{1}{2}\hat{\boldsymbol{\vartheta}}^\top\boldsymbol{\Sigma}_0^{-1}\hat{\boldsymbol{\vartheta}} - \frac{1}{2}\ln\det(\boldsymbol{\Sigma}_0\mathbf{H})$",
                fontsize=12.6, color=FG_WHITE, ha="center", va="center", alpha=a1)

    # Top Right: 7 Nested Moderator Subsets + Empirical-Bayes Null (Beat 2)
    a2 = ramp(t, t1, t1 + 1.0)
    if a2 > 0.01:
        draw_card(ax, 7.65, 4.18, 7.75, 3.16, edge=C_PURPLE, alpha=0.92 * a2)
        ax.text(8.00, 6.96, "7 Nested Moderator Subsets × 3 Prior Scales σ ∈ {0.25, 0.5, 1.0}", fontsize=13.2, fontweight="bold", color=C_PURPLE, alpha=a2)

        mods_r1 = [("M1: pLoF", C_CORAL), ("M2: AM", C_GOLD), ("M3: Constraint", C_PURPLE)]
        for idx, (lbl, col) in enumerate(mods_r1):
            mx = 8.00 + idx * 2.40
            draw_card(ax, mx, 5.95, 2.22, 0.70, edge=col, fill=BG_CARD, alpha=0.92 * a2, lw=1.4, z=3)
            ax.text(mx + 1.11, 6.30, lbl, fontsize=10.8, fontweight="bold", color=col, ha="center", va="center", alpha=a2)

        mods_r2 = [("M4: LoF+Con", "#94a3b8"), ("M5: AM+LoF", "#fb923c"), ("M6: AM+Con", "#a78bfa"), ("M7: All 3", C_EMERALD)]
        for idx, (lbl, col) in enumerate(mods_r2):
            mx = 8.00 + idx * 1.80
            draw_card(ax, mx, 5.10, 1.66, 0.64, edge=col, fill=BG_CARD, alpha=0.90 * a2, lw=1.3, z=3)
            ax.text(mx + 0.83, 5.42, lbl, fontsize=9.8, fontweight="bold", color=col, ha="center", va="center", alpha=a2)

        ax.text(11.52, 4.58, r"$\mathrm{Null}\;\mathcal{M}_{00}:\;\alpha_g \sim \mathcal{N}(0,\hat{\tau}_0^2),\;\boldsymbol{\beta}_g=\mathbf{0}\;\;\text{(EB }\hat{\tau}_0 = 0.025\text{ across central 99\%)}$",
                fontsize=12.0, color=FG_WHITE, ha="center", va="center", alpha=a2)

    # Bottom Full Card: Omnibus BF_joint + 4 Atomic Driver Boxes (Beat 3)
    a3 = ramp(t, t2, t2 + 1.0)
    if a3 > 0.01:
        draw_card(ax, 0.60, 0.62, 14.80, 3.24, edge=C_GOLD, alpha=0.93 * a3)
        ax.text(8.0, 3.46, "Combined Omnibus BF_joint  &  Explicit Four-Axis Driver Attribution", fontsize=16.0, fontweight="bold", color=C_GOLD, ha="center", alpha=a3)
        ax.text(8.0, 2.66, r"$\mathrm{BF}_{\mathrm{joint}} \;=\; \frac{1}{3}\,\mathrm{BF}_{\mathrm{intercept}} \;+\; \frac{1}{3}\,\mathrm{BF}_{\beta\text{-only}} \;+\; \frac{1}{3}\,\mathrm{BF}_{\mathrm{full}}$",
                fontsize=19.2, color=FG_WHITE, ha="center", va="center", alpha=a3)

        axes_4 = [
            (0.95,  "1. Baseline Intercept",     "log₁₀ BF_α   (α_g)",    C_CYAN),
            (4.55,  "2. Slope of pLoF",          "log₁₀ BF_M1  (β_LoF)",  C_CORAL),
            (8.15,  "3. Slope of AlphaMissense", "log₁₀ BF_M2  (β_AM)",   C_GOLD),
            (11.75, "4. Slope of Constraint",    "log₁₀ BF_M3  (β_con)",  C_PURPLE),
        ]
        for bx, t_top, t_sub, bcol in axes_4:
            draw_card(ax, bx, 0.94, 3.30, 1.12, edge=bcol, fill=BG_CARD, alpha=0.95 * a3, lw=1.4, z=3)
            ax.text(bx + 1.65, 1.70, t_top, fontsize=11.4, fontweight="bold", color=bcol, ha="center", va="center", alpha=a3)
            ax.text(bx + 1.65, 1.24, t_sub, fontsize=10.5, color=FG_MUTED, ha="center", va="center", alpha=a3)

    return fig_to_rgb(fig)


# =========================================================================
# SCENE 5: FREQUENTIST vs. BAYESIAN EXOME-WIDE CALIBRATION MORPH (BIPEX v2)
# =========================================================================
def _draw_bipex_morph(ax, x0, y0, w, h, title, pts, morph_p, show_lbls_p, hl_labels, summary_pill):
    draw_card(ax, x0, y0, w, h, edge="#334155", alpha=0.92)
    ax.text(x0 + 0.30, y0 + h - 0.38, title, fontsize=13.8, fontweight="bold", color=FG_WHITE)
    if morph_p > 0.55:
        draw_pill(ax, x0 + w - 0.24, y0 + h - 0.38, summary_pill, C_EMERALD, fill_col=BG_CARD, fs=8.5, alpha=ramp(morph_p, 0.55, 0.95), ha="right")

    px0, py0 = x0 + 0.84, y0 + 0.72
    pw, ph = w - 1.14, h - 1.40
    x_max = 35.0
    y_min, y_max = -2.3, 9.2

    def sx(v): return px0 + (min(max(v, 0.0), x_max) / x_max) * pw
    def sy(v): return py0 + ((min(max(v, y_min), y_max) - y_min) / (y_max - y_min)) * ph

    if morph_p > 0.05:
        y_bf2 = sy(2.0)
        x_p56 = sx(5.602)
        ax.add_patch(FancyBboxPatch((px0, y_bf2), pw, py0 + ph - y_bf2, boxstyle="square,pad=0", facecolor=C_EMERALD, edgecolor="none", alpha=0.085 * morph_p, zorder=2))
        ax.add_patch(FancyBboxPatch((x_p56, py0), px0 + pw - x_p56, y_bf2 - py0, boxstyle="square,pad=0", facecolor=C_CORAL, edgecolor="none", alpha=0.085 * morph_p, zorder=2))
        ax.plot([px0, px0 + pw], [y_bf2, y_bf2], color=C_EMERALD, ls="--", lw=1.2, alpha=0.78 * morph_p, zorder=3)

    ax.plot([sx(5.602), sx(5.602)], [py0, py0 + ph], color="#64748b", ls="--", lw=1.1, alpha=0.72, zorder=3)
    ax.plot([px0, px0 + pw], [sy(0.0), sy(0.0)], color="#475569", ls=":", lw=1.0, alpha=0.8, zorder=3)
    ax.plot([px0, px0 + pw], [py0, py0], color="#64748b", lw=1.2, zorder=3)
    ax.plot([px0, px0], [py0, py0 + ph], color="#64748b", lw=1.2, zorder=3)

    for tk in [0, 10, 20, 30]:
        ax.text(sx(tk), py0 - 0.24, str(tk), fontsize=10.0, color=FG_MUTED, ha="center")
    for yk in [-2, 0, 2, 4, 6, 8]:
        ax.text(px0 - 0.14, sy(yk), str(yk), fontsize=10.0, color=FG_MUTED, ha="right", va="center")

    ax.text(px0 + pw * 0.5, py0 - 0.50, "Frequentist IVW Firth Meta-Regression  −log₁₀(p)", fontsize=10.6, color=FG_MUTED, ha="center")
    ax.text(x0 + 0.22, py0 + ph * 0.5, "Bayesian  log₁₀(BF_joint)", fontsize=10.6, color=FG_MUTED, rotation=90, va="center", ha="center")

    drv_col_map = {"intercept": C_CYAN, "lof": C_CORAL, "am": C_GOLD, "con": C_PURPLE}

    bg_x, bg_y = [], []
    fp_x, fp_y = [], []
    gg_x, gg_y = [], []
    sg_x, sg_y, sg_c = [], [], []
    neg_x, neg_y, neg_c = [], [], []
    lbl_pts = []

    for gname, xp, bfj, is_g, pkey, is_pos, is_new in pts:
        y_start = min(xp * 0.24, 8.4)
        yv = y_start * (1.0 - morph_p) + bfj * morph_p
        xx, yy = sx(xp), sy(yv)
        if is_g:
            gg_x.append(xx); gg_y.append(yy)
        elif bfj >= 2.0:
            col = drv_col_map.get(pkey, C_EMERALD)
            if is_pos:
                sg_x.append(xx); sg_y.append(yy); sg_c.append(col)
            else:
                neg_x.append(xx); neg_y.append(yy); neg_c.append(col)
        elif xp >= 5.602:
            fp_x.append(xx); fp_y.append(yy)
        else:
            bg_x.append(xx); bg_y.append(yy)
        if gname in hl_labels:
            lbl_pts.append((gname + ("*" if is_new else ""), xx, yy, bfj, C_CYAN if is_new else drv_col_map.get(pkey, FG_WHITE)))

    if bg_x: ax.scatter(bg_x, bg_y, s=14, color="#475569", alpha=0.45, zorder=3)
    if fp_x: ax.scatter(fp_x, fp_y, s=26, color=C_CORAL, alpha=0.58, zorder=4)
    if gg_x: ax.scatter(gg_x, gg_y, s=44, color=C_CORAL, marker="D", edgecolors=FG_WHITE, linewidths=0.45, alpha=0.88, zorder=5)
    if neg_x: ax.scatter(neg_x, neg_y, s=54, c=neg_c, marker="v", edgecolors=FG_WHITE, linewidths=0.6, alpha=0.88, zorder=6)
    if sg_x: ax.scatter(sg_x, sg_y, s=62, c=sg_c, edgecolors=FG_WHITE, linewidths=0.65, alpha=0.96, zorder=7)

    if show_lbls_p > 0.02:
        placed_boxes = []
        cand_offsets = [
            ( 0.24,  0.22), ( 0.26, -0.22), (-0.24,  0.24), (-0.24, -0.22),
            ( 0.56,  0.14), ( 0.56,  0.46), ( 0.56, -0.44), (-0.54,  0.42),
            ( 0.16,  0.58), ( 0.16, -0.56), ( 0.90,  0.26), (-0.85, -0.26),
        ]
        ordered_lbls = sorted(lbl_pts, key=lambda r: (-r[2], -r[1]))
        for gname, xx, yy, bfj, col in ordered_lbls:
            tw = 0.105 * len(gname) + 0.08
            th = 0.27
            best_c = None
            best_pen = 1e18
            for dx, dy in cand_offsets:
                lx, ly = xx + dx, yy + dy
                ha = "left" if dx >= 0 else "right"
                bx0 = lx if ha == "left" else lx - tw
                bx1 = lx + tw if ha == "left" else lx
                by0, by1 = ly - th * 0.5, ly + th * 0.5
                pen = 0.0
                if bx0 < px0 + 0.06 or bx1 > px0 + pw - 0.06 or by0 < py0 + 0.06 or by1 > py0 + ph - 0.06:
                    pen += 1e5
                for ox0, ox1, oy0, oy1 in placed_boxes:
                    if not (bx1 < ox0 or bx0 > ox1 or by1 < oy0 or by0 > oy1):
                        pen += 2e4
                for _, qx, qy, _, _ in lbl_pts:
                    if bx0 - 0.06 <= qx <= bx1 + 0.06 and by0 - 0.06 <= qy <= by1 + 0.06:
                        pen += 5e3
                if ly < sy(2.15):
                    pen += 8e3
                pen += math.hypot(dx, dy)
                if pen < best_pen:
                    best_pen = pen
                    best_c = (lx, ly, ha, bx0, bx1, by0, by1)
            lx, ly, ha, bx0, bx1, by0, by1 = best_c
            placed_boxes.append((bx0, bx1, by0, by1))
            ax.plot([xx, lx], [yy, ly], color=col, lw=0.9, alpha=0.68 * show_lbls_p, zorder=8)
            ax.text(
                lx, ly, gname, fontsize=10.2, fontweight="bold", color=col, ha=ha, va="center", alpha=show_lbls_p,
                bbox=dict(boxstyle="round,pad=0.10", facecolor=BG_PANEL, edgecolor="none", alpha=0.82 * show_lbls_p),
                zorder=9
            )

    if morph_p > 0.65:
        a_zn = ramp(morph_p, 0.65, 1.0)
        ax.text(px0 + pw - 0.12, sy(-1.82), "3,340–4,417 Frequentist FP & all giant genes → collapsed to null",
                fontsize=8.9, fontweight="bold", color=C_CORAL, ha="right", alpha=a_zn,
                bbox=dict(boxstyle="round,pad=0.12", facecolor=BG_PANEL, edgecolor="none", alpha=0.78 * a_zn),
                zorder=10)


def render_scene_5(t: float, beats: list[float], S: dict) -> bytes:
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    draw_header(
        ax,
        "PART 5  •  FREQUENTIST vs. BAYESIAN CALIBRATION ON BIPEX v2 EXOMES",
        "Collapsing 3,340 Frequentist Inflations & 245 Giant Genes Into 21 Sharp Discoveries",
        ramp(t, 0.0, 0.7),
    )

    morph_p = ramp(t, t1 + 0.2, t1 + 3.4)
    lbl_p   = ramp(t, t2 - 0.5, t2 + 1.0)

    _draw_bipex_morph(
        ax, 0.60, 1.08, 7.15, 6.22,
        "Primary: BipEx v2 (AF ≤ 10⁻³)",
        S["pts_001"], morph_p, lbl_p,
        {"AKAP11", "DOP1A", "KDM5B", "SHANK1", "ATP2B2", "ATP2A2", "NCOR1", "RBM12", "GRM7", "WNK2"},
        f"Freq {S['c001']['freq_sig_pre']:,} → log₁₀BF≥2: {S['c001']['bf2']} | 0 Giants",
    )
    _draw_bipex_morph(
        ax, 8.25, 1.08, 7.15, 6.22,
        "Sensitivity: BipEx v2 (AF ≤ 10⁻⁴)",
        S["pts_0001"], morph_p, lbl_p,
        {"AKAP11", "DOP1A", "KDM5B", "SHANK1", "ATP2B2", "ATP2A2", "NCOR1", "RBM12", "DGKB", "WNK2"},
        f"Freq {S['c0001']['freq_sig_pre']:,} → log₁₀BF≥2: {S['c0001']['bf2']} | 0 Giants",
    )

    a_leg = ramp(t, 0.4, 1.2)
    legend_items = [
        (1.60, "● Baseline Intercept (α_g)", C_CYAN),
        (4.55, "● Slope of pLoF (β_LoF)", C_CORAL),
        (7.35, "● Slope of AM (β_AM)", C_GOLD),
        (10.15, "● Slope of Constraint (β_con)", C_PURPLE),
        (13.65, "◆ Giant Genes (0 Survive)  •  * = New", "#fb7185"),
    ]
    for lx, ltxt, lcol in legend_items:
        ax.text(lx, 0.65, ltxt, fontsize=10.2, fontweight="bold", color=lcol, ha="center", va="center", alpha=a_leg)

    return fig_to_rgb(fig)


# =========================================================================
# SCENES 6–7: NEW BIPEX DISCOVERIES BEYOND BIPEX.BROADINSTITUTE.ORG
# =========================================================================
def _draw_4axis_bars(ax, x, y, w, bf_vals: tuple[float, float, float, float], max_scale: float, prog: float, alpha_a: float):
    if alpha_a <= 0.01:
        return
    specs = [
        ("Int α", bf_vals[0], C_CYAN),
        ("pLoF",  bf_vals[1], C_CORAL),
        ("AM",    bf_vals[2], C_GOLD),
        ("Con",   bf_vals[3], C_PURPLE),
    ]
    slot_w = w / 4.0
    max_v = max(bf_vals)
    for idx, (lbl, val, col) in enumerate(specs):
        sx = x + idx * slot_w
        is_top = (val == max_v and val >= 0.8) or (val >= 1.15)
        bar_x = sx + 0.04
        bar_w = slot_w - 0.16
        txt_col = col if is_top else FG_MUTED
        ax.text(bar_x, y + 0.135, lbl, fontsize=8.3, fontweight="bold", color=txt_col, va="center", ha="left", alpha=alpha_a, zorder=5)
        ax.text(bar_x + bar_w, y + 0.135, f"{val:+.2f}", fontsize=8.3, fontweight="bold" if is_top else "normal",
                color=txt_col, va="center", ha="right", alpha=alpha_a, zorder=5)
        ax.add_patch(FancyBboxPatch(
            (bar_x, y - 0.065), bar_w, 0.11, boxstyle="round,pad=0,rounding_size=0.035",
            facecolor="#1e293b", edgecolor=col if is_top else "none", linewidth=0.55 if is_top else 0.0,
            alpha=0.88 * alpha_a, zorder=4
        ))
        v_pos = max(0.0, val)
        fw = bar_w * min(v_pos / max_scale, 1.0) * prog
        if fw > 0.025:
            ax.add_patch(FancyBboxPatch(
                (bar_x, y - 0.065), fw, 0.11, boxstyle="round,pad=0,rounding_size=0.035",
                facecolor=col, edgecolor="none", alpha=(0.96 if is_top else 0.55) * alpha_a, zorder=5
            ))


def render_scene_6(t: float, beats: list[float], S: dict) -> bytes:
    """Scene 6: New BipEx Discoveries I — Neuronal Ca2+ Clearance Triad & NCoR1-HDAC3 Valproate Complex."""
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    draw_header(
        ax,
        "PART 6  •  NEW DISCOVERIES BEYOND BIPEX.BROADINSTITUTE.ORG  (I: CALCIUM & VALPROATE COMPLEXES)",
        "Two Complete Molecular Modules Unlocked by Continuous Slopes & Clean Coding QC",
        ramp(t, 0.0, 0.7),
    )

    a_intro = ramp(t, 0.3, 1.1)

    # LEFT COLUMN: Neuronal Calcium Clearance Triad (ATP2A2*, SLC8A2*, + ATP2B2)
    draw_card(ax, 0.55, 0.56, 7.25, 6.76, edge=C_GOLD if t >= t1 - 0.2 else "#334155", alpha=0.92 * a_intro)
    ax.text(0.86, 6.96, "Neuronal Ca²⁺ Clearance Triad  (169×–515× Enriched)", fontsize=14.2, fontweight="bold", color=C_GOLD, alpha=a_intro)
    ax.text(0.86, 6.62, "2 NEW genes rescued by AlphaMissense slope • All bars show atomic log₁₀(BF)", fontsize=9.6, color=FG_MUTED, alpha=a_intro)

    left_cards = [
        ("ATP2A2* (SERCA2)", "p = 4.4e-4", "log₁₀BF +3.92", "AM + Int + Con", C_GOLD,
         "ER Ca²⁺ pump (Darier disease / Bipolar GWAS)  •  BipEx dropped 54/101 AM ≥ 0.56 sites",
         (1.49, 0.23, 2.89, 1.16), 3.6, 4.60, 0.0),
        ("SLC8A2* (NCX2)", "p = 0.013", "log₁₀BF +2.43", "Slope of AM", C_GOLD,
         "Brain Na⁺/Ca²⁺ exchanger (log₁₀M2 = +3.13, β_AM = +0.31)  •  77/110 sites dropped",
         (-0.21, -0.07, 3.13, -0.35), 3.6, 2.70, 0.55),
        ("ATP2B2 (PMCA2)", "p = 1.3e-11", "log₁₀BF +4.19", "AM + pLoF + Int", C_EMERALD,
         "Established plasma-membrane Ca²⁺ pump  •  Completes 3-gene triad (q = 0.0034)",
         (1.40, 1.47, 2.66, -0.23), 3.6, 0.80, 1.10),
    ]
    for title_s, port_s, bfj_s, badge_s, badge_col, role_s, vals4, scale_m, yy, dly in left_cards:
        ca = ramp(t, t1 + dly, t1 + dly + 0.85)
        if ca > 0.01:
            draw_card(ax, 0.82, yy, 6.72, 1.72, edge=badge_col, fill=BG_CARD, alpha=0.93 * ca, lw=1.35, z=3)
            ax.text(1.04, yy + 1.40, title_s, fontsize=11.4, fontweight="bold", color=FG_WHITE, va="center", alpha=ca)
            ax.text(3.22, yy + 1.40, port_s, fontsize=8.9, fontweight="bold", color=C_CORAL if "*" in title_s else C_EMERALD, va="center", alpha=ca)
            ax.text(5.76, yy + 1.40, bfj_s, fontsize=9.8, fontweight="bold", color=C_EMERALD, ha="right", va="center", alpha=ca)
            draw_pill(ax, 7.34, yy + 1.40, badge_s, badge_col, fill_col="#172033", fs=8.2, alpha=ca, ha="right")
            ax.text(1.04, yy + 0.96, role_s, fontsize=9.1, color=FG_MUTED, va="center", alpha=ca)
            _draw_4axis_bars(ax, 1.04, yy + 0.30, 6.26, vals4, scale_m, ramp(t, t1 + dly + 0.25, t1 + dly + 1.25), ca)

    # RIGHT COLUMN: NCoR1–HDAC3 Valproate Epigenetic Corepressor Complex (100% NEW!)
    draw_card(ax, 8.15, 0.56, 7.30, 6.76, edge=C_CORAL if t >= t2 - 0.2 else "#334155", alpha=0.92 * a_intro)
    ax.text(8.46, 6.96, "NCoR1–HDAC3 Valproate Complex  (451× • 100% NEW)", fontsize=14.0, fontweight="bold", color=C_CORAL, alpha=a_intro)
    ax.text(8.46, 6.62, "Both subunits missed by BipEx browser • All bars show atomic log₁₀(BF)", fontsize=9.6, color=FG_MUTED, alpha=a_intro)

    right_cards = [
        ("NCOR1* (Corepressor)", "p = 0.028", "log₁₀BF +3.54", "Slope of pLoF", C_CORAL,
         "19 case vs. 4 ctrl coding pLoF singletons (OR ≈ 10.8; log₁₀M1 = +4.71, β_LoF = +1.37)",
         (-0.95, 4.71, -0.68, -0.53), 5.0, 4.60, 0.0),
        ("HDAC3* (Valproate Target)", "p = 8.8e-6", "log₁₀BF +2.15", "AM + Intercept", C_GOLD,
         "Obligate catalytic partner of NCOR1  •  64 AM ≥ 0.56 sites (OR ≈ 2.47; 30 dropped on BipEx)",
         (1.25, -0.08, 1.66, -0.17), 2.5, 2.70, 0.55),
    ]
    for title_s, port_s, bfj_s, badge_s, badge_col, role_s, vals4, scale_m, yy, dly in right_cards:
        ca = ramp(t, t2 + dly, t2 + dly + 0.85)
        if ca > 0.01:
            draw_card(ax, 8.42, yy, 6.76, 1.72, edge=badge_col, fill=BG_CARD, alpha=0.93 * ca, lw=1.35, z=3)
            ax.text(8.64, yy + 1.40, title_s, fontsize=11.3, fontweight="bold", color=FG_WHITE, va="center", alpha=ca)
            ax.text(11.42, yy + 1.40, port_s, fontsize=8.9, fontweight="bold", color=C_CORAL, va="center", alpha=ca)
            ax.text(13.52, yy + 1.40, bfj_s, fontsize=9.8, fontweight="bold", color=C_EMERALD, ha="right", va="center", alpha=ca)
            draw_pill(ax, 14.98, yy + 1.40, badge_s, badge_col, fill_col="#172033", fs=8.2, alpha=ca, ha="right")
            ax.text(8.64, yy + 0.96, role_s, fontsize=9.0, color=FG_MUTED, va="center", alpha=ca)
            _draw_4axis_bars(ax, 8.64, yy + 0.30, 6.30, vals4, scale_m, ramp(t, t2 + dly + 0.25, t2 + dly + 1.25), ca)

    # Bottom Right Forensic Audit Card: Why BipEx Missed NCOR1!
    ca_aud = ramp(t, t2 + 1.05, t2 + 1.95)
    if ca_aud > 0.01:
        draw_card(ax, 8.42, 0.80, 6.76, 1.72, edge=C_CYAN, fill="#0b1526", alpha=0.95 * ca_aud, lw=1.5, z=3)
        ax.text(8.66, 2.22, "Variant-Level Forensic Audit: Why BipEx Browser Saw p = 0.028 for NCOR1", fontsize=10.4, fontweight="bold", color=C_CYAN, va="center", alpha=ca_aud)
        ax.text(8.66, 1.76, "•  Clean coding pLoF singletons:  19 cases vs. 4 controls  (OR ≈ 10.8, log₁₀M1 = +4.71)", fontsize=9.4, fontweight="bold", color=C_EMERALD, va="center", alpha=ca_aud)
        ax.text(8.66, 1.38, "•  Two commoner intronic splice sites (MAC 30–35):  10 cases vs. 55 controls", fontsize=9.6, fontweight="bold", color=C_CORAL, va="center", alpha=ca_aud)
        ax.text(8.66, 1.02, "→  BipEx flat PTV sum (32 vs. 69) was diluted by those 55 intronic control carriers!", fontsize=9.4, color=FG_WHITE, va="center", alpha=ca_aud)

    return fig_to_rgb(fig)


def render_scene_7(t: float, beats: list[float], S: dict) -> bytes:
    """Scene 7: New BipEx Discoveries II — Psychosis, Glutamate/GABA Polarity, NMD & Lithium Signaling."""
    t1, t2 = beats[0], beats[0] + beats[1]
    fig, ax = new_canvas()
    draw_header(
        ax,
        "PART 7  •  NEW DISCOVERIES BEYOND BIPEX.BROADINSTITUTE.ORG  (II: SYNAPSE, NMD & LITHIUM)",
        "87.5% Slope-Driven: Rescuing Psychosis, Empty-Mask Synaptic & Lithium-Pathway Genes",
        ramp(t, 0.0, 0.7),
    )

    a_intro = ramp(t, 0.3, 1.1)

    # LEFT COLUMN: RBM12, GRM7, WNK2
    draw_card(ax, 0.55, 0.56, 7.25, 6.76, edge=C_PURPLE if t >= t1 - 0.2 else "#334155", alpha=0.92 * a_intro)
    ax.text(0.86, 6.96, "Familial Psychosis & Empty-Mask Synaptic Genes", fontsize=14.2, fontweight="bold", color=C_PURPLE, alpha=a_intro)
    ax.text(0.86, 6.62, "Multi-class synergy & empty-mask rescues • All bars show atomic log₁₀(BF)", fontsize=9.6, color=FG_MUTED, alpha=a_intro)

    left_cards = [
        ("RBM12*", "p = 1.2e-4", "log₁₀BF +3.45", "AM + pLoF Slopes", C_GOLD,
         "Landmark familial psychosis & bipolar gene (Nat. Genet. 2017)  •  log₁₀M5 = +4.60",
         (-0.77, 2.08, 2.49, -0.34), 3.0, 4.60, 0.0),
        ("GRM7* (mGluR7)", "mis_p = NA", "log₁₀BF +2.39", "Con + Int + AM", C_PURPLE,
         "Presynaptic metabotropic glutamate receptor 7 (0 missense tested; log₁₀M7 = +2.16)",
         (1.18, 0.11, 1.04, 1.34), 2.2, 2.70, 0.55),
        ("WNK2*", "mis_p = NA", "log₁₀BF +2.33", "Slope of AM", C_GOLD,
         "Cortical KCC2/NKCC1 Cl⁻ & GABA polarity kinase (0 missense; 112 AM ≥ 0.85 OR ≈ 1.74)",
         (-1.01, -0.21, 3.19, -0.51), 3.5, 0.80, 1.10),
    ]
    for title_s, port_s, bfj_s, badge_s, badge_col, role_s, vals4, scale_m, yy, dly in left_cards:
        ca = ramp(t, t1 + dly, t1 + dly + 0.85)
        if ca > 0.01:
            draw_card(ax, 0.82, yy, 6.72, 1.72, edge=badge_col, fill=BG_CARD, alpha=0.93 * ca, lw=1.35, z=3)
            ax.text(1.04, yy + 1.40, title_s, fontsize=11.4, fontweight="bold", color=FG_WHITE, va="center", alpha=ca)
            ax.text(3.04, yy + 1.40, port_s, fontsize=8.9, fontweight="bold", color=C_CORAL, va="center", alpha=ca)
            ax.text(5.58, yy + 1.40, bfj_s, fontsize=9.8, fontweight="bold", color=C_EMERALD, ha="right", va="center", alpha=ca)
            draw_pill(ax, 7.34, yy + 1.40, badge_s, badge_col, fill_col="#172033", fs=8.2, alpha=ca, ha="right")
            ax.text(1.04, yy + 0.96, role_s, fontsize=9.0, color=FG_MUTED, va="center", alpha=ca)
            _draw_4axis_bars(ax, 1.04, yy + 0.30, 6.26, vals4, scale_m, ramp(t, t1 + dly + 0.25, t1 + dly + 1.25), ca)

    # RIGHT COLUMN: UPF1, DGKB (AF <= 10^-4), + 4-Axis Summary Card
    draw_card(ax, 8.15, 0.56, 7.30, 6.76, edge=C_CYAN if t >= t2 - 0.2 else "#334155", alpha=0.92 * a_intro)
    ax.text(8.46, 6.96, "mRNA Decay, Lithium Signaling & 4-Axis Driver Shift", fontsize=14.2, fontweight="bold", color=C_CYAN, alpha=a_intro)
    ax.text(8.46, 6.62, "Baseline Intercept & AF ≤ 10⁻⁴ sensitivity • All bars show atomic log₁₀(BF)", fontsize=9.6, color=FG_MUTED, alpha=a_intro)

    right_cards = [
        ("UPF1* (NMD Helicase)", "p = 0.106", "log₁₀BF +2.02", "Baseline Intercept", C_CYAN,
         "Core nonsense-mediated mRNA decay helicase (pLI = 1.0; α̂ = +0.38; pairs with EIF4A2)",
         (2.35, -0.05, -0.51, -0.56), 2.8, 4.60, 0.0),
        ("DGKB† (AF ≤ 10⁻⁴)", "p = 2.6e-3", "log₁₀BF +2.37", "AM + Intercept", C_GOLD,
         "Diacylglycerol kinase β in IP₃/DAG/PKC lithium signaling & PGC Bipolar GWAS locus",
         (1.27, 0.11, 1.64, 0.19), 2.5, 2.70, 0.55),
    ]
    for title_s, port_s, bfj_s, badge_s, badge_col, role_s, vals4, scale_m, yy, dly in right_cards:
        ca = ramp(t, t2 + dly, t2 + dly + 0.85)
        if ca > 0.01:
            draw_card(ax, 8.42, yy, 6.76, 1.72, edge=badge_col, fill=BG_CARD, alpha=0.93 * ca, lw=1.35, z=3)
            ax.text(8.64, yy + 1.40, title_s, fontsize=11.3, fontweight="bold", color=FG_WHITE, va="center", alpha=ca)
            ax.text(11.16, yy + 1.40, port_s, fontsize=8.9, fontweight="bold", color=C_CORAL, va="center", alpha=ca)
            ax.text(13.48, yy + 1.40, bfj_s, fontsize=9.8, fontweight="bold", color=C_EMERALD, ha="right", va="center", alpha=ca)
            draw_pill(ax, 14.98, yy + 1.40, badge_s, badge_col, fill_col="#172033", fs=8.1, alpha=ca, ha="right")
            ax.text(8.64, yy + 0.96, role_s, fontsize=9.0, color=FG_MUTED, va="center", alpha=ca)
            _draw_4axis_bars(ax, 8.64, yy + 0.30, 6.30, vals4, scale_m, ramp(t, t2 + dly + 0.25, t2 + dly + 1.25), ca)

    # Bottom Right Summary Card: 4-Axis Driver Distribution (New vs Established)
    ca_sum = ramp(t, t2 + 1.05, t2 + 1.95)
    if ca_sum > 0.01:
        draw_card(ax, 8.42, 0.80, 6.76, 1.72, edge=C_EMERALD, fill="#0b1526", alpha=0.95 * ca_sum, lw=1.5, z=3)
        ax.text(8.66, 2.22, "Four-Axis Driver Contrast: Established BipEx vs. New Discoveries", fontsize=10.6, fontweight="bold", color=C_EMERALD, va="center", alpha=ca_sum)
        ax.text(8.66, 1.78, "•  Established BipEx (8):  75.0% Slope of pLoF (6/8) — AKAP11, DOP1A, KDM5B, SHANK1", fontsize=9.0, color=FG_MUTED, va="center", alpha=ca_sum)
        ax.text(8.66, 1.40, "•  New Beyond BipEx (8):  62.5% AlphaMissense Slope (5/8)  •  87.5% Slope-Driven", fontsize=9.1, fontweight="bold", color=C_GOLD, va="center", alpha=ca_sum)
        ax.text(8.66, 1.02, "•  50.0% of new genes (4/8) show multi-axis synergy across pLoF, AM, Con & Intercept", fontsize=9.0, color=C_CYAN, va="center", alpha=ca_sum)

    return fig_to_rgb(fig)


# =========================================================================
# SCENE 8: BIOLOGICAL & PHARMACOLOGICAL CONVERGENCE IN BIPOLAR DISORDER
# =========================================================================
def render_scene_8(t: float, beats: list[float], S: dict) -> bytes:
    t1 = beats[0]
    fig, ax = new_canvas()
    draw_header(
        ax,
        "PART 8  •  EXACT-UNIVERSE PATHWAY & PHARMACOLOGICAL CONVERGENCE",
        "Newly Discovered Genes Unite Directly Into Bipolar Chromatin, Calcium & Drug Pathways",
        ramp(t, 0.0, 0.7),
    )

    # LEFT CARD: Exact-Universe Stratified Pathway Enrichments (M = 18,034)
    a1 = ramp(t, 0.3, 1.2)
    draw_card(ax, 0.65, 0.85, 7.10, 6.35, edge=C_CYAN, alpha=0.92 * a1)
    ax.text(1.05, 6.70, "Exact-Universe Stratified Enrichment (18,034 Genes)", fontsize=15.0, fontweight="bold", color=C_CYAN, alpha=a1)

    path_mods = [
        ("451×  NCoR/SMRT Chromatin Complex  (q = 0.013)", "NCOR1* (+3.54) & HDAC3* (+2.15)  •  100% NEW beyond BipEx!", C_CORAL, 5.82),
        ("322× → 515×  P-Type Ca²⁺ Pumps  (q = 0.0055)", "ATP2B2 (+4.19) & ATP2A2* (+3.92)  •  Tightens at log₁₀BF ≥ 3", C_GOLD, 4.72),
        ("169×  Excitable Membrane Conduction  (q = 0.0034)", "ATP2B2, ATP2A2* & SLC8A2*  •  251× Cytosolic Ca²⁺ Clearance", C_EMERALD, 3.62),
        ("42×–50×  Postsynaptic Density  &  19× Psychosis", "SHANK1, ATP2B2, GRM7*, RBM12* & SP4 (log₁₀BF ≥ 3–4)", C_PURPLE, 2.52),
    ]
    for title_s, desc_s, col, yy in path_mods:
        ba = ramp(t, 0.6 + (5.82 - yy) * 0.25, 1.4 + (5.82 - yy) * 0.25)
        draw_card(ax, 1.0, yy - 0.42, 6.40, 0.86, edge=col, fill=BG_CARD, alpha=0.88 * ba, lw=1.4, z=3)
        ax.text(1.22, yy + 0.14, title_s, fontsize=11.4, fontweight="bold", color=col, alpha=ba)
        ax.text(1.22, yy - 0.20, desc_s, fontsize=10.3, color=FG_WHITE, alpha=ba)

    ax.text(4.20, 1.32, "10 Mechanistic Pathways at FDR < 0.05  •  0 Giant Genes  •  IGLL5 Audited", fontsize=11.0, fontweight="bold", color=C_EMERALD, ha="center", alpha=a1)

    # RIGHT CARD: Translational Map to Bipolar Pharmacology
    a2 = ramp(t, t1, t1 + 1.1)
    if a2 > 0.01:
        draw_card(ax, 8.25, 0.85, 7.10, 6.35, edge=C_GOLD, alpha=0.92 * a2)
        ax.text(8.65, 6.70, "Translational Map to Mood-Stabilizer Biology", fontsize=15.0, fontweight="bold", color=C_GOLD, alpha=a2)

        pharm_mods = [
            ("Valproate Epigenetic Corepressor Target", "HDAC3* + NCOR1* (direct histone deacetylase inhibition)", C_CORAL, 5.82),
            ("Lithium Signaling Pathways (GSK3β & IP₃/PKC)", "AKAP11 (GSK3β anchor) + DGKB† (DAG/PKC) + GRM7*", C_GOLD, 4.72),
            ("Neuronal Ca²⁺ & Chloride Excitability", "ATP2B2 + ATP2A2* (SERCA2) + SLC8A2* (NCX2) + WNK2*", C_CYAN, 3.62),
            ("Synaptic Scaffolding, Psychosis & Translation", "SHANK1 + RBM12* + EIF4A2 + UPF1* (NMD) + SP4", C_EMERALD, 2.52),
        ]
        for title_s, desc_s, col, yy in pharm_mods:
            ba = ramp(t, t1 + 0.4 + (5.82 - yy) * 0.25, t1 + 1.2 + (5.82 - yy) * 0.25)
            draw_card(ax, 8.60, yy - 0.42, 6.40, 0.86, edge=col, fill=BG_CARD, alpha=0.88 * ba, lw=1.4, z=3)
            ax.text(8.82, yy + 0.14, title_s, fontsize=11.6, fontweight="bold", color=col, alpha=ba)
            ax.text(8.82, yy - 0.20, desc_s, fontsize=10.3, color=FG_WHITE, alpha=ba)

        ax.text(11.80, 1.32, "8 New Bipolar Risk Genes + Ultra-Rare DGKB  •  BipEx v2 Meta-Regression", fontsize=10.8, fontweight="bold", color=C_GOLD, ha="center", alpha=a2)

    return fig_to_rgb(fig)


SCENE_RENDERERS = {
    1: render_scene_1,
    2: render_scene_2,
    3: render_scene_3,
    4: render_scene_4,
    5: render_scene_5,
    6: render_scene_6,
    7: render_scene_7,
    8: render_scene_8,
}

SCENE_CHAPTER_META = {
    1: ("Meta-Regression Intuition", "Continuous functional severity vs. discrete BipEx burden masks"),
    2: ("Why Bayesian > Frequentist", "Pseudocount drift (3,340 FP), sparse MLEs & overdispersion"),
    3: ("BipEx v2 Framework & QC", "6.66M LD-pruned coding sites, 646 AN strata & Beta-Binomial"),
    4: ("Laplace BMA & 4-Axis Drivers", "Occam regularization, log₁₀(BF_joint) & atomic driver attribution"),
    5: ("Frequentist vs. Bayesian Calibration", "Live morph across BipEx v2 (AF ≤ 10⁻³ & AF ≤ 10⁻⁴)"),
    6: ("New Discoveries I: Ca²⁺ & Valproate", "Calcium clearance triad & NCoR1–HDAC3 splice audit"),
    7: ("New Discoveries II: Synapse & Lithium", "Familial psychosis, empty-mask synaptic, NMD & DAG kinase"),
    8: ("Pathway & Drug Convergence", "451× NCoR/SMRT, 515× Ca²⁺ pumps & mood-stabilizer targets"),
}


def _render_frame_worker(args):
    sc_id, f_indices, fps, beats, stats_dict, mp4_part_path = args
    fn = SCENE_RENDERERS[sc_id]
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W_PX}x{H_PX}", "-r", str(fps), "-i", "-",
            "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-video_track_timescale", "24000",
            "-threads", "1",
            mp4_part_path,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    try:
        for fi in f_indices:
            proc.stdin.write(fn(fi / float(fps), beats, stats_dict))
        proc.stdin.close()
    except Exception:
        proc.kill()
        raise
    stderr_out = proc.stderr.read()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg worker failed ({rc}): {stderr_out.decode('utf-8', 'replace')}")
    return mp4_part_path


def render_preview_frames(out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    S = load_bipex_summary_stats()
    from PIL import Image
    for sc_id in range(1, 9):
        beats = [8.0, 8.0, 8.0]
        raw = SCENE_RENDERERS[sc_id](22.0, beats, S)
        img = Image.frombytes("RGB", (W_PX, H_PX), raw)
        p = os.path.join(out_dir, f"preview_scene_{sc_id:02d}.png")
        img.save(p)
        print(f"Wrote preview {p}", flush=True)


def build_video():
    S = load_bipex_summary_stats()
    tmp = tempfile.mkdtemp(prefix="3b1b_bipex_")
    n_scenes = len(SCENE_RENDERERS)
    print(f"Building {n_scenes}-scene 3Blue1Brown BipEx v2 video in {tmp} ...", flush=True)

    # Spoken narration strictly avoids speaking alphanumeric gene symbols out loud!
    scenes_script = [
        (1, [
            "In large-scale bipolar disorder exome sequencing—spanning sixty-four thousand cases and one hundred sixty-eight thousand controls—every protein-coding gene carries hundreds of rare alleles, most neutral and only a fraction genuinely damaging. Conventional gene-burden portals rely on hard binary masks, splitting truncating alleles from missense variants, discarding over half of damaging missense mutations below rigid cutoffs, or leaving entire genes with zero missense variants tested.",
            "Gene-level meta-regression replaces brittle binary bins with a continuous biological geometry. Instead of collapsing variants into flat buckets, we model each coding variant's log-odds risk as a smooth dose-response surface that rises along AlphaMissense pathogenicity and evolutionary constraint while adding a shared step for predicted loss-of-function.",
            "Every protein-altering allele inside a gene then contributes to a single four-axis linear predictor: a baseline gene intercept alpha g, plus three functional slopes for predicted loss-of-function, AlphaMissense severity, and evolutionary constraint."
        ]),
        (2, [
            "Why is Bayesian methodology essential for fitting this meta-regression instead of standard frequentist inverse-variance weighting? Because bipolar exomes break frequentist meta-regression across three structural divides. First, millions of ultra-rare singletons have zero case or control counts, so frequentist pipelines rely on Firth or half-count pseudocounts; under a one to two-point-six case-control ratio, tiny per-singleton biases accumulate with the square root of gene length, falsely inflating three thousand three hundred and forty genes in the bipolar exome dataset. Second, when a gene carries few truncating alleles, unconstrained maximum-likelihood slopes diverge and testing seven subsets requires harsh Bonferroni penalties. Third, rigid point nulls ignore real background gene heterogeneity and multi-cohort clustering.",
            "Bayesian Beta-Binomial meta-regression eliminates all three failure modes simultaneously. Exact allele counts enter a pseudocount-free Beta-Binomial likelihood where singletons reduce identically to exact Bernoulli trials. Gaussian priors guarantee strictly concave posteriors even when truncating counts are tiny, while Empirical Bayes learns the exome-wide null dispersion directly from the central ninety-nine percent of genes.",
            "And instead of forcing a single brittle frequentist model, Bayesian model averaging integrates smoothly across every moderator subset—delivering calibrated evidence and exact four-axis driver attribution."
        ]),
        (3, [
            "Let us trace how this framework operates on the public bipolar exome version two dataset. Starting from thirty-two million raw rows, we retain strictly protein-altering germline coding variants—loss-of-function, missense, and inframe indels—excluding one hundred percent of synonymous and non-coding splice-region variants. We also exclude and separately audit the immunoglobulin lambda-like locus on chromosome twenty-two for B-cell somatic hypermutation and paralogous misalignment, where its combined log-ten Bayes factor stays flat at minus zero-point-one-five. Within each gene, we stream unphased linkage disequilibrium matrices per chromosome and greedily prune seventy-one thousand coupled coding variants above absolute r equals point zero five, leaving six-point-six-six million independent coding sites across eighteen thousand genes.",
            "Every independent allele count enters our exact pseudocount-free Beta-Binomial likelihood. Whenever total allele count equals one, the Beta-Binomial probability simplifies algebraically to an exact Bernoulli trial independent of overdispersion—completely eliminating singleton Firth drift. For multi-carrier variants, an empirical cohort concentration parameter phi of eighteen-point-seven absorbs subtle sub-cohort clustering.",
            "To account for uneven sequencing coverage across contributing biobanks, variants are binned into six hundred and forty-six discrete case-and-control haplotype strata regularized with Empirical-Bayes ridge shrinkage and centered so bulk score equals zero. Pairing signed parameter estimates with an ultra-rare sensitivity sweep below one in ten thousand also separates genuine germline risk from five control-enriched loci."
        ]),
        (4, [
            "To convert this likelihood into calibrated gene-level evidence, we compute exact Laplace marginal likelihoods. Because Gaussian priors render the log-posterior strictly concave, damped Newton-Raphson converges to the unique maximum a posteriori estimate and its curvature Hessian, automatically applying Occam's razor so unsupported slopes are penalized rather than overfit.",
            "We evaluate all seven non-empty subsets of loss-of-function, AlphaMissense, and constraint across three prior effect-size scales, comparing every alternative against the Empirical-Bayes background null whose intercept dispersion tau-zero is estimated across the central ninety-nine percent of the exome.",
            "Averaging equally over baseline-only, slope-only, and full models gives our combined omnibus Bayes factor, reported on the log base ten scale—and decomposing each discovery into four atomic single-axis log-ten Bayes factors reveals whether each bipolar association is driven by the baseline intercept, the slope of loss-of-function, the slope of AlphaMissense, or the slope of evolutionary constraint."
        ]),
        (5, [
            "Now watch frequentist meta-regression on the horizontal axis compared directly against our Bayesian Beta-Binomial meta-regression on the vertical axis across the entire bipolar exome—both at our primary cutoff of one in one thousand on the left and our ultra-rare sensitivity sweep of one in ten thousand on the right.",
            "As we morph from frequentist minus log-ten p-values into Bayesian log-ten joint Bayes factors, over three thousand three hundred frequentist false positives—including every single giant coding gene across the entire human exome—collapse directly into the null band below zero.",
            "Above the discovery threshold of log-ten Bayes factor two—corresponding to a raw Bayes factor of one hundred—just twenty-one loci emerge cleanly: sixteen positive germline risk genes—eight recovering landmark browser hits and eight completely new bipolar discoveries missed by the public browser—color-coded by their primary meta-regression driver."
        ]),
        (6, [
            "Now let us dive into the new bipolar disorder genes discovered at log-ten Bayes factor two or higher that the public bipolar exome browser did not capture. Remarkably, the very first four newly discovered genes assemble directly into two famous biological complexes central to bipolar neurobiology.",
            "On the left, continuous AlphaMissense slopes complete a three-gene neuronal calcium clearance triad. First, the endoplasmic reticulum calcium pump that causes Mendelian Darier disease—a classic dermatological condition that co-segregates with bipolar disorder—reaches a log-ten Bayes factor of three-point-nine-two through a synergy of AlphaMissense slope, baseline intercept, and evolutionary constraint; the public browser saw only p equals four-point-four times ten to the minus four because its rigid mask dropped over half of the damaging missense alleles. Second, the brain-specific sodium-calcium exchanger reaches a log-ten Bayes factor of two-point-four-three purely through its AlphaMissense slope after the browser dropped seventy-seven of its one hundred and ten damaging missense variants. Together with the established plasma-membrane calcium pump below, all three neuronal calcium-clearing transporters unite at one hundred and sixty-nine fold enrichment.",
            "On the right, our framework uncovers both subunits of the nuclear receptor corepressor and histone deacetylase three complex—the direct epigenetic target of the frontline mood stabilizer valproate—which was completely missed by the public browser. Histone deacetylase three reaches a log-ten Bayes factor of two-point-one-five via AlphaMissense slope and baseline intercept. And our variant-level audit reveals why the nuclear receptor corepressor itself was missed at p equals zero-point-zero-two-eight on the browser: its clean coding truncating singletons show nineteen cases versus just four controls—an odds ratio near eleven—yielding a massive loss-of-function slope log-ten Bayes factor of four-point-seven-one, whereas the browser's flat truncating sum was diluted by two commoner intronic splice-acceptor sites injecting fifty-five control carriers."
        ]),
        (7, [
            "Our second half of new bipolar discoveries extends across familial psychosis, empty-mask synaptic receptors, messenger R-N-A surveillance, and lithium signaling—and reveals a striking four-axis driver shift.",
            "On the left, the landmark familial psychosis and bipolar R-N-A-binding protein reaches a log-ten Bayes factor of three-point-four-five by uniting AlphaMissense and loss-of-function slopes into a joint log-ten Bayes factor of four-point-six-zero after split browser tests fell short. Right beneath it, both presynaptic metabotropic glutamate receptor seven—linked to mood circuitry and lithium response—and a brain-enriched cortical kinase governing neuronal chloride transport and G-A-B-A inhibition had zero missense variants tested on the public browser. Continuous constraint, baseline intercept, and AlphaMissense slopes recover both genes cleanly.",
            "On the right, the core nonsense-mediated messenger R-N-A decay helicase—which has virtually no truncating alleles due to extreme intolerance—emerges via its baseline intercept, partnering with translational initiation hits. And in our ultra-rare one-in-ten-thousand sensitivity sweep, diacylglycerol kinase beta—sitting directly inside the canonical lithium phosphatidylinositol and protein kinase C signaling pathway—reaches a log-ten Bayes factor of two-point-three-seven through AlphaMissense slope and baseline intercept. Overall, while established browser hits are seventy-five percent loss-of-function driven, eighty-seven-point-five percent of our eight new bipolar discoveries are propelled by functional slopes—led by AlphaMissense in five of eight genes."
        ]),
        (8, [
            "Finally, testing exact-universe over-representation across all eighteen thousand pruned coding genes proves that these new bipolar discoveries converge onto coherent, false-discovery-rate-significant biology. The nuclear receptor corepressor and histone deacetylase three complex enriches four hundred and fifty-one fold—powered one hundred percent by two newly discovered genes. P-type calcium transporter activity tightens from three hundred and twenty-two fold at log-ten Bayes factor two to five hundred and fifteen fold at log-ten Bayes factor three, while the three-gene calcium clearance triad enriches excitable membrane conduction one hundred and sixty-nine fold and cytosolic calcium reduction two hundred and fifty-one fold.",
            "Mapped onto bipolar pharmacology on the right, our Bayesian meta-regression unites the entire rare-variant landscape across four clinical pillars: the newly discovered valproate histone deacetylase corepressor axis, lithium signaling spanning both glycogen synthase kinase three beta anchoring and diacylglycerol kinase beta, the complete neuronal calcium and chloride excitability network, and postsynaptic psychosis and messenger R-N-A surveillance—all calibrated with zero giant-gene false positives."
        ]),
    ]

    try:
        all_vid_parts = []
        all_scene_wavs = []
        scene_render_specs = []
        chapters = []
        cum_sec = 0.0

        for sc_id, subtexts in scenes_script:
            sub_wavs = []
            beat_durs = []
            for bi, txt in enumerate(subtexts):
                w_path = os.path.join(tmp, f"sc{sc_id}_b{bi}.wav")
                dur = synth_subbeat(txt, w_path, pad_after=0.32)
                sub_wavs.append(w_path)
                beat_durs.append(dur)

            sc_wav_raw = os.path.join(tmp, f"scene_{sc_id:02d}_raw.wav")
            lead_in = 0.22
            tot_dur = concat_wavs(sub_wavs, sc_wav_raw, lead_in=lead_in, tail_out=0.50)
            for sw in sub_wavs:
                if os.path.exists(sw):
                    os.remove(sw)

            beats_aligned = [lead_in + beat_durs[0]] + beat_durs[1:]
            n_frames = int(round(tot_dur * FPS))
            exact_dur = n_frames / float(FPS)
            sc_wav = os.path.join(tmp, f"scene_{sc_id:02d}.wav")
            subprocess.check_call([
                "ffmpeg", "-y", "-i", sc_wav_raw,
                "-af", f"apad,atrim=0:{exact_dur:.6f}",
                "-ar", "48000", "-ac", "2", sc_wav
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            os.remove(sc_wav_raw)
            all_scene_wavs.append(sc_wav)
            scene_render_specs.append((sc_id, n_frames, exact_dur, beats_aligned))
            t_start, t_end = cum_sec, cum_sec + exact_dur
            cum_sec = t_end
            ch_title, ch_sub = SCENE_CHAPTER_META[sc_id]
            chapters.append({
                "id": sc_id,
                "title": ch_title,
                "subtitle": ch_sub,
                "start_sec": round(t_start, 2),
                "end_sec": round(t_end, 2),
                "start_label": fmt_mmss(t_start),
                "end_label": fmt_mmss(t_end),
            })
            print(f"  [Audio {sc_id}/{n_scenes}] {fmt_mmss(t_start)} – {fmt_mmss(t_end)} ({exact_dur:.2f}s, {n_frames} frames)", flush=True)

        for sc_id, n_frames, exact_dur, beats_aligned in scene_render_specs:
            print(f"  [Video {sc_id}/{n_scenes}] streaming {n_frames} HD frames (1920x1080 @ {FPS}fps) to H.264...", flush=True)
            n_workers = 8
            chunks = np.array_split(np.arange(n_frames, dtype=int), n_workers)
            tasks = []
            for wi, ch in enumerate(chunks):
                if len(ch) == 0:
                    continue
                mp4_part = os.path.join(tmp, f"sc{sc_id:02d}_part{wi:02d}.mp4")
                all_vid_parts.append(mp4_part)
                tasks.append((sc_id, ch.tolist(), FPS, beats_aligned, S, mp4_part))

            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                for _ in pool.map(_render_frame_worker, tasks):
                    pass

        vid_concat_txt = os.path.join(tmp, "vid_parts.txt")
        with open(vid_concat_txt, "w") as f:
            for mp in all_vid_parts:
                f.write(f"file '{mp}'\n")

        wav_concat_txt = os.path.join(tmp, "wav_parts.txt")
        with open(wav_concat_txt, "w") as f:
            for wp in all_scene_wavs:
                f.write(f"file '{wp}'\n")

        full_vid_mp4 = os.path.join(tmp, "full_vid.mp4")
        subprocess.check_call([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", vid_concat_txt,
            "-c", "copy", full_vid_mp4
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        full_aud_wav = os.path.join(tmp, "full_aud.wav")
        subprocess.check_call([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", wav_concat_txt,
            "-c", "copy", full_aud_wav
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        subprocess.check_call([
            "ffmpeg", "-y",
            "-i", full_vid_mp4,
            "-i", full_aud_wav,
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            OUT_MP4
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        os.makedirs(os.path.dirname(SITE_MP4), exist_ok=True)
        shutil.copy2(OUT_MP4, SITE_MP4)
        os.makedirs(os.path.dirname(CHAPTERS_JSON), exist_ok=True)
        with open(CHAPTERS_JSON, "w") as f:
            json.dump({"total_duration_sec": round(cum_sec, 2), "total_label": fmt_mmss(cum_sec), "chapters": chapters}, f, indent=2)

        final_dur = probe_duration(OUT_MP4)
        sz_mb = os.path.getsize(OUT_MP4) / (1024 * 1024)
        print(f"\nSUCCESS! Wrote {OUT_MP4} & {SITE_MP4} ({final_dur:.1f}s [{fmt_mmss(final_dur)}], {sz_mb:.2f} MB, 1920x1080 H.264 + AAC)", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    if "--preview" in sys.argv:
        render_preview_frames(f"{REPO_DIR}/_vid_preview")
    else:
        build_video()
