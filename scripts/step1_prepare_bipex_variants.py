#!/usr/bin/env python3
"""
Step 1: Prepare BipEx v2 strictly protein-altering rare coding variants (AF <= 0.001)
annotated identically to the IBD & Epi25 Bayesian Beta-Binomial Meta-Regression pipeline:
  1. Strictly protein-altering germline coding consequences (pLoF, missense, inframe, start/stop lost)
     — synonymous & splice_region variants 100% excluded.
  2. GENCODE v44 protein-coding gene mapping (gene_id -> gene_name).
  3. RGC-ME WES HMM evolutionary constraint probabilities (`prob_0`).
  4. AlphaMissense pathogenicity (BipEx native `alpha_missense` backfilled with AlphaMissense_hg38.tsv.gz).
  5. Exact Firth (+0.5) 2x2 log-OR & variance computed strictly for the Frequentist vs. Bayesian benchmark.
"""
import os
import json
import time
import numpy as np
import pandas as pd

REF_DATA = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data"
BIPEX_DIR = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression"
DATA_DIR = f"{BIPEX_DIR}/data"
OUT_PARQUET = f"{DATA_DIR}/bipex_coding_af001.parquet"

CODING_CSQ = {
    "missense_variant",
    "frameshift_variant",
    "stop_gained",
    "inframe_deletion",
    "inframe_insertion",
    "start_lost",
    "splice_donor_variant",
    "splice_acceptor_variant",
    "stop_lost",
}


def main():
    t0 = time.time()
    print("[1/5] Loading GENCODE v44 protein-coding gene annotations...", flush=True)
    gtf = pd.read_csv(
        f"{REF_DATA}/gencode.v44.basic.annotation.gtf.gz",
        sep="\t",
        comment="#",
        header=None,
        usecols=[0, 2, 8],
        names=["chr", "feature", "attribute"],
    )
    gtf = gtf[gtf["feature"] == "CDS"].copy()
    gtf["gene_type"] = gtf["attribute"].str.extract(r'gene_type "(.*?)"')
    gtf = gtf[gtf["gene_type"] == "protein_coding"].copy()
    gtf["gene_id"] = gtf["attribute"].str.extract(r'gene_id "(.*?)"')[0].str.split(".").str[0]
    gtf["gene_name"] = gtf["attribute"].str.extract(r'gene_name "(.*?)"')[0]
    gene_map = gtf[["gene_id", "gene_name"]].drop_duplicates("gene_id").set_index("gene_id")["gene_name"].to_dict()
    print(f"      Loaded {len(gene_map):,} protein-coding genes in {time.time()-t0:.1f}s", flush=True)

    t1 = time.time()
    print("[2/5] Streaming BipEx_v2_variant_results.tsv.bgz (coding, AF <= 0.001)...", flush=True)
    usecols = [
        "locus", "alleles", "gene_id", "consequence", "mpc", "alpha_missense",
        "misfit_s", "pop_eve", "group", "ac_case", "an_case", "ac_ctrl", "an_ctrl",
        "in_analysis", "missense_passing",
    ]
    kept_chunks = []
    tot_rows = 0
    groups_seen = set()
    reader = pd.read_csv(
        f"{DATA_DIR}/BipEx_v2_variant_results.tsv.bgz",
        sep="\t",
        compression="gzip",
        usecols=usecols,
        na_values=["NA", "NaN", ""],
        dtype={
            "locus": "string",
            "alleles": "string",
            "gene_id": "string",
            "consequence": "string",
            "group": "string",
            "in_analysis": "string",
            "missense_passing": "string",
            "mpc": "float64",
            "alpha_missense": "float64",
            "misfit_s": "float64",
            "pop_eve": "float64",
            "ac_case": "float64",
            "an_case": "float64",
            "ac_ctrl": "float64",
            "an_ctrl": "float64",
        },
        chunksize=1_500_000,
    )
    for ci, ch in enumerate(reader, 1):
        tot_rows += len(ch)
        groups_seen.update(ch["group"].dropna().unique().tolist())
        m = (
            ch["consequence"].isin(CODING_CSQ)
            & ch["ac_case"].notna()
            & ch["ac_ctrl"].notna()
            & (ch["an_case"] >= 1)
            & (ch["an_ctrl"] >= 1)
        )
        sub = ch.loc[m].copy()
        if len(sub) == 0:
            continue
        mac = sub["ac_case"] + sub["ac_ctrl"]
        af_pooled = mac / (sub["an_case"] + sub["an_ctrl"])
        sub = sub[(mac >= 1) & (af_pooled <= 0.001)].copy()
        if len(sub):
            sub["af_pooled"] = af_pooled.loc[sub.index].astype(np.float64)
            kept_chunks.append(sub)
        if ci % 5 == 0:
            print(f"      Scanned {tot_rows:,} raw rows -> kept {sum(len(x) for x in kept_chunks):,} rare coding rows ({time.time()-t1:.1f}s)", flush=True)

    df = pd.concat(kept_chunks, ignore_index=True)
    del kept_chunks
    print(f"      Finished scan: {tot_rows:,} total rows, groups={sorted(groups_seen)}, kept {len(df):,} rare coding rows in {time.time()-t1:.1f}s", flush=True)

    # Map gene_name & keep protein-coding genes
    df["gene_name"] = df["gene_id"].map(gene_map)
    df = df[df["gene_name"].notna()].copy().reset_index(drop=True)
    print(f"      Protein-coding genes matched: {len(df):,} rows across {df['gene_id'].nunique():,} unique genes", flush=True)

    # Parse locus & alleles -> chr, pos, ref, alt, variantID (chr1:12345:A:G)
    t2 = time.time()
    print("[3/5] Parsing variantID and joining HMM RGC-ME constraint (prob_0)...", flush=True)
    loc_parts = df["locus"].str.split(":", expand=True)
    df["chr"] = loc_parts[0].astype("string")
    df["pos"] = loc_parts[1].astype(np.int64)
    al_clean = df["alleles"].str.strip("[]").str.replace('"', "", regex=False)
    al_parts = al_clean.str.split(",", expand=True)
    df["ref"] = al_parts[0].astype("string")
    df["alt"] = al_parts[1].astype("string")
    df["variantID"] = (df["chr"] + ":" + loc_parts[1] + ":" + df["ref"] + ":" + df["alt"]).astype("string")
    df.drop(columns=["locus", "alleles"], inplace=True)

    # Deduplicate (variantID, group, gene_id) if any duplicate rows exist
    n_before = len(df)
    df = df.drop_duplicates(subset=["variantID", "group", "gene_id"]).reset_index(drop=True)
    if len(df) != n_before:
        print(f"      Deduplicated {n_before - len(df):,} duplicate (variantID, group, gene_id) rows", flush=True)

    hmm = pd.read_csv(
        f"{REF_DATA}/HMM_rgc_0.9_over20_chr2_predictions_rgc_wes.tsv.gz",
        sep="\t",
        usecols=["chr", "pos", "prob_0"],
        dtype={"chr": "string", "pos": "int64", "prob_0": "float64"},
    )
    df = pd.merge(df, hmm, on=["chr", "pos"], how="inner")
    del hmm
    print(f"      Matched HMM constraint positions: {len(df):,} rows across {df['gene_id'].nunique():,} genes in {time.time()-t2:.1f}s", flush=True)

    # Backfill any missing AlphaMissense on missense variants from AlphaMissense_hg38.tsv.gz
    t3 = time.time()
    need_am = df["alpha_missense"].isna() & (df["consequence"] == "missense_variant")
    print(f"[4/5] BipEx native AlphaMissense present on {df['alpha_missense'].notna().sum():,} rows; {need_am.sum():,} missense missing -> backfilling from AlphaMissense_hg38...", flush=True)
    df["am_pathogenicity"] = df["alpha_missense"].astype(np.float64)
    if int(need_am.sum()) > 0:
        miss_u = df.loc[need_am, ["chr", "pos", "ref", "alt"]].drop_duplicates()
        wanted = pd.MultiIndex.from_arrays([miss_u["chr"], miss_u["pos"], miss_u["ref"], miss_u["alt"]])
        am_chunks = []
        am_reader = pd.read_csv(
            f"{REF_DATA}/AlphaMissense_hg38.tsv.gz",
            sep="\t",
            header=3,
            usecols=["#CHROM", "POS", "REF", "ALT", "am_pathogenicity"],
            dtype={"#CHROM": "string", "POS": "int64", "REF": "string", "ALT": "string", "am_pathogenicity": "float64"},
            chunksize=5_000_000,
        )
        for ch in am_reader:
            ch = ch.rename(columns={"#CHROM": "chr", "POS": "pos", "REF": "ref", "ALT": "alt"})
            idx = pd.MultiIndex.from_arrays([ch["chr"], ch["pos"], ch["ref"], ch["alt"]])
            sub = ch[idx.isin(wanted)]
            if len(sub):
                am_chunks.append(sub)
        if am_chunks:
            am_col = pd.concat(am_chunks, ignore_index=True).groupby(["chr", "pos", "ref", "alt"], sort=False, as_index=False)["am_pathogenicity"].max()
            am_col = am_col.rename(columns={"am_pathogenicity": "am_ext"})
            df = pd.merge(df, am_col, on=["chr", "pos", "ref", "alt"], how="left")
            df["am_pathogenicity"] = df["am_pathogenicity"].fillna(df["am_ext"])
            df.drop(columns=["am_ext"], inplace=True)
        print(f"      Backfilled AlphaMissense -> now {df['am_pathogenicity'].notna().sum():,} rows covered ({time.time()-t3:.1f}s)", flush=True)

    # Compute Firth (+0.5) 2x2 log-OR & variance strictly for Frequentist vs. Bayesian calibration benchmark
    t4 = time.time()
    print("[5/5] Computing Firth benchmark quantities & writing parquet...", flush=True)
    alt_case = df["ac_case"].to_numpy(np.float64)
    alt_ctrl = df["ac_ctrl"].to_numpy(np.float64)
    ref_case = np.maximum(df["an_case"].to_numpy(np.float64) - alt_case, 0.0)
    ref_ctrl = np.maximum(df["an_ctrl"].to_numpy(np.float64) - alt_ctrl, 0.0)
    df["beta_firth"] = np.log(((0.5 + alt_case) * (0.5 + ref_ctrl)) / ((0.5 + ref_case) * (0.5 + alt_ctrl)))
    df["var_firth"] = (1.0 / (0.5 + ref_case)) + (1.0 / (0.5 + ref_ctrl)) + (1.0 / (0.5 + alt_case)) + (1.0 / (0.5 + alt_ctrl))
    df["beta_hybrid"] = df["beta_firth"]
    df["var_hybrid"] = df["var_firth"]
    df["used_firth_fallback"] = True
    df["ac_case"] = df["ac_case"].astype(np.int32)
    df["ac_ctrl"] = df["ac_ctrl"].astype(np.int32)
    df["an_case"] = df["an_case"].astype(np.int32)
    df["an_ctrl"] = df["an_ctrl"].astype(np.int32)

    df.to_parquet(OUT_PARQUET, index=False)
    print(f"      Saved {len(df):,} annotated BipEx rare coding rows to {OUT_PARQUET} in {time.time()-t4:.1f}s (total {time.time()-t0:.1f}s)", flush=True)
    print("      Consequence counts:")
    print(df["consequence"].value_counts().to_string())
    print("      Group counts:")
    print(df["group"].value_counts().to_string())
    print("      AN_case quantiles:", np.quantile(df["an_case"], [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).astype(int))
    print("      AN_ctrl quantiles:", np.quantile(df["an_ctrl"], [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]).astype(int))


if __name__ == "__main__":
    main()
