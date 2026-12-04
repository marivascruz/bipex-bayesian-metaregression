# BipEx v2 Bayesian Beta-Binomial Meta-Regression

**Live Interactive Site:** [https://marivascruz.github.io/bipex-bayesian-metaregression/](https://marivascruz.github.io/bipex-bayesian-metaregression/)  
**Rivas Lab Hub:** [https://marivascruz.github.io/](https://marivascruz.github.io/) · **Comparator Portal:** [bipex.broadinstitute.org/results](https://bipex.broadinstitute.org/results)

Applying our pseudocount-free **Bayesian Beta-Binomial Meta-Regression** framework to the public **BipEx v2** Bipolar Disorder exome sequencing meta-analysis (`64,435` cases vs. `168,101` controls; `BipEx_v2_variant_results.tsv.bgz`). All reported Bayes factors below are on the $`\log_{10}`$ scale ($`\log_{10}\mathrm{BF}`$; e.g., $`\log_{10}\mathrm{BF} \ge 2.0`$ corresponds to raw $`\mathrm{BF} \ge 100`$).

- **Zero Giant-Gene False Positives:** Frequentist IVW Firth meta-regression inflates **`3,340`** genes (`245 / 247` giant coding genes with `n_g >= 1,500`; `TTN` reaches `-log10(p) = 167.41`). Pseudocount-free Beta-Binomial meta-regression across **`6,657,621`** LD-pruned protein-altering coding variants (`|r| <= 0.05`, `646` discrete `(AN_case, AN_ctrl)` exposure strata, `IGLL5` explicitly audited & excluded) collapses **all `245` giant genes to `0`** (`TTN log10(BF_joint) = -1.07`) and isolates **`21`** discoveries at `log10(BF_joint) >= 2.0`.
- **8 New Positive Bipolar Risk Genes Missed by `bipex.broadinstitute.org/results` (`AF <= 10^-3`) + Ultra-Rare `DGKB` (`AF <= 10^-4`):**
  1. **`ATP2A2`** (`SERCA2`, `log10 BF = +3.92`, BipEx `p = 4.4e-4`) — **AlphaMissense Slope + Intercept + Constraint**: Darier disease ER Ca²⁺ pump & PGC Bipolar GWAS locus.
  2. **`NCOR1`** (`log10 BF = +3.54`, BipEx `p = 0.028`) — **Pure pLoF Slope (`log10 M1 = +4.71`)**: `19` case vs `4` control coding pLoF singletons (`OR ~ 10.8`), diluted on BipEx by two intronic splice-acceptor sites injecting `55` control carriers; obligate partner of `HDAC3`.
  3. **`RBM12`** (`log10 BF = +3.45`, BipEx `p = 1.2e-4`) — **AlphaMissense + pLoF Slopes (`log10 M5 = +4.60`)**: landmark familial psychosis & bipolar disorder gene (*Nature Genetics* 2017).
  4. **`SLC8A2`** (`NCX2`, `log10 BF = +2.43`, BipEx `p = 0.013`) — **Pure AlphaMissense Slope (`log10 M2 = +3.13`)**: brain-specific Na⁺/Ca²⁺ exchanger completing the 3-gene neuronal Ca²⁺ clearance triad with `ATP2B2` & `ATP2A2`.
  5. **`GRM7`** (`mGluR7`, `log10 BF = +2.39`, BipEx `mis_p = NA`) — **Constraint + Intercept + AlphaMissense (`log10 M7 = +2.16`)**: presynaptic metabotropic glutamate receptor 7 (0 missense variants tested on BipEx).
  6. **`WNK2`** (`log10 BF = +2.33`, BipEx `mis_p = NA`) — **Pure AlphaMissense Slope (`log10 M2 = +3.19`)**: cortical KCC2/NKCC1 Cl⁻ & GABA polarity kinase (0 missense variants tested on BipEx).
  7. **`HDAC3`** (`log10 BF = +2.15`, BipEx `p = 8.8e-6`) — **AlphaMissense Slope + Intercept**: obligate catalytic partner of `NCOR1` & primary epigenetic target of **valproate**.
  8. **`UPF1`** (`log10 BF = +2.02`, BipEx `p = 0.106`) — **Baseline Intercept (`log10 BF_α = +2.35`)**: core nonsense-mediated mRNA decay helicase (`pLI = 1.0`).
  9. **`DGKB`** (`log10 BF = +2.37` at `AF <= 10^-4`, `+1.77` at `AF <= 10^-3`, BipEx `p = 2.6e-3`) — **AlphaMissense Slope + Intercept**: diacylglycerol kinase beta in canonical **IP₃/DAG/PKC lithium signaling**.
- **FDR < 0.02 Exact-Universe Pathway Convergence (`M = 18,034`):**
  - **Reactome `Loss Of MECP2 Binding Ability To NCoR/SMRT Complex`:** **`450.8×`** (`q = 0.013`; `NCOR1`, `HDAC3` — 100% newly discovered)
  - **GO:MF `P-type Calcium Transporter Activity`:** **`322.0×`** at `log10 BF >= 2` (`q = 0.0097`) tightening to **`515.3×`** at `log10 BF >= 3` (`q = 0.0055`; `ATP2B2`, `ATP2A2`)
  - **GO:BP `Regulation Of Cardiac/Excitable Membrane Conduction`:** **`169.1×`** (`q = 0.0034`; `ATP2B2`, `ATP2A2`, `SLC8A2`)

## Repository Structure
- `scripts/` — Reproducible Python pipeline (`step1_prepare_bipex_variants.py`, `step2_run_bipex_bayesian_betabinom_r005.py`, `step3_export_bipex_site_data_and_plots.py`, `build_bipex_3b1b_video.py`).
- `manuscript/` — Complete 12-page two-column research article manuscript (`bipex_bayesian_metaregression_manuscript.tex` + compiled PDF + 5 vector publication figures; bioRxiv `BIORXIV/2026/770872`).
- `src/` & `public/` — Interactive React + Vite + Tailwind + KaTeX application, 4-axis JSON/TSV bundle, embedded 6-page PDF, and 1080p 3Blue1Brown video explainer.
- `docs/` — Pre-built production bundle served on GitHub Pages.
