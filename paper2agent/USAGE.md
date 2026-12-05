# Paper2Agent MCP Server — BipEx v2 Bipolar Meta-Regression

Turns **"Bayesian Beta-Binomial Meta-Regression Uncovers Calcium-Clearance and Valproate-Complex Risk Genes in Bipolar Disorder"** ([Interactive Portal](https://marivascruz.github.io/bipex-bayesian-metaregression/) · [Manuscript PDF](https://marivascruz.github.io/bipex-bayesian-metaregression/docs/bipex_bayesian_metaregression_manuscript.pdf)) into an interactive, verified **Model Context Protocol (MCP)** research agent following the Stanford Paper2Agent architecture.

Zero mandatory third-party packages are required — Python 3.9+ runs the full MCP JSON-RPC 2.0 server out of the box and automatically caches live data from `https://marivascruz.github.io/bipex-bayesian-metaregression/data/` if run outside a local clone.

---

## Quick Start

### 1. One-Line Install into Claude Code (No Repo Clone Needed)
```bash
mkdir -p ~/.rivas-paper2agent && curl -fsSL https://raw.githubusercontent.com/marivascruz/bipex-bayesian-metaregression/main/paper2agent/src/bipex_bbmr_mcp.py -o ~/.rivas-paper2agent/bipex_bbmr_mcp.py && claude mcp add bipex-bipolar-bbmr-paper2agent --scope user -- python3 ~/.rivas-paper2agent/bipex_bbmr_mcp.py
```

### 2. From a Local Clone
```bash
git clone https://github.com/marivascruz/bipex-bayesian-metaregression.git
claude mcp add bipex-bipolar-bbmr-paper2agent --scope user -- python3 "$(pwd)/bipex-bayesian-metaregression/paper2agent/src/bipex_bbmr_mcp.py"
```

### 3. Claude Desktop / Cursor / Antigravity / Windsurf (`mcpServers` JSON)
```json
{
  "mcpServers": {
    "bipex-bipolar-bbmr-paper2agent": {
      "command": "python3",
      "args": ["/path/to/bipex-bayesian-metaregression/paper2agent/src/bipex_bbmr_mcp.py"]
    }
  }
}
```

### 4. Local Self-Test & Schema Inspection
```bash
python3 paper2agent/src/bipex_bbmr_mcp.py --self-test
python3 paper2agent/src/bipex_bbmr_mcp.py --describe
```

---

## Exposed MCP Primitives

### Tools (6)
- **`get_bipex_calibration`** — Return BipEx v2 calibration (64,435 cases, 168,101 controls, 646 strata, phi_c=18.72, 0/291 giants, IGLL5 audit).
- **`query_bipex_discoveries`** — Query BipEx v2 primary (AF <= 10^-3) or ultra-rare sensitivity (AF <= 10^-4) bipolar disorder discoveries.
- **`compare_bipex_portal_14`** — Compare BBMR head-to-head against all 14 established bipex.broadinstitute.org exome-wide significant genes.
- **`query_bipex_pathways`** — Query FDR-significant bipolar complexes (NCOR1-HDAC3 valproate, Ca2+ clearance triad, thyroid signaling).
- **`get_pharmacological_complexes`** — Return structured pharmacological synthesis tying discovered BipEx v2 genes to valproate, lithium, and Ca2+ homeostasis.
- **`compute_bipex_strata_offset`** — Compute exact exposure-calibrated case-allele probability mu_i across BipEx v2 (AN_case, AN_ctrl) coverage strata.

### Resources (4)
- **`paper://bipex/metadata`** (`application/json`) — Paper2Agent metadata, bioRxiv ID, manuscript PDF URL, and software links.
- **`paper://bipex/abstract`** (`text/plain`) — Full abstract of the 12-page BipEx v2 Bipolar manuscript.
- **`paper://bipex/calibration`** (`application/json`) — Cohort overdispersion, giant-gene collapse, and IGLL5 audit.
- **`paper://bipex/portal-14-comparison`** (`application/json`) — Side-by-side comparison across all 14 established bipex.broadinstitute.org genes.

### Prompts (3)
- **`compare_with_bipex_browser`** — Compare BBMR recoveries against all 14 bipex.broadinstitute.org browser genes and summarize the 8 new risk genes.
- **`explore_valproate_calcium_complexes`** — Synthesize the NCOR1-HDAC3 valproate corepressor and ATP2A2/SLC8A2/ATP2B2 calcium-clearance complexes.
- **`inspect_bipex_gene`** — Audit a bipolar disorder gene across AF<=10^-3 and AF<=10^-4 scans.
