#!/usr/bin/env python3
"""
Paper2Agent MCP Server: BipEx v2 Bipolar Disorder Bayesian Beta-Binomial Meta-Regression
Paper: "Bayesian Beta-Binomial Meta-Regression Uncovers Calcium-Clearance and Valproate-Complex
        Risk Genes in Bipolar Disorder" (Manuel A. Rivas, Stanford University; BIORXIV/2026/770872)
Portal: https://marivascruz.github.io/bipex-bayesian-metaregression/
Repo:   https://github.com/marivascruz/bipex-bayesian-metaregression
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SERVER_NAME = "bipex-bipolar-bbmr-paper2agent"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

SITE_BASE_URL = "https://marivascruz.github.io/bipex-bayesian-metaregression"
REPO_URL = "https://github.com/marivascruz/bipex-bayesian-metaregression"
PACKAGE_URL = "https://github.com/marivascruz/betabinom-metaregression"
MANUSCRIPT_PDF_URL = f"{SITE_BASE_URL}/docs/bipex_bayesian_metaregression_manuscript.pdf"

LOCAL_DATA_CANDIDATES = [
    Path(os.environ.get("PAPER2AGENT_DATA_DIR", "")) if os.environ.get("PAPER2AGENT_DATA_DIR") else None,
    Path(__file__).resolve().parents[2] / "docs" / "data",
    Path(__file__).resolve().parents[2] / "public" / "data",
]
CACHE_DIR = Path.home() / ".cache" / "rivas-paper2agent" / "bipex-bayesian-metaregression"

PAPER_ABSTRACT = (
    "Applying pseudocount-free Bayesian Beta-Binomial meta-regression across 6,657,621 LD-pruned "
    "(|r| <= 0.05) protein-altering coding variants in 18,035 autosomal genes from BipEx v2 "
    "(64,435 bipolar disorder cases, 168,101 controls; 646 haplotype-coverage strata; phi_c = 18.72), "
    "we achieve a length-invariant exome null (0/291 giant genes surviving; TTN = -1.07), recover 9/14 "
    "established BipEx v2 browser genes at log10 BF_joint >= 2.0, and uncover 8 new primary bipolar "
    "risk genes (ATP2A2, NCOR1, RBM12, SLC8A2, GRM7, WNK2, HDAC3, UPF1) plus ultra-rare sensitivity "
    "discoveries TMUB2 and DGKB at AF <= 10^-4. These assemble into the obligate NCOR1-HDAC3 valproate "
    "epigenetic corepressor complex (450.8x, q = 0.013) and a three-engine neuronal Ca2+ clearance triad "
    "(ATP2A2/SERCA2, SLC8A2/NCX2, ATP2B2/PMCA2; 169-515x, q = 0.0034)."
)

_MEM_CACHE: Dict[str, Any] = {}


def _load_json(rel_path: str) -> Any:
    if rel_path in _MEM_CACHE:
        return _MEM_CACHE[rel_path]
    for base in LOCAL_DATA_CANDIDATES:
        if base and (base / rel_path).is_file():
            data = json.loads((base / rel_path).read_text(encoding="utf-8"))
            _MEM_CACHE[rel_path] = data
            return data
    cache_file = CACHE_DIR / rel_path
    if cache_file.is_file():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        _MEM_CACHE[rel_path] = data
        return data
    url = f"{SITE_BASE_URL}/data/{rel_path}"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
    cache_file.write_text(raw, encoding="utf-8")
    data = json.loads(raw)
    _MEM_CACHE[rel_path] = data
    return data


# =========================================================================
# PAPER2AGENT SCIENTIFIC TOOLS
# =========================================================================

def get_bipex_calibration() -> Dict[str, Any]:
    """Return BipEx v2 calibration (64,435 cases, 168,101 controls, 646 strata, phi_c=18.72, 0/291 giants, IGLL5 audit)."""
    return _load_json("calibration.json")


def query_bipex_discoveries(
    af_cutoff: str = "af001",
    gene: Optional[str] = None,
    new_only: bool = False,
    primary_driver: Optional[str] = None,
) -> Dict[str, Any]:
    """Query BipEx v2 primary (AF <= 10^-3) or ultra-rare sensitivity (AF <= 10^-4) bipolar disorder discoveries.

    Args:
        af_cutoff: 'af001' (primary, 21 hits incl. 8 new genes) or 'af0001' (ultra-rare sensitivity, 20 hits incl. TMUB2 & DGKB).
        gene: Optional gene symbol filter (case-insensitive).
        new_only: If true, return only newly discovered genes missed by bipex.broadinstitute.org.
        primary_driver: Optional substring filter ('Intercept', 'pLoF', 'AlphaMissense', 'Constraint').
    """
    fn = "discoveries_af0001_sensitivity.json" if af_cutoff.strip().lower() == "af0001" else "discoveries_4axis.json"
    rows = list(_load_json(fn))
    if gene:
        gq = gene.strip().upper()
        exact = [r for r in rows if r["gene"].upper() == gq]
        rows = exact if exact else [r for r in rows if gq in r["gene"].upper()]
    if new_only:
        rows = [r for r in rows if bool(r.get("missed_portal"))]
    if primary_driver:
        pq = primary_driver.strip().lower()
        rows = [r for r in rows if pq in str(r.get("primary_driver", "")).lower()]
    rows.sort(key=lambda r: float(r.get("bf_joint", -99)), reverse=True)
    return {"af_cutoff": af_cutoff, "count": len(rows), "discoveries": rows}


def compare_bipex_portal_14(gene: Optional[str] = None) -> Dict[str, Any]:
    """Compare BBMR head-to-head against all 14 established bipex.broadinstitute.org exome-wide significant genes.

    Args:
        gene: Optional gene symbol filter among the 14 portal genes.
    """
    rows = list(_load_json("bipex_portal_14_comparison.json"))
    if gene:
        gq = gene.strip().upper()
        rows = [r for r in rows if r["gene"].upper() == gq]
    recovered = sum(1 for r in rows if bool(r.get("recovered_bf2")))
    return {"count": len(rows), "recovered_at_bf2": recovered, "comparison": rows}


def query_bipex_pathways(subset: str = "BIPEX_RISK", limit: int = 15) -> Dict[str, Any]:
    """Query FDR-significant bipolar complexes (NCOR1-HDAC3 valproate, Ca2+ clearance triad, thyroid signaling).

    Args:
        subset: One of 'BIPEX_RISK', 'BIPEX_ALL', 'BIPEX_AF0001'.
        limit: Maximum entries to return.
    """
    pw = _load_json("pathways.json")
    sk = subset.strip().upper()
    if sk not in pw:
        return {"error": f"Unknown subset '{subset}'. Valid keys: {list(pw.keys())}"}
    val = pw[sk]
    cap = max(1, min(int(limit), 50))
    if isinstance(val, dict):
        return {"subset": sk, "tiers": {k: (v[:cap] if isinstance(v, list) else v) for k, v in val.items()}}
    return {"subset": sk, "pathways": val[:cap] if isinstance(val, list) else val}


def get_pharmacological_complexes() -> Dict[str, Any]:
    """Return structured pharmacological synthesis tying discovered BipEx v2 genes to valproate, lithium, and Ca2+ homeostasis."""
    d_af001 = {r["gene"]: r for r in _load_json("discoveries_4axis.json")}
    d_af0001 = {r["gene"]: r for r in _load_json("discoveries_af0001_sensitivity.json")}
    return {
        "valproate_epigenetic_corepressor": {
            "complex": "NCOR1-HDAC3 Histone Deacetylase Corepressor Complex",
            "fold_enrichment": 450.8,
            "fdr_q": 0.013,
            "mechanism": "Direct pharmacological target of valproic acid (HDAC inhibition); 100% newly discovered.",
            "genes": [d_af001.get("NCOR1"), d_af001.get("HDAC3")],
        },
        "neuronal_calcium_clearance_triad": {
            "complex": "SERCA2 (ATP2A2) + NCX2 (SLC8A2) + PMCA2 (ATP2B2)",
            "fold_enrichment_range": "169.1x - 515.3x",
            "fdr_q": 0.0034,
            "mechanism": "Three major ATP-dependent & Na+/Ca2+ presynaptic calcium-extrusion engines; ATP2A2 causes Mendelian Darier disease with bipolar comorbidity.",
            "genes": [d_af001.get("ATP2A2"), d_af001.get("SLC8A2"), d_af001.get("ATP2B2")],
        },
        "lithium_signaling_axis": {
            "complex": "AKAP11 (GSK3beta anchor) + DGKB (Diacylglycerol kinase beta)",
            "mechanism": "Connects established lithium-pathway anchor AKAP11 with ultra-rare AF<=10^-4 discovery DGKB (DAG/PKC lithium-responsive signaling).",
            "genes": [d_af001.get("AKAP11"), d_af0001.get("DGKB")],
        },
    }


def compute_bipex_strata_offset(
    an_case: int,
    an_ctrl: int,
    d0: float = 0.0,
    d_strat: float = 0.0,
    theta: float = 0.0,
) -> Dict[str, Any]:
    """Compute exact exposure-calibrated case-allele probability mu_i across BipEx v2 (AN_case, AN_ctrl) coverage strata.

    Args:
        an_case: Case allele number (> 0).
        an_ctrl: Control allele number (> 0).
        d0: Global cohort intercept offset.
        d_strat: Empirical-Bayes ridge stratum shift (kappa = 25).
        theta: Variant log-odds effect shift.
    """
    if an_case <= 0 or an_ctrl <= 0:
        return {"error": "an_case and an_ctrl must be > 0"}
    stratum_id = (round(10.0 * math.log(an_case)), round(10.0 * math.log(an_ctrl)))
    eta0 = math.log(float(an_case) / float(an_ctrl)) + float(d0) + float(d_strat)
    mu0 = 1.0 / (1.0 + math.exp(-max(min(eta0, 30.0), -30.0)))
    mu1 = 1.0 / (1.0 + math.exp(-max(min(eta0 + float(theta), 30.0), -30.0)))
    return {
        "stratum_key": list(stratum_id),
        "case_ctrl_an_ratio": round(an_case / an_ctrl, 6),
        "eta0": round(eta0, 6),
        "mu0_null_case_prob": round(mu0, 6),
        "mu1_shifted_case_prob": round(mu1, 6),
        "implied_odds_ratio": round(math.exp(float(theta)), 4),
    }


RESOURCES: Dict[str, Dict[str, Any]] = {
    "paper://bipex/metadata": {
        "name": "BipEx v2 Bipolar BBMR Metadata",
        "mimeType": "application/json",
        "description": "Paper2Agent metadata, bioRxiv ID, manuscript PDF URL, and software links.",
        "loader": lambda: {
            "title": "Bayesian Beta-Binomial Meta-Regression Uncovers Calcium-Clearance and Valproate-Complex Risk Genes in Bipolar Disorder",
            "author": "Manuel A. Rivas",
            "preprint_id": "BIORXIV/2026/770872",
            "portal_url": SITE_BASE_URL,
            "manuscript_pdf_url": MANUSCRIPT_PDF_URL,
            "repository_url": REPO_URL,
            "package_url": PACKAGE_URL,
        },
    },
    "paper://bipex/abstract": {
        "name": "Manuscript Abstract",
        "mimeType": "text/plain",
        "description": "Full abstract of the 12-page BipEx v2 Bipolar manuscript.",
        "loader": lambda: PAPER_ABSTRACT,
    },
    "paper://bipex/calibration": {
        "name": "BipEx v2 Calibration & IGLL5 Audit",
        "mimeType": "application/json",
        "description": "Cohort overdispersion, giant-gene collapse, and IGLL5 audit.",
        "loader": lambda: _load_json("calibration.json"),
    },
    "paper://bipex/portal-14-comparison": {
        "name": "Head-to-Head vs 14 BipEx v2 Browser Genes",
        "mimeType": "application/json",
        "description": "Side-by-side comparison across all 14 established bipex.broadinstitute.org genes.",
        "loader": lambda: _load_json("bipex_portal_14_comparison.json"),
    },
}

PROMPTS: Dict[str, Dict[str, Any]] = {
    "compare_with_bipex_browser": {
        "description": "Compare BBMR recoveries against all 14 bipex.broadinstitute.org browser genes and summarize the 8 new risk genes.",
        "arguments": [],
        "builder": lambda args: (
            "Call `compare_bipex_portal_14()` and `query_bipex_discoveries(af_cutoff='af001', new_only=True)` "
            "to summarize the 9/14 browser recoveries and the 8 newly discovered bipolar genes."
        ),
    },
    "explore_valproate_calcium_complexes": {
        "description": "Synthesize the NCOR1-HDAC3 valproate corepressor and ATP2A2/SLC8A2/ATP2B2 calcium-clearance complexes.",
        "arguments": [],
        "builder": lambda args: (
            "Call `get_pharmacological_complexes()` and `query_bipex_pathways(subset='BIPEX_RISK')` to present "
            "the genetic and pharmacological convergence on valproate, lithium, and neuronal Ca2+ clearance."
        ),
    },
    "inspect_bipex_gene": {
        "description": "Audit a bipolar disorder gene across AF<=10^-3 and AF<=10^-4 scans.",
        "arguments": [{"name": "gene", "description": "HGNC gene symbol (e.g., ATP2A2, NCOR1, HDAC3, AKAP11, DGKB)", "required": True}],
        "builder": lambda args: (
            f"Call `query_bipex_discoveries(af_cutoff='af001', gene='{args.get('gene', 'ATP2A2')}')` and "
            f"`query_bipex_discoveries(af_cutoff='af0001', gene='{args.get('gene', 'ATP2A2')}')` and report 4-axis BFs and biology."
        ),
    },
}

TOOLS: Dict[str, Callable[..., Any]] = {
    "get_bipex_calibration": get_bipex_calibration,
    "query_bipex_discoveries": query_bipex_discoveries,
    "compare_bipex_portal_14": compare_bipex_portal_14,
    "query_bipex_pathways": query_bipex_pathways,
    "get_pharmacological_complexes": get_pharmacological_complexes,
    "compute_bipex_strata_offset": compute_bipex_strata_offset,
}


def _py_type_to_schema(ann: Any) -> Dict[str, Any]:
    s = str(ann)
    if ann is bool or "bool" in s:
        return {"type": "boolean"}
    if ann is int or ("int" in s and "float" not in s):
        return {"type": "integer"}
    if ann is float or "float" in s:
        return {"type": "number"}
    return {"type": "string"}


def _tool_descriptor(name: str, fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    props: Dict[str, Any] = {}
    req: List[str] = []
    for pname, param in sig.parameters.items():
        props[pname] = _py_type_to_schema(param.annotation)
        if param.default is inspect.Parameter.empty:
            req.append(pname)
        elif param.default is not None:
            props[pname]["default"] = param.default
    doc = (inspect.getdoc(fn) or "").strip()
    return {
        "name": name,
        "description": doc.splitlines()[0] if doc else name,
        "inputSchema": {"type": "object", "properties": props, "required": req},
    }


def _handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method, req_id, params = msg.get("method"), msg.get("id"), (msg.get("params") or {})
    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()]}}
    if method == "tools/call":
        tname = params.get("name")
        if tname not in TOOLS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
        try:
            res = TOOLS[tname](**(params.get("arguments") or {}))
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": False}}
        except Exception as exc:
            return {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": f"Tool error: {exc}"}], "isError": True}}
    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": [{"uri": u, "name": m["name"], "mimeType": m["mimeType"], "description": m["description"]} for u, m in RESOURCES.items()]}}
    if method == "resources/read":
        uri = params.get("uri")
        if uri not in RESOURCES:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource: {uri}"}}
        m = RESOURCES[uri]
        val = m["loader"]()
        text = val if isinstance(val, str) else json.dumps(val, indent=2)
        return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": uri, "mimeType": m["mimeType"], "text": text}]}}
    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": [{"name": k, "description": v["description"], "arguments": v["arguments"]} for k, v in PROMPTS.items()]}}
    if method == "prompts/get":
        pname = params.get("name")
        if pname not in PROMPTS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown prompt: {pname}"}}
        text = PROMPTS[pname]["builder"](params.get("arguments") or {})
        return {"jsonrpc": "2.0", "id": req_id, "result": {"description": PROMPTS[pname]["description"], "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}}
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _run_stdio_loop() -> None:
    buf_in, buf_out = sys.stdin.buffer, sys.stdout.buffer
    while True:
        line = buf_in.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        use_cl = False
        if stripped.lower().startswith(b"content-length:"):
            use_cl = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = buf_in.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = buf_in.read(length)
        else:
            body = stripped
        try:
            msg = json.loads(body.decode("utf-8"))
        except Exception:
            continue
        resp = _handle_rpc(msg)
        if resp is not None:
            payload = json.dumps(resp).encode("utf-8")
            buf_out.write((f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload) if use_cl else (payload + b"\n"))
            buf_out.flush()


def _run_self_test() -> Dict[str, Any]:
    d1 = query_bipex_discoveries("af001")
    assert d1["count"] == 21
    p14 = compare_bipex_portal_14()
    assert p14["count"] == 14 and p14["recovered_at_bf2"] == 9
    cx = get_pharmacological_complexes()
    assert cx["valproate_epigenetic_corepressor"]["genes"][0]["gene"] == "NCOR1"
    return {
        "server": SERVER_NAME,
        "status": "PASSED",
        "checks": {
            "primary_discoveries": d1["count"],
            "portal_14_recovered": f"{p14['recovered_at_bf2']}/{p14['count']}",
            "ncor1_bf_joint": cx["valproate_epigenetic_corepressor"]["genes"][0]["bf_joint"],
            "atp2a2_bf_joint": cx["neuronal_calcium_clearance_triad"]["genes"][0]["bf_joint"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper2Agent MCP server for BipEx v2 Bipolar BBMR.")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    if args.describe:
        print(json.dumps({
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()],
            "resources": list(RESOURCES.keys()),
            "prompts": list(PROMPTS.keys()),
        }, indent=2))
        return
    _run_stdio_loop()


if __name__ == "__main__":
    main()
