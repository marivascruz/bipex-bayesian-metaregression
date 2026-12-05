# Paper2Agent Validation Report — bipex-bipolar-bbmr-paper2agent

- **Verified At:** `2026-12-05T20:05:27Z`
- **Protocol:** MCP JSON-RPC 2.0 (`2024-11-05`) over stdio
- **Server Entrypoint:** `paper2agent/src/bipex_bbmr_mcp.py`
- **Status:** **PASSED** (`initialize`, `ping`, `tools/list`, `resources/list`, `resources/read`, `prompts/list`, `prompts/get`, and live `tools/call` verified against published paper data)

## Ground-Truth Paper Self-Test Assertions

| Metric / Assertion | Observed Value | Status |
| :--- | :--- | :--- |
| `primary_discoveries` | `21` | PASS |
| `portal_14_recovered` | `9/14` | PASS |
| `ncor1_bf_joint` | `3.54` | PASS |
| `atp2a2_bf_joint` | `3.92` | PASS |

## End-to-End MCP `tools/call` Verification

| Tool | Test Arguments | Response Payload | Status |
| :--- | :--- | ---: | :--- |
| `get_bipex_calibration` | `{}` | 1,929 B | PASS |
| `query_bipex_discoveries` | `{"af_cutoff": "af001", "new_only": true}` | 19,493 B | PASS |
| `compare_bipex_portal_14` | `{}` | 4,511 B | PASS |
| `get_pharmacological_complexes` | `{}` | 11,896 B | PASS |
