LangGraph evaluator-optimizer that drafts the CapitalTrust EGP morning brief from CBE, EGX and FX data, self-reviews it, and pauses for human sign-off before publishing.
# 16676 - EGP Financial Analyst: Evaluator-Optimizer Multi-Agent System

**Assignment:** Production-Ready Agent Systems - Sprint Project (CapitalTrust Securities)

## What this is

A LangGraph multi-agent system that drafts CapitalTrust's daily EGP brief from CBE policy
(RAG), a live/mocked EGP-USD rate via an MCP tool, and EGX daily summaries. An Analyst node
drafts, a Reviewer node judges against regulatory criteria, the graph loops until approved,
then suspends at a human pre-publish gateway that a director resumes.

## Contents

```
deliverables/
├── data/
│   ├── egx_daily_summaries.csv
│   └── cbe_monetary_policy_guidelines.md
├── src/
│   ├── state_schema.py       TypedDict state, A2A handoff, ReviewerVerdict, scratchpad
│   ├── mcp_tools.py          fetch_egp_rate tool + MCP client loader
│   ├── workflow_graph.py     Analyst / Reviewer / revise / prepare_publish / publish_gate
│   └── mcp_egp_server.py     FastMCP server for the FX tool
├── notebooks/
│   └── system_execution.ipynb  executed: Chroma ingest, EGX context, reject->approve, interrupt, resume
├── schemas/a2a_message_schema.json
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/system_execution.ipynb    # already executed, outputs included
python src/workflow_graph.py                          # headless run of the same graph
```

Optional keys: `OPENAI_API_KEY` (live model and embeddings), `LANGFUSE_PUBLIC_KEY` /
`LANGFUSE_SECRET_KEY` (real trace links). Without them the graph runs offline: the Reviewer is
a deterministic rule set, embeddings are local, and each retrieval records a `local-trace:` id
in `traces/`. No Langfuse URL is ever fabricated.

## What the notebook demonstrates

| Criterion | Evidence in the notebook |
| --- | --- |
| Self-correction | Draft 0 is rejected (fewer than three sources, unlabelled speculation, no Sources line); the Analyst revises; the Reviewer approves |
| State persistence | The sqlite checkpoint is closed, the graph is rebuilt from disk, and the interrupted thread resumes with the director's `publish` decision |
| Schema compliance | The A2A handoff validates against `A2AHandoff`; a rejected `ReviewerVerdict` without feedback is refused |
| Auditability | Every RAG retrieval emits a trace id and link; the scratchpad records each tool call with its observation |
