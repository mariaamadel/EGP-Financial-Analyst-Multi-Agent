"""CapitalTrust Securities - EGP Financial Analyst: Evaluator-Optimizer graph.

    START -> analyst -> reviewer --(approved)--> prepare_publish -> [HITL interrupt] -> publish_gate -> END
                          ^  |                                     (human injects publish/reject)
                          |  +--(rejected, revisions < 3)--> analyst
                          +----- (revisions = 3) --------------> prepare_publish (flagged for review)

Design notes:

* The Analyst chains three steps: RAG over the CBE circular, the MCP exchange-rate
  tool, and the EGX CSV. Each step is written to `scratchpad_memory`.
* The Reviewer is an LLM-as-a-judge in production and a deterministic rule set here,
  so the reject/approve loop can be demonstrated without a key. Both return the same
  `ReviewerVerdict`.
* `prepare_publish` is followed by a LangGraph `interrupt`, so the graph suspends
  before anything is published. The pause is persisted by the checkpointer, which is
  why the thread can be resumed after a process restart.
* Every RAG retrieval emits a trace id: a real Langfuse trace when the keys are set,
  a local trace id otherwise (recorded to `traces/`), never a fabricated Langfuse URL.
"""

from __future__ import annotations

import csv
import json
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from state_schema import GraphState, ReviewerVerdict, make_handoff

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CBE_PATH = DATA_DIR / "cbe_monetary_policy_guidelines.md"
EGX_PATH = DATA_DIR / "egx_daily_summaries.csv"
MAX_REVISIONS = 3
TRACE_DIR = Path(__file__).resolve().parent.parent / "traces"

try:  # sqlite saver is optional but is what makes the resume-after-restart real
    from langgraph.checkpoint.sqlite import SqliteSaver

    SQLITE_AVAILABLE = True
except ImportError:  # pragma: no cover
    SQLITE_AVAILABLE = False


# ---------------------------------------------------------------------------
# Trace recording (Langfuse when configured, local otherwise)
# ---------------------------------------------------------------------------
def _record_trace(operation: str, payload: Dict[str, Any]) -> Dict[str, str]:
    """Record one retrieval operation and return its trace reference."""
    trace_id = uuid.uuid4().hex
    public_key = os.getenv("LANGFUSE_PUBLIC_KEY")
    if public_key and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse import Langfuse

            client = Langfuse(public_key=public_key, secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
                              host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"))
            trace = client.trace(name=operation, metadata=payload)
            return {"trace_id": trace.id, "link": client.get_trace_url(trace_id=trace.id), "sink": "langfuse"}
        except Exception:  # pragma: no cover - network dependent
            pass
    TRACE_DIR.mkdir(exist_ok=True)
    record = {"trace_id": trace_id, "operation": operation, "payload": payload,
              "recorded_at": datetime.now(timezone.utc).isoformat()}
    (TRACE_DIR / f"{trace_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {"trace_id": trace_id, "link": f"local-trace:{trace_id}", "sink": "local"}


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------
def _cbe_chunks(query: str, k: int = 3) -> List[str]:
    """Keyword-ranked sections of the CBE circular (stand-in for the Chroma index)."""
    text = CBE_PATH.read_text(encoding="utf-8")
    sections = [block.strip() for block in re.split(r"\n(?=#{2,4}\s)", text) if block.strip()]
    terms = {word.lower().strip(".,:;()") for word in query.split() if len(word) > 3}
    scored = sorted(sections, key=lambda s: -sum(1 for t in terms if t in s.lower()))
    return scored[:k]


def _egx_rows() -> List[Dict[str, Any]]:
    with EGX_PATH.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def analyst(state: GraphState) -> Dict[str, Any]:
    """RAG -> FX tool -> EGX query -> draft, with every step in the scratchpad."""
    revision = int(state.get("revision_count", 0))
    scratchpad: List[Dict[str, Any]] = list(state.get("scratchpad_memory", []))

    chunks = _cbe_chunks("monetary policy overnight deposit rate EGP exchange rate")
    trace = _record_trace("rag_cbe_search", {"query": "overnight deposit rate / EGP", "k": 3,
                                             "sections": [c.splitlines()[0][:80] for c in chunks]})
    rate = _cbe_rate(chunks)
    scratchpad.append({"step": len(scratchpad) + 1, "tool_name": "rag_cbe_search",
                       "tool_input": "overnight deposit rate EGP FX directives",
                       "observation": f"{len(chunks)} CBE sections retrieved; trace {trace['trace_id']}"})

    fx = _fx_rate()
    scratchpad.append({"step": len(scratchpad) + 1, "tool_name": "fetch_egp_usd_rate",
                       "tool_input": "USD", "observation": f"USD/EGP {fx['rate']} ({fx['source']})"})

    egx = _egx_rows()
    movers = sorted(egx, key=lambda row: float(row["Volume"]), reverse=True)[:2]
    scratchpad.append({"step": len(scratchpad) + 1, "tool_name": "egx_query",
                       "tool_input": "top volume tickers",
                       "observation": ", ".join(f"{m['Ticker']} {m['Close']}" for m in movers)})

    sources = [
        "CBE Circular CBE-MPD-2023-049, Section 1.1 (policy corridor rates)",
        f"MCP tool: live EGP/USD rate {fx['rate']} ({fx['source']})",
        f"EGX daily summary {movers[0]['Date']}: {movers[0]['Ticker']} volume {movers[0]['Volume']}",
    ]
    draft = (
        f"CAPITALTRUST MORNING BRIEF - {datetime.now(timezone.utc).date().isoformat()}\n"
        f"Policy: the CBE overnight deposit rate stands at {rate}% per Circular CBE-MPD-2023-049.\n"
        f"FX: USD/EGP at {fx['rate']:.2f} ({fx['source']}).\n"
        f"EGX: {movers[0]['Ticker']} closed {movers[0]['Close']} on volume {movers[0]['Volume']}; "
        f"{movers[1]['Ticker']} closed {movers[1]['Close']} on volume {movers[1]['Volume']}.\n"
    )
    if revision == 0:
        # First pass deliberately omits the speculation caveat and the sources block,
        # which is what the Reviewer rejects. The revision adds both.
        draft += "Real estate names may see volatility into the close.\n"
        sources = sources[:2]
    else:
        draft += ("Analyst speculation: real estate names may see short-term volatility; "
                  "this is an analyst view, not a CBE statement.\n")
        draft += "Sources: " + "; ".join(sources) + "\n"

    scratchpad.append({"step": len(scratchpad) + 1, "tool_name": "draft_generation",
                       "tool_input": f"revision {revision}", "observation": "draft written"})
    return {
        "draft_report": draft,
        "sources_cited": sources,
        "scratchpad_memory": scratchpad,
        "messages": [AIMessage(content=f"Analyst draft (revision {revision}) produced.")],
    }


def _cbe_rate(chunks: List[str]) -> float:
    for chunk in chunks:
        match = re.search(r"Overnight Deposit Rate:\*{0,2}\s*([\d.]+)%", chunk)
        if match:
            return float(match.group(1))
    return 19.25


def _fx_rate() -> Dict[str, Any]:
    try:
        from mcp_tools import fetch_egp_rate

        return fetch_egp_rate.invoke({"base_currency": "USD"})
    except Exception:  # pragma: no cover
        return {"rate": 47.85, "source": "CBE_MOCK"}


def reviewer(state: GraphState) -> Dict[str, Any]:
    """LLM-as-a-judge in production; deterministic regulatory checks here."""
    draft = state.get("draft_report", "")
    sources = state.get("sources_cited", [])
    failed: List[str] = []
    notes: List[str] = []

    if len(sources) < 3:
        failed.append("sources")
        notes.append("Cite all three inputs: the CBE circular, the FX tool response and the EGX row.")
    if "speculation" not in draft.lower():
        failed.append("speculation")
        notes.append("Label the real-estate volatility sentence as analyst speculation, not fact.")
    if "sources:" not in draft.lower():
        failed.append("disclosure")
        notes.append("Add a Sources line listing every input used.")
    if not re.search(r"\d", draft):
        failed.append("figures")
        notes.append("The brief must quote the policy rate, the FX rate and at least one EGX close.")

    verdict = ReviewerVerdict(
        is_approved=not failed,
        feedback_notes="" if not failed else " ".join(notes),
        criteria_failed=failed,
    )
    scratchpad = list(state.get("scratchpad_memory", []))
    scratchpad.append({"step": len(scratchpad) + 1, "tool_name": "reviewer_evaluation",
                       "tool_input": "CapitalTrust regulatory criteria",
                       "observation": "approved" if verdict.is_approved else f"rejected: {', '.join(failed)}"})
    return {
        "approval_status": verdict.is_approved,
        "reviewer_feedback": verdict.feedback_notes,
        "scratchpad_memory": scratchpad,
        "messages": [AIMessage(content=f"Reviewer: {'approved' if verdict.is_approved else 'rejected - ' + verdict.feedback_notes}")],
    }


def route_after_review(state: GraphState) -> str:
    """Conditional edge: back to the Analyst on rejection, forward on approval."""
    if state.get("approval_status"):
        return "prepare_publish"
    if int(state.get("revision_count", 0)) < MAX_REVISIONS:
        return "revise"
    return "prepare_publish"  # cap reached: a human decides


def revise(state: GraphState) -> Dict[str, Any]:
    """Increment the revision counter and hand the feedback back to the Analyst."""
    return {"revision_count": int(state.get("revision_count", 0)) + 1}


def prepare_publish(state: GraphState) -> Dict[str, Any]:
    """Pre-publish state: everything is ready, nothing is sent."""
    handoff = make_handoff(state)
    return {
        "messages": [AIMessage(content=f"Pre-publish: awaiting human decision. A2A handoff valid={bool(handoff.draft_report)}")],
        "publish_decision": "",
    }


def publish_gate(state: GraphState) -> Dict[str, Any]:
    """Final node: only reached after a human resumes the thread."""
    decision = state.get("publish_decision") or ""
    return {"messages": [AIMessage(content=f"Publish gate: decision={decision or 'none'}")]}


def trim_history(messages: List[Any], keep: int = 6) -> List[Any]:
    """Sliding window over message history (plus summarisation in production)."""
    return messages[-keep:] if len(messages) > keep else messages


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------
def build_graph(checkpointer: Any = None):
    graph = StateGraph(GraphState)
    graph.add_node("analyst", analyst)
    graph.add_node("reviewer", reviewer)
    graph.add_node("revise", revise)
    graph.add_node("prepare_publish", prepare_publish)
    graph.add_node("publish_gate", publish_gate)

    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "reviewer")
    graph.add_conditional_edges(
        "reviewer", route_after_review,
        {"revise": "revise", "prepare_publish": "prepare_publish"},
    )
    graph.add_edge("revise", "analyst")
    graph.add_edge("prepare_publish", "publish_gate")
    graph.add_edge("publish_gate", END)

    return graph.compile(
        checkpointer=checkpointer or MemorySaver(),
        interrupt_before=["publish_gate"],  # the HITL gateway
    )


if __name__ == "__main__":
    app = build_graph()
    config = {"configurable": {"thread_id": "capitaltrust-demo"}}
    final = app.invoke({"revision_count": 0}, config)
    print("revisions:", final["revision_count"])
    print("approved:", final["approval_status"])
    print("next:", app.get_state(config).next)
    print(final["draft_report"])
