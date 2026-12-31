"""CapitalTrust Securities - shared state and A2A message models.

The graph state carries a scratchpad for intermediate reasoning, the draft and its
review verdict, and the message history that the Analyst/Reviewer loop appends to.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field, field_validator


class A2AHandoff(BaseModel):
    """Agent-to-agent handoff message (matches schemas/a2a_message_schema.json)."""

    draft_report: str = Field(description="The current draft of the financial brief.")
    sources_cited: List[str] = Field(min_length=1, description="Sources used by the Analyst.")
    reviewer_feedback: str = Field(default="", description="Reviewer feedback for the Analyst.")
    approval_status: bool = Field(description="True when the draft is ready for the human gateway.")
    scratchpad_memory: List[Dict[str, Any]] = Field(
        default_factory=list, description="Reasoning steps: step, tool_name, tool_input, observation."
    )
    market_context: Optional[Dict[str, Any]] = Field(
        default=None, description="live_egp_usd, egx30_trend, cbe_policy_rate."
    )


class ReviewerVerdict(BaseModel):
    """The Reviewer node's structured verdict."""

    is_approved: bool = Field(description="True only if the draft passes all regulatory criteria.")
    feedback_notes: str = Field(
        default="", description="Specific corrections the Analyst must make. Empty when approved."
    )
    criteria_failed: List[str] = Field(
        default_factory=list, description="Which criteria failed: sources, figures, speculation, disclosure."
    )

    @field_validator("feedback_notes")
    @classmethod
    def _feedback_required_when_rejected(cls, value: str, info):
        if info.data.get("is_approved") is False and not value.strip():
            raise ValueError("a rejected draft must carry feedback_notes for the Analyst")
        return value


class ScratchpadStep(BaseModel):
    step: int = Field(ge=1, description="1-based order of the reasoning step.")
    tool_name: str = Field(description="rag_cbe_search | fetch_egp_usd_rate | egx_query | draft_generation | reviewer_evaluation")
    tool_input: str = Field(description="The input passed to that tool.")
    observation: str = Field(description="What the tool returned, verbatim or summarised.")


class GraphState(TypedDict, total=False):
    """LangGraph state for the Evaluator-Optimizer loop."""

    messages: Annotated[List[AnyMessage], add_messages]
    thread_id: str
    draft_report: str
    sources_cited: List[str]
    reviewer_feedback: str
    approval_status: bool
    scratchpad_memory: List[Dict[str, Any]]
    market_context: Dict[str, Any]
    revision_count: int
    publish_decision: Literal["publish", "reject", ""]


def make_handoff(state: GraphState) -> A2AHandoff:
    """Build and validate the A2A message from the current state."""
    return A2AHandoff(
        draft_report=state.get("draft_report", ""),
        sources_cited=state.get("sources_cited", []) or ["CBE Circular (unspecified)"],
        reviewer_feedback=state.get("reviewer_feedback", ""),
        approval_status=bool(state.get("approval_status", False)),
        scratchpad_memory=state.get("scratchpad_memory", []),
        market_context=state.get("market_context", {}),
    )
