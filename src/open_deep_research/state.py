"""Graph state definitions and data structures for the Deep Research agent."""

import operator
from typing import Annotated, Optional

from langchain_core.messages import MessageLikeRepresentation
from langgraph.graph import MessagesState
from pydantic import BaseModel, Field
from typing_extensions import NotRequired, TypedDict


###################
# Structured Outputs
###################
class ConductResearch(BaseModel):
    """Call this tool to conduct research on a specific topic."""
    research_topic: str = Field(
        description="The topic to research. Should be a single topic, and should be described in high detail (at least a paragraph).",
    )

class ResearchComplete(BaseModel):
    """Call this tool to indicate that the research is complete."""

class Summary(BaseModel):
    """Research summary with key findings."""
    
    summary: str
    key_excerpts: str

class ClarifyWithUser(BaseModel):
    """Model for user clarification requests."""
    
    need_clarification: bool = Field(
        description="Whether the user needs to be asked a clarifying question.",
    )
    question: str = Field(
        description="A question to ask the user to clarify the report scope",
    )
    verification: str = Field(
        description="Verify message that we will start research after the user has provided the necessary information.",
    )

class ResearchQuestion(BaseModel):
    """Research question and brief for guiding research."""
    
    research_brief: str = Field(
        description="A research question that will be used to guide the research.",
    )


###################
# State Definitions
###################

def override_reducer(current_value, new_value):
    """Reducer function that allows overriding values in state."""
    if isinstance(new_value, dict) and new_value.get("type") == "override":
        return new_value.get("value", new_value)
    else:
        return operator.add(current_value, new_value)
    
class AgentInputState(MessagesState):
    """Input state accepts user messages and optional retrieved reference excerpts."""

    reference_material: NotRequired[list[dict[str, str]]]

class AgentState(MessagesState):
    """Main agent state containing messages and research data."""
    
    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: Optional[str]
    raw_notes: Annotated[list[str], override_reducer] = []
    notes: Annotated[list[str], override_reducer] = []
    final_report: str
    selection_frame: dict
    selection_assessment: dict
    selection_results: dict
    reference_material: NotRequired[list[dict[str, str]]]
    evidence_review_round: int
    evidence_gaps: list[str]
    needs_evidence_review: bool
    research_incomplete: bool
    research_provenance: Annotated[list[dict], operator.add]

class SupervisorState(TypedDict):
    """State for the supervisor that manages research tasks."""
    #普通列表更新会追加，只有显式使用 {"type": "override", ...} 才整体替换。
    supervisor_messages: Annotated[list[MessageLikeRepresentation], override_reducer]
    research_brief: str
    notes: Annotated[list[str], override_reducer] = []
    research_iterations: int = 0
    raw_notes: Annotated[list[str], override_reducer] = []
    reference_material: NotRequired[list[dict[str, str]]]
    research_incomplete: bool
    research_provenance: Annotated[list[dict], operator.add]

class ResearcherState(TypedDict):
    """State for individual researchers conducting research."""
    
    researcher_messages: Annotated[list[MessageLikeRepresentation], operator.add]
    tool_call_iterations: int = 0
    research_topic: str
    compressed_research: str
    compression_status: str
    compression_warnings: list[str]
    compression_progress: dict[str, int]
    source_registry: list[dict]
    raw_notes: Annotated[list[str], override_reducer] = []

class ResearcherOutputState(BaseModel):
    """Output state from individual researchers."""
    
    compressed_research: str
    compression_status: str = "complete"
    compression_warnings: list[str] = Field(default_factory=list)
    compression_progress: dict[str, int] = Field(default_factory=dict)
    source_registry: list[dict] = Field(default_factory=list)
    raw_notes: Annotated[list[str], override_reducer] = []
