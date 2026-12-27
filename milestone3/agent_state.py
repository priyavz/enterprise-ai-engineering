"""Serializable LangGraph state; one checkpoint thread per conversation."""
from typing import TypedDict


class Requirements(TypedDict):
    must_have: list[str]
    nice_to_have: list[str]
    min_years: int
    skill_min_years: dict[str, int]


class AgentState(TypedDict, total=False):
    query: str
    messages: list[dict]
    intent: str
    requirements: Requirements
    pending_requirements: Requirements | None
    previous_requirements: Requirements | None
    ranked: list[dict]
    previous_ranks: list[dict]
    shortlist: list[dict]
    retrieval: dict
    changes: list[dict]
    report: str
    response: str
    feedback: str
    status: str
    trace: list[dict]
    provider_calls: list[dict]
    review_mode: str
    decision: str
