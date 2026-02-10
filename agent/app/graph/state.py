from __future__ import annotations

from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    query: str
    language: str
    domain: str
    translated_query: str
    retrieved_context: list[dict]
    answer: str
    references: list[dict]
