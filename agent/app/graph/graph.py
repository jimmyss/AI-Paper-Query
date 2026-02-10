from langgraph.graph import StateGraph

from app.graph.state import AgentState

builder = StateGraph(AgentState)

graph = builder.compile()
