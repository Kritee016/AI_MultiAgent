"""Router Agent + Retriever Agent definitions and their tasks."""

from __future__ import annotations

from typing import Literal

from crewai import Agent, LLM, Task
from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    """Structured output of the Router Agent (the contract between the two agents)."""

    route: Literal["pdf", "web"] = Field(
        description="'pdf' to search the local PDF, 'web' to search the internet.")
    reasoning: str = Field(description="One or two sentences explaining the choice.")


def build_router_agent(llm: LLM, step_callback) -> Agent:
    return Agent(
        role="Query Router",
        goal="Decide whether a user question is best answered from the local PDF "
             "knowledge base or from a live web search.",
        backstory=(
            "You are a meticulous triage specialist. You never answer questions "
            "yourself; you only classify them so the right retrieval method is used."
        ),
        llm=llm,
        tools=[],                 # the router needs no tools - it only reasons
        allow_delegation=False,
        step_callback=step_callback,
        verbose=False,
    )


def build_router_task(agent: Agent, question: str, pdf_description: str) -> Task:
    return Task(
        description=(
            f"Classify this user question:\n\"{question}\"\n\n"
            f"The local PDF knowledge base covers: {pdf_description}\n\n"
            "Rules:\n"
            "- Choose 'pdf' if the question is about the topics the PDF covers.\n"
            "- Choose 'web' if it needs current/recent information, news, prices, "
            "or anything outside the PDF's topics.\n"
            "Do NOT answer the question."
        ),
        expected_output="A route ('pdf' or 'web') and a short reasoning.",
        agent=agent,
        output_pydantic=RouteDecision,
    )


def build_retriever_agent(llm: LLM, tool, step_callback) -> Agent:
    return Agent(
        role="Retrieval Specialist",
        goal="Use the assigned retrieval tool to find evidence and write an accurate, "
             "source-grounded answer to the user's question.",
        backstory=(
            "You are a careful research analyst. You only state facts that appear in "
            "the retrieved material and you always cite where they came from. If the "
            "retrieved material does not contain the answer, you say so."
        ),
        llm=llm,
        tools=[tool],             # ONLY the tool the router selected
        allow_delegation=False,
        step_callback=step_callback,
        verbose=False,
    )


def build_retriever_task(agent: Agent, question: str, route: str, source_hint: str) -> Task:
    return Task(
        description=(
            f"Answer this question using the retrieval tool you were given "
            f"(route: {route}):\n\"{question}\"\n\n"
            "Steps: 1) call the tool with a focused query; 2) read the results; "
            "3) write a concise answer using ONLY the retrieved content.\n"
            f"Cite sources: {source_hint}"
        ),
        expected_output="A concise answer followed by a 'Sources:' list.",
        agent=agent,
    )
