"""Orchestration: question -> Router Agent -> Retriever Agent -> grounded answer."""

from __future__ import annotations

from dataclasses import dataclass

from crewai import Crew, Process

from agentic_rag.agents import (RouteDecision, build_retriever_agent, build_retriever_task,
                                build_router_agent, build_router_task)
from agentic_rag.config import get_llm, require_keys
from agentic_rag.logger import InteractionLogger
from agentic_rag.tools import build_pdf_tool, build_web_tool


@dataclass
class RAGResult:
    question: str
    route: str
    reasoning: str
    answer: str
    run_id: str


class AgenticRAG:
    def __init__(self, pdf_path: str, pdf_description: str,
                 logger: InteractionLogger | None = None) -> None:
        require_keys()
        self.pdf_path = pdf_path
        self.pdf_description = pdf_description
        self.logger = logger or InteractionLogger()
        self.llm = get_llm()
        self._pdf_tool = None   # built lazily: embedding the PDF costs API calls
        self._web_tool = build_web_tool(self.logger)

    def _tool_for(self, route: str):
        if route == "pdf":
            if self._pdf_tool is None:
                self.logger.log("System", "index_pdf", f"Embedding {self.pdf_path}")
                self._pdf_tool = build_pdf_tool(self.pdf_path)
            return self._pdf_tool, f"mention the PDF file name ({self.pdf_path}) and page if available"
        return self._web_tool, "list the URLs of the web results you used"

    def ask(self, question: str) -> RAGResult:
        log = self.logger
        log.new_run()
        log.log("System", "question", question)

        # ---- Stage 1: Router Agent classifies the question ----------------
        router = build_router_agent(self.llm, log.callback_for("Router Agent"))
        router_task = build_router_task(router, question, self.pdf_description)
        router_out = Crew(agents=[router], tasks=[router_task],
                          process=Process.sequential, verbose=False).kickoff()
        decision: RouteDecision = router_out.pydantic
        log.log("Router Agent", "routing_decision",
                {"route": decision.route, "reasoning": decision.reasoning})

        # ---- Stage 2: Retriever Agent runs ONLY the chosen tool -----------
        tool, source_hint = self._tool_for(decision.route)
        retriever = build_retriever_agent(self.llm, tool, log.callback_for("Retriever Agent"))
        retriever_task = build_retriever_task(retriever, question, decision.route, source_hint)
        answer = Crew(agents=[retriever], tasks=[retriever_task],
                      process=Process.sequential, verbose=False).kickoff().raw
        log.log("Retriever Agent", "final_answer", answer)

        return RAGResult(question, decision.route, decision.reasoning, answer, log.run_id)
