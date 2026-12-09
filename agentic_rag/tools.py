"""Retrieval tools available to the Retriever Agent.

1. PDF search  -> crewai_tools.PDFSearchTool (semantic/vector search over one PDF)
2. Web search  -> langchain_community TavilySearchResults, wrapped as a CrewAI tool
"""

from __future__ import annotations

from crewai.tools import BaseTool, tool
from crewai_tools import PDFSearchTool
from langchain_community.tools.tavily_search import TavilySearchResults

from agentic_rag.config import get_embedding_config
from agentic_rag.logger import InteractionLogger


def build_pdf_tool(pdf_path: str) -> PDFSearchTool:
    """Chunk + embed the PDF into a local vector store and expose it as a search tool.

    Passing ``pdf=`` binds the tool to this one document, so the agent only has
    to supply a ``query`` (smaller surface for the LLM to get wrong).
    """
    return PDFSearchTool(pdf=pdf_path, config={"embedding_model": get_embedding_config()})


def build_web_tool(logger: InteractionLogger, max_results: int = 4) -> BaseTool:
    """Wrap TavilySearchResults so results carry URLs the agent can cite."""
    tavily = TavilySearchResults(max_results=max_results)

    @tool("Web Search")
    def web_search(query: str) -> str:
        """Search the live web (Tavily) for current events, recent facts or topics
        not covered by the local PDF. Input: a concise search query."""
        results = tavily.invoke({"query": query})
        # Tavily returns a list of {"url", "content"} dicts (or an error string)
        if not isinstance(results, list):
            return f"Web search failed: {results}"
        formatted = "\n\n".join(
            f"[{i}] {r.get('url', 'unknown source')}\n{r.get('content', '')}"
            for i, r in enumerate(results, 1)
        )
        logger.log("Retriever Agent", "web_sources", [r.get("url") for r in results])
        return formatted or "No web results found."

    return web_search
