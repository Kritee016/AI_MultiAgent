"""Agentic RAG: a Router Agent + Retriever Agent system built with CrewAI."""

from agentic_rag.logger import InteractionLogger
from agentic_rag.pipeline import AgenticRAG

__all__ = ["AgenticRAG", "InteractionLogger"]
