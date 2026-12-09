"""Central configuration: environment variables, LLM and embedding settings."""

import os

from crewai import LLM
from dotenv import load_dotenv

load_dotenv()


GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def get_llm() -> LLM:
    """LLM shared by both agents, served by Groq's OpenAI-compatible API.

    temperature=0 keeps routing deterministic.
    """
    return LLM(
        model=os.getenv("LLM_MODEL", "openai/gpt-oss-120b"),
        provider="openai",              # use the OpenAI-compatible client against Groq
        base_url=GROQ_BASE_URL,
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
    )


def get_embedding_config() -> dict:
    """Embedding provider used by PDFSearchTool to build the vector index.

    Groq has no embeddings API, so the default is the local ONNX MiniLM model
    (runs offline, no API key). Set EMBEDDING_PROVIDER/EMBEDDING_MODEL to change it.
    """
    config = {"provider": os.getenv("EMBEDDING_PROVIDER", "onnx")}
    if os.getenv("EMBEDDING_MODEL"):
        config["config"] = {"model_name": os.environ["EMBEDDING_MODEL"]}
    return config


def require_keys() -> None:
    """Fail early with a clear message instead of a deep stack trace."""
    missing = [k for k in ("GROQ_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
    if missing:
        raise EnvironmentError(
            f"Missing environment variables: {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )
