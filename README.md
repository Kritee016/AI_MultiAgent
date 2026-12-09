# Agentic RAG: Router Agent + Retriever Agent (CrewAI)

A multi-agent system that takes a natural-language question, decides **where** to look for the answer, retrieves evidence with the right tool, and returns a source-grounded answer. Every step is logged.

```mermaid
flowchart LR
    Q[User question] --> R[Router Agent<br/>classifies: pdf or web]
    R -- "pdf" --> P[PDFSearchTool<br/>vector search]
    R -- "web" --> W[TavilySearchResults<br/>web search]
    P --> T[Retriever Agent<br/>writes grounded answer + sources]
    W --> T
    T --> A[Answer]
    R -. log .-> L[(logs/interactions.jsonl)]
    T -. log .-> L
```

## Agents

| Agent | Responsibility | Tools | Output |
|---|---|---|---|
| **Router** (`Query Router`) | Analyse the question and choose a retrieval method. It never answers. | none | `RouteDecision(route="pdf"\|"web", reasoning)` (Pydantic) |
| **Retriever** (`Retrieval Specialist`) | Call the selected tool, read the results, write an answer using only retrieved content, and cite sources. | exactly one: `PDFSearchTool` or Tavily web search | Answer + `Sources:` list |

**Input/output contract:** the Router returns a structured `RouteDecision`. The pipeline reads `route` and gives the Retriever only that tool. The LLM cannot call the wrong tool, and retrieval cost is paid only when needed.

## Tools
* **PDF search:** `crewai_tools.PDFSearchTool`. It chunks and embeds the PDF into a local vector store (index built lazily on first PDF question).
* **Web search:** `langchain_community...TavilySearchResults`, wrapped as a CrewAI tool that returns `[n] url + content` so the agent can cite URLs.

## Why CrewAI?
* Role/goal/backstory agents map one-to-one onto the "router" and "retriever" roles in the brief.
* `crewai_tools` ships `PDFSearchTool`, which handles chunking, embedding and vector search out of the box.
* Native support for structured task output (`output_pydantic`) gives a typed hand-off between agents.
* Step callbacks make reasoning traces easy to capture.
* Compared with LangGraph or AutoGen, it needs less boilerplate for a small, linear, role-based workflow.

**Design choice:** two sequential single-agent crews rather than one static crew, because the Retriever's toolset depends on the Router's output (dynamic routing).

## Logging / traceability
`InteractionLogger` records `question`, `thought`, `routing_decision`, `tool_call`, `tool_result`, `web_sources`, `final_answer`. Events are printed to the console and appended to `logs/interactions.jsonl`, with a `run_id` per question and the agent name, step number and timestamp on each event.

## Project layout
```
agentic_rag/
  config.py      env vars, LLM + embedding settings
  logger.py      InteractionLogger
  tools.py       PDF + Tavily tools
  agents.py      Router/Retriever agents, tasks, RouteDecision
  pipeline.py    AgenticRAG.ask(question) orchestration
  sample_pdf.py  generates data/sample.pdf for the demo
agentic_rag_demo.ipynb   demo notebook
requirements.txt, .env.example
```

## Run it
```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
copy .env.example .env     # add GROQ_API_KEY and TAVILY_API_KEY
jupyter notebook agentic_rag_demo.ipynb
```
Or in Python:
```python
from agentic_rag import AgenticRAG
rag = AgenticRAG("data/sample.pdf", "Agentic RAG, embeddings, vector databases")
print(rag.ask("What chunk size is recommended?").answer)
```

## Limitations
* The Router makes a single choice per question (no hybrid pdf+web, no retry on weak retrieval); these would be natural extensions.
* Router quality depends on the `pdf_description` you provide.
* The LLM is served by Groq (OpenAI-compatible endpoint, default `openai/gpt-oss-120b`; change `LLM_MODEL` in `.env`). Groq has no embeddings API, so the PDF index uses a local ONNX MiniLM model (`EMBEDDING_PROVIDER=onnx`), which needs no key.
