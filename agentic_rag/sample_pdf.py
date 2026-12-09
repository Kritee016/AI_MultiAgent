"""Create a small sample PDF (data/sample.pdf) used by the PDF-search route."""

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

SECTIONS = {
    "Retrieval-Augmented Generation (RAG)": [
        "RAG combines a retriever with a large language model. Instead of relying only on "
        "what the model memorised during training, the system first retrieves relevant "
        "passages from an external knowledge base and supplies them to the model as context.",
        "The main benefits of RAG are reduced hallucination, access to up-to-date or private "
        "data without retraining, and the ability to cite sources for each answer.",
    ],
    "Vector Databases and Embeddings": [
        "Documents are split into chunks, and each chunk is converted into an embedding, a "
        "numeric vector capturing its meaning. Embeddings are stored in a vector database "
        "such as Chroma, Qdrant or FAISS.",
        "At query time the question is embedded too, and the database returns the chunks "
        "whose vectors are closest by cosine similarity. This is called semantic search.",
    ],
    "Agentic RAG": [
        "Agentic RAG adds autonomous agents on top of basic RAG. A router agent decides which "
        "knowledge source or tool should handle a question, and a retriever agent executes "
        "the chosen tool and writes a grounded answer.",
        "Compared with a fixed pipeline, agentic RAG can choose between sources such as a "
        "PDF index, a SQL database or live web search, and can retry with a refined query "
        "when the first retrieval is weak.",
    ],
    "Chunking Best Practices": [
        "Chunk sizes of 500 to 1000 tokens with 10 to 20 percent overlap are a common "
        "starting point. Chunks that are too small lose context; chunks that are too large "
        "dilute the embedding and waste the model's context window.",
    ],
}


def build(path: str = "data/sample.pdf") -> str:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    story = [Paragraph("Introduction to Agentic RAG Systems", styles["Title"]), Spacer(1, 12)]
    for heading, paras in SECTIONS.items():
        story.append(Paragraph(heading, styles["Heading2"]))
        for p in paras:
            story += [Paragraph(p, styles["BodyText"]), Spacer(1, 8)]
    SimpleDocTemplate(path, pagesize=A4).build(story)
    return path


if __name__ == "__main__":
    print("Created", build())
