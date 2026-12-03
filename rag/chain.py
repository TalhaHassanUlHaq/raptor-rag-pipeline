"""LCEL RAG chain with RunnableBranch refusal guard."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableBranch,
    RunnableLambda,
    RunnablePassthrough,
)
from langchain_postgres import PGVector as LangchainPGVector

from langchain_community.utils.math import cosine_similarity

from rag.store import get_embeddings
from utils.client import PGVECTOR_CONNECTION_STRING, get_chat_llm

logger = logging.getLogger(__name__)


REFUSAL_STRING: str = "I cannot answer this from the provided documents."

SYSTEM_PROMPT: str = (
    "**Purpose**: You are a precise question-answering assistant for a corpus of "
    "RAG research papers.\n"
    "**Task**: Answer the user's question using ONLY the provided context passages.\n"
    "**Context**: Each passage is numbered and tagged with its source and page. "
    f"If the answer is not contained in the context, reply exactly with: "
    f"\"{REFUSAL_STRING}\" and nothing else. Do not use outside knowledge and do "
    "not guess.\n"
    "**Format**: Write a concise answer and cite the passages you used with their "
    "bracketed numbers, e.g. [1], [2]."
)


def format_docs(docs: list[Document]) -> str:
    """Format retrieved documents into a single context string with citations.

    Each chunk is rendered as::

        [1] [source: honda_10k.pdf, page 5]
        <page_content>

        [2] [source: honda_10k.pdf, page 6]
        <page_content>

    Pages are displayed 1-indexed (the metadata page is 0-indexed for
    PyPDFLoader output).  Returns "(no context retrieved)" for an empty
    list.
    """
    if not docs:
        return "(no context retrieved)"

    blocks: list[str] = []
    for i, doc in enumerate(docs, 1):
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        page = meta.get("page")
        page_str = f"page {int(page) + 1}" if isinstance(page, (int, float)) else "page --"
        blocks.append(f"[{i}] [source: {source}, {page_str}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def filter_docs_by_similarity(
    query: str,
    docs: list[Document],
    embeddings: Any,
    threshold: float = 0.5,
) -> list[Document]:
    """Filter documents by cosine similarity to the query.

    Embeds the query and each document chunk, computes cosine
    similarity, and drops chunks below the threshold.

    Args:
        query: The user's query string.
        docs: Retrieved documents.
        embeddings: Embeddings instance (e.g. ``DatabricksEmbeddings``).
        threshold: Minimum cosine similarity to keep a document.

    Returns:
        Filtered list of documents.
    """
    if not docs:
        return []

    query_emb = embeddings.embed_query(query)
    doc_embs = embeddings.embed_documents([doc.page_content for doc in docs])
    sims = cosine_similarity([query_emb], doc_embs)[0]

    return [doc for doc, sim in zip(docs, sims) if sim >= threshold]


def _retrieve_and_format(
    query: str, retriever: Any, embeddings: Any, score_threshold: float
) -> dict[str, Any]:
    """Pre-step: retrieve docs, filter by similarity, produce dict for RunnableBranch."""
    docs = retriever.invoke(query)
    docs = filter_docs_by_similarity(query, docs, embeddings, score_threshold)
    return {
        "question": query,
        "docs": docs,
        "context": format_docs(docs),
    }


def build_rag_chain(
    store: Any,
    *,
    k: int = 4,
    chat_client: Any = None,
    history: list[dict[str, Any]] | None = None,
    score_threshold: float = 0.5,
) -> Runnable:
    """Build the LCEL RAG chain with a RunnableBranch refusal guard.

    Flow: retrieve -> filter by similarity -> check if empty -> refusal OR prompt -> LLM -> parse

    Args:
        store: The pgvector store (LangchainPGVector instance).
        k: Number of docs to retrieve.
        chat_client: Unused (present for API symmetry).
        history: Optional prior-turn message dicts (OpenAI format).
        score_threshold: Minimum cosine similarity [0, 1] for a document
            to be considered relevant.

    Returns:
        A LangChain Runnable that takes a question string and returns
        the answer string.
    """
    retriever = store.as_retriever(search_kwargs={"k": k})
    embeddings = get_embeddings()
    llm = get_chat_llm()

    rag_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("placeholder", "{history}"),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    # Default arm: feed prompt -> LLM -> parse. Runs only when docs survive filtering.
    default_arm = (
        RunnableLambda(
            lambda payload: {
                "question": payload["question"],
                "context": payload["context"],
                "history": payload.get("history", []),
            }
        )
        | rag_prompt
        | llm
        | StrOutputParser()
    )

    # Refusal arm: short-circuit to the refusal string -- no LLM call.
    refusal_arm = RunnableLambda(lambda payload: REFUSAL_STRING)

    def _prepare(query: str) -> dict[str, Any]:
        payload = _retrieve_and_format(query, retriever, embeddings, score_threshold)
        if history:
            payload["history"] = history
        return payload

    branched = RunnableLambda(_prepare) | RunnableBranch(
        (lambda payload: len(payload["docs"]) == 0, refusal_arm),
        default_arm,
    )
    return branched


_DEFAULT_STORE: Any = None


def get_default_store() -> Any:
    """Return the module-cached baseline pgvector store.

    Builds a LangchainPGVector against the baseline collection (the one
    produced by Part 2.4's build_store).
    Idempotent: re-calls return the same instance.
    """
    global _DEFAULT_STORE
    if _DEFAULT_STORE is None:
        _DEFAULT_STORE = LangchainPGVector(
            embeddings=get_embeddings(),
            collection_name="baseline",
            connection=PGVECTOR_CONNECTION_STRING,
            use_jsonb=True,
        )
    return _DEFAULT_STORE


def get_rag_chain(k: int = 4, score_threshold: float = 0.5) -> Runnable:
    """Build and return the RAG chain for retrieval width k.

    Lazy-imports get_chat_client from chat.client to break the
    circular dependency (chat.client.ask also imports from rag.chain).

    Args:
        k: Number of docs to retrieve.
        score_threshold: Minimum cosine similarity [0, 1] for a document
            to be considered relevant.
    """
    from chat.client import get_chat_client  # lazy import breaks circular dependency

    client = get_chat_client()
    return build_rag_chain(
        get_default_store(),
        k=k,
        chat_client=client,
        history=None,
        score_threshold=score_threshold,
    )


def answer(
    query: str,
    *,
    k: int = 4,
    history: list[dict[str, Any]] | None = None,
    score_threshold: float = 0.5,
) -> dict[str, Any]:
    """Run a single query through the RAG chain and return the answer + docs.

    Args:
        query: The user's question.
        k: Number of docs to retrieve.
        history: Optional prior-turn message dicts (OpenAI format).
        score_threshold: Minimum cosine similarity [0, 1] for a document
            to be considered relevant.

    Returns:
        A dict with keys "answer" and "docs".
    """
    store = get_default_store()
    retriever = store.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(query)
    docs = filter_docs_by_similarity(query, docs, get_embeddings(), score_threshold)

    if not docs:
        return {"answer": REFUSAL_STRING, "docs": []}

    chain = get_rag_chain(k=k, score_threshold=score_threshold)
    result = chain.invoke(query)
    return {"answer": result, "docs": docs}
