"""Multi-Query retrieval with LLM-based query expansion.

Expands a single user query into N semantically-different variants using
an LLM, runs each variant through the base retriever, then fuses via
Reciprocal Rank Fusion (RRF).

* MultiQueryRetriever: wraps a base retriever with LLM query
  expansion + RRF fusion.
* QueryList: Pydantic model for structured LLM output.
* parse_queries_output: extracts query list from LLM response.
* make_query_gen: builds the LCEL sub-chain for query expansion.
* QUERY_EXPANSION_SYSTEM / QUERY_EXPANSION_HUMAN: inline
  prompt templates (no YAML, course repo pattern).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


QUERY_EXPANSION_SYSTEM: str = (
    "You are an expert at information retrieval and query reformulation. "
    "Your job is to expand a single user question into several alternative "
    "search queries that capture the same information need using different "
    "wording, synonyms, and levels of specificity. This helps overcome the "
    "vocabulary mismatch between how a user phrases a question and how the "
    "answer is written in the documents. "
    "Return ONLY the alternative queries as a JSON object with a single key "
    "'queries' whose value is a list of strings. Do not include the original "
    "query verbatim and do not add explanations."
)

QUERY_EXPANSION_HUMAN: str = (
    "Generate {num_variants} alternative search queries for the following "
    "question:\n\n{question}"
)


class QueryList(BaseModel):
    """Structured output for query expansion."""

    queries: list[str] = Field(description="List of alternative search queries")


def parse_queries_output(message: Any) -> list[str]:
    """Extract query list from the LLM response.

    Handles both structured (QueryList) and unstructured responses.
    """
    # Structured output: a QueryList (or any object exposing `.queries`).
    if hasattr(message, "queries"):
        return list(message.queries)

    # Plain dict with a "queries" key.
    if isinstance(message, dict) and "queries" in message:
        return list(message["queries"])

    # Otherwise treat it as a chat message / raw string and parse the content.
    content = getattr(message, "content", message)
    if isinstance(content, str):
        import json

        try:
            parsed = json.loads(content)
            if isinstance(parsed, dict) and "queries" in parsed:
                return list(parsed["queries"])
            if isinstance(parsed, list):
                return [str(q) for q in parsed]
        except (json.JSONDecodeError, TypeError):
            pass
        # Last resort: one query per non-empty line.
        return [line.strip() for line in content.splitlines() if line.strip()]

    return []


def make_query_gen(llm: Runnable, prompt: ChatPromptTemplate) -> Runnable:
    """Build the LCEL sub-chain for query expansion.

    Args:
        llm: Chat model (e.g. get_chat_client().llm).
        prompt: ChatPromptTemplate with {question} and
            {num_variants} placeholders.

    Returns:
        A Runnable that takes a dict {"question": str, "num_variants": int}
        and returns list[str].
    """
    return prompt | llm.with_structured_output(QueryList) | parse_queries_output


def reciprocal_rank_fusion(
    results: list[list[Document]],
    k: int = 60,
) -> list[Document]:
    """Fuse multiple ranked document lists using Reciprocal Rank Fusion.

    RRF formula: score(d) = sum(1 / (rank_in_list + k)) across all lists.

    Higher k -> more uniform weighting across ranks
    Lower k -> top ranks dominate

    Args:
        results: List of ranked document lists.  Each inner list is
            assumed to be sorted by relevance (rank 0 = most relevant).
        k: RRF smoothing constant (default 60, from the original paper).

    Returns:
        Fused list of Document objects, sorted by fused score.
    """
    scores: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}

    for ranked_list in results:
        for rank, doc in enumerate(ranked_list):
            doc_id = (doc.metadata or {}).get("id")
            if doc_id is None:
                raise ValueError(
                    "reciprocal_rank_fusion requires every document to have "
                    "metadata['id'] (stamped by make_chunk_id in build_store)."
                )
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + k)
            docs_by_id.setdefault(doc_id, doc)

    ranked_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    return [docs_by_id[doc_id] for doc_id in ranked_ids]


class MultiQueryRetriever(BaseRetriever):
    """Multi-Query retriever with LLM-based query expansion.

    Expands a single query into N variants via an LLM, runs each
    variant through the base retriever (batch), then fuses via
    reciprocal_rank_fusion.

    Args:
        base_retriever: The retriever to wrap (e.g. native hybrid).
        llm: Chat model for query expansion.
        num_variants: Number of alternative queries to generate (default 3).
        include_original: If True, also search with the user's
            literal query (default True).
        rrf_k: RRF smoothing constant (default 60).
    """

    base_retriever: BaseRetriever
    llm: Any
    num_variants: int = 3
    include_original: bool = True
    rrf_k: int = 60
    query_gen: Any = None

    def model_post_init(self, __context: Any) -> None:
        """Build the query expansion chain after construction."""
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", QUERY_EXPANSION_SYSTEM),
                ("human", QUERY_EXPANSION_HUMAN),
            ]
        )
        self.query_gen = make_query_gen(self.llm, prompt)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: Any = None,
    ) -> list[Document]:
        """Expand query -> batch retrieve -> RRF fusion."""
        variants = self.query_gen.invoke(
            {"question": query, "num_variants": self.num_variants}
        )

        queries = ([query] if self.include_original else []) + list(variants)
        if not queries:
            queries = [query]

        logger.info("MultiQueryRetriever expanded to %d queries", len(queries))

        # Batch retrieve: one ranked list per query.
        ranked_lists = self.base_retriever.batch(queries)
        return reciprocal_rank_fusion(ranked_lists, k=self.rrf_k)
