"""
rag/router.py
Query routing: logical routing (LLM-based classification) and
semantic routing (embedding similarity).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field
from databricks_langchain.embeddings import DatabricksEmbeddings
from langchain_community.utils.math import cosine_similarity

from utils.client import get_chat_llm


# ---------------------------------------------------------------------------
# Shared prompt templates for all routing domains
# ---------------------------------------------------------------------------

SEMANTIC_ROUTER_PROMPTS: dict[str, str] = {
    "physics": (
        "You are a very smart physics professor. You are great at "
        "answering questions about physics in a concise and easy-to-understand manner. "
        "When you don't know the answer to a question, you admit that you don't know.\n\n"
        "Here is a question:\n{question}"
    ),
    "math": (
        "You are a very good mathematician. You are great at answering "
        "math questions. You are so good because you are able to break down hard "
        "problems into their component parts, answer the component parts, and then "
        "put them together to answer the broader question.\n\n"
        "Here is a question:\n{question}"
    ),
    "cs": (
        "You are a knowledgeable computer science professor. You are great at "
        "answering questions about algorithms, data structures, programming languages, "
        "and software engineering. You explain concepts clearly with examples.\n\n"
        "Here is a question:\n{question}"
    ),
}


# ---------------------------------------------------------------------------
# Logical routing: LLM classifies query via structured output
# ---------------------------------------------------------------------------


class RouteQuery(BaseModel):
    """Route a user query to the most relevant data source."""

    datasource: Literal["physics", "math", "cs"] = Field(
        ...,
        description=(
            "Given a user question, choose which subject domain is most relevant "
            "for answering it: 'physics', 'math', or 'cs' (computer science)."
        ),
    )


LOGICAL_ROUTE_SYSTEM: str = (
    "You are an expert at routing a user question to the correct subject domain. "
    "Based on the subject the question is about, classify it as one of: "
    "'physics', 'math', or 'cs' (computer science). "
    "Return only the structured classification."
)


def choose_route(result: RouteQuery) -> PromptTemplate:
    """Map a RouteQuery result to the corresponding prompt template."""
    domain = result.datasource.lower()
    template = SEMANTIC_ROUTER_PROMPTS[domain]
    return PromptTemplate.from_template(template)


def build_logical_router(llm=None):
    """Build a logical routing chain.

    Returns an LCEL chain that routes the query to the most relevant domain
    prompt using LLM-based classification, then generates a response.
    """
    if llm is None:
        llm = get_chat_llm()

    classifier_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", LOGICAL_ROUTE_SYSTEM),
            ("human", "{question}"),
        ]
    )
    classifier = classifier_prompt | llm.with_structured_output(RouteQuery)

    def route_and_format(inputs: dict) -> str:
        question = inputs["question"] if isinstance(inputs, dict) else inputs
        result = classifier.invoke({"question": question})
        prompt_template = choose_route(result)
        return prompt_template.format(question=question)

    return RunnableLambda(route_and_format) | llm | StrOutputParser()


# ---------------------------------------------------------------------------
# Semantic routing (Ch3 p84-86): embed prompts, cosine similarity
# ---------------------------------------------------------------------------


class SemanticRouter:
    """Route queries to the most relevant prompt template using embedding similarity."""

    def __init__(self, prompts: dict[str, str], embeddings: DatabricksEmbeddings) -> None:
        self.prompts = prompts
        self.embeddings = embeddings
        self.domains = list(prompts.keys())
        self.prompt_embeddings = embeddings.embed_documents(
            [prompts[d] for d in self.domains]
        )

    def route(self, query: str) -> str:
        """Return the domain key with highest cosine similarity to the query."""
        query_emb = self.embeddings.embed_query(query)
        sims = cosine_similarity([query_emb], self.prompt_embeddings)[0]
        best_idx = max(range(len(sims)), key=lambda i: sims[i])
        return self.domains[best_idx]

    def get_prompt(self, query: str) -> PromptTemplate:
        """Return the PromptTemplate for the matched domain."""
        domain = self.route(query)
        return PromptTemplate.from_template(self.prompts[domain])


def build_semantic_router(
    embeddings: DatabricksEmbeddings = None,
    llm=None,
    prompts: dict[str, str] | None = None,
):
    """Build a semantic routing chain: get prompt from router -> give to llm -> parse output.

    Returns an LCEL chain that routes the query to the most similar domain prompt,
    then generates a response using the LLM.
    """
    from rag.store import get_embeddings  # lazy import: defer heavy deps

    if embeddings is None:
        embeddings = get_embeddings()
    if llm is None:
        llm = get_chat_llm()
    if prompts is None:
        prompts = SEMANTIC_ROUTER_PROMPTS

    router = SemanticRouter(prompts, embeddings)

    def route_and_format(inputs: dict) -> str:
        question = inputs["question"] if isinstance(inputs, dict) else inputs
        prompt_template = router.get_prompt(question)
        return prompt_template.format(question=question)

    return RunnableLambda(route_and_format) | llm | StrOutputParser()
