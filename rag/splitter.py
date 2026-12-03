"""
rag/splitter.py
Two text splitters: recursive (syntax-based) and semantic (embedding-based).
"""

from __future__ import annotations

import re
from typing import Protocol

import nltk
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_community.utils.math import cosine_similarity


class BaseSplitter(Protocol):
    """Protocol for text splitters."""

    def split_text(self, text: str) -> list[str]: ...

    def split_documents(self, docs: list[Document]) -> list[Document]: ...


class RecursiveTextSplitter:
    """Recursive text splitter that tries larger units first, falls back to smaller.

    Tries separators in order (``\\n\\n``, ``\\n``, ``" "``, ``""``).  When a
    chunk exceeds ``chunk_size`` after splitting with one separator, it recurses
    on the oversized chunk with the *next* separator.  Base case: character-level
    split when no separators remain.
    """

    def __init__(
        self,
        chunk_size: int = 250,
        chunk_overlap: int = 0,
        separators: list[str] | None = None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators if separators is not None else ["\n\n", "\n", " ", ""]

    def split_text(self, text: str) -> list[str]:
        """Split *text* recursively using the separator list."""
        return self._split_recursive(text, self.separators)

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        # Base case: text already small enough.
        if len(text) <= self.chunk_size:
            return [text] if text else []

        # No separators left -> fall back to character-level split.
        if not separators:
            return self._split_by_chars(text)

        sep, *rest = separators

        # Empty separator means: split by characters (finest possible unit).
        if sep == "":
            return self._split_by_chars(text)

        pieces = text.split(sep)

        # Re-attach the separator to every piece but the last so that joining
        # back together (in _merge_chunks) preserves the original text.
        rejoined: list[str] = []
        for i, piece in enumerate(pieces):
            if i < len(pieces) - 1:
                rejoined.append(piece + sep)
            elif piece:
                rejoined.append(piece)

        # Any piece still too large gets recursed with the next (finer) separator.
        out: list[str] = []
        for piece in rejoined:
            if len(piece) <= self.chunk_size:
                out.append(piece)
            else:
                out.extend(self._split_recursive(piece, rest))

        # Merge adjacent small pieces back up toward chunk_size.
        return self._merge_chunks(out)

    def _split_by_chars(self, text: str) -> list[str]:
        """Character-level split: base case when no separators remain."""
        if not text:
            return []
        step = max(1, self.chunk_size - self.chunk_overlap)
        chunks: list[str] = []
        start = 0
        while start < len(text):
            chunks.append(text[start : start + self.chunk_size])
            start += step
        return chunks

    def _merge_chunks(self, chunks: list[str]) -> list[str]:
        """Merge small adjacent chunks up to ``chunk_size``."""
        merged: list[str] = []
        current = ""
        for chunk in chunks:
            if not current:
                current = chunk
            elif len(current) + len(chunk) <= self.chunk_size:
                current += chunk
            else:
                merged.append(current)
                current = chunk
        if current:
            merged.append(current)
        return merged

    def split_documents(self, docs: list[Document]) -> list[Document]:
        """Split each document, preserving parent metadata."""
        out: list[Document] = []
        for doc in docs:
            for idx, piece in enumerate(self.split_text(doc.page_content)):
                metadata = dict(doc.metadata)
                metadata["chunk_index"] = idx
                out.append(Document(page_content=piece, metadata=metadata))
        return out


class SemanticSplitter:
    """Semantic splitter that groups sentences by meaning.

    Embeds each sentence, computes cosine distance between consecutive
    sentences, and breaks where the distance exceeds ``distance_threshold``
    (indicating a topic shift).  ``buffer_size`` controls how many consecutive
    distances are averaged before deciding to split (smoothing).
    """

    def __init__(
        self,
        embeddings: Embeddings,
        distance_threshold: float = 0.5,
        buffer_size: int = 1,
    ):
        self.embeddings = embeddings
        self.distance_threshold = distance_threshold
        self.buffer_size = buffer_size

    def _sentences(self, text: str) -> list[str]:
        """Tokenize *text* into sentences, downloading the punkt model if needed."""
        try:
            return nltk.sent_tokenize(text)
        except LookupError:
            # First run on a fresh machine: fetch the sentence tokenizer models.
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
            return nltk.sent_tokenize(text)

    def split_text(self, text: str) -> list[str]:
        """Split *text* by semantic boundaries between sentences."""
        sentences = self._sentences(text)
        if len(sentences) <= 1:
            return [text] if text.strip() else []

        vectors = self.embeddings.embed_documents(sentences)
        distances = self._pairwise_distances(vectors)
        split_indices = self._find_splits(distances)
        return self._group_sentences(sentences, split_indices)

    def _pairwise_distances(self, vectors: list[list[float]]) -> list[float]:
        """Cosine distance between consecutive sentence embeddings."""
        distances: list[float] = []
        for a, b in zip(vectors, vectors[1:]):
            sim = cosine_similarity([a], [b])[0][0]
            distances.append(1.0 - float(sim))
        return distances

    def _find_splits(self, distances: list[float]) -> list[int]:
        """Find sentence indices where semantic distance exceeds threshold.

        Uses a rolling average over ``buffer_size`` distances for smoothing.
        A split index ``i`` means a boundary *after* sentence ``i`` (i.e. the
        next chunk starts at sentence ``i + 1``).
        """
        splits: list[int] = []
        buffer: list[float] = []
        for i, dist in enumerate(distances):
            buffer.append(dist)
            if len(buffer) >= self.buffer_size:
                rolling_avg = sum(buffer) / len(buffer)
                if rolling_avg > self.distance_threshold:
                    splits.append(i)
                    buffer = []
        return splits

    def _group_sentences(
        self, sentences: list[str], split_indices: list[int]
    ) -> list[str]:
        """Group sentences into chunks using the split points."""
        chunks: list[str] = []
        start = 0
        for split in split_indices:
            group = sentences[start : split + 1]
            if group:
                chunks.append(" ".join(group))
            start = split + 1
        # Trailing sentences after the last split.
        if start < len(sentences):
            chunks.append(" ".join(sentences[start:]))
        return chunks

    def split_documents(self, docs: list[Document]) -> list[Document]:
        """Split each document, preserving parent metadata."""
        out: list[Document] = []
        for doc in docs:
            for idx, piece in enumerate(self.split_text(doc.page_content)):
                metadata = dict(doc.metadata)
                metadata["chunk_index"] = idx
                out.append(Document(page_content=piece, metadata=metadata))
        return out
