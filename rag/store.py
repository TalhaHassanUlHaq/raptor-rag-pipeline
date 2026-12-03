"""
rag/store.py
Pipeline integration: loaders, splitters, record manager, vector store.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_classic.indexes import SQLRecordManager, index
from databricks_langchain.embeddings import DatabricksEmbeddings
from langchain_postgres import PGVector
from langchain_community.document_loaders import PyPDFLoader

from utils.client import PGVECTOR_CONNECTION_STRING

load_dotenv()


# ---------------------------------------------------------------------------
# Given code -- look at course repo
# ---------------------------------------------------------------------------


def make_record_manager(namespace: str, db_url: str | None = None) -> SQLRecordManager:
    """Creates SQLRecordManager + schema. Provided -- do not modify."""
    record_manager = SQLRecordManager(
        namespace,
        db_url=db_url or PGVECTOR_CONNECTION_STRING,
    )
    record_manager.create_schema()
    return record_manager


def make_vectorstore(
    collection_name: str,
    embeddings: DatabricksEmbeddings | None = None,
) -> PGVector:
    """Creates PGVector collection. Provided -- do not modify."""
    return PGVector(
        embeddings=embeddings or get_embeddings(),
        collection_name=collection_name,
        connection=PGVECTOR_CONNECTION_STRING,
        use_jsonb=True,
    )


def get_embeddings() -> DatabricksEmbeddings:
    """Read EMBEDDINGS env var, fall back to 'databricks-gte-large-en'."""
    model = os.environ.get("EMBEDDINGS", "databricks-gte-large-en")
    return DatabricksEmbeddings(endpoint=model)


def _ensure_ivfflat_index(vectorstore: PGVector) -> None:
    """Create IVFFlat index if it does not already exist."""
    import psycopg

    conn = psycopg.connect(PGVECTOR_CONNECTION_STRING.replace("+psycopg", ""))
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT indexname FROM pg_indexes
                WHERE tablename = 'langchain_pg_embedding' AND indexname = %s
                """,
                (f"{vectorstore.collection_name}_ivfflat",),
            )
            if cur.fetchone() is None:
                cur.execute(
                    """
                    ALTER TABLE langchain_pg_embedding
                    ALTER COLUMN embedding TYPE vector(1024);
                    """
                )
                cur.execute(
                    f"""
                    CREATE INDEX IF NOT EXISTS {vectorstore.collection_name}_ivfflat
                    ON langchain_pg_embedding
                    USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = 100);
                    """
                )
                conn.commit()
    finally:
        conn.close()

def file_hash(path: str) -> str:
    """16-char hex SHA-256 prefix of file bytes (rename-resilient source ID)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

# ---------------------------------------------------------------------------
# Task 2.3 functions -- implement these
# ---------------------------------------------------------------------------


def make_chunk_id(source: str, page: int, chunk_index: int) -> str:
    """16-char hex SHA-256 prefix of (source, page, chunk_index)."""
    raw = f"{source}|{page}|{chunk_index}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def load_corpus(corpus_dir: str) -> list[Document]:
    """Load every PDF via PyPDFLoader, stamp 4-field metadata.

    Metadata fields: source, page, doc_type, file_hash.
    """
    documents: list[Document] = []
    for pdf_path in sorted(Path(corpus_dir).glob("*.pdf")):
        digest = file_hash(str(pdf_path))
        pages = PyPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["source"] = pdf_path.name
            page.metadata["page"] = page.metadata.get("page", 0)
            page.metadata["doc_type"] = "pdf"
            page.metadata["file_hash"] = digest
            documents.append(page)
    return documents


def build_store(
    documents: list[Document],
    *,
    embeddings: DatabricksEmbeddings,
    collection_name: str = "baseline",
    chunk_size: int = 250,
    splitter=None,
) -> None:
    """Chunk documents, index via the record manager.

    Uses cleanup="incremental" and source_id_key="file_hash" for
    idempotent ingestion. Ensures an IVFFlat index on the collection.
    """
    from rag.splitter import RecursiveTextSplitter

    # Step 1: default splitter.
    if splitter is None:
        splitter = RecursiveTextSplitter(chunk_size=chunk_size)

    # Step 2: split into chunks (chunk_index stamped by the splitter).
    chunks = splitter.split_documents(documents)

    # Step 3: stamp a deterministic id used by RRF dedup downstream.
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 0)
        chunk_index = chunk.metadata.get("chunk_index", 0)
        chunk.metadata["id"] = make_chunk_id(source, page, chunk_index)

    # Step 4 + 5: vector store + record manager.
    vectorstore = make_vectorstore(collection_name, embeddings=embeddings)
    record_manager = make_record_manager(f"pgvector/{collection_name}")

    # Step 6: idempotent indexing -- incremental cleanup keyed on file_hash so
    # re-ingesting an unchanged source is a no-op and a changed source replaces
    # only its own stale chunks.
    #
    # batch_size MUST cover every chunk of any single source in one batch.
    # index()'s incremental cleanup deletes a source's stale rows *per batch*:
    # if one source's chunks span multiple batches, an early batch deletes the
    # source's not-yet-reprocessed rows and a later batch re-adds them -- churn
    # (num_added/num_deleted both high) even though the final count is stable.
    # Indexing everything in a single batch makes re-runs truly idempotent
    # (all rows skipped, nothing deleted).
    result = index(
        chunks,
        record_manager,
        vectorstore,
        cleanup="incremental",
        source_id_key="file_hash",
        batch_size=max(len(chunks), 1),
    )
    print(f"[build_store] {collection_name}: {result}")

    # Step 7: ensure ANN index exists for the collection.
    _ensure_ivfflat_index(vectorstore)
