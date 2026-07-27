from __future__ import annotations

"""Document ingestion ETL pipeline.

Stages:
1. Load: Read documents from source (file upload, S3, database)
2. Parse: Extract text content with structure preservation
3. Chunk: Split documents into retrievable chunks
4. Embed: Generate vector embeddings for each chunk
5. Index: Store chunks in vector database
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Optional


class IngestionStatus(str, Enum):
    PENDING = "pending"
    LOADING = "loading"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class IngestionResult:
    """Result of a document ingestion job."""

    doc_id: str
    status: IngestionStatus = IngestionStatus.PENDING
    chunks_created: int = 0
    tokens_processed: int = 0
    latency_ms: int = 0
    error_message: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class IngestionPipeline:
    """Configurable pipeline for document ingestion.

    The pipeline is composed of pluggable stages:
    - loader: Loads documents from a source
    - parser: Extracts text from raw document bytes
    - chunker: Splits text into manageable chunks
    - embedder: Generates vector embeddings
    - indexer: Stores chunks in vector database
    """

    def __init__(
        self,
        loader: Any = None,
        parser: Any = None,
        chunker: Any = None,
        embedder: Any = None,
        indexer: Any = None,
    ) -> None:
        self.loader = loader
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.indexer = indexer

        self._progress_callbacks: list[Callable] = []

    def on_progress(self, callback: Callable) -> None:
        """Register a progress callback: fn(stage: str, progress: float, message: str)."""
        self._progress_callbacks.append(callback)

    async def _notify(self, stage: str, progress: float, message: str = "") -> None:
        for cb in self._progress_callbacks:
            try:
                await cb(stage, progress, message) if hasattr(cb, "__call__") else cb(
                    stage, progress, message
                )
            except Exception:
                pass

    async def ingest(
        self,
        source: str,
        kb_id: str,
        tenant_id: str,
        doc_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> IngestionResult:
        """Run the full ingestion pipeline on a document.

        Args:
            source: Document path, URL, or raw text.
            kb_id: Target knowledge base ID.
            tenant_id: Owning tenant.
            doc_id: Optional document ID (auto-generated if not provided).
            metadata: Additional metadata to attach to chunks.

        Returns:
            IngestionResult with status and statistics.
        """
        import time
        import uuid

        start = time.monotonic()
        doc_id = doc_id or f"doc_{uuid.uuid4().hex[:12]}"
        result = IngestionResult(doc_id=doc_id)

        try:
            # Stage 1: Load
            result.status = IngestionStatus.LOADING
            await self._notify("loading", 0.1, f"Loading document: {source}")
            raw_content = await self._load(source)

            # Stage 2: Parse
            result.status = IngestionStatus.PARSING
            await self._notify("parsing", 0.3, "Parsing document content...")
            parsed = await self._parse(raw_content, source)

            # Stage 3: Chunk
            result.status = IngestionStatus.CHUNKING
            await self._notify("chunking", 0.5, "Splitting into chunks...")
            chunks = await self._chunk(parsed)

            # Stage 4: Embed
            result.status = IngestionStatus.EMBEDDING
            await self._notify("embedding", 0.7, f"Generating embeddings for {len(chunks)} chunks...")
            embeddings = await self._embed(chunks)

            # Stage 5: Index
            result.status = IngestionStatus.INDEXING
            await self._notify("indexing", 0.9, "Indexing to vector store...")
            await self._index(
                chunks=chunks,
                embeddings=embeddings,
                kb_id=kb_id,
                tenant_id=tenant_id,
                doc_id=doc_id,
                metadata=metadata,
            )

            result.status = IngestionStatus.COMPLETED
            result.chunks_created = len(chunks)
            result.latency_ms = int((time.monotonic() - start) * 1000)

            await self._notify("completed", 1.0, f"Ingestion complete: {len(chunks)} chunks")

        except Exception as e:
            result.status = IngestionStatus.FAILED
            result.error_message = str(e)
            await self._notify("failed", 0, str(e))

        return result

    async def _load(self, source: str) -> bytes:
        """Load document from source."""
        if self.loader:
            return await self.loader.load(source)
        # Default: read file from disk
        with open(source, "rb") as f:
            return f.read()

    async def _parse(self, content: bytes, source: str) -> str:
        """Parse raw bytes to text."""
        if self.parser:
            return await self.parser.parse(content, source)
        # Default: treat as UTF-8 text
        return content.decode("utf-8", errors="replace")

    async def _chunk(self, text: str) -> list[dict[str, Any]]:
        """Split parsed text into chunks."""
        if self.chunker:
            return await self.chunker.chunk(text)
        # Default: simple fixed-size splitting
        chunk_size = 512
        overlap = 128
        chunks = []
        words = text.split()
        i = 0
        while i < len(words):
            chunk_text = " ".join(words[i : i + chunk_size])
            chunks.append({
                "text": chunk_text,
                "index": len(chunks),
                "token_count": len(chunk_text.split()),
            })
            i += chunk_size - overlap
        return chunks

    async def _embed(self, chunks: list[dict[str, Any]]) -> list[list[float]]:
        """Generate embeddings for chunks."""
        if self.embedder:
            return await self.embedder.embed([c["text"] for c in chunks])
        # Default: zero vectors (placeholder)
        return [[0.0] * 1024 for _ in chunks]

    async def _index(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        kb_id: str,
        tenant_id: str,
        doc_id: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        """Index chunks to vector store."""
        if self.indexer:
            await self.indexer.index(
                chunks=chunks,
                embeddings=embeddings,
                kb_id=kb_id,
                tenant_id=tenant_id,
                doc_id=doc_id,
                metadata=metadata,
            )
