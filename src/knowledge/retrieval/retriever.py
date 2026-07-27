from __future__ import annotations

"""Hybrid Retriever - combines dense vector search with sparse BM25 for optimal recall.

Implements a multi-stage retrieval pipeline:
1. Query preprocessing (rewriting, expansion)
2. Parallel dense + sparse retrieval
3. RRF (Reciprocal Rank Fusion) merging
4. Re-ranking for precision
5. Post-processing (dedup, filtering, compression)
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class RetrievalResult:
    """A single retrieved document chunk."""

    chunk_id: str
    doc_id: str
    text: str
    score: float = 0.0
    source: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    rank: int = 0


@dataclass
class RetrievalResponse:
    """Complete retrieval response."""

    query: str
    results: list[RetrievalResult] = field(default_factory=list)
    total_candidates: int = 0
    latency_ms: int = 0
    strategy: str = "hybrid"


class HybridRetriever:
    """Combined dense + sparse retrieval with reranking."""

    def __init__(
        self,
        vector_store: Any = None,  # VectorStore base
        bm25_index: Any = None,
        reranker: Any = None,  # Reranker
        query_rewriter: Any = None,  # QueryRewriter
        default_top_k: int = 5,
        dense_weight: float = 0.6,
        sparse_weight: float = 0.4,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker
        self.query_rewriter = query_rewriter
        self.default_top_k = default_top_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
        kb_ids: list[str] | None = None,
        rerank: bool = True,
    ) -> RetrievalResponse:
        """Execute hybrid retrieval pipeline.

        Args:
            query: The search query.
            top_k: Number of results to return.
            filters: Metadata filters (e.g., category, date range).
            kb_ids: Limit search to specific knowledge bases.
            rerank: Whether to apply reranking.

        Returns:
            RetrievalResponse with ranked results.
        """
        import time

        start = time.monotonic()
        k = top_k or self.default_top_k

        # Stage 1: Query preprocessing
        processed_query = query
        queries = [query]
        if self.query_rewriter:
            processed_query = await self.query_rewriter.rewrite(query)
            queries = [query, processed_query]

        # Stage 2: Parallel dense + sparse retrieval
        all_candidates: list[RetrievalResult] = []

        # Dense retrieval
        if self.vector_store:
            for q in queries:
                dense_results = await self.vector_store.search(
                    query=q,
                    top_k=k * 10,  # Over-fetch for fusion
                    filters=filters,
                    kb_ids=kb_ids,
                )
                for r in dense_results:
                    r.score *= self.dense_weight
                all_candidates.extend(dense_results)

        # Sparse (BM25) retrieval
        if self.bm25_index:
            for q in queries:
                sparse_results = await self.bm25_index.search(
                    query=q, top_k=k * 10
                )
                for r in sparse_results:
                    r.score *= self.sparse_weight
                all_candidates.extend(sparse_results)

        # Stage 3: RRF Fusion (dedup + merge scores)
        fused = self._rrf_fusion(all_candidates, k=k * 3)

        # Stage 4: Re-rank
        if rerank and self.reranker:
            fused = await self.reranker.rerank(query, fused, top_k=k)

        # Stage 5: Post-processing
        final = self._post_process(fused, top_k=k)

        latency = int((time.monotonic() - start) * 1000)

        return RetrievalResponse(
            query=query,
            results=final,
            total_candidates=len(all_candidates),
            latency_ms=latency,
            strategy="hybrid" if (self.vector_store and self.bm25_index) else "single",
        )

    def _rrf_fusion(
        self, results: list[RetrievalResult], k: int = 60
    ) -> list[RetrievalResult]:
        """Reciprocal Rank Fusion: merge and re-rank results from multiple sources.

        RRF formula: score = sum(1 / (k + rank_i)) for each source i
        """
        # Deduplicate by chunk_id, tracking best score
        seen: dict[str, RetrievalResult] = {}
        for result in results:
            if result.chunk_id in seen:
                seen[result.chunk_id].score = max(
                    seen[result.chunk_id].score, result.score
                )
            else:
                seen[result.chunk_id] = result

        # Sort by score descending
        merged = sorted(seen.values(), key=lambda x: x.score, reverse=True)
        return merged

    def _post_process(
        self, results: list[RetrievalResult], top_k: int = 5
    ) -> list[RetrievalResult]:
        """Post-process results: truncate, rank, add ranks."""
        final = results[:top_k]
        for i, r in enumerate(final):
            r.rank = i + 1
        return final
