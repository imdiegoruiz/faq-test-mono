# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Two-Tier Hybrid Semantic Cache coordinating L1 In-Memory and L2 Firestore."""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

from app.cache.embedding_service import VertexAIEmbeddingService
from app.cache.interfaces import (
    CacheEntry,
    CacheLookupResult,
    CacheTier,
    IEmbeddingService,
    ISemanticCacheStorage,
)
from app.cache.l1_in_memory import L1InMemoryCacheStorage
from app.cache.l2_firestore import L2FirestoreVectorCacheStorage
from app.config import get_settings

logger = logging.getLogger(__name__)


class TwoTierSemanticCache:
    """Two-tier semantic cache coordinating L1 memory and L2 Firestore."""

    def __init__(
        self,
        l1_storage: Optional[ISemanticCacheStorage] = None,
        l2_storage: Optional[ISemanticCacheStorage] = None,
        embedding_service: Optional[IEmbeddingService] = None,
        enabled: bool = True,
        similarity_threshold: float = 0.85,
    ):
        settings = get_settings()
        self.enabled = enabled
        self.similarity_threshold = similarity_threshold

        self.embedding_service = embedding_service or VertexAIEmbeddingService()
        self.l1 = l1_storage or L1InMemoryCacheStorage(
            similarity_threshold=self.similarity_threshold,
            max_size=settings.semantic_cache_max_size,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )
        self.l2 = l2_storage or L2FirestoreVectorCacheStorage(
            similarity_threshold=self.similarity_threshold,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )

        self.total_lookups = 0
        self.l1_hits = 0
        self.l2_hits = 0
        self.total_misses = 0

    async def get_embedding_async(self, text: str) -> List[float]:
        """Generate embedding vector using the injected embedding service."""
        return await self.embedding_service.get_embedding_async(text)

    async def lookup_async(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
    ) -> CacheLookupResult:
        """Execute two-tier lookup: L1 (In-Memory) -> L2 (Firestore Vector Search)."""
        if not self.enabled:
            return CacheLookupResult(is_hit=False, tier=CacheTier.MISS)

        t0 = time.perf_counter()
        self.total_lookups += 1

        # 1. Generate embedding if not already provided
        if query_embedding is None:
            try:
                query_embedding = await self.get_embedding_async(query)
            except Exception as e:
                logger.warning(f"[TwoTierCache] Failed to generate embedding (fail-open): {e}")
                self.total_misses += 1
                return CacheLookupResult(is_hit=False, tier=CacheTier.MISS)

        # 2. Check L1 In-Memory Cache (< 1 ms)
        l1_result = await self.l1.lookup_async(query, query_embedding)
        if l1_result.is_hit:
            self.l1_hits += 1
            total_elapsed_ms = (time.perf_counter() - t0) * 1000
            l1_result.elapsed_ms = total_elapsed_ms
            logger.info(
                f"[SemanticCache] ⚡ L1 MEMORY HIT (sim={l1_result.similarity:.4f}, "
                f"time={total_elapsed_ms:.1f}ms) for '{query[:50]}'"
            )
            return l1_result

        # 3. Check L2 Firestore Vector Search (~20-30 ms)
        if self.l2 is not None:
            l2_result = await self.l2.lookup_async(query, query_embedding)
            if l2_result.is_hit and l2_result.entry is not None:
                self.l2_hits += 1
                total_elapsed_ms = (time.perf_counter() - t0) * 1000
                l2_result.elapsed_ms = total_elapsed_ms

                logger.info(
                    f"[SemanticCache] 🌐 L2 FIRESTORE HIT (sim={l2_result.similarity:.4f}, "
                    f"time={total_elapsed_ms:.1f}ms) for '{query[:50]}' -> Populating L1"
                )

                # Populate L1 In-Memory cache with the entry from L2 for subsequent lookups
                asyncio.create_task(
                    self.l1.store_async(
                        query=l2_result.entry.query,
                        response_text=l2_result.entry.response_text,
                        embedding=l2_result.entry.embedding,
                        metadata=l2_result.entry.metadata,
                    )
                )

                return l2_result

        # 4. Total Cache Miss
        self.total_misses += 1
        total_elapsed_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[SemanticCache] ❄️ CACHE MISS (best_l1_sim={l1_result.similarity:.4f}, "
            f"time={total_elapsed_ms:.1f}ms) for '{query[:50]}'"
        )

        return CacheLookupResult(
            is_hit=False,
            entry=None,
            similarity=l1_result.similarity,
            elapsed_ms=total_elapsed_ms,
            tier=CacheTier.MISS,
            embedding=query_embedding,
        )

    async def store_async(
        self,
        query: str,
        response_text: str,
        embedding: Optional[List[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store query and response in both L1 memory and L2 Firestore."""
        if not self.enabled:
            return

        if embedding is None:
            try:
                embedding = await self.get_embedding_async(query)
            except Exception as e:
                logger.warning(f"[TwoTierCache] Failed to embed for storage: {e}")
                return

        # 1. Store in L1 In-Memory cache immediately
        await self.l1.store_async(query, response_text, embedding, metadata)

        # 2. Store in L2 Firestore asynchronously
        if self.l2 is not None:
            asyncio.create_task(
                self.l2.store_async(query, response_text, embedding, metadata)
            )

    async def clear_async(self) -> None:
        """Clear both L1 in-memory and L2 Firestore caches."""
        await self.l1.clear_async()
        if self.l2 is not None:
            await self.l2.clear_async()
        self.total_lookups = 0
        self.l1_hits = 0
        self.l2_hits = 0
        self.total_misses = 0

    def get_stats(self) -> Dict[str, Any]:
        """Return combined operational metrics for telemetry."""
        total_hits = self.l1_hits + self.l2_hits
        hit_rate = (total_hits / self.total_lookups * 100.0) if self.total_lookups > 0 else 0.0
        return {
            "enabled": self.enabled,
            "similarity_threshold": self.similarity_threshold,
            "total_lookups": self.total_lookups,
            "total_hits": total_hits,
            "l1_memory_hits": self.l1_hits,
            "l2_firestore_hits": self.l2_hits,
            "total_misses": self.total_misses,
            "overall_hit_rate_pct": round(hit_rate, 2),
            "l1_stats": self.l1.get_stats(),
            "l2_stats": self.l2.get_stats() if self.l2 else None,
        }
