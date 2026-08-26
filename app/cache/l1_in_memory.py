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

"""L1 In-Memory Cache Storage with LRU eviction and Cosine Similarity."""

import asyncio
import logging
import math
import time
from typing import Any, Dict, List, Optional

from app.cache.interfaces import CacheEntry, CacheLookupResult, CacheTier, ISemanticCacheStorage

logger = logging.getLogger(__name__)


def _cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Compute cosine similarity between two float vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(v1, v2):
        dot_product += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))


class L1InMemoryCacheStorage(ISemanticCacheStorage):
    """L1 In-Process Memory Cache Storage (sub-millisecond lookups)."""

    def __init__(
        self,
        similarity_threshold: float = 0.85,
        max_size: int = 200,
        ttl_seconds: int = 86400,
    ):
        self.similarity_threshold = similarity_threshold
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._entries: List[CacheEntry] = []
        self._lock = asyncio.Lock()

        # Telemetry stats
        self.hits = 0
        self.misses = 0
        self.total_lookups = 0

    async def lookup_async(
        self,
        query: str,
        query_embedding: List[float],
    ) -> CacheLookupResult:
        """Lookup semantically similar queries in local container memory."""
        t0 = time.perf_counter()
        async with self._lock:
            self.total_lookups += 1
            now = time.time()

            # Evict expired entries
            valid_entries = []
            for entry in self._entries:
                if (now - entry.created_at) <= self.ttl_seconds:
                    valid_entries.append(entry)
            self._entries = valid_entries

            best_entry: Optional[CacheEntry] = None
            best_sim = -1.0

            for entry in self._entries:
                sim = _cosine_similarity(query_embedding, entry.embedding)
                if sim > best_sim:
                    best_sim = sim
                    best_entry = entry

            elapsed_ms = (time.perf_counter() - t0) * 1000

            if best_entry is not None and best_sim >= self.similarity_threshold:
                self.hits += 1
                best_entry.last_accessed_at = now
                best_entry.hit_count += 1
                return CacheLookupResult(
                    is_hit=True,
                    entry=best_entry,
                    similarity=best_sim,
                    elapsed_ms=elapsed_ms,
                    tier=CacheTier.L1_MEMORY,
                    embedding=query_embedding,
                )

            self.misses += 1
            return CacheLookupResult(
                is_hit=False,
                entry=None,
                similarity=max(0.0, best_sim),
                elapsed_ms=elapsed_ms,
                tier=CacheTier.MISS,
                embedding=query_embedding,
            )

    async def store_async(
        self,
        query: str,
        response_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store an entry into in-memory LRU cache."""
        async with self._lock:
            now = time.time()
            # Update existing if exact query already exists
            for entry in self._entries:
                if entry.query == query:
                    entry.response_text = response_text
                    entry.embedding = embedding
                    entry.last_accessed_at = now
                    if metadata:
                        entry.metadata.update(metadata)
                    return

            # LRU Eviction if full
            if len(self._entries) >= self.max_size:
                self._entries.sort(key=lambda e: e.last_accessed_at)
                evicted = self._entries.pop(0)
                logger.debug(f"[L1Memory] LRU evicted query: '{evicted.query[:40]}'")

            entry = CacheEntry(
                query=query,
                embedding=embedding,
                response_text=response_text,
                created_at=now,
                last_accessed_at=now,
                hit_count=0,
                metadata=metadata or {},
                tier=CacheTier.L1_MEMORY,
            )
            self._entries.append(entry)

    async def clear_async(self) -> None:
        """Clear in-memory cache."""
        async with self._lock:
            self._entries.clear()
            self.hits = 0
            self.misses = 0
            self.total_lookups = 0

    def get_stats(self) -> Dict[str, Any]:
        """Return L1 cache operational metrics."""
        hit_rate = (self.hits / self.total_lookups * 100.0) if self.total_lookups > 0 else 0.0
        return {
            "tier": "L1_MEMORY",
            "total_entries": len(self._entries),
            "max_size": self.max_size,
            "similarity_threshold": self.similarity_threshold,
            "total_lookups": self.total_lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(hit_rate, 2),
            "ttl_seconds": self.ttl_seconds,
        }
