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

"""Semantic Caching engine for ADK agents.

Uses Vertex AI text-embedding-005 to generate vector embeddings of user queries,
matches incoming queries against cached Q&A pairs using cosine similarity, and
serves cached responses in sub-100ms when similarity meets or exceeds the threshold.
"""

import asyncio
from dataclasses import dataclass, field
import json
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types

from app.config import get_settings

logger = logging.getLogger(__name__)


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """Calculate cosine similarity between two float vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot_product += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))


@dataclass
class SemanticCacheEntry:
    """Represents a cached query-response pair with vector embedding."""

    query: str
    embedding: List[float]
    response_text: str
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    hit_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize cache entry to dictionary."""
        return {
            "query": self.query,
            "embedding": self.embedding,
            "response_text": self.response_text,
            "created_at": self.created_at,
            "last_accessed_at": self.last_accessed_at,
            "hit_count": self.hit_count,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticCacheEntry":
        """Deserialize cache entry from dictionary."""
        return cls(
            query=data["query"],
            embedding=data["embedding"],
            response_text=data["response_text"],
            created_at=data.get("created_at", time.time()),
            last_accessed_at=data.get("last_accessed_at", time.time()),
            hit_count=data.get("hit_count", 0),
            metadata=data.get("metadata", {}),
        )


class SemanticCache:
    """In-memory and file-backed semantic cache with vector similarity lookup."""

    def __init__(
        self,
        similarity_threshold: Optional[float] = None,
        max_size: Optional[int] = None,
        ttl_seconds: Optional[int] = None,
        embedding_model: Optional[str] = None,
        persistence_path: str = "/tmp/faq_semantic_cache.json",
    ):
        cfg = get_settings()
        self.similarity_threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else cfg.semantic_cache_similarity_threshold
        )
        self.max_size = (
            max_size if max_size is not None else cfg.semantic_cache_max_size
        )
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else cfg.semantic_cache_ttl_seconds
        )
        self.embedding_model = (
            embedding_model or cfg.semantic_cache_embedding_model
        )
        self.persistence_path = persistence_path

        self._entries: List[SemanticCacheEntry] = []
        self._lock = asyncio.Lock()
        self._genai_client: Optional[genai.Client] = None

        # Statistics
        self.total_lookups = 0
        self.hits = 0
        self.misses = 0
        self.total_saved_ms = 0.0

        # Load persisted entries if present
        self._load_persisted()

    def _get_genai_client(self) -> genai.Client:
        """Lazily initialize the GenAI Client for embeddings."""
        if self._genai_client is None:
            cfg = get_settings()
            self._genai_client = genai.Client(
                vertexai=cfg.use_vertex_ai,
                project=cfg.project_id or None,
                location=cfg.location,
            )
        return self._genai_client

    def _load_persisted(self) -> None:
        """Load cache entries from JSON persistence file if available."""
        if not self.persistence_path or not os.path.exists(self.persistence_path):
            return
        try:
            with open(self.persistence_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    self._entries = [
                        SemanticCacheEntry.from_dict(item) for item in data
                    ]
                    logger.info(
                        f"[SemanticCache] Loaded {len(self._entries)} entries from {self.persistence_path}"
                    )
        except Exception as e:
            logger.warning(f"[SemanticCache] Failed to load persisted cache: {e}")

    def _save_persisted(self) -> None:
        """Persist current cache entries to JSON file."""
        if not self.persistence_path:
            return
        try:
            with open(self.persistence_path, "w", encoding="utf-8") as f:
                json.dump([e.to_dict() for e in self._entries], f)
        except Exception as e:
            logger.warning(f"[SemanticCache] Failed to persist cache: {e}")

    async def get_embedding_async(self, text: str) -> List[float]:
        """Generate text embedding vector using Vertex AI text-embedding model."""
        client = self._get_genai_client()
        clean_text = text.strip()
        config = types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
        try:
            response = await client.aio.models.embed_content(
                model=self.embedding_model,
                contents=clean_text,
                config=config,
            )
            if response.embeddings and len(response.embeddings) > 0:
                return response.embeddings[0].values
        except Exception as e:
            logger.error(f"[SemanticCache] Error generating embedding for '{clean_text[:40]}...': {e}")
            raise
        raise RuntimeError("No embedding returned from embedding model.")

    def get_embedding_sync(self, text: str) -> List[float]:
        """Synchronously generate text embedding vector."""
        client = self._get_genai_client()
        clean_text = text.strip()
        config = types.EmbedContentConfig(task_type="SEMANTIC_SIMILARITY")
        response = client.models.embed_content(
            model=self.embedding_model,
            contents=clean_text,
            config=config,
        )
        if response.embeddings and len(response.embeddings) > 0:
            return response.embeddings[0].values
        raise RuntimeError("No embedding returned from embedding model.")

    async def lookup_async(
        self,
        query: str,
        query_embedding: Optional[List[float]] = None,
    ) -> Tuple[Optional[SemanticCacheEntry], float, float, Optional[List[float]]]:
        """Lookup query in semantic cache.

        Returns:
            Tuple of (matched_entry or None, similarity_score, elapsed_ms, query_embedding)
        """
        start_time = time.perf_counter()
        clean_query = query.strip()
        if not clean_query:
            return None, 0.0, 0.0, None

        if query_embedding is None:
            try:
                query_embedding = await self.get_embedding_async(clean_query)
            except Exception as e:
                logger.warning(f"[SemanticCache] Embedding failure during lookup: {e}")
                return None, 0.0, (time.perf_counter() - start_time) * 1000, None

        now = time.time()
        best_entry: Optional[SemanticCacheEntry] = None
        best_similarity = -1.0

        async with self._lock:
            self.total_lookups += 1
            # Clean expired entries
            valid_entries = []
            for entry in self._entries:
                if self.ttl_seconds > 0 and (now - entry.created_at) > self.ttl_seconds:
                    continue
                valid_entries.append(entry)
                sim = _cosine_similarity(query_embedding, entry.embedding)
                if sim > best_similarity:
                    best_similarity = sim
                    best_entry = entry

            self._entries = valid_entries

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            if best_entry is not None and best_similarity >= self.similarity_threshold:
                self.hits += 1
                best_entry.hit_count += 1
                best_entry.last_accessed_at = now
                logger.info(
                    f"[SemanticCache] HIT! Sim={best_similarity:.4f} >= {self.similarity_threshold} "
                    f"in {elapsed_ms:.1f}ms for query='{clean_query[:50]}' (matched='{best_entry.query[:50]}')"
                )
                return best_entry, best_similarity, elapsed_ms, query_embedding
            else:
                self.misses += 1
                logger.info(
                    f"[SemanticCache] MISS. BestSim={best_similarity:.4f} < {self.similarity_threshold} "
                    f"in {elapsed_ms:.1f}ms for query='{clean_query[:50]}'"
                )
                return None, best_similarity, elapsed_ms, query_embedding

    async def store_async(
        self,
        query: str,
        response_text: str,
        embedding: Optional[List[float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SemanticCacheEntry:
        """Store a new query-response pair in the semantic cache."""
        clean_query = query.strip()
        clean_response = response_text.strip()
        if not clean_query or not clean_response:
            raise ValueError("Query and response text must both be non-empty.")

        if embedding is None:
            embedding = await self.get_embedding_async(clean_query)

        entry = SemanticCacheEntry(
            query=clean_query,
            embedding=embedding,
            response_text=clean_response,
            metadata=metadata or {},
        )

        async with self._lock:
            # Check if an identical or near-identical query already exists
            existing = None
            for e in self._entries:
                if e.query.lower() == clean_query.lower():
                    existing = e
                    break

            if existing is not None:
                existing.response_text = clean_response
                existing.embedding = embedding
                existing.last_accessed_at = time.time()
                existing.metadata.update(metadata or {})
                entry = existing
            else:
                # Enforce max size LRU eviction
                if len(self._entries) >= self.max_size:
                    # Evict least recently accessed
                    self._entries.sort(key=lambda x: x.last_accessed_at)
                    evicted = self._entries.pop(0)
                    logger.debug(f"[SemanticCache] Evicted LRU entry: '{evicted.query[:40]}'")

                self._entries.append(entry)

            self._save_persisted()
            logger.info(
                f"[SemanticCache] Stored entry for query='{clean_query[:50]}' (Total size: {len(self._entries)})"
            )

        return entry

    async def clear_async(self) -> None:
        """Clear all entries and reset stats."""
        async with self._lock:
            self._entries.clear()
            self.total_lookups = 0
            self.hits = 0
            self.misses = 0
            self.total_saved_ms = 0.0
            if os.path.exists(self.persistence_path):
                try:
                    os.remove(self.persistence_path)
                except OSError:
                    pass

    def get_stats(self) -> Dict[str, Any]:
        """Return cache hit/miss statistics and sizing."""
        hit_rate = (self.hits / self.total_lookups * 100.0) if self.total_lookups > 0 else 0.0
        return {
            "total_entries": len(self._entries),
            "max_size": self.max_size,
            "similarity_threshold": self.similarity_threshold,
            "embedding_model": self.embedding_model,
            "total_lookups": self.total_lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(hit_rate, 2),
            "ttl_seconds": self.ttl_seconds,
        }


# Global singleton instance
_cache_instance: Optional[SemanticCache] = None


def get_semantic_cache() -> SemanticCache:
    """Obtain or initialize the global SemanticCache singleton."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = SemanticCache()
    return _cache_instance
