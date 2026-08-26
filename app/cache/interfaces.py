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

"""Interfaces and data contracts for Semantic Caching.

Adheres to SOLID principles (Interface Segregation and Dependency Inversion).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


class CacheTier(str, Enum):
    """Identifies the tier that served the cache hit."""

    L1_MEMORY = "L1_MEMORY"
    L2_FIRESTORE = "L2_FIRESTORE"
    MISS = "MISS"


@dataclass
class CacheEntry:
    """Represents a cached query-response pair with vector embedding."""

    query: str
    embedding: List[float]
    response_text: str
    created_at: float = field(default_factory=time.time)
    last_accessed_at: float = field(default_factory=time.time)
    hit_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    tier: CacheTier = CacheTier.L1_MEMORY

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
    def from_dict(cls, data: Dict[str, Any], tier: CacheTier = CacheTier.L1_MEMORY) -> CacheEntry:
        """Deserialize cache entry from dictionary."""
        return cls(
            query=data.get("query", ""),
            embedding=data.get("embedding", []),
            response_text=data.get("response_text", ""),
            created_at=data.get("created_at", time.time()),
            last_accessed_at=data.get("last_accessed_at", time.time()),
            hit_count=data.get("hit_count", 0),
            metadata=data.get("metadata", {}),
            tier=tier,
        )


@dataclass
class CacheLookupResult:
    """Result of a semantic cache lookup."""

    is_hit: bool
    entry: Optional[CacheEntry] = None
    similarity: float = 0.0
    elapsed_ms: float = 0.0
    tier: CacheTier = CacheTier.MISS
    embedding: Optional[List[float]] = None


@runtime_checkable
class IEmbeddingService(Protocol):
    """Interface for vector embedding generation."""

    async def get_embedding_async(self, text: str) -> List[float]:
        """Generate a vector embedding for the input text."""
        ...

    def get_embedding(self, text: str) -> List[float]:
        """Synchronously generate a vector embedding."""
        ...


@runtime_checkable
class ISemanticCacheStorage(Protocol):
    """Interface for a semantic cache storage tier (L1, L2, or composite)."""

    async def lookup_async(
        self,
        query: str,
        query_embedding: List[float],
    ) -> CacheLookupResult:
        """Lookup semantically similar queries in the cache tier."""
        ...

    async def store_async(
        self,
        query: str,
        response_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a query-response pair with embedding in the cache tier."""
        ...

    async def clear_async(self) -> None:
        """Clear all entries in the cache tier."""
        ...

    def get_stats(self) -> Dict[str, Any]:
        """Return operational statistics for telemetry and monitoring."""
        ...
