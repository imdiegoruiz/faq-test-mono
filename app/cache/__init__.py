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

"""Semantic Cache module for ADK agents."""

from app.cache.embedding_service import VertexAIEmbeddingService
from app.cache.factory import get_two_tier_semantic_cache
from app.cache.interfaces import (
    CacheEntry,
    CacheLookupResult,
    CacheTier,
    IEmbeddingService,
    ISemanticCacheStorage,
)
from app.cache.l1_in_memory import L1InMemoryCacheStorage
from app.cache.l2_firestore import L2FirestoreVectorCacheStorage
from app.cache.two_tier_cache import TwoTierSemanticCache

__all__ = [
    "CacheEntry",
    "CacheLookupResult",
    "CacheTier",
    "IEmbeddingService",
    "ISemanticCacheStorage",
    "L1InMemoryCacheStorage",
    "L2FirestoreVectorCacheStorage",
    "TwoTierSemanticCache",
    "VertexAIEmbeddingService",
    "get_two_tier_semantic_cache",
]
