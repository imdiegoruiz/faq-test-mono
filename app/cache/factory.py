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

"""Factory and dependency injection for Semantic Cache."""

import logging
from typing import Optional

from app.cache.embedding_service import VertexAIEmbeddingService
from app.cache.l1_in_memory import L1InMemoryCacheStorage
from app.cache.l2_firestore import L2FirestoreVectorCacheStorage
from app.cache.two_tier_cache import TwoTierSemanticCache
from app.config import get_settings

logger = logging.getLogger(__name__)

_global_cache_instance: Optional[TwoTierSemanticCache] = None


def get_two_tier_semantic_cache() -> TwoTierSemanticCache:
    """Singleton factory to initialize and return the Two-Tier Semantic Cache."""
    global _global_cache_instance
    if _global_cache_instance is None:
        settings = get_settings()

        embedding_svc = VertexAIEmbeddingService(
            model_name=settings.semantic_cache_embedding_model,
            project_id=settings.project_id,
            location=settings.location,
        )

        l1_storage = L1InMemoryCacheStorage(
            similarity_threshold=settings.semantic_cache_similarity_threshold,
            max_size=settings.semantic_cache_max_size,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )

        l2_storage = L2FirestoreVectorCacheStorage(
            collection_name=getattr(settings, "firestore_cache_collection", "faq_semantic_cache"),
            similarity_threshold=settings.semantic_cache_similarity_threshold,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
            project_id=getattr(settings, "firestore_project_id", None) or settings.project_id,
        )

        _global_cache_instance = TwoTierSemanticCache(
            l1_storage=l1_storage,
            l2_storage=l2_storage,
            embedding_service=embedding_svc,
            enabled=settings.semantic_cache_enabled,
            similarity_threshold=settings.semantic_cache_similarity_threshold,
        )
        logger.info("[SemanticCacheFactory] Two-Tier Semantic Cache (L1 Memory + L2 Firestore) initialized.")

    return _global_cache_instance
