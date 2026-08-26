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

"""L2 Cloud Firestore Vector Search Cache Storage."""

import asyncio
import datetime
import hashlib
import logging
import time
from typing import Any, Dict, List, Optional

from google.cloud import firestore
from google.cloud.firestore_v1.base_vector_query import DistanceMeasure
from google.cloud.firestore_v1.vector import Vector

from app.cache.interfaces import CacheEntry, CacheLookupResult, CacheTier, ISemanticCacheStorage
from app.config import get_settings

logger = logging.getLogger(__name__)


def _doc_id_for_query(query: str) -> str:
    """Generate deterministic document ID from query string."""
    normalized = query.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]


class L2FirestoreVectorCacheStorage(ISemanticCacheStorage):
    """L2 Distributed Vector Cache Storage backed by Cloud Firestore."""

    def __init__(
        self,
        collection_name: str = "faq_semantic_cache",
        similarity_threshold: float = 0.85,
        ttl_seconds: int = 86400,
        project_id: Optional[str] = None,
        database_id: Optional[str] = None,
    ):
        settings = get_settings()
        self.collection_name = collection_name
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        
        raw_project = (
            project_id
            or getattr(settings, "firestore_project_id", None)
            or settings.project_id
        )
        if raw_project and str(raw_project).isdigit():
            raw_project = (
                getattr(settings, "firestore_project_id", None)
                or os.environ.get("FIRESTORE_PROJECT_ID", None)
            )
        self.project_id = raw_project or None
        self.database_id = database_id

        self._db: Optional[firestore.AsyncClient] = None
        self._sync_db: Optional[firestore.Client] = None

        # Telemetry metrics
        self.hits = 0
        self.misses = 0
        self.total_lookups = 0

    def _get_async_db(self) -> firestore.AsyncClient:
        if self._db is None:
            db_kwargs = {"project": self.project_id}
            if self.database_id and self.database_id != "(default)":
                db_kwargs["database"] = self.database_id
            self._db = firestore.AsyncClient(**db_kwargs)
        return self._db

    def _get_sync_db(self) -> firestore.Client:
        if self._sync_db is None:
            db_kwargs = {"project": self.project_id}
            if self.database_id and self.database_id != "(default)":
                db_kwargs["database"] = self.database_id
            self._sync_db = firestore.Client(**db_kwargs)
        return self._sync_db

    async def lookup_async(
        self,
        query: str,
        query_embedding: List[float],
    ) -> CacheLookupResult:
        """Lookup semantically similar queries in Firestore using find_nearest vector search."""
        t0 = time.perf_counter()
        self.total_lookups += 1

        try:
            db = self._get_async_db()
            coll = db.collection(self.collection_name)

            # Perform Firestore vector search with cosine distance
            vector_query = coll.find_nearest(
                vector_field="embedding",
                query_vector=Vector(query_embedding),
                distance_measure=DistanceMeasure.COSINE,
                limit=1,
                distance_result_field="distance",
            )

            docs = [doc async for doc in vector_query.stream()]
            elapsed_ms = (time.perf_counter() - t0) * 1000

            if docs:
                doc_snap = docs[0]
                data = doc_snap.to_dict()
                dist = doc_snap.get("distance")
                sim = 1.0 - dist if dist is not None else 0.0

                now = time.time()
                created_at = data.get("created_at", now)

                # Check TTL expiration
                if (now - created_at) <= self.ttl_seconds and sim >= self.similarity_threshold:
                    self.hits += 1
                    raw_emb = data.get("embedding")
                    if isinstance(raw_emb, Vector):
                        emb_list = list(raw_emb)
                    elif isinstance(raw_emb, (list, tuple)):
                        emb_list = list(raw_emb)
                    else:
                        emb_list = []

                    entry = CacheEntry(
                        query=data.get("query", query),
                        embedding=list(emb_list),
                        response_text=data.get("response_text", ""),
                        created_at=created_at,
                        last_accessed_at=now,
                        hit_count=data.get("hit_count", 0) + 1,
                        metadata=data.get("metadata", {}),
                        tier=CacheTier.L2_FIRESTORE,
                    )

                    # Update last_accessed_at in background without blocking
                    asyncio.create_task(
                        self._update_access_stats(doc_snap.id, entry.hit_count)
                    )

                    return CacheLookupResult(
                        is_hit=True,
                        entry=entry,
                        similarity=sim,
                        elapsed_ms=elapsed_ms,
                        tier=CacheTier.L2_FIRESTORE,
                        embedding=query_embedding,
                    )

            self.misses += 1
            return CacheLookupResult(
                is_hit=False,
                entry=None,
                similarity=0.0,
                elapsed_ms=elapsed_ms,
                tier=CacheTier.MISS,
                embedding=query_embedding,
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            # Fail-open pattern: Never fail user execution due to cache issues
            logger.warning(f"[L2Firestore] Vector search failed (fail-open): {e}")
            self.misses += 1
            return CacheLookupResult(
                is_hit=False,
                entry=None,
                similarity=0.0,
                elapsed_ms=elapsed_ms,
                tier=CacheTier.MISS,
                embedding=query_embedding,
            )

    async def _update_access_stats(self, doc_id: str, new_hit_count: int) -> None:
        """Helper to asynchronously update last access time and hit counter."""
        try:
            db = self._get_async_db()
            doc_ref = db.collection(self.collection_name).document(doc_id)
            await doc_ref.update({
                "last_accessed_at": time.time(),
                "hit_count": new_hit_count,
            })
        except Exception as e:
            logger.debug(f"[L2Firestore] Error updating access stats for {doc_id}: {e}")

    async def store_async(
        self,
        query: str,
        response_text: str,
        embedding: List[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store query, embedding vector, and response in Firestore."""
        try:
            db = self._get_async_db()
            doc_id = _doc_id_for_query(query)
            doc_ref = db.collection(self.collection_name).document(doc_id)

            now = time.time()
            expire_dt = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(
                seconds=self.ttl_seconds
            )

            data = {
                "query": query,
                "embedding": Vector(embedding),
                "response_text": response_text,
                "created_at": now,
                "last_accessed_at": now,
                "hit_count": 0,
                "metadata": metadata or {},
                "expire_at": expire_dt,
            }

            await doc_ref.set(data)
            logger.debug(f"[L2Firestore] Stored entry '{query[:40]}' in doc {doc_id}")
        except Exception as e:
            logger.warning(f"[L2Firestore] Failed to store cache entry: {e}")

    async def clear_async(self) -> None:
        """Delete all documents in the Firestore cache collection."""
        try:
            db = self._get_async_db()
            coll = db.collection(self.collection_name)
            docs = [doc async for doc in coll.stream()]
            for doc in docs:
                await doc.reference.delete()
            self.hits = 0
            self.misses = 0
            self.total_lookups = 0
            logger.info(f"[L2Firestore] Cleared {len(docs)} entries from {self.collection_name}")
        except Exception as e:
            logger.warning(f"[L2Firestore] Failed to clear collection: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Return L2 operational statistics."""
        hit_rate = (self.hits / self.total_lookups * 100.0) if self.total_lookups > 0 else 0.0
        return {
            "tier": "L2_FIRESTORE",
            "collection_name": self.collection_name,
            "similarity_threshold": self.similarity_threshold,
            "total_lookups": self.total_lookups,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate_pct": round(hit_rate, 2),
            "ttl_seconds": self.ttl_seconds,
        }
