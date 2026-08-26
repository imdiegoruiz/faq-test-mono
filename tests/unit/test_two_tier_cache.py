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

"""Unit tests for Two-Tier Semantic Cache (L1 Memory + L2 Firestore) following SOLID principles."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from google.genai import types

from app.cache.interfaces import (
    CacheEntry,
    CacheLookupResult,
    CacheTier,
    IEmbeddingService,
    ISemanticCacheStorage,
)
from app.cache.l1_in_memory import L1InMemoryCacheStorage, _cosine_similarity
from app.cache.l2_firestore import L2FirestoreVectorCacheStorage
from app.cache.two_tier_cache import TwoTierSemanticCache
from app.semantic_cache_plugin import SemanticCachePlugin


class MockEmbeddingService(IEmbeddingService):
    """Mock embedding service for deterministic vector generation."""

    def __init__(self, mapping: dict = None):
        self.mapping = mapping or {}

    async def get_embedding_async(self, text: str) -> list[float]:
        return self.mapping.get(text, [1.0, 0.0, 0.0])

    def get_embedding(self, text: str) -> list[float]:
        return self.mapping.get(text, [1.0, 0.0, 0.0])


def test_cosine_similarity() -> None:
    """Test cosine math."""
    assert pytest.approx(_cosine_similarity([1.0, 0.0], [1.0, 0.0]), 0.001) == 1.0
    assert pytest.approx(_cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.001) == 0.0
    assert pytest.approx(_cosine_similarity([0.7071, 0.7071], [1.0, 0.0]), 0.001) == 0.7071


@pytest.mark.asyncio
async def test_l1_in_memory_hit_and_miss() -> None:
    """Test L1 in-memory storage."""
    l1 = L1InMemoryCacheStorage(similarity_threshold=0.85, max_size=10, ttl_seconds=3600)

    # Store entry
    await l1.store_async("What is revenue?", "Revenue is $100M.", [1.0, 0.0, 0.0])

    # Lookup hit (sim = 1.0)
    hit_res = await l1.lookup_async("What is revenue?", [0.99, 0.05, 0.0])
    assert hit_res.is_hit is True
    assert hit_res.tier == CacheTier.L1_MEMORY
    assert hit_res.entry.response_text == "Revenue is $100M."
    assert hit_res.similarity >= 0.85

    # Lookup miss (orthogonal vector)
    miss_res = await l1.lookup_async("What is headcount?", [0.0, 1.0, 0.0])
    assert miss_res.is_hit is False
    assert miss_res.tier == CacheTier.MISS


@pytest.mark.asyncio
async def test_two_tier_cache_l1_hit() -> None:
    """Test that an L1 hit returns immediately without calling L2."""
    mock_l1 = AsyncMock(spec=ISemanticCacheStorage)
    mock_l2 = AsyncMock(spec=ISemanticCacheStorage)
    mock_emb = MockEmbeddingService({"Q1": [1.0, 0.0, 0.0]})

    entry = CacheEntry("Q1", [1.0, 0.0, 0.0], "Answer 1", tier=CacheTier.L1_MEMORY)
    mock_l1.lookup_async.return_value = CacheLookupResult(
        is_hit=True, entry=entry, similarity=0.98, tier=CacheTier.L1_MEMORY
    )

    cache = TwoTierSemanticCache(
        l1_storage=mock_l1,
        l2_storage=mock_l2,
        embedding_service=mock_emb,
        similarity_threshold=0.85,
    )

    res = await cache.lookup_async("Q1")
    assert res.is_hit is True
    assert res.tier == CacheTier.L1_MEMORY
    assert res.entry.response_text == "Answer 1"
    # Verify L2 was NEVER queried because L1 served the request
    mock_l2.lookup_async.assert_not_called()


@pytest.mark.asyncio
async def test_two_tier_cache_l1_miss_l2_hit_populates_l1() -> None:
    """Test that when L1 misses but L2 hits, result is returned and L1 is populated."""
    l1 = L1InMemoryCacheStorage(similarity_threshold=0.85, max_size=10, ttl_seconds=3600)
    mock_l2 = AsyncMock(spec=ISemanticCacheStorage)
    mock_emb = MockEmbeddingService({"Q1": [1.0, 0.0, 0.0]})

    # L2 returns a hit
    entry_l2 = CacheEntry("Q1", [1.0, 0.0, 0.0], "L2 Answer", tier=CacheTier.L2_FIRESTORE)
    mock_l2.lookup_async.return_value = CacheLookupResult(
        is_hit=True, entry=entry_l2, similarity=0.95, tier=CacheTier.L2_FIRESTORE
    )

    cache = TwoTierSemanticCache(
        l1_storage=l1,
        l2_storage=mock_l2,
        embedding_service=mock_emb,
        similarity_threshold=0.85,
    )

    # First lookup: L1 is empty -> calls L2 -> hits L2 -> populates L1
    res1 = await cache.lookup_async("Q1")
    assert res1.is_hit is True
    assert res1.tier == CacheTier.L2_FIRESTORE
    assert res1.entry.response_text == "L2 Answer"

    # Allow background asyncio task to store into L1
    await asyncio.sleep(0.05)

    # Second lookup: Now L1 has the entry -> hits L1 directly!
    mock_l2.lookup_async.reset_mock()
    res2 = await cache.lookup_async("Q1")
    assert res2.is_hit is True
    assert res2.tier == CacheTier.L1_MEMORY
    assert res2.entry.response_text == "L2 Answer"
    # L2 was bypassed on second call!
    mock_l2.lookup_async.assert_not_called()


@pytest.mark.asyncio
async def test_two_tier_plugin_integration() -> None:
    """Test SemanticCachePlugin intercepts runner invocations on TwoTierCache hit."""
    mock_emb = MockEmbeddingService({"Alphabet revenue?": [1.0, 0.0, 0.0]})
    l1 = L1InMemoryCacheStorage(similarity_threshold=0.85)
    await l1.store_async("Alphabet revenue?", "Revenues were $109,896M.", [1.0, 0.0, 0.0])

    cache = TwoTierSemanticCache(
        l1_storage=l1,
        l2_storage=None,  # Only L1 for unit test
        embedding_service=mock_emb,
        similarity_threshold=0.85,
    )

    plugin = SemanticCachePlugin(cache=cache)

    mock_agent = Agent(
        name="test_agent",
        model="gemini-2.5-flash",
        instruction="You are a helpful assistant.",
    )
    app = App(name="app", root_agent=mock_agent, plugins=[plugin])
    runner = InMemoryRunner(app=app)

    session = await runner.session_service.create_session(app_name="app", user_id="u1")
    msg = types.Content(role="user", parts=[types.Part.from_text(text="Alphabet revenue?")])

    responses = []
    async for event in runner.run_async(user_id="u1", session_id=session.id, new_message=msg):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    responses.append(part.text)

    full_resp = " ".join(responses)
    assert "Revenues were $109,896M." in full_resp
    assert cache.l1_hits == 1
