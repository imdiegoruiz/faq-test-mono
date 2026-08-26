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

"""Unit tests for SemanticCache and SemanticCachePlugin."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.adk.agents import Agent
from google.adk.runners import InMemoryRunner
from google.adk.apps import App
from google.genai import types

from app.semantic_cache import (
    SemanticCache,
    SemanticCacheEntry,
    _cosine_similarity,
)
from app.semantic_cache_plugin import SemanticCachePlugin


def test_cosine_similarity() -> None:
    """Test cosine similarity calculations."""
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]
    v4 = [0.7071, 0.7071, 0.0]

    assert pytest.approx(_cosine_similarity(v1, v2), 0.001) == 1.0
    assert pytest.approx(_cosine_similarity(v1, v3), 0.001) == 0.0
    assert pytest.approx(_cosine_similarity(v1, v4), 0.001) == 0.7071
    assert _cosine_similarity([], []) == 0.0
    assert _cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_cache_entry_serialization() -> None:
    """Test serializing and deserializing cache entries."""
    entry = SemanticCacheEntry(
        query="What are the Q1 revenues?",
        embedding=[0.1, 0.2, 0.3],
        response_text="Revenues were $109B.",
        hit_count=5,
        metadata={"source": "10-Q"},
    )
    d = entry.to_dict()
    assert d["query"] == "What are the Q1 revenues?"
    assert d["embedding"] == [0.1, 0.2, 0.3]
    assert d["response_text"] == "Revenues were $109B."
    assert d["hit_count"] == 5
    assert d["metadata"] == {"source": "10-Q"}

    deserialized = SemanticCacheEntry.from_dict(d)
    assert deserialized.query == entry.query
    assert deserialized.embedding == entry.embedding
    assert deserialized.response_text == entry.response_text
    assert deserialized.hit_count == 5


@pytest.mark.asyncio
async def test_semantic_cache_hit_and_miss(tmp_path) -> None:
    """Test semantic cache hit on similar query and miss on dissimilar query."""
    cache_file = str(tmp_path / "test_cache.json")
    cache = SemanticCache(
        similarity_threshold=0.85,
        max_size=10,
        ttl_seconds=3600,
        persistence_path=cache_file,
    )

    # Store entry with known embedding
    v_base = [1.0, 0.0, 0.0]
    await cache.store_async(
        query="What is the revenue?",
        response_text="Revenue is $100M.",
        embedding=v_base,
    )

    assert len(cache._entries) == 1

    # Lookup identical or very close vector (Sim = 1.0 >= 0.85) -> HIT
    entry, sim, elapsed, _ = await cache.lookup_async(
        query="Tell me the revenue",
        query_embedding=[0.99, 0.1, 0.0],
    )
    assert entry is not None
    assert entry.response_text == "Revenue is $100M."
    assert sim >= 0.85
    assert cache.hits == 1

    # Lookup orthogonal vector (Sim = 0.0 < 0.85) -> MISS
    entry_miss, sim_miss, _, _ = await cache.lookup_async(
        query="What about employee count?",
        query_embedding=[0.0, 1.0, 0.0],
    )
    assert entry_miss is None
    assert sim_miss < 0.85
    assert cache.misses == 1

    stats = cache.get_stats()
    assert stats["total_entries"] == 1
    assert stats["total_lookups"] == 2
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate_pct"] == 50.0


@pytest.mark.asyncio
async def test_semantic_cache_lru_eviction(tmp_path) -> None:
    """Test LRU eviction when exceeding max_size."""
    cache_file = str(tmp_path / "test_cache_lru.json")
    cache = SemanticCache(
        similarity_threshold=0.85,
        max_size=2,
        ttl_seconds=3600,
        persistence_path=cache_file,
    )

    await cache.store_async("Q1", "A1", embedding=[1.0, 0.0])
    time.sleep(0.01)
    await cache.store_async("Q2", "A2", embedding=[0.0, 1.0])
    time.sleep(0.01)

    assert len(cache._entries) == 2

    # Adding a 3rd entry should evict Q1
    await cache.store_async("Q3", "A3", embedding=[0.5, 0.5])
    assert len(cache._entries) == 2
    queries = [e.query for e in cache._entries]
    assert "Q1" not in queries
    assert "Q2" in queries
    assert "Q3" in queries


@pytest.mark.asyncio
async def test_semantic_cache_ttl_expiration(tmp_path) -> None:
    """Test that expired entries are evicted during lookup."""
    cache_file = str(tmp_path / "test_cache_ttl.json")
    cache = SemanticCache(
        similarity_threshold=0.85,
        max_size=10,
        ttl_seconds=1,  # 1 second TTL
        persistence_path=cache_file,
    )

    await cache.store_async("Q1", "A1", embedding=[1.0, 0.0])
    # Manually expire entry
    cache._entries[0].created_at = time.time() - 10

    entry, sim, _, _ = await cache.lookup_async("Q1", query_embedding=[1.0, 0.0])
    assert entry is None
    assert len(cache._entries) == 0


@pytest.mark.asyncio
async def test_semantic_cache_plugin_integration(tmp_path) -> None:
    """Test SemanticCachePlugin intercepts runner invocations on hit."""
    from app.cache.l1_in_memory import L1InMemoryCacheStorage
    from app.cache.two_tier_cache import TwoTierSemanticCache
    from app.cache.embedding_service import VertexAIEmbeddingService

    l1 = L1InMemoryCacheStorage(similarity_threshold=0.80)
    await l1.store_async(
        query="What is Alphabet revenue?",
        response_text="Alphabet revenue is $109,896M.",
        embedding=[1.0, 0.0, 0.0],
    )

    mock_emb = MagicMock(spec=VertexAIEmbeddingService)
    mock_emb.get_embedding_async = AsyncMock(return_value=[0.98, 0.05, 0.0])

    cache = TwoTierSemanticCache(
        l1_storage=l1,
        l2_storage=None,
        embedding_service=mock_emb,
        similarity_threshold=0.80,
    )

    plugin = SemanticCachePlugin(cache=cache)

    mock_agent = Agent(
        name="test_faq",
        model="gemini-2.5-flash",
        instruction="You are a helpful assistant.",
    )
    app = App(name="app", root_agent=mock_agent, plugins=[plugin])
    runner = InMemoryRunner(app=app)

    session = await runner.session_service.create_session(
        app_name="app", user_id="test_user"
    )
    msg = types.Content(
        role="user",
        parts=[types.Part.from_text(text="What is Alphabet revenue?")],
    )

    responses = []
    async for event in runner.run_async(
        user_id="test_user", session_id=session.id, new_message=msg
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    responses.append(part.text)

    full_response = " ".join(responses)
    assert "Alphabet revenue is $109,896M." in full_response
    assert cache.l1_hits == 1
