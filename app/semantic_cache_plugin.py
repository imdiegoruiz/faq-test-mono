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

"""ADK Plugin for Two-Tier Semantic Caching (L1 In-Memory + L2 Firestore Vector Search).

Intercepts incoming user queries before agent execution to check for semantically
similar cached questions across L1 (Memory) and L2 (Firestore). If found (similarity >= threshold),
short-circuits the LLM and tool execution to immediately return the cached response.
On a cache miss, allows the agent to run normally and caches the resulting answer upon completion.
"""

import logging
from typing import Optional

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from app.cache import (
    CacheLookupResult,
    CacheTier,
    TwoTierSemanticCache,
    get_two_tier_semantic_cache,
)
from app.config import get_settings

logger = logging.getLogger(__name__)


def _extract_text_from_content(content: types.Content) -> str:
    """Extract plain text from a types.Content object."""
    if not content or not content.parts:
        return ""
    texts = []
    for part in content.parts:
        if hasattr(part, "text") and part.text:
            texts.append(part.text)
    return " ".join(texts).strip()


class SemanticCachePlugin(BasePlugin):
    """ADK Plugin that provides two-tier semantic caching of agent responses."""

    def __init__(
        self,
        name: str = "semantic_cache_plugin",
        cache: Optional[TwoTierSemanticCache] = None,
    ):
        super().__init__(name=name)
        self.cache = cache or get_two_tier_semantic_cache()
        self.cfg = get_settings()

    def _extract_latest_user_query(
        self, callback_context: CallbackContext
    ) -> Optional[str]:
        """Find the latest user query text from the session events."""
        try:
            events = callback_context._invocation_context.session.events
            for ev in reversed(events):
                if ev.content and (ev.content.role == "user" or ev.author == "user"):
                    text = _extract_text_from_content(ev.content)
                    if text:
                        return text
        except Exception as e:
            logger.debug(f"[SemanticCachePlugin] Could not extract user query from events: {e}")
        return None

    def _extract_latest_model_response(
        self, callback_context: CallbackContext, agent_name: str
    ) -> Optional[str]:
        """Find the latest model response text generated in the current invocation."""
        try:
            events = callback_context._invocation_context.session.events
            for ev in reversed(events):
                if ev.content and (ev.content.role == "model" or ev.author == agent_name):
                    text = _extract_text_from_content(ev.content)
                    if text:
                        return text
        except Exception as e:
            logger.debug(f"[SemanticCachePlugin] Could not extract model response from events: {e}")
        return None

    async def before_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> Optional[types.Content]:
        """Check two-tier semantic cache before running the agent.

        If a semantic match is found in L1 Memory or L2 Firestore, return the cached
        Content to short-circuit LLM generation and tool invocation.
        """
        if not self.cfg.semantic_cache_enabled:
            return None

        user_query = self._extract_latest_user_query(callback_context)
        if not user_query:
            return None

        # Two-tier semantic lookup (L1 -> L2)
        result: CacheLookupResult = await self.cache.lookup_async(user_query)

        if result.is_hit and result.entry is not None:
            # Cache HIT!
            logger.info(
                f"[SemanticCache] HIT ({result.tier.value}) for query '{user_query[:60]}' "
                f"(similarity={result.similarity:.4f}, latency={result.elapsed_ms:.1f}ms, "
                f"matched='{result.entry.query[:60]}')"
            )
            # Record state for downstream telemetry and verification
            callback_context.state["semantic_cache_hit"] = True
            callback_context.state["semantic_cache_tier"] = result.tier.value
            callback_context.state["semantic_cache_similarity"] = result.similarity
            callback_context.state["semantic_cache_matched_query"] = result.entry.query
            callback_context.state["semantic_cache_latency_ms"] = result.elapsed_ms

            # Return cached response to short-circuit agent execution
            return types.Content(
                role="model",
                parts=[types.Part.from_text(text=result.entry.response_text)],
            )

        # Cache MISS
        logger.info(
            f"[SemanticCache] MISS for query '{user_query[:60]}' "
            f"(best_sim={result.similarity:.4f}, latency={result.elapsed_ms:.1f}ms)"
        )
        callback_context.state["semantic_cache_hit"] = False
        callback_context.state["semantic_cache_tier"] = CacheTier.MISS.value
        callback_context.state["_pending_cache_query"] = user_query
        callback_context.state["_pending_cache_embedding"] = result.embedding
        return None

    async def after_agent_callback(
        self, *, agent: BaseAgent, callback_context: CallbackContext
    ) -> Optional[types.Content]:
        """Cache the agent's response upon completing an invocation."""
        if not self.cfg.semantic_cache_enabled:
            return None

        # Do not re-cache on cache hits
        if callback_context.state.get("semantic_cache_hit", False):
            return None

        pending_query = callback_context.state.get("_pending_cache_query")
        if not pending_query:
            return None

        model_response = self._extract_latest_model_response(
            callback_context, agent.name
        )
        if not model_response:
            return None

        pending_embedding = callback_context.state.get("_pending_cache_embedding")

        try:
            await self.cache.store_async(
                query=pending_query,
                response_text=model_response,
                embedding=pending_embedding,
                metadata={"agent": agent.name},
            )
            logger.info(
                f"[SemanticCache] Stored query '{pending_query[:50]}' into L1 Memory & L2 Firestore."
            )
        except Exception as e:
            logger.warning(f"[SemanticCache] Failed to store cache entry: {e}")

        return None
