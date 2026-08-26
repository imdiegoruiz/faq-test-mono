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

"""Latency benchmarking suite for Semantic Cache in ADK Agent.

Compares response latencies between cold queries (Cache Miss + RAG Engine Tool Execution)
and paraphrased queries (Semantic Cache Hit).
"""

import asyncio
import json
import time
from typing import Any, Dict, List, Tuple

from google.adk.runners import InMemoryRunner
from google.genai import types

from app.agent import app as adk_app
from app.semantic_cache import get_semantic_cache


BENCHMARK_SCENARIOS = [
    # 3 Most Common Asked Questions (Tested first as Cold Miss, then as Paraphrased Hit)
    {
        "category": "Common Question 1 (Revenues)",
        "cold_query": "What were the total revenues in Q1 2026 according to the FAQ?",
        "hit_query": "Can you tell me Alphabet's overall Q1 2026 revenue?",
    },
    {
        "category": "Common Question 2 (Google Cloud)",
        "cold_query": "What was the Google Cloud revenue in Q1 2026?",
        "hit_query": "How much revenue did Google Cloud generate in the first quarter of 2026?",
    },
    {
        "category": "Common Question 3 (Headcount)",
        "cold_query": "What was Alphabet's total headcount at the end of Q1 2026?",
        "hit_query": "How many employees did Alphabet have as of March 31, 2026?",
    },
]

NON_COMMON_QUESTIONS = [
    {
        "category": "Non-Common Question 1 (Hedging)",
        "query": "What were the hedging gains or losses reported in the three months ended March 31, 2026?",
    },
    {
        "category": "Non-Common Question 2 (Stock Repurchases)",
        "query": "What was the total amount spent on share repurchases in Q1 2026?",
    },
    {
        "category": "Non-Common Question 3 (Legal / EC Fines)",
        "query": "What were the European Commission fines or legal proceedings mentioned in the commitments and contingencies?",
    },
]


async def run_single_query(
    runner: InMemoryRunner, user_id: str, session_id: str, query: str
) -> Tuple[str, float, bool, float]:
    """Execute query through ADK runner and measure response latency."""
    cache = get_semantic_cache()
    # Check cache status prior to execution
    entry, sim, lookup_ms, _ = await cache.lookup_async(query)
    is_hit = entry is not None and sim >= cache.similarity_threshold

    start = time.perf_counter()
    msg = types.Content(role="user", parts=[types.Part.from_text(text=query)])
    response_text = ""
    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=msg
    ):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if hasattr(part, "text") and part.text:
                    response_text += part.text
    elapsed_ms = (time.perf_counter() - start) * 1000
    return response_text.strip(), elapsed_ms, is_hit, sim


async def run_benchmark() -> Dict[str, Any]:
    """Run full benchmark comparing common vs non-common queries."""
    cache = get_semantic_cache()
    await cache.clear_async()

    runner = InMemoryRunner(app=adk_app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="benchmark_user"
    )

    results: List[Dict[str, Any]] = []

    print("=" * 80)
    print("🚀 STARTING SEMANTIC CACHE BENCHMARK (3 Common + 3 Non-Common Questions)")
    print("=" * 80)

    # 1. Test 3 Common Questions
    for idx, item in enumerate(BENCHMARK_SCENARIOS, 1):
        cat = item["category"]
        cold_q = item["cold_query"]
        hit_q = item["hit_query"]

        print(f"\n--- [Scenario {idx}: {cat}] ---")

        # Cold Execution (Cache MISS)
        ans_cold, lat_cold, hit_cold, sim_cold = await run_single_query(
            runner, "benchmark_user", session.id, cold_q
        )
        print(f"❄️  Cold Query: '{cold_q}'")
        print(f"    Status: {'HIT' if hit_cold else 'MISS (Cold Exec)'} | Latency: {lat_cold:.1f} ms")
        print(f"    Answer: {ans_cold[:90]}...")

        # Warm Execution (Paraphrased Semantic Cache HIT)
        ans_hit, lat_hit, hit_warm, sim_warm = await run_single_query(
            runner, "benchmark_user", session.id, hit_q
        )
        speedup = lat_cold / lat_hit if lat_hit > 0 else 1.0
        reduction_pct = ((lat_cold - lat_hit) / lat_cold * 100) if lat_cold > 0 else 0.0

        print(f"⚡ Semantic Hit Query: '{hit_q}'")
        print(
            f"    Status: {'HIT' if hit_warm else 'MISS'} (Similarity: {sim_warm:.4f}) | "
            f"Latency: {lat_hit:.1f} ms | Speedup: {speedup:.1f}x ({reduction_pct:.1f}% faster)"
        )
        print(f"    Answer: {ans_hit[:90]}...")

        results.append({
            "category": cat,
            "cold_query": cold_q,
            "cold_latency_ms": round(lat_cold, 1),
            "cold_status": "MISS",
            "hit_query": hit_q,
            "hit_latency_ms": round(lat_hit, 1),
            "hit_status": "HIT" if hit_warm else "MISS",
            "similarity": round(sim_warm, 4),
            "speedup": round(speedup, 1),
            "latency_reduction_pct": round(reduction_pct, 1),
            "answer_preview": ans_hit[:100],
        })

    # 2. Test 3 Non-Common Questions (Novel queries, expect MISS)
    non_common_results: List[Dict[str, Any]] = []
    print("\n" + "=" * 80)
    print("🔍 TESTING 3 NON-COMMON QUESTIONS (Expected: Cache MISS)")
    print("=" * 80)

    for idx, item in enumerate(NON_COMMON_QUESTIONS, 1):
        cat = item["category"]
        q = item["query"]

        ans, lat, is_hit, sim = await run_single_query(
            runner, "benchmark_user", session.id, q
        )
        print(f"\n❓ Non-Common Query {idx} ({cat}): '{q}'")
        print(
            f"    Status: {'HIT' if is_hit else 'MISS (Expected)'} (Best Similarity: {sim:.4f}) | "
            f"Latency: {lat:.1f} ms"
        )
        print(f"    Answer: {ans[:90]}...")

        non_common_results.append({
            "category": cat,
            "query": q,
            "latency_ms": round(lat, 1),
            "status": "HIT" if is_hit else "MISS",
            "similarity": round(sim, 4),
            "answer_preview": ans[:100],
        })

    cache_stats = cache.get_stats()
    print("\n" + "=" * 80)
    print("📊 BENCHMARK SUMMARY & CACHE STATS")
    print(json.dumps(cache_stats, indent=2))
    print("=" * 80)

    return {
        "common_scenarios": results,
        "non_common_queries": non_common_results,
        "cache_stats": cache_stats,
    }


if __name__ == "__main__":
    asyncio.run(run_benchmark())
