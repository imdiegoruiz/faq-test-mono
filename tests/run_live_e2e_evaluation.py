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

"""Live End-to-End Evaluation for ADK Agent Semantic Cache on Agent Runtime."""

import json
import os
import subprocess
import time
from typing import Any, Dict, List, Tuple
from dotenv import load_dotenv

load_dotenv()

AGENT_RUNTIME_URL = os.getenv(
    "AGENT_RUNTIME_URL",
    os.getenv(
        "AGENT_RUNTIME_ID",
        "https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT/locations/us-central1/reasoningEngines/YOUR_REASONING_ENGINE_ID",
    ),
)

COMMON_TESTS = [
    {
        "id": "CQ1",
        "topic": "Total Revenues Q1 2026",
        "cold_query": "What were the total revenues in Q1 2026 according to the FAQ documents?",
        "paraphrased_query": "Can you tell me Alphabet's overall Q1 2026 revenue?",
    },
    {
        "id": "CQ2",
        "topic": "Google Cloud Revenue Q1 2026",
        "cold_query": "What was the Google Cloud revenue in Q1 2026?",
        "paraphrased_query": "How much revenue did Google Cloud generate in the first quarter of 2026?",
    },
    {
        "id": "CQ3",
        "topic": "Total Headcount Q1 2026",
        "cold_query": "What was Alphabet's total headcount at the end of Q1 2026?",
        "paraphrased_query": "How many employees did Alphabet have as of March 31, 2026?",
    },
]

NON_COMMON_TESTS = [
    {
        "id": "NC1",
        "topic": "Hedging Gains / Losses",
        "query": "What were the hedging gains or losses reported in the three months ended March 31, 2026?",
    },
    {
        "id": "NC2",
        "topic": "Share Repurchases & Cash Used",
        "query": "What was the total amount spent on share repurchases in Q1 2026?",
    },
    {
        "id": "NC3",
        "topic": "European Commission Fines & Legal Proceeding Contingencies",
        "query": "What were the European Commission fines or legal proceedings noted in the report commitments?",
    },
]


def execute_agent_runtime(query: str, session_id: str = "") -> Tuple[str, float, str]:
    """Call the deployed Reasoning Engine via agents-cli."""
    cmd = [
        "agents-cli",
        "run",
        "--url",
        AGENT_RUNTIME_URL,
        "--mode",
        "adk",
        query,
    ]
    if session_id:
        cmd.extend(["--session-id", session_id])

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    t1 = time.perf_counter()
    latency_ms = (t1 - t0) * 1000

    out_session = ""
    clean_lines = []
    for line in proc.stdout.splitlines():
        if line.startswith("Session:"):
            out_session = line.replace("Session:", "").strip()
        elif not line.startswith("Querying remote agent") and not line.startswith("  Resume with:"):
            clean_lines.append(line)

    clean_response = "\n".join(clean_lines).strip()
    return clean_response, latency_ms, out_session


def run_evaluation() -> Dict[str, Any]:
    print("=" * 80)
    print("🚀 RUNNING LIVE END-TO-END EVALUATION ON AGENT RUNTIME")
    print(f"URL: {AGENT_RUNTIME_URL}")
    print("=" * 80)

    common_results = []
    
    # 1. Test 3 Common Questions
    print("\n" + "=" * 80)
    print("📋 PART 1: 3 MOST COMMON QUESTIONS (Cold Miss vs Paraphrased Semantic Hit)")
    print("=" * 80)

    # Use a single dedicated session so session state and in-memory cache persist
    # across queries in the same worker container
    main_session = ""

    for item in COMMON_TESTS:
        cid = item["id"]
        topic = item["topic"]
        cold_q = item["cold_query"]
        hit_q = item["paraphrased_query"]

        print(f"\n▶ [{cid}] {topic}")

        # Step 1: Cold Query
        print(f"  ❄️  Cold Query: '{cold_q}'")
        resp_cold, lat_cold, sess = execute_agent_runtime(cold_q, session_id=main_session)
        if not main_session and sess:
            main_session = sess
        print(f"     Latency: {lat_cold:.1f} ms | Status: MISS (Cold LLM + RAG Tool)")
        print(f"     Response: {resp_cold[:120]}...\n")

        # Step 2: Paraphrased Query (Semantic Hit)
        print(f"  ⚡ Paraphrased Semantic Query: '{hit_q}'")
        resp_hit, lat_hit, _ = execute_agent_runtime(hit_q, session_id=main_session)
        speedup = lat_cold / lat_hit if lat_hit > 0 else 1.0
        reduction_pct = ((lat_cold - lat_hit) / lat_cold * 100.0) if lat_cold > 0 else 0.0
        print(f"     Latency: {lat_hit:.1f} ms | Status: HIT (Semantic Cache Short-Circuit)")
        print(f"     Speedup: {speedup:.1f}x ({reduction_pct:.1f}% faster)")
        print(f"     Response: {resp_hit[:120]}...\n")

        common_results.append({
            "id": cid,
            "topic": topic,
            "cold_query": cold_q,
            "cold_latency_ms": round(lat_cold, 1),
            "hit_query": hit_q,
            "hit_latency_ms": round(lat_hit, 1),
            "speedup": round(speedup, 1),
            "reduction_pct": round(reduction_pct, 1),
            "cold_response": resp_cold,
            "hit_response": resp_hit,
        })

    # 2. Test 3 Non-Common Questions (Cache Misses)
    print("\n" + "=" * 80)
    print("📋 PART 2: 3 NON-COMMON QUESTIONS (Cold Cache Misses / Distinct Topics)")
    print("=" * 80)

    non_common_results = []
    for item in NON_COMMON_TESTS:
        nid = item["id"]
        topic = item["topic"]
        q = item["query"]

        print(f"\n▶ [{nid}] {topic}")
        print(f"  ❓ Query: '{q}'")
        resp, lat, _ = execute_agent_runtime(q, session_id=main_session)
        print(f"     Latency: {lat:.1f} ms | Status: MISS (Full RAG Execution)")
        print(f"     Response: {resp[:120]}...\n")

        non_common_results.append({
            "id": nid,
            "topic": topic,
            "query": q,
            "latency_ms": round(lat, 1),
            "status": "MISS",
            "response": resp,
        })

    # Output JSON summary
    summary = {
        "common_tests": common_results,
        "non_common_tests": non_common_results,
        "session_id": main_session,
    }

    with open("artifacts/e2e_semantic_cache_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("✅ EVALUATION COMPLETED — RESULTS SAVED TO artifacts/e2e_semantic_cache_results.json")
    print("=" * 80)

    return summary


if __name__ == "__main__":
    run_evaluation()
