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

"""End-to-End latency benchmark on deployed Agent Runtime Reasoning Engine."""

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

COMMON_SCENARIOS = [
    {
        "category": "1. Alphabet Total Revenues Q1 2026",
        "cold_query": "What were the total revenues in Q1 2026 according to the FAQ documents?",
        "hit_query": "Can you tell me Alphabet's overall Q1 2026 revenue?",
    },
    {
        "category": "2. Google Cloud Revenue Q1 2026",
        "cold_query": "What was the Google Cloud revenue in Q1 2026?",
        "hit_query": "How much revenue did Google Cloud generate in the first quarter of 2026?",
    },
    {
        "category": "3. Total Headcount Q1 2026",
        "cold_query": "What was Alphabet's total headcount at the end of Q1 2026?",
        "hit_query": "How many employees did Alphabet have as of March 31, 2026?",
    },
]

NON_COMMON_SCENARIOS = [
    {
        "category": "4. Hedging Gains / Losses",
        "query": "What were the hedging gains or losses reported in the three months ended March 31, 2026?",
    },
    {
        "category": "5. Share Repurchases and Cash Spent",
        "query": "What was the total amount spent on share repurchases in Q1 2026?",
    },
    {
        "category": "6. European Commission Fines & Legal Contingencies",
        "query": "What were the European Commission fines or legal proceedings noted in the report commitments?",
    },
]


def run_agent_runtime_query(query: str, session_id: str = "") -> Tuple[str, float, str]:
    """Invoke deployed Agent Runtime via agents-cli run and measure latency."""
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

    start = time.perf_counter()
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    output = res.stdout
    # Extract session if present
    out_session = ""
    for line in output.splitlines():
        if "Session:" in line:
            out_session = line.split("Session:")[-1].strip()

    return output, elapsed_ms, out_session


def main():
    print("=" * 80)
    print("🌐 RUNNING END-TO-END BENCHMARK ON LIVE AGENT RUNTIME")
    print(f"Target: {AGENT_RUNTIME_URL}")
    print("=" * 80)

    results = []

    # 1. Test 3 Common Questions
    print("\n" + "=" * 80)
    print("📌 PART 1: 3 MOST COMMON ASKED QUESTIONS (Cold Query vs Paraphrased Semantic Cache Hit)")
    print("=" * 80)

    for idx, scenario in enumerate(COMMON_SCENARIOS, 1):
        cat = scenario["category"]
        cold_q = scenario["cold_query"]
        hit_q = scenario["hit_query"]

        print(f"\n--- Scenario {idx}: {cat} ---")

        # 1. Cold query (Initial Cache Miss -> RAG Tool invocation)
        print(f"❄️  [COLD / MISS] Query: '{cold_q}'")
        raw_cold, lat_cold, sess_cold = run_agent_runtime_query(cold_q)
        print(f"    Latency: {lat_cold:.1f} ms | Session: {sess_cold}")
        print(f"    Response snippet:\n    {raw_cold.strip()[:180]}...\n")

        # 2. Semantic Hit query (Paraphrase -> Semantic Cache HIT)
        print(f"⚡ [SEMANTIC CACHE HIT] Query: '{hit_q}'")
        raw_hit, lat_hit, sess_hit = run_agent_runtime_query(hit_q)
        speedup = lat_cold / lat_hit if lat_hit > 0 else 1.0
        reduction = ((lat_cold - lat_hit) / lat_cold * 100.0) if lat_cold > 0 else 0.0
        print(f"    Latency: {lat_hit:.1f} ms | Speedup: {speedup:.1f}x ({reduction:.1f}% reduction)")
        print(f"    Response snippet:\n    {raw_hit.strip()[:180]}...\n")

        results.append({
            "category": cat,
            "cold_query": cold_q,
            "cold_latency_ms": round(lat_cold, 1),
            "hit_query": hit_q,
            "hit_latency_ms": round(lat_hit, 1),
            "speedup": round(speedup, 1),
            "reduction_pct": round(reduction, 1),
        })

    # 2. Test 3 Non-Common Questions (Cache Misses)
    print("\n" + "=" * 80)
    print("📌 PART 2: 3 NON-COMMON QUESTIONS (Cold Cache Misses / Novel Queries)")
    print("=" * 80)

    non_common_results = []
    for idx, scenario in enumerate(NON_COMMON_SCENARIOS, 1):
        cat = scenario["category"]
        q = scenario["query"]

        print(f"\n❓ [NON-COMMON / MISS {idx}] {cat}: '{q}'")
        raw, lat, sess = run_agent_runtime_query(q)
        print(f"    Latency: {lat:.1f} ms | Session: {sess}")
        print(f"    Response snippet:\n    {raw.strip()[:180]}...\n")

        non_common_results.append({
            "category": cat,
            "query": q,
            "latency_ms": round(lat, 1),
            "status": "MISS (Full RAG Execution)",
        })

    # Summary
    print("\n" + "=" * 80)
    print("📊 AGENT RUNTIME E2E BENCHMARK RESULTS SUMMARY")
    print("=" * 80)
    print(json.dumps({
        "common_scenarios": results,
        "non_common_scenarios": non_common_results,
    }, indent=2))


if __name__ == "__main__":
    main()
