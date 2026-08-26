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

"""End-to-End Verification of Two-Tier Semantic Cache (L1 Memory + L2 Firestore Vector Search)
on Gemini Enterprise / Agent Runtime.
"""

import json
import os
import time
from typing import Optional

import google.auth
import google.auth.transport.requests
import requests
from dotenv import load_dotenv

load_dotenv()

# Target Configuration
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT", "your-gcp-project-id")
LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
REASONING_ENGINE_ID = os.getenv("AGENT_RUNTIME_ID", "")

if REASONING_ENGINE_ID.startswith("projects/"):
    SERVICE_URL = f"https://{LOCATION}-aiplatform.googleapis.com/v1/{REASONING_ENGINE_ID}"
else:
    SERVICE_URL = REASONING_ENGINE_ID or f"https://{LOCATION}-aiplatform.googleapis.com/v1/projects/{PROJECT_ID}/locations/{LOCATION}/reasoningEngines/YOUR_REASONING_ENGINE_ID"


class GeminiEnterpriseAgent:
    """Client for invoking the deployed Agent Runtime Reasoning Engine."""

    def __init__(self, service_url: str = SERVICE_URL, user_id: str = "test-user"):
        self.service_url = service_url
        self.user_id = user_id
        self.creds, _ = google.auth.default()
        self.auth_req = google.auth.transport.requests.Request()
        self._session_id: Optional[str] = None

    def _get_headers(self) -> dict:
        if not self.creds.valid:
            self.creds.refresh(self.auth_req)
        return {
            "Authorization": f"Bearer {self.creds.token}",
            "Content-Type": "application/json",
        }

    def _get_or_create_session(self) -> str:
        """Create or reuse an agent session on Agent Runtime."""
        if self._session_id:
            return self._session_id

        headers = self._get_headers()
        resp = requests.post(
            f"{self.service_url}:query",
            headers=headers,
            json={
                "class_method": "async_create_session",
                "input": {"user_id": self.user_id},
            },
            timeout=30,
        )
        resp.raise_for_status()
        self._session_id = resp.json().get("output", {}).get("id")
        return self._session_id

    def invoke(self, query: str) -> str:
        """Invoke the deployed agent and return the full text response."""
        session_id = self._get_or_create_session()
        headers = self._get_headers()

        payload = {
            "class_method": "async_stream_query",
            "input": {
                "user_id": self.user_id,
                "session_id": session_id,
                "message": query,
            },
        }

        resp = requests.post(
            f"{self.service_url}:streamQuery",
            headers=headers,
            json=payload,
            stream=True,
            timeout=120,
        )
        resp.raise_for_status()

        response_parts = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                event = json.loads(line)
                content = event.get("content") or {}
                for part in content.get("parts", []):
                    if isinstance(part, dict) and "text" in part and part["text"]:
                        response_parts.append(part["text"])
            except json.JSONDecodeError:
                continue

        return "".join(response_parts).strip()


def main():
    agent = GeminiEnterpriseAgent()

    print("=" * 80)
    print("🤖 GEMINI ENTERPRISE / AGENT RUNTIME TWO-TIER SEMANTIC CACHE VERIFICATION")
    print(f"Target: {SERVICE_URL}")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # PART 1: 3 MOST COMMON ASKED QUESTIONS
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("📌 PART 1: 3 MOST COMMON QUESTIONS (Cold Miss -> Exact Hit -> Semantic Hit)")
    print("=" * 80)

    common_questions = [
        {
            "num": 1,
            "topic": "Total Revenues Q1 2026",
            "cold_q": "What were the total revenues in Q1 2026 according to the FAQ documents?",
            "similar_q": "Can you tell me Alphabet's overall Q1 2026 revenue?",
        },
        {
            "num": 2,
            "topic": "Google Cloud Revenue Q1 2026",
            "cold_q": "What was the Google Cloud revenue in Q1 2026?",
            "similar_q": "How much revenue did Google Cloud generate in the first quarter of 2026?",
        },
        {
            "num": 3,
            "topic": "Total Headcount Q1 2026",
            "cold_q": "What was Alphabet's total headcount at the end of Q1 2026?",
            "similar_q": "How many employees did Alphabet have as of March 31, 2026?",
        },
    ]

    for item in common_questions:
        n = item["num"]
        topic = item["topic"]
        cold_q = item["cold_q"]
        similar_q = item["similar_q"]

        print(f"\n🔹 [Common Question {n}: {topic}]")

        # 1. First call - Cold query (Cache Miss -> LLM + RAG, writes to L1 & L2 Firestore)
        start = time.time()
        response1 = agent.invoke(cold_q)
        elapsed1 = time.time() - start
        print(f"1. First call (Cold Miss)    ({elapsed1:.2f}s): {response1[:95]}...")

        # 2. Second call - Exact same query (Exact Cache Hit)
        start = time.time()
        response2 = agent.invoke(cold_q)
        elapsed2 = time.time() - start
        speedup_exact = (elapsed1 / elapsed2) if elapsed2 > 0 else 1.0
        print(f"2. Same query (Exact Hit)    ({elapsed2:.2f}s): {response2[:95]}...")
        print(f"   ↳ Speedup: {speedup_exact:.1f}x faster")

        # 3. Third call - Paraphrased wording (Semantic Cache Hit)
        start = time.time()
        response3 = agent.invoke(similar_q)
        elapsed3 = time.time() - start
        speedup_semantic = (elapsed1 / elapsed3) if elapsed3 > 0 else 1.0
        print(f"3. Similar query (Semantic)  ({elapsed3:.2f}s): {response3[:95]}...")
        print(f"   ↳ Speedup: {speedup_semantic:.1f}x faster with semantic cache")

    # -------------------------------------------------------------------------
    # PART 2: 3 NON-COMMON QUESTIONS (Cold Cache Misses / Novel Queries)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("📌 PART 2: 3 NON-COMMON QUESTIONS (Expected: Cache Miss -> Full RAG Execution)")
    print("=" * 80)

    non_common_questions = [
        {
            "num": 1,
            "topic": "Hedging Gains / Losses",
            "query": "What were the hedging gains or losses reported in the three months ended March 31, 2026?",
        },
        {
            "num": 2,
            "topic": "Share Repurchases & Cash Spent",
            "query": "What was the total amount spent on share repurchases in Q1 2026?",
        },
        {
            "num": 3,
            "topic": "European Commission Fines & Legal Contingencies",
            "query": "What were the European Commission fines or legal proceedings noted in the report commitments?",
        },
    ]

    for item in non_common_questions:
        n = item["num"]
        topic = item["topic"]
        q = item["query"]

        print(f"\n🔸 [Non-Common Question {n}: {topic}]")
        start = time.time()
        response = agent.invoke(q)
        elapsed = time.time() - start
        print(f"Query: '{q}'")
        print(f"Result (Cold Miss) ({elapsed:.2f}s): {response[:95]}...")

    print("\n" + "=" * 80)
    print("✅ TWO-TIER SEMANTIC CACHE VERIFICATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
