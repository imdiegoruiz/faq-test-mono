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

"""RAG retrieval tool for faq-test-mono agent.

Queries the Gemini Enterprise Agent Platform RAG Engine on Vertex AI.
"""

import logging
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types

from app.config import get_settings

logger = logging.getLogger(__name__)


def _get_genai_client() -> genai.Client:
    """Initialize Vertex AI GenAI client for RAG Engine retrieval."""
    cfg = get_settings()
    return genai.Client(
        vertexai=cfg.use_vertex_ai,
        project=cfg.project_id or None,
        location=cfg.location,
    )


def search_faq_documents(query: str, top_k: Optional[int] = None) -> dict:
    """Search for information across FAQ documents using Gemini Enterprise Agent Platform RAG Engine.

    Use this tool whenever the user asks questions about corporate reports, financial statements,
    results, revenues, costs, operating margins, segment data, headcount, cash flows, risk factors,
    or general FAQ topics in the knowledge base.

    Args:
        query: The search terms or question keywords to retrieve information for.
        top_k: Maximum number of relevant document excerpts to return (defaults to configured similarity_top_k).

    Returns:
        A dictionary containing the status, query, rag_corpus, total_matches, grounded summary,
        and a list of matched excerpts with source and text.
    """
    try:
        cfg = get_settings()
        cfg.validate()

        effective_top_k = top_k if top_k is not None else cfg.similarity_top_k
        client = _get_genai_client()

        rag_tool = types.Tool(
            retrieval=types.Retrieval(
                vertex_rag_store=types.VertexRagStore(
                    rag_resources=[
                        types.VertexRagStoreRagResource(
                            rag_corpus=cfg.rag_corpus_id
                        )
                    ],
                    similarity_top_k=effective_top_k,
                )
            )
        )

        response = client.models.generate_content(
            model=cfg.model,
            contents=f"Extract and return all relevant factual excerpts, statements, and figures from the RAG knowledge corpus to answer: {query}",
            config=types.GenerateContentConfig(
                tools=[rag_tool]
            ),
        )

        retrieved_contexts: List[Dict[str, Any]] = []
        if response.candidates and response.candidates[0].grounding_metadata:
            gm = response.candidates[0].grounding_metadata
            for idx, chunk in enumerate(gm.grounding_chunks or []):
                if chunk.retrieved_context:
                    retrieved_contexts.append({
                        "title": chunk.retrieved_context.title or "",
                        "uri": chunk.retrieved_context.uri or "",
                        "text": chunk.retrieved_context.text or "",
                        "chunk_index": idx + 1,
                    })

        return {
            "status": "success",
            "engine": "agent_platform_rag_engine",
            "rag_corpus": cfg.rag_corpus_id,
            "query": query,
            "rag_summary": response.text or "",
            "total_matches": len(retrieved_contexts),
            "results": retrieved_contexts,
        }
    except Exception as e:
        logger.error(f"Error querying Agent Platform RAG Engine: {e}")
        return {
            "status": "error",
            "message": f"Failed to retrieve contexts from RAG Engine: {str(e)}",
            "results": [],
        }
