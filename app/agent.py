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

"""Agent definition for faq-test-mono."""

from google.adk.agents import Agent
from google.adk.apps import App
from google.adk.models import Gemini
from google.genai import types

from app.config import settings
from app.semantic_cache_plugin import SemanticCachePlugin
from app.tools import search_faq_documents

INSTRUCTION = """You are the official FAQ Assistant (faq-test-mono) specialized in answering questions using the knowledge base indexed in the Gemini Enterprise Agent Platform RAG Engine.

Guidelines:
1. Always use the `search_faq_documents` tool to retrieve accurate, grounded factual context from the RAG knowledge corpus before answering any factual or financial query.
2. Ground your answers strictly in the retrieved context.
3. Cite the document source title or URI whenever providing figures, definitions, or statements from the knowledge corpus.
4. If the retrieved context does not contain the answer, politely state that the specific information is not available in the FAQ repository.
5. Provide clear, professional, well-formatted answers with bullet points or tables when summarizing financial figures.
"""

semantic_cache_plugin = SemanticCachePlugin()

root_agent = Agent(
    name=settings.sanitized_agent_name,
    model=Gemini(
        model=settings.model,
        retry_options=types.HttpRetryOptions(attempts=3),
    ),
    instruction=INSTRUCTION,
    description="FAQ assistant using Gemini Enterprise Agent Platform RAG Engine.",
    tools=[search_faq_documents],
)

app = App(
    root_agent=root_agent,
    name="app",
    plugins=[semantic_cache_plugin],
)
