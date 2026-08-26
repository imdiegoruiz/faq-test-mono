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

"""Embedding service for semantic cache using Vertex AI text-embedding-005."""

import logging
from typing import List, Optional

from google.genai import Client, types

from app.config import get_settings

logger = logging.getLogger(__name__)


class VertexAIEmbeddingService:
    """Generates vector embeddings using Vertex AI text-embedding models."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
    ):
        settings = get_settings()
        self.model_name = model_name or settings.semantic_cache_embedding_model
        self.project_id = project_id or settings.project_id
        self.location = location or settings.location
        self._client: Optional[Client] = None

    def _get_client(self) -> Client:
        if self._client is None:
            self._client = Client(
                vertexai=True,
                project=self.project_id,
                location=self.location,
            )
        return self._client

    async def get_embedding_async(self, text: str) -> List[float]:
        """Asynchronously generate a 768-dimensional embedding vector."""
        client = self._get_client()
        response = await client.aio.models.embed_content(
            model=self.model_name,
            contents=[text],
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
            ),
        )
        if response.embeddings and len(response.embeddings) > 0:
            return list(response.embeddings[0].values)
        raise ValueError(f"No embeddings returned for input text: {text[:50]}...")

    def get_embedding(self, text: str) -> List[float]:
        """Synchronously generate a 768-dimensional embedding vector."""
        client = self._get_client()
        response = client.models.embed_content(
            model=self.model_name,
            contents=[text],
            config=types.EmbedContentConfig(
                task_type="SEMANTIC_SIMILARITY",
            ),
        )
        if response.embeddings and len(response.embeddings) > 0:
            return list(response.embeddings[0].values)
        raise ValueError(f"No embeddings returned for input text: {text[:50]}...")
