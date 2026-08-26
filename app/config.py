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

"""Centralized configuration module for faq-test-mono agent.

Loads environment variables from .env and system environment, validating
required parameters and providing strongly typed settings.
"""

from dataclasses import dataclass, field
import os
from dotenv import load_dotenv

# Load variables from .env if present
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Application and Agent configuration settings."""

    project_id: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    )
    location: str = field(
        default_factory=lambda: os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
    )
    model: str = field(
        default_factory=lambda: os.environ.get("MODEL", "gemini-2.5-flash")
    )
    agent_name: str = field(
        default_factory=lambda: os.environ.get("AGENT_NAME", "faq_test_mono")
    )
    rag_corpus_id: str = field(
        default_factory=lambda: os.environ.get("RAG_CORPUS_ID", "")
    )
    similarity_top_k: int = field(
        default_factory=lambda: int(os.environ.get("RAG_SIMILARITY_TOP_K", "5"))
    )
    gemini_enterprise_app_id: str = field(
        default_factory=lambda: os.environ.get("GEMINI_ENTERPRISE_APP_ID", "")
    )
    agent_runtime_id: str = field(
        default_factory=lambda: os.environ.get("AGENT_RUNTIME_ID", "")
    )
    use_vertex_ai: bool = field(
        default_factory=lambda: os.environ.get(
            "GOOGLE_GENAI_USE_VERTEXAI", "true"
        ).lower()
        in ("true", "1")
    )
    enable_telemetry: bool = field(
        default_factory=lambda: os.environ.get(
            "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "true"
        ).lower()
        in ("true", "1")
    )
    otel_service_name: str = field(
        default_factory=lambda: os.environ.get(
            "OTEL_SERVICE_NAME", "faq-test-mono"
        )
    )
    otel_capture_message_content: str = field(
        default_factory=lambda: os.environ.get(
            "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT", "SPAN_AND_EVENT"
        )
    )
    capture_message_content_in_spans: bool = field(
        default_factory=lambda: os.environ.get(
            "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "true"
        ).lower()
        in ("true", "1")
    )
    semantic_cache_enabled: bool = field(
        default_factory=lambda: os.environ.get(
            "SEMANTIC_CACHE_ENABLED", "true"
        ).lower()
        in ("true", "1")
    )
    semantic_cache_similarity_threshold: float = field(
        default_factory=lambda: float(
            os.environ.get("SEMANTIC_CACHE_SIMILARITY_THRESHOLD", "0.85")
        )
    )
    semantic_cache_max_size: int = field(
        default_factory=lambda: int(
            os.environ.get("SEMANTIC_CACHE_MAX_SIZE", "500")
        )
    )
    semantic_cache_ttl_seconds: int = field(
        default_factory=lambda: int(
            os.environ.get("SEMANTIC_CACHE_TTL_SECONDS", "86400")
        )
    )
    semantic_cache_embedding_model: str = field(
        default_factory=lambda: os.environ.get(
            "SEMANTIC_CACHE_EMBEDDING_MODEL", "text-embedding-005"
        )
    )
    firestore_cache_collection: str = field(
        default_factory=lambda: os.environ.get(
            "FIRESTORE_CACHE_COLLECTION", "faq_semantic_cache"
        )
    )
    firestore_project_id: str = field(
        default_factory=lambda: os.environ.get(
            "FIRESTORE_PROJECT_ID",
            os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
        )
    )

    @property
    def sanitized_agent_name(self) -> str:
        """Return agent name sanitized as a valid Python identifier."""
        return self.agent_name.replace("-", "_")

    def validate(self) -> None:
        """Validates critical settings at startup."""
        if not self.rag_corpus_id:
            raise ValueError(
                "Missing required configuration: RAG_CORPUS_ID is not set in environment or .env file."
            )


def get_settings() -> Settings:
    """Factory to obtain a fresh Settings instance."""
    return Settings()


# Default singleton instance
settings = get_settings()
