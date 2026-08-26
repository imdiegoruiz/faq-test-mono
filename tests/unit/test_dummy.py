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
import pytest
from unittest.mock import MagicMock, patch
from app.config import Settings, get_settings
from app.tools import search_faq_documents


def test_settings_defaults() -> None:
    """Test Settings initialized with default / environment values."""
    with patch.dict(
        "os.environ",
        {
            "GOOGLE_CLOUD_PROJECT": "test-project",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
            "MODEL": "gemini-2.5-flash",
            "AGENT_NAME": "my-faq-agent",
            "RAG_CORPUS_ID": "projects/123/locations/us-central1/ragCorpora/456",
            "RAG_SIMILARITY_TOP_K": "7",
        },
        clear=True,
    ):
        cfg = get_settings()
        assert cfg.project_id == "test-project"
        assert cfg.location == "us-central1"
        assert cfg.model == "gemini-2.5-flash"
        assert cfg.agent_name == "my-faq-agent"
        assert cfg.sanitized_agent_name == "my_faq_agent"
        assert cfg.rag_corpus_id == "projects/123/locations/us-central1/ragCorpora/456"
        assert cfg.similarity_top_k == 7
        assert cfg.use_vertex_ai is True

        # Validation should succeed
        cfg.validate()


def test_settings_validation_failure() -> None:
    """Test Settings validation fails when RAG_CORPUS_ID is missing."""
    with patch.dict("os.environ", {}, clear=True):
        cfg = get_settings()
        with pytest.raises(ValueError, match="Missing required configuration: RAG_CORPUS_ID"):
            cfg.validate()


def test_search_faq_documents_success() -> None:
    """Test search_faq_documents successfully retrieves grounded contexts from RAG Engine."""
    mock_chunk = MagicMock()
    mock_chunk.retrieved_context.title = "Form 10-Q Report"
    mock_chunk.retrieved_context.uri = "gs://faq-test-mono/report.pdf"
    mock_chunk.retrieved_context.text = "Alphabet total revenues were $89,637 million."

    mock_candidate = MagicMock()
    mock_candidate.grounding_metadata.grounding_chunks = [mock_chunk]

    mock_response = MagicMock()
    mock_response.candidates = [mock_candidate]
    mock_response.text = "Total revenues were $89,637 million."

    with patch("app.tools._get_genai_client") as mock_client_factory:
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response
        mock_client_factory.return_value = mock_client

        result = search_faq_documents(query="What were total revenues?", top_k=3)

        assert result["status"] == "success"
        assert result["engine"] == "agent_platform_rag_engine"
        assert result["total_matches"] == 1
        assert result["results"][0]["title"] == "Form 10-Q Report"
        assert result["results"][0]["uri"] == "gs://faq-test-mono/report.pdf"
        assert "89,637 million" in result["results"][0]["text"]
        assert result["rag_summary"] == "Total revenues were $89,637 million."


def test_search_faq_documents_missing_env() -> None:
    """Test search_faq_documents handles missing RAG_CORPUS_ID gracefully."""
    with patch.dict("os.environ", {}, clear=True):
        result = search_faq_documents(query="Test query")

        assert result["status"] == "error"
        assert "Missing required configuration: RAG_CORPUS_ID" in result["message"]
        assert result["results"] == []

