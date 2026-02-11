"""
Tests for the tools module.
These tests verify the tools work correctly with mock data.
Embedding calls are mocked to avoid requiring a running Ollama server.
A temporary ChromaDB directory is used so tests never pollute the real DB.
"""

import tempfile
import pytest
from unittest.mock import patch, MagicMock

from agent.tools import fetch_jsm_tickets, fetch_salesforce_info
import agent.memory as memory_module


@pytest.fixture(autouse=True)
def use_temp_chroma(tmp_path):
    """Use a temporary directory for ChromaDB so tests don't pollute the real DB."""
    memory_module.reset_all()
    with patch.object(memory_module, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma_test")):
        yield
    memory_module.reset_all()


class TestFetchJSMTickets:
    @patch("agent.memory.get_embedding_function")
    def test_fetch_known_customer(self, mock_embed_fn):
        mock_embeddings = MagicMock()
        mock_embeddings.embed_documents.side_effect = lambda docs: [[0.1] * 10 for _ in docs]
        mock_embed_fn.return_value = mock_embeddings

        result = fetch_jsm_tickets.invoke({"customer_name": "Acme Corp"})
        assert "Acme Corp" in result
        assert "JSM-1001" in result
        assert "ticket" in result.lower()

    def test_fetch_unknown_customer(self):
        result = fetch_jsm_tickets.invoke({"customer_name": "Unknown Co"})
        assert "No JSM tickets found" in result

    @patch("agent.memory.get_embedding_function")
    def test_fetch_delta_technologies(self, mock_embed_fn):
        mock_embeddings = MagicMock()
        mock_embeddings.embed_documents.side_effect = lambda docs: [[0.1] * 10 for _ in docs]
        mock_embed_fn.return_value = mock_embeddings

        memory_module.reset_all()  # ensure fresh client picks up patched dir
        result = fetch_jsm_tickets.invoke({"customer_name": "Delta Technologies"})
        assert "Delta Technologies" in result
        assert "JSM-1006" in result


class TestFetchSalesforceInfo:
    def test_fetch_known_customer(self):
        result = fetch_salesforce_info.invoke({"customer_name": "Acme Corp"})
        assert "Acme Corp" in result
        assert "5000" in result  # MRR
        assert "$0" in result     # Debt

    def test_fetch_unknown_customer(self):
        result = fetch_salesforce_info.invoke({"customer_name": "Unknown Co"})
        assert "No Salesforce record found" in result

    def test_fetch_customer_with_debt(self):
        result = fetch_salesforce_info.invoke({"customer_name": "Gamma Solutions"})
        assert "Gamma Solutions" in result
        assert "1500" in result  # Debt

    def test_fetch_low_mrr_customer(self):
        result = fetch_salesforce_info.invoke({"customer_name": "Beta Industries"})
        assert "Beta Industries" in result
        assert "800" in result  # MRR
