"""
Integration-level tests for the discount agent.
These test the business logic expectations based on mock data,
mocking the LLM calls to verify correct tool orchestration and
decision flow.
"""

import json
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from agent.discount_agent import process_customer, _parse_decision, _format_response


@pytest.fixture(autouse=True)
def mock_memory():
    """Mock the memory layer so tests don't touch ChromaDB or Ollama."""
    with patch("agent.discount_agent.get_previous_decision", return_value=None) as mock_get, \
         patch("agent.discount_agent.store_decision") as mock_store:
        yield {"get_previous_decision": mock_get, "store_decision": mock_store}


class TestExpectedDecisions:
    """
    Test expected business outcomes based on mock data:

    - Acme Corp: MRR $5000, no debt, outage >1hr, 5 tickets last month
      → discount 15% for 3 months (10% outage + 5% tickets)

    - Beta Industries: MRR $800 → decline (MRR < $1000)

    - Gamma Solutions: MRR $3000, debt $1500 → decline (has debt)

    - Delta Technologies: MRR $12000, no debt, outage >1hr, 7 tickets
      → discount 15% for 3 months (10% outage + 5% tickets)

    - Epsilon Services: MRR $2500, no debt, outage 20min, 1 ticket
      → decline (no qualifying outage, not enough tickets)
    """

    @pytest.mark.asyncio
    async def test_acme_corp_gets_discount(self):
        """Acme Corp: high MRR, no debt, >1hr outage, >3 tickets → 15%."""
        mock_decision = {
            "decision": "discount",
            "discount_percentage": 15,
            "discount_duration_months": 3,
            "reasoning": "Outage >1hr and >3 tickets last month",
        }
        mock_email = "Dear John, we are offering you a 15% discount..."

        with patch("agent.discount_agent._run_decision_agent", new_callable=AsyncMock) as mock_agent, \
             patch("agent.discount_agent._generate_email", new_callable=AsyncMock) as mock_gen:
            mock_agent.return_value = mock_decision
            mock_gen.return_value = mock_email

            result = await process_customer("Acme Corp")

        assert result["decision"] == "discount"
        assert "15%" in result["discount_size"]
        assert result["customer_email_text"] is not None

    @pytest.mark.asyncio
    async def test_beta_industries_declined_low_mrr(self):
        """Beta Industries: MRR < $1000 → decline."""
        mock_decision = {
            "decision": "decline",
            "discount_percentage": 0,
            "discount_duration_months": 0,
            "reasoning": "MRR is below $1000 threshold",
        }
        mock_email = "Dear Jane, after review we cannot offer a discount..."

        with patch("agent.discount_agent._run_decision_agent", new_callable=AsyncMock) as mock_agent, \
             patch("agent.discount_agent._generate_email", new_callable=AsyncMock) as mock_gen:
            mock_agent.return_value = mock_decision
            mock_gen.return_value = mock_email

            result = await process_customer("Beta Industries")

        assert result["decision"] == "decline"
        assert result["discount_size"] is None

    @pytest.mark.asyncio
    async def test_gamma_solutions_declined_debt(self):
        """Gamma Solutions: has debt → decline."""
        mock_decision = {
            "decision": "decline",
            "discount_percentage": 0,
            "discount_duration_months": 0,
            "reasoning": "Customer has outstanding debt of $1500",
        }
        mock_email = "Dear Alex, we cannot offer a discount at this time..."

        with patch("agent.discount_agent._run_decision_agent", new_callable=AsyncMock) as mock_agent, \
             patch("agent.discount_agent._generate_email", new_callable=AsyncMock) as mock_gen:
            mock_agent.return_value = mock_decision
            mock_gen.return_value = mock_email

            result = await process_customer("Gamma Solutions")

        assert result["decision"] == "decline"

    @pytest.mark.asyncio
    async def test_delta_technologies_gets_discount(self):
        """Delta Technologies: high MRR, no debt, >1hr outage, 7 tickets → 15%."""
        mock_decision = {
            "decision": "discount",
            "discount_percentage": 15,
            "discount_duration_months": 3,
            "reasoning": "Outage >1hr and >3 support tickets last month",
        }
        mock_email = "Dear Sarah, we are offering a 15% discount..."

        with patch("agent.discount_agent._run_decision_agent", new_callable=AsyncMock) as mock_agent, \
             patch("agent.discount_agent._generate_email", new_callable=AsyncMock) as mock_gen:
            mock_agent.return_value = mock_decision
            mock_gen.return_value = mock_email

            result = await process_customer("Delta Technologies")

        assert result["decision"] == "discount"
        assert "15%" in result["discount_size"]

    @pytest.mark.asyncio
    async def test_epsilon_services_declined(self):
        """Epsilon Services: short outage, few tickets → decline."""
        mock_decision = {
            "decision": "decline",
            "discount_percentage": 0,
            "discount_duration_months": 0,
            "reasoning": "No qualifying outage (20 min < 60 min), only 1 support ticket",
        }
        mock_email = "Dear Mike, after review..."

        with patch("agent.discount_agent._run_decision_agent", new_callable=AsyncMock) as mock_agent, \
             patch("agent.discount_agent._generate_email", new_callable=AsyncMock) as mock_gen:
            mock_agent.return_value = mock_decision
            mock_gen.return_value = mock_email

            result = await process_customer("Epsilon Services")

        assert result["decision"] == "decline"


class TestPreviousDecisionMemory:
    """Test that previous decisions are reused."""

    @pytest.mark.asyncio
    async def test_reuses_previous_decision(self, mock_memory):
        """When a previous decision exists, agent should reuse it without calling LLM."""
        previous_decision = {
            "customer_name": "Acme Corp",
            "decision": "discount",
            "discount_percentage": 10,
            "discount_duration_months": 3,
            "reasoning": "outage",
            "customer_email_text": "Dear customer...",
        }

        # Override the mock to return a previous decision
        mock_memory["get_previous_decision"].return_value = previous_decision

        with patch("agent.discount_agent._run_decision_agent", new_callable=AsyncMock) as mock_agent:
            result = await process_customer("Acme Corp")
            # The agent should NOT have been called since we have a cached decision
            mock_agent.assert_not_called()

        assert result["decision"] == "discount"
        assert result["discount_size"] == "10% for 3 months"
        assert result["customer_email_text"] == "Dear customer..."


class TestResponseFormat:
    """Test that the API response format is correct."""

    def test_response_has_required_fields(self):
        decision = {
            "decision": "discount",
            "discount_percentage": 10,
            "discount_duration_months": 3,
            "customer_email_text": "Hello",
        }
        result = _format_response(decision)
        assert set(result.keys()) == {"decision", "discount_size", "customer_email_text"}

    def test_decline_response_format(self):
        decision = {
            "decision": "decline",
            "discount_percentage": 0,
            "discount_duration_months": 0,
        }
        result = _format_response(decision)
        assert result["decision"] == "decline"
        assert result["discount_size"] is None
        assert result["customer_email_text"] is None
