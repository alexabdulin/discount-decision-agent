"""
Tests for the decision parsing and formatting logic.
"""

import pytest
from agent.discount_agent import _parse_decision, _format_response


class TestParseDecision:
    """Tests for _parse_decision — LLM response parsing."""

    def test_parse_valid_json(self):
        raw = '{"decision": "discount", "discount_percentage": 10, "discount_duration_months": 3, "reasoning": "outage"}'
        result = _parse_decision(raw)
        assert result["decision"] == "discount"
        assert result["discount_percentage"] == 10
        assert result["discount_duration_months"] == 3

    def test_parse_json_with_code_block(self):
        raw = '```json\n{"decision": "decline", "discount_percentage": 0, "discount_duration_months": 0, "reasoning": "low MRR"}\n```'
        result = _parse_decision(raw)
        assert result["decision"] == "decline"
        assert result["discount_percentage"] == 0

    def test_parse_json_embedded_in_text(self):
        raw = 'Here is my decision:\n{"decision": "discount", "discount_percentage": 15, "discount_duration_months": 3, "reasoning": "test"}\nThat is all.'
        result = _parse_decision(raw)
        assert result["decision"] == "discount"
        assert result["discount_percentage"] == 15

    def test_parse_garbage_returns_decline(self):
        raw = "I cannot understand the request."
        result = _parse_decision(raw)
        assert result["decision"] == "decline"
        assert result["discount_percentage"] == 0

    def test_parse_missing_fields_get_defaults(self):
        raw = '{"decision": "discount"}'
        result = _parse_decision(raw)
        assert result["decision"] == "discount"
        assert result["discount_percentage"] == 0
        assert result["discount_duration_months"] == 0
        assert result["reasoning"] == ""

    def test_parse_empty_string(self):
        result = _parse_decision("")
        assert result["decision"] == "decline"


class TestFormatResponse:
    """Tests for _format_response — API response formatting."""

    def test_format_discount_response(self):
        decision = {
            "decision": "discount",
            "discount_percentage": 10,
            "discount_duration_months": 3,
            "reasoning": "outage",
            "customer_email_text": "Dear customer...",
        }
        result = _format_response(decision)
        assert result["decision"] == "discount"
        assert result["discount_size"] == "10% for 3 months"
        assert result["customer_email_text"] == "Dear customer..."

    def test_format_decline_response(self):
        decision = {
            "decision": "decline",
            "discount_percentage": 0,
            "discount_duration_months": 0,
            "reasoning": "low MRR",
        }
        result = _format_response(decision)
        assert result["decision"] == "decline"
        assert result["discount_size"] is None
        assert result["customer_email_text"] is None

    def test_format_discount_with_no_email_yet(self):
        decision = {
            "decision": "discount",
            "discount_percentage": 15,
            "discount_duration_months": 3,
        }
        result = _format_response(decision)
        assert result["decision"] == "discount"
        assert result["discount_size"] == "15% for 3 months"
        assert result["customer_email_text"] is None

    def test_format_response_has_required_keys(self):
        decision = {"decision": "decline"}
        result = _format_response(decision)
        assert "decision" in result
        assert "discount_size" in result
        assert "customer_email_text" in result
