"""
Tests for mock_apis module.
"""

import pytest
from agent.mock_apis import (
    get_salesforce_customer_info,
    get_jsm_tickets,
    get_all_customer_names,
)


class TestSalesforceAPI:
    """Tests for the Salesforce mock API."""

    def test_get_existing_customer(self):
        info = get_salesforce_customer_info("Acme Corp")
        assert info is not None
        assert info["customer_name"] == "Acme Corp"
        assert info["mrr_usd"] == 5000
        assert info["debt_usd"] == 0
        assert "contact_email" in info

    def test_get_customer_case_insensitive(self):
        info = get_salesforce_customer_info("acme corp")
        assert info is not None
        assert info["customer_name"] == "Acme Corp"

    def test_get_nonexistent_customer(self):
        info = get_salesforce_customer_info("Nonexistent Company")
        assert info is None

    def test_customer_with_debt(self):
        info = get_salesforce_customer_info("Gamma Solutions")
        assert info is not None
        assert info["debt_usd"] > 0

    def test_customer_low_mrr(self):
        info = get_salesforce_customer_info("Beta Industries")
        assert info is not None
        assert info["mrr_usd"] < 1000

    def test_customer_many_tickets(self):
        info = get_salesforce_customer_info("Delta Technologies")
        assert info is not None
        assert info["support_tickets_last_month"] > 3


class TestJSMAPI:
    """Tests for the JSM mock API."""

    def test_get_tickets_for_known_customer(self):
        tickets = get_jsm_tickets("Acme Corp")
        assert len(tickets) > 0
        assert all(t["customer_name"] == "Acme Corp" for t in tickets)

    def test_get_tickets_case_insensitive(self):
        tickets = get_jsm_tickets("acme corp")
        assert len(tickets) > 0

    def test_get_tickets_nonexistent_customer(self):
        tickets = get_jsm_tickets("Nonexistent Company")
        assert tickets == []

    def test_ticket_has_required_fields(self):
        tickets = get_jsm_tickets("Acme Corp")
        assert len(tickets) > 0
        required_fields = [
            "ticket_id", "summary", "description", "status",
            "priority", "outage_duration_minutes", "category",
        ]
        for ticket in tickets:
            for field in required_fields:
                assert field in ticket, f"Missing field: {field}"

    def test_acme_has_outage_over_1_hour(self):
        tickets = get_jsm_tickets("Acme Corp")
        has_long_outage = any(t["outage_duration_minutes"] > 60 for t in tickets)
        assert has_long_outage, "Acme Corp should have at least one outage >1 hour"

    def test_beta_has_short_outage_only(self):
        tickets = get_jsm_tickets("Beta Industries")
        for t in tickets:
            assert t["outage_duration_minutes"] <= 60, (
                "Beta Industries should only have short outages"
            )


class TestGetAllCustomerNames:
    def test_returns_list(self):
        names = get_all_customer_names()
        assert isinstance(names, list)
        assert len(names) > 0

    def test_contains_known_customers(self):
        names = get_all_customer_names()
        assert "Acme Corp" in names
        assert "Beta Industries" in names
        assert "Gamma Solutions" in names
