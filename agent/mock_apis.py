"""
Mock APIs for Salesforce and JSM (Jira Service Management).
Reads data from JSON files and provides lookup functions.
"""

import json
import os
from typing import Optional

MOCK_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "mock_data")


def _load_json(filename: str) -> dict:
    filepath = os.path.join(MOCK_DATA_DIR, filename)
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def get_salesforce_customer_info(customer_name: str) -> Optional[dict]:
    """
    Retrieve customer information from Salesforce (mocked).
    Returns dict with: contact_email, contact_name, mrr_usd, debt_usd,
    support_tickets_last_month, contract_start_date, plan.
    Returns None if customer not found.
    """
    data = _load_json("salesforce_customers.json")
    for customer in data["customers"]:
        if customer["customer_name"].lower() == customer_name.lower():
            return customer
    return None


def get_jsm_tickets(customer_name: str) -> list[dict]:
    """
    Retrieve all JSM tickets for a given customer (mocked).
    Returns a list of ticket dicts with: ticket_id, summary, description,
    status, priority, created_date, resolved_date, outage_duration_minutes, category.
    """
    data = _load_json("jsm_tickets.json")
    return [
        t for t in data["tickets"]
        if t["customer_name"].lower() == customer_name.lower()
    ]


def get_all_customer_names() -> list[str]:
    """Return all known customer names from Salesforce mock data."""
    data = _load_json("salesforce_customers.json")
    return [c["customer_name"] for c in data["customers"]]
