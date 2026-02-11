"""
LangChain tools that the agent can use to retrieve data from
the vector DB and mock APIs.
"""

import logging

from langchain_core.tools import tool

from agent.mock_apis import get_salesforce_customer_info, get_jsm_tickets
from agent.memory import (
    store_tickets_in_vectordb,
    query_tickets_for_customer,
)

@tool
def fetch_jsm_tickets(customer_name: str) -> str:
    """
    Fetch JSM (Jira Service Management) tickets for a customer and store
    them in the vector database. Returns a summary of the tickets found.
    Use this tool to retrieve incident/outage information for a customer.
    """
    tickets = get_jsm_tickets(customer_name)
    if not tickets:
        return f"No JSM tickets found for customer '{customer_name}'."

    # Store in vector DB for later retrieval
    store_tickets_in_vectordb(customer_name, tickets)

    # Build summary
    lines = [f"Found {len(tickets)} JSM ticket(s) for '{customer_name}':\n"]
    for t in tickets:
        lines.append(
            f"- [{t['ticket_id']}] {t['summary']} "
            f"(Priority: {t['priority']}, Category: {t['category']}, "
            f"Outage Duration: {t['outage_duration_minutes']} min, "
            f"Status: {t['status']})"
        )
    return "\n".join(lines)


@tool
def fetch_salesforce_info(customer_name: str) -> str:
    """
    Fetch customer information from Salesforce.
    Returns MRR, debt, support ticket count, plan, and contact details.
    Use this tool to get business and financial data about a customer.
    """
    info = get_salesforce_customer_info(customer_name)
    if info is None:
        return f"No Salesforce record found for customer '{customer_name}'."

    return (
        f"Salesforce info for '{customer_name}':\n"
        f"- Contact: {info['contact_name']} ({info['contact_email']})\n"
        f"- Plan: {info['plan']}\n"
        f"- MRR (Monthly Recurring Revenue): ${info['mrr_usd']} USD\n"
        f"- Outstanding Debt: ${info['debt_usd']} USD\n"
        f"- Support Tickets Last Month: {info['support_tickets_last_month']}\n"
        f"- Contract Start Date: {info['contract_start_date']}"
    )


@tool
def search_customer_tickets(customer_name: str, query: str) -> str:
    """
    Search the vector database for ticket information about a customer.
    Use this to find specific outage or incident details.
    The query should describe what you're looking for, e.g.
    'service outage duration' or 'critical incidents'.
    """
    results = query_tickets_for_customer(customer_name, query)
    if not results:
        return (
            f"No matching ticket data found in the vector DB for '{customer_name}'. "
            "Make sure tickets have been fetched first using fetch_jsm_tickets."
        )

    lines = [f"Found {len(results)} matching result(s) for '{customer_name}':\n"]
    for r in results:
        lines.append(f"--- Ticket Data ---\n{r['document']}\n")
    return "\n".join(lines)


ALL_TOOLS = [fetch_jsm_tickets, fetch_salesforce_info, search_customer_tickets]
