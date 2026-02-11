"""
Main agent logic.

Orchestrates the discount decision workflow:
0. Check vector DB for a previous decision → skip to email if found.
1. Fetch JSM tickets and store embeddings.
2. Fetch Salesforce customer info.
3. Invoke the LLM with tools to evaluate data and decide.
4-6. Store decision, generate email, persist in vector DB.
"""

import json
import logging
import os
from typing import Any

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

from agent.memory import get_previous_decision, store_decision
from agent.tools import ALL_TOOLS

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-oss:20b")


def _build_llm() -> ChatOllama:
    return ChatOllama(
        model=LLM_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0.1,
    )


DECISION_SYSTEM_PROMPT = """\
You are a sales operations AI agent. Your job is to evaluate whether a customer \
qualifies for a service-outage discount and determine the discount size.

You have access to tools that can:
- fetch_jsm_tickets: Retrieve Jira Service Management tickets for a customer
- fetch_salesforce_info: Retrieve Salesforce data (MRR, debt, tickets) for a customer
- search_customer_tickets: Search the vector DB for specific ticket details

DECISION RULES (apply strictly):
1. If the customer's MRR is less than $1,000 USD → DECLINE (no discount).
2. If the customer has any outstanding debt (debt > $0) → DECLINE (no discount).
3. If the customer experienced an outage lasting MORE THAN 1 hour (>60 minutes) → \
   offer a 10% discount for 3 months.
4. If the customer opened MORE THAN 3 support tickets last month → add an ADDITIONAL \
   5% discount (so it could be 15% total with rule 3, or just 5% on its own if no \
   qualifying outage).

If none of the discount conditions (rules 3-4) are met, DECLINE.

WORKFLOW:
1. First, call fetch_jsm_tickets with the customer name.
2. Then, call fetch_salesforce_info with the customer name.
3. Optionally, call search_customer_tickets to search for outage details in the vector DB.
4. Analyze ALL the data and apply the rules above.
5. Return your decision as a JSON object with EXACTLY these fields:
   - "decision": "discount" or "decline"
   - "discount_percentage": number (0 if declined)
   - "discount_duration_months": number (0 if declined)
   - "reasoning": string explaining why

Return ONLY the JSON object, no other text. Do not wrap it in markdown code blocks.
"""

EMAIL_SYSTEM_PROMPT = """\
You are a professional customer success manager. Write a polite, empathetic email \
to the customer based on the discount decision provided.

If the decision is "discount":
- Thank the customer for their patience during the service disruption.
- Clearly state the discount percentage and duration.
- Express commitment to service reliability.

If the decision is "decline":
- Acknowledge the customer's experience.
- Politely explain that after review the request cannot be approved at this time.
- Offer to discuss further if they have questions.

Keep the email professional, concise, and under 200 words.
Sign as "Customer Success Team".
Return ONLY the email text, nothing else.
"""


async def process_customer(customer_name: str) -> dict[str, Any]:
    """
    Main entry point: process a discount decision for a customer.

    Returns dict with:
      - decision: "discount" or "decline"
      - discount_size: str like "10% for 3 months" or None
      - customer_email_text: str or None
    """
    logger.info("Processing customer: %s", customer_name)

    # ── Step 0: Check for previous decision ──
    previous = get_previous_decision(customer_name)
    if previous:
        logger.info("Found previous decision for %s, reusing.", customer_name)
        return _format_response(previous)

    # ── Steps 1-3: Run agent with tools to gather data and decide ──
    decision_data = await _run_decision_agent(customer_name)
    logger.info("Decision for %s: %s", customer_name, decision_data)

    # ── Step 4: Store decision in memory ──
    store_decision(customer_name, decision_data)

    # ── Step 5: Generate email ──
    if decision_data.get("decision") == "discount":
        email_text = await _generate_email(customer_name, decision_data)
        decision_data["customer_email_text"] = email_text
        # Update stored decision with email
        store_decision(customer_name, decision_data)
    else:
        email_text = await _generate_email(customer_name, decision_data)
        decision_data["customer_email_text"] = email_text
        store_decision(customer_name, decision_data)

    # ── Step 6: Already stored above ──
    return _format_response(decision_data)


async def _run_decision_agent(customer_name: str) -> dict:
    """
    Use the LLM with tool-calling to fetch data and produce a decision.
    Implements an agentic loop: the model calls tools, we execute them,
    feed results back, until the model returns a final answer.
    """
    llm = _build_llm()
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    messages = [
        SystemMessage(content=DECISION_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Evaluate customer '{customer_name}' for a service-outage discount. "
                f"Use the available tools to gather data, then apply the decision rules "
                f"and return your final decision as JSON."
            )
        ),
    ]

    # Agentic tool-calling loop (max 10 iterations to prevent infinite loops)
    tools_by_name = {t.name: t for t in ALL_TOOLS}

    for _ in range(10):
        response = await llm_with_tools.ainvoke(messages)
        messages.append(response)

        # If no tool calls, we have the final answer
        if not response.tool_calls:
            break

        # Execute each tool call and append results
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            logger.info("Calling tool: %s(%s)", tool_name, tool_args)

            tool_fn = tools_by_name.get(tool_name)
            if tool_fn is None:
                from langchain_core.messages import ToolMessage
                messages.append(
                    ToolMessage(
                        content=f"Error: Unknown tool '{tool_name}'",
                        tool_call_id=tool_call["id"],
                    )
                )
                continue

            result = await tool_fn.ainvoke(tool_args)
            from langchain_core.messages import ToolMessage
            messages.append(
                ToolMessage(content=str(result), tool_call_id=tool_call["id"])
            )

    # Parse the final response
    return _parse_decision(response.content)


def _parse_decision(content: str) -> dict:
    """Parse the LLM's JSON decision response."""
    # Try to extract JSON from the response
    text = content.strip()

    # Remove markdown code block wrapper if present
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines (``` markers)
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines).strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON within the text
        import re
        match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                logger.warning("Could not parse decision JSON from LLM: %s", text)
                data = {
                    "decision": "decline",
                    "discount_percentage": 0,
                    "discount_duration_months": 0,
                    "reasoning": f"Failed to parse LLM response: {text[:200]}",
                }
        else:
            logger.warning("No JSON found in LLM response: %s", text)
            data = {
                "decision": "decline",
                "discount_percentage": 0,
                "discount_duration_months": 0,
                "reasoning": f"No structured response from LLM: {text[:200]}",
            }

    # Ensure required fields exist
    data.setdefault("decision", "decline")
    data.setdefault("discount_percentage", 0)
    data.setdefault("discount_duration_months", 0)
    data.setdefault("reasoning", "")
    return data


async def _generate_email(customer_name: str, decision_data: dict) -> str:
    """Use the LLM to generate a customer email based on the decision."""
    llm = _build_llm()

    from agent.mock_apis import get_salesforce_customer_info
    sf_info = get_salesforce_customer_info(customer_name)
    contact_name = sf_info["contact_name"] if sf_info else customer_name

    decision_summary = (
        f"Customer: {customer_name}\n"
        f"Contact Name: {contact_name}\n"
        f"Decision: {decision_data['decision']}\n"
        f"Discount: {decision_data.get('discount_percentage', 0)}% "
        f"for {decision_data.get('discount_duration_months', 0)} months\n"
        f"Reasoning: {decision_data.get('reasoning', 'N/A')}"
    )

    messages = [
        SystemMessage(content=EMAIL_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Write an email based on this decision:\n\n{decision_summary}"
            )
        ),
    ]

    response = await llm.ainvoke(messages)
    return response.content.strip()


def _format_response(decision_data: dict) -> dict[str, Any]:
    """Format the final API response."""
    decision = decision_data.get("decision", "decline")
    discount_pct = decision_data.get("discount_percentage", 0)
    duration = decision_data.get("discount_duration_months", 0)

    result = {
        "decision": decision,
        "discount_size": None,
        "customer_email_text": None,
    }

    if decision == "discount" and discount_pct > 0:
        result["discount_size"] = f"{discount_pct}% for {duration} months"

    email = decision_data.get("customer_email_text")
    if email:
        result["customer_email_text"] = email

    return result
