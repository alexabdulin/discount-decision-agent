"""
Vector DB / memory layer using ChromaDB with Ollama embeddings.
Handles:
- Storing JSM ticket data as embeddings for retrieval
- Storing and retrieving previous decisions for customers
"""

import json
import os
import chromadb
from langchain_ollama import OllamaEmbeddings

CHROMA_PERSIST_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "chroma_db"
)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = "mxbai-embed-large:latest"

_client: chromadb.ClientAPI | None = None
_embeddings: OllamaEmbeddings | None = None


def get_chroma_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    return _client


def get_embedding_function() -> OllamaEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
        )
    return _embeddings


def _get_tickets_collection() -> chromadb.Collection:
    client = get_chroma_client()
    return client.get_or_create_collection(
        name="jsm_tickets",
        metadata={"hnsw:space": "cosine"},
    )


def _get_decisions_collection() -> chromadb.Collection:
    client = get_chroma_client()
    return client.get_or_create_collection(
        name="decisions",
        metadata={"hnsw:space": "cosine"},
    )


def store_tickets_in_vectordb(customer_name: str, tickets: list[dict]) -> None:
    """Embed and store JSM tickets in ChromaDB for later retrieval."""
    if not tickets:
        return

    collection = _get_tickets_collection()
    embeddings_fn = get_embedding_function()

    documents = []
    metadatas = []
    ids = []

    for ticket in tickets:
        doc_text = (
            f"Customer: {customer_name}\n"
            f"Ticket ID: {ticket['ticket_id']}\n"
            f"Summary: {ticket['summary']}\n"
            f"Description: {ticket['description']}\n"
            f"Priority: {ticket['priority']}\n"
            f"Category: {ticket['category']}\n"
            f"Outage Duration (minutes): {ticket['outage_duration_minutes']}\n"
            f"Status: {ticket['status']}\n"
            f"Created: {ticket['created_date']}\n"
            f"Resolved: {ticket.get('resolved_date', 'N/A')}"
        )
        documents.append(doc_text)
        metadatas.append({
            "customer_name": customer_name,
            "ticket_id": ticket["ticket_id"],
            "outage_duration_minutes": ticket["outage_duration_minutes"],
            "category": ticket["category"],
        })
        ids.append(f"ticket_{ticket['ticket_id']}")

    # Compute embeddings via Ollama
    raw_embeddings = embeddings_fn.embed_documents(documents)

    # Upsert into ChromaDB
    collection.upsert(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=raw_embeddings,
    )


def query_tickets_for_customer(customer_name: str, query: str, n_results: int = 10) -> list[dict]:
    """
    Query the vector DB for ticket information about a customer.
    Returns matching documents with metadata.
    """
    collection = _get_tickets_collection()
    embeddings_fn = get_embedding_function()

    query_embedding = embeddings_fn.embed_query(query)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where={"customer_name": customer_name},
    )

    output = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i] if results["metadatas"] else {}
            output.append({"document": doc, "metadata": meta})
    return output


def store_decision(customer_name: str, decision: dict) -> None:
    """
    Store a discount decision in the vector DB for future lookups.
    The decision dict should contain: decision, discount_percentage,
    discount_duration_months, reasoning, customer_email_text.
    """
    collection = _get_decisions_collection()
    embeddings_fn = get_embedding_function()

    decision_text = (
        f"Decision for customer: {customer_name}\n"
        f"Decision: {decision.get('decision', 'unknown')}\n"
        f"Discount: {decision.get('discount_percentage', 0)}%\n"
        f"Duration: {decision.get('discount_duration_months', 0)} months\n"
        f"Reasoning: {decision.get('reasoning', '')}\n"
    )

    embedding = embeddings_fn.embed_query(decision_text)

    metadata = {
        "customer_name": customer_name,
        "decision": decision.get("decision", "unknown"),
        "discount_percentage": decision.get("discount_percentage", 0),
        "discount_duration_months": decision.get("discount_duration_months", 0),
    }

    # Store the full decision as JSON in the document
    full_doc = json.dumps({
        "customer_name": customer_name,
        **decision,
    })

    collection.upsert(
        ids=[f"decision_{customer_name.lower().replace(' ', '_')}"],
        documents=[full_doc],
        metadatas=[metadata],
        embeddings=[embedding],
    )


def get_previous_decision(customer_name: str) -> dict | None:
    """
    Check if there's a previous decision stored for this customer.
    Returns the decision dict if found, else None.
    """
    collection = _get_decisions_collection()

    try:
        results = collection.get(
            ids=[f"decision_{customer_name.lower().replace(' ', '_')}"],
        )
    except Exception:
        return None

    if results and results["documents"] and results["documents"][0]:
        try:
            return json.loads(results["documents"][0])
        except (json.JSONDecodeError, IndexError):
            return None
    return None


def clear_customer_data(customer_name: str) -> None:
    """Remove all stored data for a customer (useful for testing)."""
    # Clear decisions
    decisions_col = _get_decisions_collection()
    decision_id = f"decision_{customer_name.lower().replace(' ', '_')}"
    try:
        decisions_col.delete(ids=[decision_id])
    except Exception:
        pass

    # Clear tickets
    tickets_col = _get_tickets_collection()
    try:
        results = tickets_col.get(where={"customer_name": customer_name})
        if results and results["ids"]:
            tickets_col.delete(ids=results["ids"])
    except Exception:
        pass


def reset_all() -> None:
    """Reset the global client and embeddings (useful for testing)."""
    global _client, _embeddings
    _client = None
    _embeddings = None
