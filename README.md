# Discount Decision Agent

An AI agent that evaluates whether a customer qualifies for a service-outage discount, determines the discount size, and generates an email to the customer. Built with LangChain, Ollama, and ChromaDB.

## Prerequisites

| Dependency | Purpose |
|---|---|
| Python 3.12+ | Runtime |
| [Ollama](https://ollama.com) | Local LLM and embedding inference |
| `gpt-oss:20b` model | Decision-making and email generation |
| `mxbai-embed-large` model | Ticket/decision embedding for vector search |

Pull the required Ollama models before running:

```bash
ollama pull gpt-oss:20b
ollama pull mxbai-embed-large
```

## Quick Start

```bash
python -m venv venv
.\venv\Scripts\activate        # Windows
pip install -r requirements.txt
python main.py                 # Starts server on port 6789
```

Test with:

```powershell
# PowerShell
Invoke-RestMethod -Uri http://127.0.0.1:6789/evaluate `
     -Method Post -ContentType "application/json" `
     -Body '{"customer_name": "Acme Corp"}' | ConvertTo-Json -Depth 5
```

```bash
# Linux/macOS
curl -X POST http://127.0.0.1:6789/evaluate \
     -H "Content-Type: application/json" \
     -d '{"customer_name": "Acme Corp"}' | jq
```

## Project Structure

```
├── main.py                          # Entry point — starts HTTP server
├── requirements.txt
├── pytest.ini
├── agent/
│   ├── server.py                    # aiohttp HTTP server (port 6789)
│   ├── discount_agent.py            # Core agent orchestration logic
│   ├── tools.py                     # LangChain tools the LLM can call
│   ├── memory.py                    # ChromaDB vector store + embeddings
│   └── mock_apis.py                 # Mock Salesforce & JSM data access
├── mock_data/
│   ├── salesforce_customers.json    # Customer profiles (MRR, debt, etc.)
│   └── jsm_tickets.json             # Support tickets with outage data
├── chroma_db/                       # ChromaDB persistent storage (auto-created)
└── tests/
    ├── test_mock_apis.py            # Mock API layer tests
    ├── test_tools.py                # LangChain tools tests
    ├── test_decision_logic.py       # Decision parsing & formatting tests
    ├── test_server.py               # HTTP endpoint tests
    └── test_agent_integration.py    # End-to-end workflow tests
```

## API

### `POST /evaluate`

**Request:**
```json
{ "customer_name": "Acme Corp" }
```

**Response (discount):**
```json
{
  "decision": "discount",
  "discount_size": "15% for 3 months",
  "customer_email_text": "Subject: Your 15% Service Credit..."
}
```

**Response (decline):**
```json
{
  "decision": "decline",
  "discount_size": null,
  "customer_email_text": null
}
```

### `GET /health`

Returns `{"status": "ok"}`.

---

## Internal Architecture

### Agent Workflow (step by step)

The core logic lives in `discount_agent.py → process_customer()`. Every request follows these steps:

```
Request ─► Step 0: Check memory ──[found]──► Step 5: Return cached
               │                                       │
           [not found]                                  │
               ▼                                        │
          Step 1-3: LLM agent loop                      │
          (tool calls + decision)                       │
               │                                        │
               ▼                                        │
          Step 4: Store decision                        │
               │                                        │
               ▼                                        │
          Step 5: Generate email via LLM                │
               │                                        │
               ▼                                        │
          Step 6: Persist to vector DB ◄────────────────┘
               │
               ▼
          Return JSON response
```

#### Step 0 — Memory lookup

`memory.get_previous_decision(customer_name)` does a direct ID lookup in the ChromaDB `decisions` collection using a deterministic key (`decision_acme_corp`). If found, the stored JSON is returned immediately — no LLM calls are made.

#### Steps 1–3 — Agentic tool-calling loop

`_run_decision_agent()` implements a ReAct-style loop:

1. A `ChatOllama` instance (`gpt-oss:20b`, temperature 0.1) is created and bound to the three tools via `llm.bind_tools()`.
2. The system prompt contains the decision rules and instructs the model to call tools, then return structured JSON.
3. The loop runs up to 10 iterations:
   - The LLM is invoked with the conversation history.
   - If the response contains `tool_calls`, each tool is executed and its result is appended as a `ToolMessage`.
   - If no tool calls remain, the loop exits and the final text is parsed as the decision.

In practice, a typical run looks like:

```
LLM → calls fetch_jsm_tickets("Acme Corp")      → gets ticket summary
LLM → calls fetch_salesforce_info("Acme Corp")   → gets MRR, debt, etc.
LLM → (optionally) calls search_customer_tickets  → vector search for details
LLM → returns JSON decision
```

#### Step 4 — Store decision

The raw decision dict is stored in ChromaDB's `decisions` collection, embedded with `mxbai-embed-large`. The full decision is serialized as JSON in the document field, while key fields (`decision`, `discount_percentage`, etc.) are stored as metadata.

#### Step 5 — Email generation

A separate LLM call (no tools) uses `EMAIL_SYSTEM_PROMPT` to generate a professional email. The customer's contact name is looked up from Salesforce data. The decision is then updated with the email text and re-stored.

#### Step 6 — Persistence

Already handled by the `store_decision()` call in step 4/5. The decision is persisted in ChromaDB on disk (`chroma_db/`), so it survives server restarts.

---

### Business Rules

The LLM is instructed (via system prompt) to apply these rules strictly:

| # | Condition | Outcome |
|---|---|---|
| 1 | MRR < $1,000 | **Decline** |
| 2 | Outstanding debt > $0 | **Decline** |
| 3 | Any outage > 60 minutes | **10% discount for 3 months** |
| 4 | More than 3 support tickets last month | **Additional 5% discount** |

Rules are evaluated in order. Rules 1–2 are disqualifiers (checked first). Rules 3–4 are additive (a customer can get 10% + 5% = 15%).

---

### Tools (`tools.py`)

Three LangChain `@tool`-decorated functions are exposed to the LLM:

| Tool | Input | What it does |
|---|---|---|
| `fetch_jsm_tickets` | `customer_name` | Reads tickets from the JSM mock, embeds them in ChromaDB, returns a text summary with ticket IDs, categories, and outage durations. |
| `fetch_salesforce_info` | `customer_name` | Reads customer profile from the Salesforce mock, returns MRR, debt, ticket count, plan, and contact info as text. |
| `search_customer_tickets` | `customer_name`, `query` | Performs a cosine-similarity vector search on the `jsm_tickets` ChromaDB collection, filtered by customer name. Used for follow-up queries on ticket details. |

Tools return **plain text** (not structured data) because the LLM consumes them as context in the conversation.

---

### Memory Layer (`memory.py`)

Uses **ChromaDB** (persistent, on-disk) with **Ollama embeddings** (`mxbai-embed-large`, 1024 dimensions).

**Two collections:**

| Collection | Key scheme | Purpose |
|---|---|---|
| `jsm_tickets` | `ticket_{ticket_id}` | Stores embedded ticket text. Metadata includes `customer_name`, `outage_duration_minutes`, `category`. Supports filtered vector search. |
| `decisions` | `decision_{customer_name}` | Stores the full decision JSON as document text. Used for deterministic ID lookup (step 0) and as permanent memory. |

Both collections use cosine similarity (`hnsw:space: cosine`).

**Globals:** The ChromaDB client and `OllamaEmbeddings` instance are lazily initialized as module-level singletons. `reset_all()` clears them (used by tests and at server startup).

---

### Mock APIs (`mock_apis.py`)

Simulates Salesforce and JSM by reading from JSON files in `mock_data/`. Lookup is case-insensitive on `customer_name`.

**Five mock customers covering all rule combinations:**

| Customer | MRR | Debt | Max Outage | Tickets/mo | Expected Decision |
|---|---|---|---|---|---|
| Acme Corp | $5,000 | $0 | 150 min | 5 | 15% discount (rules 3+4) |
| Beta Industries | $800 | $0 | 15 min | 1 | Decline (rule 1: low MRR) |
| Gamma Solutions | $3,000 | $1,500 | 240 min | 2 | Decline (rule 2: has debt) |
| Delta Technologies | $12,000 | $0 | 180 min | 7 | 15% discount (rules 3+4) |
| Epsilon Services | $2,500 | $0 | 20 min | 1 | Decline (no qualifying conditions) |

---

### HTTP Server (`server.py`)

Minimal aiohttp application with two routes:

- `POST /evaluate` — validates the JSON body, calls `process_customer()`, returns the result or a 400/500 error.
- `GET /health` — returns `{"status": "ok"}`.

On startup, `reset_all()` is called to ensure the ChromaDB client is fresh.

---

### LLM Response Parsing (`_parse_decision`)

The LLM is asked to return raw JSON, but responses can vary. The parser handles:

1. Clean JSON → parse directly.
2. Markdown-wrapped JSON (` ```json ... ``` `) → strip markers, then parse.
3. JSON embedded in surrounding text → regex extract `{...}`, then parse.
4. Unparseable → default to `"decline"` with `discount_percentage: 0`.

Missing fields are filled with safe defaults via `dict.setdefault()`.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `gpt-oss:20b` | Chat model for decisions and emails |

The embedding model (`mxbai-embed-large:latest`) is hardcoded in `memory.py`.

---

## Tests

Run all 44 tests:

```bash
python -m pytest tests/ -v
```

Tests are fully offline — they mock all Ollama/LLM calls and use temporary ChromaDB directories so they never touch the real database.

| Test file | Count | What's tested |
|---|---|---|
| `test_mock_apis.py` | 12 | JSON data loading, case-insensitive lookup, field validation, data correctness for each business scenario |
| `test_decision_logic.py` | 10 | JSON parsing (clean, code-block-wrapped, embedded, garbage, empty), response formatting for discount/decline cases |
| `test_tools.py` | 7 | Tool invocation with mocked embeddings, unknown customer handling, Salesforce field presence |
| `test_server.py` | 5 | Health endpoint, request validation (missing body, missing field, empty name, wrong type) |
| `test_agent_integration.py` | 8 | Full `process_customer()` flow with mocked LLM, expected outcomes for each customer, cached decision reuse, response schema |

---

## Future Integration Points

The mock layer (`mock_apis.py`) is designed to be swapped for real API clients:

- **Salesforce** → Replace `get_salesforce_customer_info()` with a Salesforce REST/SOQL client.
- **Jira Service Management** → Replace `get_jsm_tickets()` with JSM REST API calls.

No other code needs to change — the tools and agent logic only depend on the function signatures, not the data source.
