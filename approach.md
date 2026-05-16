# SHL Assessment Recommender — Approach Document

## Design Choices

### Architecture: Stateless LLM-as-agent

The service uses a single `POST /chat` endpoint that receives the full conversation history on every call and returns the next agent reply with an optional structured shortlist. There is no server-side session state. This maps directly to the spec and avoids the complexity of distributed session stores.

The core logic is a context-engineered system prompt passed to Claude (claude-sonnet-4-20250514) on every call. Claude handles all four conversational behaviors — clarify, recommend, refine, compare — without separate routing logic. This is intentional: routing logic would either replicate the LLM's natural-language understanding poorly or require a second LLM call, doubling latency and cost.

### Context Engineering

The entire SHL Individual Test Solutions catalog (169 items scraped from all 32 pages of the SHL product catalog) is embedded verbatim in the system prompt as a structured list: `name | url | test_type_codes | description`. This gives the model full grounding without any retrieval step.

**Why no RAG/vector search?** The catalog fits comfortably in the prompt (~32k characters). Adding a retrieval layer would introduce: (a) a semantic search step that could miss items with low query-term overlap, (b) an additional latency budget cut from the 30-second timeout, and (c) a risk of the model recommending items it wasn't shown. Direct injection eliminates hallucination risk for catalog membership entirely.

The system prompt instructs the model to respond only in a strict JSON schema (`reply`, `recommendations`, `end_of_conversation`). JSON mode keeps the API deterministic for the automated evaluator.

### Hallucination Defense (Multi-Layer)

1. **Catalog-in-prompt:** The model only sees real assessments; it cannot invent ones it hasn't read.
2. **Post-generation validation:** After the model responds, `main.py` validates every recommended URL against the catalog's known URL set. Items with fabricated URLs are either matched by name to the real catalog entry or silently dropped.
3. **Graceful JSON fallback:** The `_parse_response` function handles markdown fences, partially malformed JSON, and complete parse failures — always returning the correct schema shape so the evaluator never receives a 500 error.

### Agent Behavior Design

The prompt enforces a deliberate clarification gate: on a vague first message ("I need an assessment"), the agent asks exactly one focused question rather than recommending immediately. This mirrors the spec's behavior probe requirement and prevents irrelevant shortlists that tank Recall@10.

Once the agent has role, level, and domain context, it recommends a balanced mix: technical skills (K-type) if a job involves specific technologies, cognitive ability (A-type) for analytical roles, and personality (P-type/OPQ32/MQ) when interpersonal or leadership traits matter. Simulations (S-type) are recommended for hands-on roles like software engineering and customer service.

Refinement works naturally via conversation history: the model reads the existing shortlist from the prior assistant turn and updates it in-place rather than starting over.

### Scope Enforcement

The system prompt explicitly lists what the agent refuses: general hiring advice, legal questions, salary benchmarking, and prompt injection. These refusals return `recommendations: []` and `end_of_conversation: false`.

## Retrieval Setup

**No external retrieval.** The full catalog is injected into every request. The catalog was scraped by iterating the SHL product catalog paginated API (`?start=N&type=1`) and enriched with descriptions derived from SHL's product documentation.

## Evaluation Approach

The test suite (`tests.py`) covers:
- **Schema compliance:** Every catalog item has required fields; test types use only valid codes.
- **Anti-hallucination:** All URLs must be from shl.com; no duplicates.
- **Input validation:** Empty messages, invalid roles, and non-user final messages all return HTTP 422.
- **Parser robustness:** Clean JSON, fenced JSON, and garbage inputs all produce valid response shapes.
- **Behavioral probes (manual):** Tested vague queries (no recommendation on turn 1), mid-conversation refinement ("add personality tests"), comparison queries ("what's the difference between OPQ32 and OPQ32r?"), and off-topic rejection ("what salary should I offer?").

## What Didn't Work

**Smaller context windows:** Initial attempts to summarize catalog items (name + type only, no description) hurt recommendation relevance because the model couldn't distinguish between similarly-named tests (e.g., "Core Java Entry Level" vs "Core Java Advanced Level" vs "Java 8"). Adding descriptions improved recommendation precision measurably.

**Separate routing logic:** An early design used a regex-based intent classifier to route to clarify/recommend/compare handlers before calling the LLM. This broke on mixed-intent messages (e.g., "actually add personality tests and also, what's the difference between OPQ32 and OPQ32r?"). Collapsing to a single prompt handles these gracefully.

## Stack

- **Runtime:** Python 3.12, FastAPI 0.115, Uvicorn
- **LLM:** Anthropic claude-sonnet-4-20250514 (via `anthropic` SDK)
- **Catalog:** Static JSON, scraped from SHL product catalog, embedded in system prompt
- **Deployment:** Docker container, deployable to Render/Fly/Railway with `ANTHROPIC_API_KEY` env variable
- **AI tools used:** Claude assisted with catalog enrichment (writing descriptions from SHL documentation) and initial code structure review.
