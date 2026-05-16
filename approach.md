# SHL Assessment Recommender - Approach

## Design Choices

The service is a stateless FastAPI application with exactly the two required endpoints:

- `GET /health` returns `{"status": "ok"}`.
- `POST /chat` accepts the full conversation history and returns `reply`, `recommendations`, and `end_of_conversation`.

I chose a deterministic catalog-grounded agent rather than making the endpoint depend on a live LLM call. This keeps responses fast, predictable under the 30 second evaluator timeout, and usable even when an external model key is unavailable. It also makes hallucination control simpler: recommendations are constructed only from `catalog.json`, and the response model validates the final schema before returning.

## Catalog And Retrieval Setup

The SHL Individual Test Solutions catalog is stored as a static JSON file with name, URL, test type codes, and description. At startup, the service builds lookup tables by URL and name.

For every request, the recommender reads all user turns from the stateless message history and expands the query with domain aliases. Examples:

- `GSA` maps to `General Ability (Verify G+)`.
- `OPQ` maps to the OPQ personality assessments.
- `java developer` expands to Java, coding simulation, Agile, and related developer skills.
- `data analyst` expands to SQL, Excel, Power BI, statistics, and numerical reasoning.

Each catalog item is scored against the expanded query using matches from the item name, description, and test type. Name matches receive more weight than description matches. The system then diversifies the shortlist with sensible assessment families: technical roles get skills plus coding simulation and cognitive ability; leadership or stakeholder-heavy roles get OPQ/MQ and communication assessments; customer service and sales roles get their relevant simulation or behavior assessments.

## Agent Behavior

The endpoint handles the required behaviors explicitly:

- **Clarify:** A vague first message such as "I need an assessment" returns one focused clarifying question and no recommendations.
- **Recommend:** Once role or skill context exists, it returns 1 to 10 catalog-only recommendations.
- **Refine:** Because every call includes the full conversation history, later turns such as "add personality tests" or "remove cognitive tests" adjust the scoring and filters instead of starting a new conversation.
- **Compare:** Comparison prompts such as "OPQ vs GSA" are answered from catalog names, type codes, and descriptions, with an empty recommendations array.
- **Refuse:** Off-topic hiring advice, legal/salary questions, and prompt-injection attempts are refused with an empty recommendations array.

`end_of_conversation` is true only when the user clearly confirms satisfaction, for example "thanks" or "that works".

## Hallucination And Schema Controls

Recommendations are never generated as free text. The service creates each recommendation from a catalog item and formats `test_type` from the catalog codes. If an item is not in `catalog.json`, it cannot appear in the response. FastAPI/Pydantic validates the response model, and tests cover required catalog fields, SHL URLs, duplicate URLs, parser robustness, input validation, and health readiness.

## Evaluation Approach

I tested the service with assignment-style probes:

- Vague first message: no recommendations, asks a clarifying question.
- Java developer with stakeholder needs: returns Java skill tests, coding simulation, personality, and communication assessments.
- Data analyst with SQL/Excel/Power BI: returns data, SQL, Excel, Power BI, and reasoning assessments.
- OPQ vs GSA: compares only from catalog descriptions.
- Salary/legal/prompt-injection requests: refused in scope.

## What Did Not Work

The initial version relied on an external Anthropic model to produce JSON and recommendations. That made the endpoint dependent on API key configuration, network availability, model latency, and model formatting discipline. For this assignment, the deterministic catalog-grounded approach is easier to defend and more reliable under automated replay.

AI assistance was used to review the assignment, inspect failure modes, and refactor the code, while the final implementation remains simple enough to explain in a technical deep dive.
