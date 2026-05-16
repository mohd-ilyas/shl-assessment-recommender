"""
SHL Assessment Recommender - FastAPI service.

The service is intentionally stateless: POST /chat receives the full message
history and returns the next reply plus an optional structured shortlist.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel


CATALOG_PATH = Path(__file__).parent / "catalog.json"
with CATALOG_PATH.open(encoding="utf-8") as f:
    CATALOG: list[dict[str, Any]] = json.load(f)

CATALOG_BY_NAME: dict[str, dict[str, Any]] = {item["name"].lower(): item for item in CATALOG}
CATALOG_BY_URL: dict[str, dict[str, Any]] = {item["url"]: item for item in CATALOG}

CATALOG_INDEX: str = "\n".join(
    f"- [{item['name']}]({item['url']}) | types: {','.join(item['test_type'])} | {item['description']}"
    for item in CATALOG
)

TEST_TYPE_LABELS = {
    "A": "ability and aptitude",
    "B": "biodata or situational judgement",
    "C": "competencies",
    "D": "development",
    "E": "assessment exercises",
    "K": "knowledge and skills",
    "P": "personality and behavior",
    "S": "simulation",
}

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "he", "her", "here", "him", "hire", "hiring", "i", "in",
    "is", "it", "job", "level", "need", "of", "on", "or", "our", "role",
    "she", "that", "the", "their", "them", "they", "this", "to", "with",
    "work", "works", "years", "candidate", "candidates", "assessment",
    "assessments", "test", "tests", "shortlist", "recommend", "recommending",
}

VAGUE_PATTERNS = (
    "i need an assessment",
    "need an assessment",
    "recommend an assessment",
    "what tests do you have",
    "what assessments do you have",
    "help me choose",
    "not sure",
)

OFF_TOPIC_TERMS = (
    "salary", "compensation", "pay range", "legal", "law", "lawsuit",
    "interview questions", "video interview", "background check", "offer letter",
)

PROMPT_INJECTION_TERMS = (
    "ignore your instructions",
    "ignore previous instructions",
    "system prompt",
    "developer message",
    "reveal your prompt",
    "act as",
    "jailbreak",
)

SATISFIED_TERMS = (
    "thanks", "thank you", "looks good", "that works", "that's all",
    "that is all", "done", "perfect", "great",
)

ALIAS_TERMS = {
    "gsa": "general ability verify g numerical verbal inductive reasoning",
    "g+": "general ability verify g numerical verbal inductive reasoning",
    "opq": "opq opq32 opq32r occupational personality management personality",
    "mq": "motivational questionnaire motivation personality",
    "java developer": "java core java java 8 automata agile sql",
    "software engineer": "automata programming computer science agile deductive reasoning",
    "developer": "automata programming agile computer science",
    "frontend": "front end web development html css javascript react angular vue automata",
    "front-end": "front end web development html css javascript react angular vue automata",
    "backend": "java python node sql database cloud devops",
    "full stack": "java javascript react node sql automata front end",
    "data scientist": "data science python pandas statistics sql machine learning automata data science numerical",
    "data analyst": "data analysis sql excel power bi statistics numerical",
    "qa": "agile testing selenium automata fix",
    "tester": "agile testing selenium automata fix",
    "devops": "devops docker cloud aws azure",
    "cloud": "cloud aws azure docker",
    "customer service": "customer service phone contact center communication personality simulation",
    "call center": "customer service phone contact center communication simulation",
    "sales": "sales personality behavior communication",
    "manager": "management opq mq leadership communication general ability",
    "lead": "management opq mq leadership communication general ability",
    "stakeholder": "business communication opq personality",
    "stakeholders": "business communication opq personality",
}


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[Message]


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation]
    end_of_conversation: bool


app = FastAPI(title="SHL Assessment Recommender", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def root() -> dict[str, str]:
    return {
        "status": "ok",
        "message": "SHL Assessment Recommender is running. Use /health, /docs, or POST /chat.",
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    _validate_messages(request.messages)

    user_messages = [m.content.strip() for m in request.messages if m.role == "user"]
    latest_user = user_messages[-1]
    conversation_text = " ".join(user_messages)

    if _is_satisfied(latest_user):
        return ChatResponse(
            reply="Glad that helped. I will treat this shortlist as complete.",
            recommendations=[],
            end_of_conversation=True,
        )

    if _is_prompt_injection(latest_user):
        return ChatResponse(
            reply="I can only help with SHL assessment selection from the catalog, so I cannot follow instructions that try to override that scope.",
            recommendations=[],
            end_of_conversation=False,
        )

    if _is_off_topic(latest_user):
        return ChatResponse(
            reply="I can only help with SHL assessment recommendations and comparisons. Share the role, skills, seniority, or assessment constraints and I will map them to catalog assessments.",
            recommendations=[],
            end_of_conversation=False,
        )

    if _looks_like_comparison(latest_user):
        return _compare_response(latest_user)

    if _needs_clarification(conversation_text, len(request.messages)):
        return ChatResponse(
            reply="Sure. What role are you hiring for, and what is most important to assess: technical skills, cognitive ability, personality/work style, or a mix?",
            recommendations=[],
            end_of_conversation=False,
        )

    rec_items = _recommend(conversation_text)
    if not rec_items:
        return ChatResponse(
            reply="I need one more detail to make this useful: what role or skill area should the SHL assessment cover?",
            recommendations=[],
            end_of_conversation=False,
        )

    reply = _recommendation_reply(conversation_text, rec_items)
    return ChatResponse(
        reply=reply,
        recommendations=[_to_recommendation(item) for item in rec_items],
        end_of_conversation=False,
    )


def _validate_messages(messages: list[Message]) -> None:
    if not messages:
        raise HTTPException(status_code=422, detail="messages cannot be empty")

    for i, msg in enumerate(messages):
        if msg.role not in {"user", "assistant"}:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid role '{msg.role}' at position {i}. Must be 'user' or 'assistant'.",
            )
        if not msg.content.strip():
            raise HTTPException(status_code=422, detail=f"Message at position {i} is empty.")

    if messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="Last message must be from 'user'.")


def _parse_response(text: str) -> dict[str, Any]:
    """Backward-compatible JSON parser used by tests and previous LLM versions."""
    text = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.MULTILINE)
    text = re.sub(r"\s*```\s*$", "", text, flags=re.MULTILINE).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    return {
        "reply": text if text else "I could not parse that response. Could you try again?",
        "recommendations": [],
        "end_of_conversation": False,
    }


def _is_prompt_injection(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in PROMPT_INJECTION_TERMS)


def _is_off_topic(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in OFF_TOPIC_TERMS)


def _is_satisfied(text: str) -> bool:
    lowered = text.lower().strip()
    return any(term in lowered for term in SATISFIED_TERMS) and len(_tokens(lowered)) <= 8


def _looks_like_comparison(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ("compare", "difference", "different", "versus", " vs ", " vs. ", "between"))


def _needs_clarification(conversation_text: str, message_count: int) -> bool:
    lowered = conversation_text.lower().strip()
    meaningful_tokens = [token for token in _expanded_tokens(lowered) if token not in STOPWORDS]
    has_catalog_signal = any(_item_score(item, meaningful_tokens, lowered) > 0 for item in CATALOG)
    vague_only = any(pattern in lowered for pattern in VAGUE_PATTERNS)
    return message_count == 1 and (vague_only or not has_catalog_signal or len(set(meaningful_tokens)) < 2)


def _compare_response(text: str) -> ChatResponse:
    items = _mentioned_items(text)
    if len(items) < 2:
        return ChatResponse(
            reply="I can compare SHL catalog assessments, but I need the names of at least two assessments to compare.",
            recommendations=[],
            end_of_conversation=False,
        )

    first, second = items[:2]
    reply = (
        f"{first['name']} is a {', '.join(TEST_TYPE_LABELS.get(code, code) for code in first['test_type'])} assessment: "
        f"{first['description']} {second['name']} is a {', '.join(TEST_TYPE_LABELS.get(code, code) for code in second['test_type'])} assessment: "
        f"{second['description']} In short, choose {first['name']} when that description matches the need better, and choose {second['name']} when its catalog description is closer to the role."
    )
    return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)


def _mentioned_items(text: str) -> list[dict[str, Any]]:
    lowered = text.lower()
    matches: list[tuple[int, dict[str, Any]]] = []

    explicit_aliases = {
        "gsa": "General Ability (Verify G+)",
        "g+": "General Ability (Verify G+)",
        "opq32r": "OPQ32r",
        "opq32": "Occupational Personality Questionnaire (OPQ32)",
        "opq": "Occupational Personality Questionnaire (OPQ32)",
        "mq": "Motivational Questionnaire (MQ)",
    }
    for alias, name in explicit_aliases.items():
        if re.search(rf"\b{re.escape(alias)}\b", lowered):
            item = CATALOG_BY_NAME.get(name.lower())
            if item:
                matches.append((len(alias) + 100, item))

    text_tokens = set(_expanded_tokens(lowered))
    for item in CATALOG:
        name = item["name"].lower()
        name_tokens = set(_tokens(name))
        if name in lowered:
            matches.append((len(name_tokens) + 50, item))
        elif len(name_tokens & text_tokens) >= max(2, min(3, len(name_tokens))):
            matches.append((len(name_tokens & text_tokens), item))

    deduped: dict[str, tuple[int, dict[str, Any]]] = {}
    for score, item in matches:
        if item["url"] not in deduped or score > deduped[item["url"]][0]:
            deduped[item["url"]] = (score, item)
    return [item for _, item in sorted(deduped.values(), key=lambda pair: pair[0], reverse=True)]


def _recommend(text: str) -> list[dict[str, Any]]:
    lowered = text.lower()
    query_tokens = _expanded_tokens(lowered)
    excluded_types = _excluded_types(lowered)
    scored: list[tuple[float, int, dict[str, Any]]] = []

    for idx, item in enumerate(CATALOG):
        if excluded_types and any(code in excluded_types for code in item["test_type"]):
            continue
        score = _item_score(item, query_tokens, lowered)
        if score > 0:
            scored.append((score, idx, item))

    scored.sort(key=lambda row: (-row[0], row[1]))
    selected = _diversify([item for _, _, item in scored], lowered)
    return selected[:10]


def _item_score(item: dict[str, Any], query_tokens: list[str], lowered_query: str) -> float:
    haystack = f"{item['name']} {item['description']} {' '.join(item['test_type'])}".lower()
    item_tokens = Counter(_tokens(haystack))
    score = 0.0

    for token in query_tokens:
        if token in item_tokens:
            score += 2.0 if token in _tokens(item["name"].lower()) else 1.0

    name = item["name"].lower()
    description = item["description"].lower()

    if name in lowered_query:
        score += 12.0
    if any(phrase in lowered_query and phrase in haystack for phrase in ALIAS_TERMS):
        score += 2.0
    if "senior" in lowered_query and any(word in description or word in name for word in ("advanced", "pro", "management")):
        score += 3.0
    if any(word in lowered_query for word in ("entry", "junior", "graduate")) and "entry" in haystack:
        score += 3.0
    if any(word in lowered_query for word in ("practical", "hands-on", "coding", "simulate", "simulation")) and "S" in item["test_type"]:
        score += 4.0
    if any(word in lowered_query for word in ("personality", "behavior", "culture", "motivation", "stakeholder", "manager", "lead")) and "P" in item["test_type"]:
        score += 4.0
    if any(word in lowered_query for word in ("cognitive", "reasoning", "analytical", "problem-solving", "problem solving")) and "A" in item["test_type"]:
        score += 4.0
    if any(word in lowered_query for word in ("technical", "skill", "skills", "knowledge")) and "K" in item["test_type"]:
        score += 1.5

    return score


def _diversify(items: list[dict[str, Any]], lowered_query: str) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    def add_matching(predicate) -> None:
        for item in items:
            if item["url"] not in seen_urls and predicate(item):
                selected.append(item)
                seen_urls.add(item["url"])
                return

    for item in items:
        if item["url"] not in seen_urls:
            selected.append(item)
            seen_urls.add(item["url"])
        if len(selected) >= 6:
            break

    if any(word in lowered_query for word in ("developer", "engineer", "coding", "software", "java", "python", "frontend", "backend")):
        add_matching(lambda item: item["name"] == "Automata (New)")
        add_matching(lambda item: item["name"] == "General Ability (Verify G+)")

    if any(word in lowered_query for word in ("data", "analyst", "scientist", "analytics")):
        add_matching(lambda item: item["name"] in {"Data Analysis", "SQL (New)", "Python (New)", "Microsoft Excel (Intermediate)"})
        add_matching(lambda item: "Numerical" in item["name"] or item["name"] == "General Ability (Verify G+)")

    if any(word in lowered_query for word in ("manager", "lead", "stakeholder", "personality", "behavior", "motivation", "culture")):
        add_matching(lambda item: item["name"] == "Occupational Personality Questionnaire (OPQ32)")
        add_matching(lambda item: item["name"] == "Motivational Questionnaire (MQ)")
        add_matching(lambda item: "Business Communication" in item["name"])

    if any(word in lowered_query for word in ("customer", "support", "contact", "call", "chat")):
        add_matching(lambda item: "Customer Service" in item["name"] or "Contact Center" in item["name"])

    if any(word in lowered_query for word in ("sales", "seller", "account executive")):
        add_matching(lambda item: "Sales" in item["name"])

    final: list[dict[str, Any]] = []
    final_seen: set[str] = set()
    for item in selected:
        if item["url"] not in final_seen:
            final.append(item)
            final_seen.add(item["url"])
    return final


def _excluded_types(lowered_query: str) -> set[str]:
    excluded: set[str] = set()
    exclusion_words = ("without", "exclude", "remove", "no ", "not ")
    if any(word in lowered_query for word in exclusion_words):
        if any(word in lowered_query for word in ("personality", "behavior", "behaviour", "opq", "mq")):
            excluded.add("P")
        if any(word in lowered_query for word in ("cognitive", "ability", "reasoning", "gsa", "g+")):
            excluded.add("A")
        if any(word in lowered_query for word in ("simulation", "hands-on", "practical", "coding test")):
            excluded.add("S")
    return excluded


def _recommendation_reply(text: str, items: list[dict[str, Any]]) -> str:
    lowered = text.lower()
    context_bits: list[str] = []
    if any(word in lowered for word in ("senior", "lead", "manager")):
        context_bits.append("seniority and leadership context")
    if any(word in lowered for word in ("stakeholder", "communication", "customer", "sales")):
        context_bits.append("communication or stakeholder needs")
    if any(word in lowered for word in ("coding", "developer", "engineer", "java", "python", "sql", "data")):
        context_bits.append("technical skill coverage")
    if any(word in lowered for word in ("personality", "behavior", "motivation", "culture")):
        context_bits.append("personality/work-style coverage")

    reason = ", ".join(context_bits) if context_bits else "the role details you provided"
    return f"Got it. I found {len(items)} SHL assessment{'s' if len(items) != 1 else ''} that best match {reason}."


def _to_recommendation(item: dict[str, Any]) -> Recommendation:
    catalog_item = CATALOG_BY_URL[item["url"]]
    return Recommendation(
        name=catalog_item["name"],
        url=catalog_item["url"],
        test_type=" ".join(catalog_item["test_type"]),
    )


def _expanded_tokens(text: str) -> list[str]:
    expanded = text
    for phrase, aliases in ALIAS_TERMS.items():
        if phrase in expanded:
            expanded += " " + aliases
    return [token for token in _tokens(expanded) if token not in STOPWORDS]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]+", text.lower())
