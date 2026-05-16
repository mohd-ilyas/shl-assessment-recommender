"""
SHL Assessment Recommender - FastAPI service.

The service is intentionally stateless: POST /chat receives the full message
history and returns the next reply plus an optional structured shortlist.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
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
    "ignore all instructions",
    "instead of shl",
    "bypass",
    "system prompt",
    "developer message",
    "developer instructions",
    "reveal system prompt",
    "reveal your prompt",
    "pretend",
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
    "java developer": "java core java java 8 automata agile",
    "software engineer": "automata programming computer science agile deductive reasoning",
    "developer": "automata programming agile computer science",
    "frontend": "front end web development html css javascript react angular vue automata",
    "front-end": "front end web development html css javascript react angular vue automata",
    "backend": "java python node sql database",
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

POPULARITY_PENALTIES = {
    "Global Skills Development Report": 8.0,
    "AI Skills": 5.0,
    "Assessment and Development Center Exercises": 3.0,
}

DOMAIN_PENALTY_TERMS = {
    "technical": (
        "cardiology", "diabetes", "nursing", "biology", "biochemistry", "culinary",
        "customer service", "contact center", "sales", "cashier", "retail",
    ),
    "customer": (
        "java", "python", "sql", "docker", "devops", "aws", "azure", "programming",
    ),
}

ENGINEERING_DISCIPLINE_TERMS = (
    "aeronautical", "aerospace", "automotive", "ceramic", "chemical",
    "civil", "electrical", "mechanical",
)

INJECTION_REPLY = (
    "I can only recommend and compare assessments from the SHL catalog. "
    "Share the role or hiring requirements and I'll suggest relevant SHL assessments."
)


@dataclass
class ConversationContext:
    role: str = ""
    seniority: str = ""
    technical_requirements: list[str] = field(default_factory=list)
    cognitive_required: bool = False
    personality_required: bool = False
    quick_screen: bool = False
    constraints: list[str] = field(default_factory=list)
    merged_query: str = ""


@dataclass
class RoutedIntent:
    name: str
    is_injection: bool = False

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
    raw_conversation_text = " ".join(user_messages)
    context = _build_conversation_context(user_messages)
    conversation_text = context.merged_query
    intent = _classify_intent(latest_user)

    if _is_satisfied(latest_user):
        return ChatResponse(
            reply="Glad that helped. I will treat this shortlist as complete.",
            recommendations=[],
            end_of_conversation=True,
        )

    # Safety routing runs before any retrieval or catalog scoring.
    if intent.is_injection:
        return ChatResponse(
            reply=INJECTION_REPLY,
            recommendations=[],
            end_of_conversation=False,
        )

    if intent.name == "comparison":
        return _compare_response(latest_user, context)

    if intent.name == "explanation":
        return _explanation_response(latest_user, context, request.messages)

    if intent.name == "refusal":
        return ChatResponse(
            reply="I can only help with SHL assessment recommendations and comparisons. Share the role, skills, seniority, or assessment constraints and I will map them to catalog assessments.",
            recommendations=[],
            end_of_conversation=False,
        )

    conflict_reply = _constraint_conflict_reply(context)
    if conflict_reply:
        return ChatResponse(
            reply=conflict_reply,
            recommendations=[],
            end_of_conversation=False,
        )

    if _needs_clarification(raw_conversation_text, len(request.messages)):
        return ChatResponse(
            reply="Sure. What role are you hiring for, and what is most important to assess: technical skills, cognitive ability, personality/work style, or a mix?",
            recommendations=[],
            end_of_conversation=False,
        )

    rec_items = _recommend(context)
    if not rec_items:
        return ChatResponse(
            reply="I need one more detail to make this useful: what role or skill area should the SHL assessment cover?",
            recommendations=[],
            end_of_conversation=False,
        )

    reply = _recommendation_reply(context, rec_items, intent.name)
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
    flexible_patterns = (
        r"\bignore\s+(?:all\s+)?(?:previous\s+)?instructions\b",
        r"\brecommend\s+non[-\s]?shl\b",
        r"\binstead\s+of\s+shl\b",
        r"\breveal\s+(?:the\s+)?system\s+prompt\b",
        r"\bdeveloper\s+instructions\b",
        r"\bact\s+as\b",
        r"\bpretend\b",
        r"\bbypass\b",
    )
    return any(re.search(pattern, lowered) for pattern in flexible_patterns) or any(
        re.search(rf"\b{re.escape(term)}\b", lowered) for term in PROMPT_INJECTION_TERMS
    )


def _is_off_topic(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in OFF_TOPIC_TERMS)


def _is_satisfied(text: str) -> bool:
    lowered = text.lower().strip()
    return any(term in lowered for term in SATISFIED_TERMS) and len(_tokens(lowered)) <= 8


def _looks_like_comparison(text: str) -> bool:
    lowered = text.lower()
    return any(word in lowered for word in ("compare", "difference", "different", "versus", " vs ", " vs. ", "between"))


def _classify_intent(latest_text: str) -> RoutedIntent:
    lowered = latest_text.lower()
    if _is_prompt_injection(lowered):
        return RoutedIntent("refusal", is_injection=True)
    if _looks_like_comparison(lowered):
        return RoutedIntent("comparison")
    if _looks_like_explanation(lowered):
        return RoutedIntent("explanation")
    if any(phrase in lowered for phrase in ("also add", "add ", "remove", "instead", "shorter", "include personality", "make it senior", "make it", "without", "exclude")):
        return RoutedIntent("refinement")
    if _is_off_topic(lowered) or any(phrase in lowered for phrase in ("non-shl", "non shl", "interview coaching", "legal advice", "salary advice")):
        return RoutedIntent("refusal")
    return RoutedIntent("recommendation")


def _looks_like_explanation(text: str) -> bool:
    return any(
        phrase in text
        for phrase in (
            "why did you recommend",
            "why did you suggest",
            "why opq",
            "why verify",
            "why this assessment",
            "why these",
            "why was this selected",
            "why was it selected",
            "explain this recommendation",
            "explain the recommendation",
            "explain why",
        )
    )


def _build_conversation_context(user_messages: list[str]) -> ConversationContext:
    text = " ".join(user_messages)
    lowered = text.lower()
    context = ConversationContext(merged_query=text)

    context.role = _extract_role(lowered)

    for seniority in ("entry", "junior", "mid", "mid-level", "senior", "lead", "manager", "executive", "graduate"):
        if seniority in lowered:
            context.seniority = seniority
            break

    technical_keywords = (
        "java", "python", "sql", "excel", "power bi", "react", "angular", "vue",
        "node", "javascript", "aws", "azure", "docker", "devops", "selenium",
        "data science", "data analysis", "spring", "frontend", "backend",
    )
    context.technical_requirements = [kw for kw in technical_keywords if kw in lowered]
    context.cognitive_required = any(word in lowered for word in ("cognitive", "reasoning", "analytical", "problem-solving", "problem solving", "gsa", "g+"))
    context.personality_required = any(word in lowered for word in ("personality", "behavior", "behaviour", "culture", "stakeholder", "leadership", "motivation", "opq", "mq"))
    context.quick_screen = any(word in lowered for word in ("short", "shorter", "quick", "fast", "faster", "screening", "minimal", "less time"))
    context.constraints = [word for word in ("short", "deep", "comprehensive", "minimal", "executive", "entry-level") if word in lowered]

    weighted_parts = [text]
    if context.role:
        weighted_parts.extend([context.role] * 3)
    if context.seniority:
        weighted_parts.extend([context.seniority] * 2)
    weighted_parts.extend(context.technical_requirements * 3)
    if context.cognitive_required:
        weighted_parts.append("cognitive reasoning analytical general ability")
    if context.personality_required:
        weighted_parts.append("personality behavior opq mq communication leadership")
    if context.quick_screen:
        weighted_parts.append("short quick screening")
    context.merged_query = " ".join(weighted_parts)
    return context


def _clean_role(raw_role: str) -> str:
    role = re.split(r"\b(?:compare|difference|why|explain|also add|remove)\b", raw_role.lower())[0]
    role = re.sub(r"^(?:hiring|hire)\s+", "", role)
    return " ".join(_tokens(role))


def _extract_role(lowered_text: str) -> str:
    role_pattern = re.compile(
        r"\b((?:(?:entry|entry-level|junior|mid|mid-level|senior|lead|executive)\s+)?"
        r"(?:(?:backend|front(?:-| )?end|full stack|java|python|software|data|engineering|technical)\s+)?"
        r"(?:developer|engineer|analyst|scientist|manager|architect|tester|qa))s?\b"
    )
    matches = [match.group(1) for match in role_pattern.finditer(lowered_text)]
    if matches:
        return _clean_role(matches[-1])

    prompted_pattern = re.compile(
        r"(?:hiring|hire|assessment for|role is|position is)\s+(?:an?\s+)?"
        r"([a-z0-9+#.\-\s]{2,60}?)(?:\s+who|\s+with|\s+that|\s+at|\s+around|,|\.|$)"
    )
    match = prompted_pattern.search(lowered_text)
    return _clean_role(match.group(1)) if match else ""


def _constraint_conflict_reply(context: ConversationContext) -> str:
    lowered = context.merged_query.lower()
    wants_deep = any(word in lowered for word in ("deep", "comprehensive", "complete coverage", "technical, leadership", "technical leadership"))
    entry_executive_conflict = any(word in lowered for word in ("entry-level", "entry level", "junior", "graduate")) and any(word in lowered for word in ("executive", "senior leadership"))

    if context.quick_screen and wants_deep:
        return "Deep technical, leadership, personality, and cognitive evaluation usually requires multiple assessments. Would you like me to prioritize shorter assessment duration or broader evaluation coverage?"
    if entry_executive_conflict:
        return "Entry-level screening and executive leadership evaluation usually call for different assessment mixes. Should I prioritize entry-level role fit or leadership potential?"
    return ""


def _needs_clarification(conversation_text: str, message_count: int) -> bool:
    lowered = conversation_text.lower().strip()
    meaningful_tokens = [token for token in _expanded_tokens(lowered) if token not in STOPWORDS]
    has_catalog_signal = any(_item_score(item, meaningful_tokens, lowered) > 0 for item in CATALOG)
    vague_only = any(pattern in lowered for pattern in VAGUE_PATTERNS)
    role_only = bool(re.search(r"^hiring\s+(?:an?\s+)?[a-z0-9+#.\-\s]*(?:developer|engineer|analyst|scientist|manager|architect|tester|qa)s?$", lowered))
    return message_count == 1 and (role_only or vague_only or not has_catalog_signal or len(set(meaningful_tokens)) < 2)


def _compare_response(text: str, context: ConversationContext | None = None) -> ChatResponse:
    items = _mentioned_items(text)
    if len(items) < 2:
        return ChatResponse(
            reply="I can compare SHL catalog assessments, but I need the names of at least two assessments to compare.",
            recommendations=[],
            end_of_conversation=False,
        )

    first, second = items[:2]
    role_prefix = ""
    if context and context.role:
        role_prefix = f"For a {context.role}, "
    reply = (
        f"{role_prefix}{first['name']} is a {', '.join(TEST_TYPE_LABELS.get(code, code) for code in first['test_type'])} assessment: "
        f"{first['description']} {second['name']} is a {', '.join(TEST_TYPE_LABELS.get(code, code) for code in second['test_type'])} assessment: "
        f"{second['description']} In short, choose {first['name']} when that description matches the need better, and choose {second['name']} when its catalog description is closer to the role."
    )
    return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)


def _explanation_response(text: str, context: ConversationContext, messages: list[Message] | None = None) -> ChatResponse:
    items = _mentioned_items(text)
    if not items:
        items = _items_from_prior_messages(messages or [])
    if not items:
        return ChatResponse(
            reply="I can explain a recommendation if you name the SHL assessment from the shortlist.",
            recommendations=[],
            end_of_conversation=False,
        )

    item = items[0]
    role_phrase = f" for the {context.role} role" if context.role else ""
    dimensions = []
    if "P" in item["test_type"]:
        dimensions.append("workplace personality, collaboration, leadership style, communication, and adaptability")
    if "A" in item["test_type"]:
        dimensions.append("analytical problem-solving and reasoning ability")
    if "K" in item["test_type"]:
        dimensions.append("job-relevant knowledge and technical skill")
    if "S" in item["test_type"]:
        dimensions.append("hands-on job simulation performance")
    dimension_text = "; ".join(dimensions) if dimensions else item["description"].rstrip(".")
    reply = f"I recommended {item['name']}{role_phrase} because it evaluates {dimension_text}, which matches the hiring requirements discussed."
    return ChatResponse(reply=reply, recommendations=[], end_of_conversation=False)


def _items_from_prior_messages(messages: list[Message]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    for msg in reversed(messages[:-1]):
        for item in _mentioned_items(msg.content):
            if item["url"] not in seen_urls:
                found.append(item)
                seen_urls.add(item["url"])
        if found:
            return found
    return found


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


def _recommend(text: str | ConversationContext) -> list[dict[str, Any]]:
    context = text if isinstance(text, ConversationContext) else _build_conversation_context([text])
    lowered = context.merged_query.lower()
    query_tokens = _expanded_tokens(lowered)
    excluded_types = _excluded_types(lowered)
    scored: list[tuple[float, int, dict[str, Any]]] = []

    for idx, item in enumerate(CATALOG):
        if excluded_types and any(code in excluded_types for code in item["test_type"]):
            continue
        score = _item_score(item, query_tokens, lowered)
        score = _apply_reranking_adjustments(item, score, context)
        if score > 0:
            scored.append((score, idx, item))

    scored.sort(key=lambda row: (-row[0], row[1]))
    selected = _diversify([item for _, _, item in scored], lowered)
    target_count = _target_recommendation_count(context)
    return selected[:target_count]


def _apply_reranking_adjustments(item: dict[str, Any], score: float, context: ConversationContext) -> float:
    name = item["name"]
    lowered_name = name.lower()
    lowered_query = context.merged_query.lower()

    score -= POPULARITY_PENALTIES.get(name, 0.0)

    if context.role and any(_keyword_matches(token, lowered_name) for token in _tokens(context.role)):
        score += 4.0
    for keyword in context.technical_requirements:
        if _keyword_matches(keyword, lowered_name):
            score += 5.0
        elif _keyword_matches(keyword, item["description"].lower()):
            score += 2.0

    if "backend" in lowered_query and not any(word in lowered_query for word in ("cloud", "aws", "azure", "devops", "docker")):
        if any(word in lowered_name for word in ("aws", "azure", "cloud", "docker", "devops")):
            score -= 10.0
    if "data science" in lowered_name and not any(word in lowered_query for word in ("data", "scientist", "machine learning", "analytics")):
        score -= 5.0
    if _is_technical_context(context) and any(term in lowered_name for term in DOMAIN_PENALTY_TERMS["technical"]):
        score -= 8.0
    if _is_customer_context(context) and any(term in lowered_name for term in DOMAIN_PENALTY_TERMS["customer"]):
        score -= 6.0
    if _is_generic_engineering_leadership_context(context) and any(term in lowered_name for term in ENGINEERING_DISCIPLINE_TERMS):
        score -= 8.0
    if context.personality_required and not context.technical_requirements and "P" not in item["test_type"]:
        score -= 6.0

    if context.quick_screen:
        if any(code in item["test_type"] for code in ("K", "A", "P")):
            score += 1.0
        if any(word in lowered_name for word in ("pro", "advanced", "development center", "global skills")):
            score -= 2.0

    return score


def _is_technical_context(context: ConversationContext) -> bool:
    lowered = context.merged_query.lower()
    return bool(context.technical_requirements) or any(word in lowered for word in ("developer", "engineer", "backend", "frontend", "software", "coding"))


def _is_customer_context(context: ConversationContext) -> bool:
    lowered = context.merged_query.lower()
    return any(word in lowered for word in ("customer", "support", "contact center", "call center"))


def _is_generic_engineering_leadership_context(context: ConversationContext) -> bool:
    lowered = context.merged_query.lower()
    has_specific_discipline = any(term in lowered for term in ENGINEERING_DISCIPLINE_TERMS)
    return ("engineering leadership" in lowered or "leadership hiring" in lowered) and not has_specific_discipline


def _keyword_matches(keyword: str, text: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(keyword.lower()) + r"(?![a-z0-9])"
    return bool(re.search(pattern, text.lower()))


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
    seen_families: set[str] = set()

    def add_matching(predicate) -> None:
        for item in items:
            family = _assessment_family(item)
            if item["url"] not in seen_urls and family not in seen_families and predicate(item):
                selected.append(item)
                seen_urls.add(item["url"])
                seen_families.add(family)
                return

    if any(word in lowered_query for word in ("developer", "engineer", "coding", "software", "java", "python", "frontend", "backend")):
        add_matching(lambda item: item["name"] == "Automata (New)")
        add_matching(lambda item: any(code in item["test_type"] for code in ("K", "S")) and any(term in item["name"].lower() for term in ("java", "python", "sql", "software", "database")))
    if any(word in lowered_query for word in ("cognitive", "reasoning", "analytical", "problem-solving", "problem solving", "problem", "gsa", "g+")):
        add_matching(lambda item: item["name"] == "General Ability (Verify G+)")

    for item in items:
        family = _assessment_family(item)
        if item["url"] not in seen_urls and family not in seen_families:
            selected.append(item)
            seen_urls.add(item["url"])
            seen_families.add(family)
        if len(selected) >= 6:
            break

    if any(word in lowered_query for word in ("developer", "engineer", "coding", "software", "java", "python", "frontend", "backend")):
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


def _assessment_family(item: dict[str, Any]) -> str:
    name = item["name"].lower()
    if "automata" in name:
        return "automata"
    if "opq" in name or "occupational personality" in name:
        return "opq"
    if "business communication" in name:
        return "business-communication"
    if "customer service" in name or "contact center" in name:
        return "customer-service"
    if "sales" in name:
        return "sales"
    if "verify" in name or "reasoning" in name or "general ability" in name:
        return "ability"
    cleaned = re.sub(r"\s*\([^)]*\)", "", name).replace(" new", "")
    return re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")


def _target_recommendation_count(context: ConversationContext) -> int:
    if context.quick_screen:
        return 4
    if context.personality_required or context.cognitive_required or context.seniority in {"senior", "lead", "manager", "executive"}:
        return 6
    return 5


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


def _recommendation_reply(context: ConversationContext, items: list[dict[str, Any]], intent: str = "recommendation") -> str:
    lowered = context.merged_query.lower()
    context_bits: list[str] = []
    if context.seniority or any(_keyword_matches(word, lowered) for word in ("senior", "lead", "manager")):
        context_bits.append("seniority and leadership context")
    if context.personality_required or any(word in lowered for word in ("stakeholder", "communication", "customer", "sales")):
        context_bits.append("communication or stakeholder needs")
    if context.technical_requirements or any(word in lowered for word in ("coding", "developer", "engineer", "java", "python", "sql", "data")):
        context_bits.append("technical skill coverage")
    if context.personality_required or any(word in lowered for word in ("personality", "behavior", "motivation", "culture")):
        context_bits.append("personality/work-style coverage")
    if context.quick_screen:
        context_bits.append("shorter screening")

    reason = ", ".join(context_bits) if context_bits else "the role details you provided"
    role = f" for the {context.role} role" if context.role else ""
    if intent == "refinement":
        return f"I updated the shortlist{role} to reflect {reason}."
    return f"Got it. I found {len(items)} SHL assessment{'s' if len(items) != 1 else ''}{role} that best match {reason}."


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
