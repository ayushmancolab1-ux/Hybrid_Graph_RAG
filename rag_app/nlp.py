from __future__ import annotations

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI

from rag_app.config import settings
from rag_app.models import EntityRelation


TRIPLE_PROMPT = """
You are extracting legal knowledge graph triples from text.
Return JSON with this exact schema:
{"entities": ["..."], "relations": [{"subject": "...", "relation": "...", "object": "..."}]}
Rules:
- Keep entities concise and canonical.
- relation should be short verb phrase in snake_case.
- Only include facts explicitly present in the text.
- If nothing useful is present, return empty arrays.
""".strip()


QUERY_ENTITY_PROMPT = """
Extract retrieval entities from this legal user question.
Return strict JSON only:
{"entities": ["..."]}

Goal:
- Maximize recall for legal retrieval (statutes, sections, offences, legal concepts, actor roles, document terms).

Include:
- Statute names, section references, rule/article numbers.
- Legal concepts and domain terms (e.g., handcuffs, arrest, bail, first-time offender, habitual offender).
- Parties/roles (accused, police officer, complainant, court, state).
- Organizations, courts, acts, contracts, dates when relevant.

Exclude:
- Interrogative/helping words: can, what, how, when, where, why, should, would, could.
- Generic filler terms with no retrieval value.

Normalization rules:
- Keep entities concise (1-4 words usually), lowercase except proper nouns/statute names.
- Preserve exact section references (e.g., "Section 43").
- Deduplicate near-duplicates.

If no strong entities exist, return:
{"entities": []}
""".strip()

QUERY_REWRITE_PROMPT = """
Rewrite this legal question for retrieval.
Return strict JSON only:
{"rewrites": ["..."]}

Requirements:
- Provide 2-3 rewrites.
- Preserve legal meaning and constraints (numbers, dates, sections, actors).
- Use legal/statutory wording where possible.
- Include one concise keyword-style rewrite.
- Do not answer the question.
""".strip()

QUERY_STOPWORDS = {
    "can",
    "could",
    "should",
    "would",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "when",
    "where",
    "who",
    "whom",
    "whose",
    "why",
    "how",
    "in",
    "on",
    "at",
    "of",
    "to",
    "for",
    "with",
    "by",
    "be",
    "used",
    "use",
    "under",
}

LEGAL_KEYWORDS = {
    "victim",
    "accused",
    "arrest",
    "bail",
    "investigation",
    "investigating officer",
    "offender",
    "first-time offender",
    "habitual offender",
    "charge sheet",
    "chargesheet",
    "fir",
    "notice",
    "summons",
    "warrant",
    "handcuffs",
    "police officer",
    "complainant",
    "court",
    "state",
    "progress of investigation",
    "forensic",
    "forensic expert",
    "forensic experts",
    "crime scene",
    "forensic evidence",
    "seven years",
    "7 years",
}


def extract_relations(text: str, chunk_id: str) -> tuple[list[str], list[EntityRelation]]:
    payload = _call_json(TRIPLE_PROMPT, text)
    entities = _clean_entities(payload.get("entities", []))

    relations: list[EntityRelation] = []
    for rel in payload.get("relations", []):
        subject = str(rel.get("subject", "")).strip()
        relation = str(rel.get("relation", "")).strip().lower()
        obj = str(rel.get("object", "")).strip()
        if not (subject and relation and obj):
            continue
        relations.append(EntityRelation(subject=subject, relation=relation, object=obj, chunk_id=chunk_id))

    # Fallback heuristics when model returns nothing.
    if not entities and not relations:
        entities = _naive_entities(text)

    return entities, relations


def extract_query_entities(question: str) -> list[str]:
    payload = _call_json(QUERY_ENTITY_PROMPT, question)
    llm_entities = _clean_entities(payload.get("entities", []))
    heuristic_entities = _naive_entities(question)
    ql = question.lower()
    if "forensic" in ql:
        heuristic_entities.append("forensic expert")
    if "crime scene" in ql:
        heuristic_entities.append("crime scene")
    if "7 years" in ql or "seven years" in ql:
        heuristic_entities.append("7 years")

    merged = []
    seen = set()
    for item in llm_entities + heuristic_entities:
        key = item.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item)
    return merged[:12]


def rewrite_query_variants(question: str) -> list[str]:
    payload = _call_json(QUERY_REWRITE_PROMPT, question)
    rewrites_raw = payload.get("rewrites", []) if isinstance(payload, dict) else []

    rewrites = []
    seen = set()
    for value in rewrites_raw:
        q = _normalize_query_text(str(value))
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        rewrites.append(q)

    # Deterministic fallback if model rewrite is unavailable.
    if not rewrites:
        base = _normalize_query_text(question)
        keyword = _keyword_style_query(question)
        rewrites = [base, keyword] if keyword and keyword.lower() != base.lower() else [base]

    return rewrites[:3]


def _call_json(system_prompt: str, text: str) -> dict[str, Any]:
    if not settings.openai_api_key:
        return {}

    llm = ChatOpenAI(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        temperature=0,
    )
    try:
        response = llm.invoke(
            [
                ("system", system_prompt),
                ("human", text[:12000]),
            ]
        )
    except Exception:
        return {}

    content = response.content if isinstance(response.content, str) else str(response.content)
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if not match:
        return {}

    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


def _clean_entities(values: list[Any]) -> list[str]:
    out = []
    seen = set()
    for value in values:
        entity = str(value).strip()
        if len(entity) < 2:
            continue
        norm = entity.lower()
        if norm in QUERY_STOPWORDS:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        out.append(entity)
    return out


def _naive_entities(text: str) -> list[str]:
    # Fallback: legal section references + noun phrases; skip interrogatives.
    candidates = set(re.findall(r"\b(?:Section\s+\d+[A-Za-z0-9\-]*)\b", text))
    candidates.update(re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3}\b", text))
    candidates.update(re.findall(r"\b[a-z]+(?:-[a-z]+)+\b", text.lower()))
    text_l = re.sub(r"\s+", " ", text.lower()).strip()
    tokens = re.findall(r"[a-z][a-z\-]+", text_l)

    # Include legal unigram keywords from lowercase questions.
    for t in tokens:
        if t in LEGAL_KEYWORDS:
            candidates.add(t)

    # Include legal bi/tri-grams from lowercase questions.
    for n in (2, 3):
        for i in range(0, max(0, len(tokens) - n + 1)):
            phrase = " ".join(tokens[i : i + n])
            if phrase in LEGAL_KEYWORDS:
                candidates.add(phrase)

    # Capture "X of Y" legal phrases often used in statutes and procedures.
    candidates.update(
        re.findall(
            r"\b([a-z][a-z\-]{2,}(?:\s+[a-z][a-z\-]{2,})?\s+of\s+[a-z][a-z\-]{2,}(?:\s+[a-z][a-z\-]{2,})?)\b",
            text_l,
        )
    )

    cleaned = []
    seen = set()
    for c in sorted(candidates):
        value = c.strip()
        norm = value.lower()
        if len(value) < 3:
            continue
        if norm in QUERY_STOPWORDS:
            continue
        if norm in seen:
            continue
        seen.add(norm)
        cleaned.append(value)
    return cleaned[:12]


def _normalize_query_text(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    replacements = {
        # Keep "crime scene" unchanged; normalize only standalone legal usage of crime.
        r"\bcrime\b(?!\s*scene\b)": "offence",
        r"\bcrimes\b": "offences",
        r"\bmandatory\b": "required",
        r"\bimprisonment from\b": "punishable with",
        r"\bpreliminary investigation\b": "preliminary inquiry",
        r"\bthree to seven years\b": "3 to 7 years",
        r"\bthree[-\s]+to[-\s]+seven[-\s]+years\b": "3 to 7 years",
    }
    for pattern, repl in replacements.items():
        t = re.sub(pattern, repl, t, flags=re.IGNORECASE)
    return t


def _keyword_style_query(text: str) -> str:
    entities = _naive_entities(text)
    return " ".join(entities[:6]).strip()
