"""Natural-language query parsing for ATLAS.

ATLAS answers questions from its own memory without an LLM. This parser maps a
question onto one of a small set of evidence-backed intents and extracts the
object mention and optional colour filter. Anything it cannot ground is
reported as unknown rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from atlas.db import Database
from atlas.memory import store

# Colour words mapped to OpenCV hue ranges (0-179) for attribute-based search.
COLOURS = {
    "cyan": [(80, 105)],
    "blue": [(100, 125)],
    "teal": [(85, 100)],
    "violet": [(128, 152)],
    "purple": [(130, 155)],
    "orange": [(8, 26)],
    "amber": [(15, 30)],
    "red": [(0, 6), (170, 179)],
    "green": [(36, 80)],
}

STOPWORDS = {
    "the", "a", "an", "my", "your", "of", "in", "on", "at", "to", "for", "is",
    "are", "was", "were", "do", "does", "did", "have", "has", "had", "there",
    "any", "some", "me", "i", "you", "it", "its", "that", "this", "please",
    "can", "could", "would", "show", "tell", "and", "or", "with", "from",
}


@dataclass(slots=True)
class ParsedQuery:
    raw: str
    intent: str
    label: str | None = None
    canonical_name: str | None = None
    colour: str | None = None
    tokens: list[str] = field(default_factory=list)
    matched_object: dict | None = None


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and len(word) > 3 and word[-3] in "sxzh":
        return word[:-2]
    if word.endswith("s") and len(word) > 3:
        return word[:-1]
    return word


def _match_object(db: Database, text: str, tokens: list[str]) -> tuple[dict | None, str | None]:
    """Prefer an explicit canonical name ("laptop 2"), then a label match."""
    lowered = text.lower()
    objects = store.list_objects(db, limit=500)
    for obj in sorted(objects, key=lambda o: -len(o["canonical_name"] or "")):
        name = (obj["canonical_name"] or "").lower()
        if name and re.search(rf"\b{re.escape(name)}\b", lowered):
            return obj, obj["label"]
    labels = {obj["label"] for obj in objects}
    token_set = {_singular(t) for t in tokens}
    for label in sorted(labels, key=len, reverse=True):
        parts = {_singular(p) for p in label.split()}
        if label in token_set or (parts and parts.issubset(token_set)):
            candidates = [o for o in objects if o["label"] == label]
            candidates.sort(key=lambda o: o["last_seen"] or "", reverse=True)
            return (candidates[0] if candidates else None), label
    return None, None


def parse(db: Database, question: str) -> ParsedQuery:
    text = question.strip()
    lowered = text.lower()
    tokens = [t for t in _tokens(text) if t not in STOPWORDS]
    obj, label = _match_object(db, text, tokens)
    colour = next((c for c in COLOURS if c in tokens), None)

    def has(*phrases: str) -> bool:
        return any(p in lowered for p in phrases)

    if has("what changed", "what's changed", "whats changed", "what is different",
           "what's different", "any changes", "changes since", "diff since"):
        intent = "changes"
    elif has("how many", "count of", "number of"):
        intent = "count"
    elif has("first see", "first saw", "first observed", "first appeared",
              "when did you first", "earliest"):
        intent = "first_seen"
    elif has("last see", "last saw", "last observed", "last appeared",
              "when did you last", "most recent", "latest"):
        intent = "last_seen"
    elif has("next to", "near", "beside", "close to", "around", "left of",
              "right of", "above", "below", "under", "on top"):
        intent = "relations"
    elif has("where is", "where was", "where did", "location of", "located"):
        intent = "where"
    elif has("history", "trajectory", "timeline of", "movements", "moved"):
        intent = "history"
    elif has("find", "show me", "looks like", "similar to", "search for", "retrieve"):
        intent = "find"
    elif has("what do you remember", "what have you seen", "summary", "overview",
              "what do you know"):
        intent = "summary"
    else:
        intent = "unknown"

    # "how many X" / "find X" are label-scoped; singular names are fine elsewhere.
    if intent in {"count", "find"} and obj is not None and label is not None:
        # Only keep the object mention when a bare label was used, otherwise the
        # count is about one instance rather than the class.
        if obj["canonical_name"].lower() not in lowered:
            obj = None

    return ParsedQuery(
        raw=text,
        intent=intent,
        label=label,
        canonical_name=obj["canonical_name"] if obj else None,
        colour=colour,
        tokens=tokens,
        matched_object=obj,
    )


def colour_hue_match(meta: dict | None, colour: str) -> bool:
    if not meta or colour not in COLOURS:
        return False
    attributes = meta.get("attributes") or {}
    hue = attributes.get("hue")
    saturation = attributes.get("saturation")
    if hue is None:
        return False
    if saturation is not None and float(saturation) < 0.18:
        return False
    return any(lo <= float(hue) <= hi for lo, hi in COLOURS[colour])
