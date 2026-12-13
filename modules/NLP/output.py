"""output.py - scene-graph schema, controlled prompt rendering and validation.

This file defines the OUTPUT of the NLP engine: the contract between the NLP team and the CV/feedback team.

Required contract keys (agreed with the team lead):
    objects[]       -> id, name, attributes
    relationships[] -> subject, relation, object
    refined_prompt

Extra keys (additive, safe to ignore by a strict consumer):
    objects[].count / .color                 -> needed by the verifier (proposal §05)
    relationships[].type / subject_id / object_id / verifiable
    context, warnings, needs_clarification   -> ambiguity policy (proposal §04, §05)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

COLORS = {
    "red", "green", "blue", "yellow", "orange", "purple", "pink", "brown",
    "black", "white", "gray", "grey", "golden", "silver", "violet", "cyan",
    "beige", "turquoise",
}

# Relations the CV verifier can check from 2D boxes (proposal: left/right/above/below).
VERIFIABLE_RELATIONS = {"left_of", "right_of", "above", "below"}
# Relations we extract and keep, but the MVP verifier will report as "unverified".
# "action" = verb relation (wearing, holding, looks at...); "of" / "with" = part/possession links.
OTHER_RELATIONS = {"next_to", "near", "in_front_of", "behind", "on", "in", "action", "of", "with"}
SUPPORTED_RELATIONS = VERIFIABLE_RELATIONS | OTHER_RELATIONS

# Nouns that exist only in the plural (one item). spaCy's lemmatiser would turn "jeans" into "jean".
PLURALIA_TANTUM = {
    "jeans", "pants", "trousers", "shorts", "glasses", "sunglasses", "scissors", "clothes",
    "headphones", "goggles", "binoculars", "tongs", "pliers", "leggings", "pajamas", "pyjamas",
    "overalls", "tights", "boxers", "briefs", "slippers", "earbuds", "tweezers", "stairs",
}

# Words meaning "some, but not a precise number": count stays None and a warning is raised.
VAGUE_QUANTITY = {"several", "many", "some", "few", "couple", "multiple", "numerous", "various", "lots", "bunch"}


@dataclass
class SceneObject:
    id: int
    name: str
    attributes: list[str] = field(default_factory=list)
    count: Optional[int] = 1          # None = unspecified / vague (e.g. "apples", "several")
    color: Optional[str] = None       # set only when exactly one colour attribute is present
    surface: str = ""                 # internal: noun as written (plural form); not exported

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "attributes": list(self.attributes),
            "count": self.count,
            "color": self.color,
        }


@dataclass
class Relationship:
    subject: str
    relation: str          # surface text, e.g. "sitting next to"
    object: str
    type: str              # canonical, e.g. "next_to"
    subject_id: int
    object_id: int
    pos: int = 0                 # internal: token position in the prompt (keeps the original order)

    @property
    def verifiable(self) -> bool:
        return self.type in VERIFIABLE_RELATIONS

    def to_dict(self) -> dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "object": self.object,
            "type": self.type,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "verifiable": self.verifiable,
        }


@dataclass
class SceneGraph:
    objects: list[SceneObject] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    refined_prompt: str = ""
    context: list[str] = field(default_factory=list)    # scene/style details, never verified
    warnings: list[str] = field(default_factory=list)
    needs_clarification: bool = False
    # "rendered" = refined_prompt was built from the graph; "original" = safe fallback to the user text
    refinement_source: str = "original"

    def to_dict(self) -> dict:
        return {
            "objects": [o.to_dict() for o in self.objects],
            "relationships": [r.to_dict() for r in self.relationships],
            "refined_prompt": self.refined_prompt,
            "context": list(self.context),
            "warnings": list(self.warnings),
            "needs_clarification": self.needs_clarification,
            "refinement_source": self.refinement_source,
        }


# ==========================================================================
# Controlled prompt rendering: scene graph -> readable text, without adding facts
# ==========================================================================
_NUM_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
              "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
              "eighteen", "nineteen", "twenty"]


def noun_phrase(o: SceneObject) -> str:
    attrs = " ".join(o.attributes)
    if o.name in PLURALIA_TANTUM and o.count == 1:      # "jeans", not "a jeans"
        return f"{attrs} {o.name}".strip()
    if o.count == 1:
        words = f"{attrs} {o.name}".strip()
        article = "an" if words[0].lower() in "aeiou" else "a"
        return f"{article} {words}"
    noun = o.surface or o.name
    if o.count is None:
        parts = noun.split(" ", 1)
        if parts[0] in VAGUE_QUANTITY and len(parts) > 1:
            return f"{parts[0]} {attrs} {parts[1]}".replace("  ", " ")
        return f"{attrs} {noun}".strip()
    number = _NUM_WORDS[o.count] if o.count < len(_NUM_WORDS) else str(o.count)
    return f"{number} {attrs} {noun}".replace("  ", " ")


def render(graph: SceneGraph) -> str:
    """Build the controlled prompt from the graph. Same facts as the user's text, canonical wording.

    * relations with the same subject and verb are merged: "a girl wearing a jacket and jeans"
    * a relation whose subject is the previous object continues the sentence (chaining)
    """
    by_id = {o.id: o for o in graph.objects}
    # 1) group consecutive relations that share subject + relation text
    groups: list[tuple[int, str, list[int]]] = []
    for r in graph.relationships:
        if groups and groups[-1][0] == r.subject_id and groups[-1][1] == r.relation:
            groups[-1][2].append(r.object_id)
        else:
            groups.append((r.subject_id, r.relation, [r.object_id]))

    clauses: list[str] = []
    chain_end: int | None = None
    last_subject: int | None = None
    used: set[int] = set()
    for subject_id, relation, object_ids in groups:
        subj = by_id[subject_id]
        targets = " and ".join(noun_phrase(by_id[i]) for i in object_ids)
        if clauses and (chain_end == subject_id or last_subject == subject_id):
            clauses[-1] += f" {relation} {targets}"
        else:
            clauses.append(f"{noun_phrase(subj)} {relation} {targets}")
        last_subject = subject_id
        chain_end = object_ids[-1] if len(object_ids) == 1 else None
        used.add(subject_id)
        used.update(object_ids)

    for o in graph.objects:
        if o.id not in used:
            clauses.append(noun_phrase(o))

    if not clauses and not graph.context:
        return ""
    text = " and ".join(clauses)
    if graph.context:
        text = ", ".join([text] + graph.context) if text else ", ".join(graph.context)
    return text[0].upper() + text[1:] + "."


# ==========================================================================
# Semantic validation: IDs, endpoints, relation types, counts, intent preservation
# ==========================================================================
def validate(data: dict, original_prompt: str | None = None) -> list[str]:
    """Return a list of error strings; empty list means the graph is valid."""
    errors: list[str] = []
    objects = data.get("objects", [])
    rels = data.get("relationships", [])

    ids = [o.get("id") for o in objects]
    if len(ids) != len(set(ids)):
        errors.append("duplicate object ids")
    id_set = set(ids)

    for o in objects:
        if not o.get("name"):
            errors.append(f"object {o.get('id')} has no name")
        c = o.get("count")
        if c is not None and (not isinstance(c, int) or c <= 0):
            errors.append(f"object {o.get('id')} ('{o.get('name')}') has non-positive count {c!r}")
        if not isinstance(o.get("attributes", []), list):
            errors.append(f"object {o.get('id')} attributes must be a list")

    for r in rels:
        if r.get("subject_id") not in id_set or r.get("object_id") not in id_set:
            errors.append(f"relation '{r.get('relation')}' has an unknown endpoint")
        if r.get("subject_id") == r.get("object_id"):
            errors.append(f"relation '{r.get('relation')}' links an object to itself")
        if r.get("type") not in SUPPORTED_RELATIONS:
            errors.append(f"unsupported relation type {r.get('type')!r}")

    if not data.get("refined_prompt"):
        errors.append("refined_prompt is empty")

    # Intent preservation: nothing may be invented that is absent from the user's prompt.
    if original_prompt:
        low = original_prompt.lower()
        for o in objects:
            stem = o["name"].split()[-1][:4]
            if stem not in low:
                errors.append(f"object '{o['name']}' does not appear in the prompt (invented?)")
            for a in o.get("attributes", []):
                if a not in low:
                    errors.append(f"attribute '{a}' of '{o['name']}' does not appear in the prompt (invented?)")
    return errors
