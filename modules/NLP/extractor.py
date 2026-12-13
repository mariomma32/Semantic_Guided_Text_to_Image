"""extractor.py - rule-based + spaCy extraction: entities, attributes, counts, relations.

CPU only. No LLM. Uses en_core_web_sm for POS tagging and dependency parsing,
and deterministic rules for normalisation (proposal §04: "team-owned logic").
"""
from __future__ import annotations

from .output import COLORS, PLURALIA_TANTUM, VAGUE_QUANTITY, Relationship, SceneGraph, SceneObject

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "single": 1, "zero": 0,
}
NEGATIONS = {"no", "not", "without", "never", "n't", "none"}
# Spatial words we do not model: never drop them silently, tell the user they are not enforced.
UNSUPPORTED_RELATION_WORDS = {"between", "among", "amongst", "across", "along", "around", "opposite", "against", "beyond"}

# Nouns that describe the picture / location in the picture, not a physical object to detect.
POSITION_NOUNS = {
    "front", "side", "top", "left", "right", "middle", "background", "foreground", "center",
    "centre", "edge", "corner", "back", "bottom",
}
SCENE_NOUNS = {
    "photograph", "photo", "photography", "picture", "image", "render", "shot", "scene", "view",
    "sunset", "sunrise", "night", "day", "morning", "evening", "afternoon", "dusk", "dawn",
    "lighting",
}
STOP_NOUNS = POSITION_NOUNS | SCENE_NOUNS

# (words, canonical type) - longest first so "on top of" wins over "on".
RELATION_PHRASES: list[tuple[tuple[str, ...], str]] = sorted(
    [
        (("to", "the", "left", "of"), "left_of"),
        (("on", "the", "left", "side", "of"), "left_of"),
        (("on", "the", "left", "of"), "left_of"),
        (("at", "the", "left", "of"), "left_of"),
        (("left", "of"), "left_of"),
        (("to", "the", "right", "of"), "right_of"),
        (("on", "the", "right", "side", "of"), "right_of"),
        (("on", "the", "right", "of"), "right_of"),
        (("at", "the", "right", "of"), "right_of"),
        (("right", "of"), "right_of"),
        (("on", "top", "of"), "on"),
        (("above",), "above"),
        (("over",), "above"),
        (("below",), "below"),
        (("under",), "below"),
        (("underneath",), "below"),
        (("beneath",), "below"),
        (("next", "to"), "next_to"),
        (("beside",), "next_to"),
        (("near",), "near"),
        (("close", "to"), "near"),
        (("in", "front", "of"), "in_front_of"),
        (("behind",), "behind"),
        (("inside",), "in"),
        (("on",), "on"),
        (("in",), "in"),
    ],
    key=lambda p: -len(p[0]),
)


DEFINITE_DETERMINERS = {"the", "this", "that", "these", "those"}


def _to_int(tok) -> int | None:
    text = tok.lower_
    if text.isdigit():
        return int(text)
    return NUMBER_WORDS.get(text)


class SceneExtractor:
    def __init__(self, nlp):
        self.nlp = nlp

    # ------------------------------------------------------------------ public
    def extract(self, prompt: str) -> SceneGraph:
        doc = self.nlp(prompt.strip())
        graph = SceneGraph()

        self._check_negation(doc, graph)
        heads = self._object_heads(doc, graph)
        removed: set[int] = set()

        for tok in heads:
            obj = self._build_object(tok, len(graph.objects) + 1, graph, removed)
            if obj is None:
                continue
            earlier = self._find_earlier_mention(tok, obj, graph)
            if earlier is not None:                     # "a robot ... the robot" -> one object
                self._merge_mention(earlier, obj)
                self._head_to_obj[tok.i] = earlier
                continue
            graph.objects.append(obj)
            self._head_to_obj[tok.i] = obj

        self._extract_relations(doc, graph)
        if not graph.objects:
            graph.warnings.append("no concrete objects found in the prompt")
            graph.needs_clarification = True
        graph.warnings = list(dict.fromkeys(graph.warnings))      # remove repeated warnings
        return graph

    # ------------------------------------------------------- repeated mentions
    @staticmethod
    def _is_definite(tok) -> bool:
        return any(c.dep_ == "det" and c.lower_ in DEFINITE_DETERMINERS for c in tok.children)

    def _find_earlier_mention(self, tok, obj: SceneObject, graph: SceneGraph):
        """A definite mention ("the robot") refers back to the same object mentioned earlier
        ("a robot"), unless both carry different colours (then they are different objects)."""
        if not self._is_definite(tok):
            return None
        colors = {a for a in obj.attributes if a in COLORS}
        for earlier in reversed(graph.objects):
            if earlier.name != obj.name:
                continue
            earlier_colors = {a for a in earlier.attributes if a in COLORS}
            if colors and earlier_colors and colors != earlier_colors:
                continue
            return earlier
        return None

    @staticmethod
    def _merge_mention(earlier: SceneObject, mention: SceneObject) -> None:
        for a in mention.attributes:
            if a not in earlier.attributes:
                earlier.attributes.append(a)
        colors = [a for a in earlier.attributes if a in COLORS]
        earlier.color = colors[0] if len(colors) == 1 else None

    # --------------------------------------------------------------- internals
    def _check_negation(self, doc, graph: SceneGraph) -> None:
        for tok in doc:
            if tok.lower_ in NEGATIONS or tok.dep_ == "neg":
                graph.warnings.append(
                    f"negation '{tok.text}' detected; negation is not supported and was not enforced"
                )
                return

    def _object_heads(self, doc, graph: SceneGraph) -> list:
        self._head_to_obj: dict[int, SceneObject] = {}
        heads = []
        for tok in doc:
            if tok.pos_ not in ("NOUN", "PROPN"):
                continue
            # compound modifiers belong to their head noun ("traffic light")
            if tok.dep_ == "compound" and tok.head.pos_ in ("NOUN", "PROPN") and tok.lower_ not in COLORS:
                continue
            if tok.lower_ in POSITION_NOUNS:
                continue                      # part of a relation phrase ("to the left of")
            if self._is_negated(tok):         # "without cars" / "no dog": must NOT become a required object
                self._add_negated_context(tok, graph)
                continue
            if tok.lower_ in SCENE_NOUNS:
                self._add_context(tok, graph)
                continue
            heads.append(tok)
        return heads

    @staticmethod
    def _is_negated(tok) -> bool:
        for _ in range(4):
            if tok.dep_ == "pobj" and tok.head.lower_ == "without":
                return True
            if any(c.dep_ == "neg" or (c.dep_ == "det" and c.lower_ == "no") for c in tok.children):
                return True
            if tok.dep_ == "conj" and tok.head.pos_ in ("NOUN", "PROPN"):
                tok = tok.head                # "without cars and trees": trees is negated too
                continue
            return False
        return False

    def _add_negated_context(self, tok, graph: SceneGraph) -> None:
        mods = [c.lower_ for c in tok.lefts if c.dep_ in ("amod", "compound", "nummod")]
        words = " ".join(mods + [tok.lower_])
        head = tok
        for _ in range(4):
            if head.dep_ == "pobj" and head.head.lower_ == "without":
                text = f"without {words}"
                break
            if head.dep_ == "conj":
                head = head.head
                continue
            text = f"no {words}"
            break
        else:
            text = f"no {words}"
        if text not in graph.context:
            graph.context.append(text)

    def _add_context(self, tok, graph: SceneGraph) -> None:
        words = [c.lower_ for c in tok.lefts if c.dep_ in ("amod", "compound")] + [tok.lower_]
        text = " ".join(words)
        if tok.dep_ == "pobj" and tok.head.pos_ == "ADP":
            text = f"{tok.head.lower_} {text}"
        if text not in graph.context:
            graph.context.append(text)

    def _build_object(self, tok, new_id: int, graph: SceneGraph, removed: set[int]) -> SceneObject | None:
        compounds = [c.lower_ for c in tok.lefts if c.dep_ == "compound" and c.lower_ not in COLORS
                     and c.pos_ in ("NOUN", "PROPN")]
        base = tok.lower_ if tok.lower_ in PLURALIA_TANTUM else tok.lemma_.lower()
        name = " ".join(compounds + [base])
        surface = " ".join(compounds + [tok.lower_])

        attributes: list[str] = []
        vague = False

        def add_attr(t):
            w = t.lower_
            if w in VAGUE_QUANTITY:
                return True
            if _to_int(t) is not None and t.dep_ in ("nummod", "det", "quantmod"):
                return False
            if w not in attributes:
                attributes.append(w)
            return False

        for c in tok.children:
            if c.dep_ == "amod" or (c.dep_ == "compound" and c.lower_ in COLORS):
                if c.lower_ in NUMBER_WORDS or c.like_num:
                    continue
                vague |= add_attr(c)
                for conj in c.conjuncts:
                    if conj.i != c.i and conj.pos_ == "ADJ":
                        vague |= add_attr(conj)
        # predicative adjective: "the car is red"
        if tok.dep_ == "nsubj" and tok.head.lemma_ == "be":
            for c in tok.head.children:
                if c.dep_ == "acomp":
                    vague |= add_attr(c)
                    for conj in c.conjuncts:
                        if conj.i != c.i and conj.pos_ == "ADJ":
                            vague |= add_attr(conj)

        colors = [a for a in attributes if a in COLORS]
        color = colors[0] if len(colors) == 1 else None
        if len(colors) > 1:
            graph.warnings.append(f"'{name}' has several colours {colors}; colour left unconstrained")

        count = self._count(tok, name, vague, graph)
        if count is None:
            q = [c.lower_ for c in tok.lefts if c.lower_ in VAGUE_QUANTITY]
            surface = " ".join(q + [surface])
        return SceneObject(id=new_id, name=name, attributes=attributes, count=count,
                           color=color, surface=surface)

    def _count(self, tok, name: str, vague: bool, graph: SceneGraph) -> int | None:
        for c in tok.children:
            if c.dep_ in ("nummod", "det", "amod", "quantmod") and _to_int(c) is not None:
                return _to_int(c)
        if tok.lower_ in PLURALIA_TANTUM:               # "jeans" = one item unless a number is given
            return 1
        if vague or any(c.lower_ in VAGUE_QUANTITY for c in tok.children):
            graph.warnings.append(f"vague quantity for '{name}'; exact count not enforced")
            return None
        if tok.tag_ in ("NNS", "NNPS"):
            graph.warnings.append(f"plural '{tok.text}' without an explicit number; count not enforced")
            return None
        return 1

    # --------------------------------------------------------------- relations
    def _extract_relations(self, doc, graph: SceneGraph) -> None:
        for tok in doc:
            if tok.lower_ in UNSUPPORTED_RELATION_WORDS and tok.pos_ in ("ADP", "ADV"):
                graph.warnings.append(f"relation '{tok.text}' is not supported; it was not enforced")
        self._spatial_tokens: set[int] = set()
        self._extract_spatial(doc, graph)
        self._extract_verb_relations(doc, graph)
        self._extract_noun_prepositions(doc, graph)
        graph.relationships.sort(key=lambda r: r.pos)          # same order as in the user's text

    def _add_relation(self, graph: SceneGraph, subj: SceneObject, text: str, obj: SceneObject, rtype: str, pos: int = 0) -> None:
        if subj.id == obj.id:
            return
        for r in graph.relationships:
            if (r.subject_id, r.object_id, r.type, r.relation) == (subj.id, obj.id, rtype, text):
                return
        graph.relationships.append(Relationship(
            subject=subj.name, relation=text, object=obj.name, type=rtype,
            subject_id=subj.id, object_id=obj.id, pos=pos,
        ))

    def _objects_of(self, tokens) -> list[SceneObject]:
        """Objects for these head tokens plus the tokens they are coordinated with ("a cat and a dog")."""
        found: list[SceneObject] = []
        for t in tokens:
            for cand in [t, *t.conjuncts]:
                o = self._head_to_obj.get(cand.i)
                if o is not None and o not in found:
                    found.append(o)
        return found

    # ---- spatial phrases: "to the left of", "next to", "inside", ...
    def _extract_spatial(self, doc, graph: SceneGraph) -> None:
        n = len(doc)
        i = 0
        while i < n:
            match = self._match_phrase(doc, i)
            if match is None:
                i += 1
                continue
            length, rtype = match
            j = i + length
            if length == 1 and doc[i].pos_ not in ("ADP", "ADV"):
                i += 1
                continue
            self._spatial_tokens.update(range(i, j))

            subjects, by_dependency = self._spatial_subjects(doc, i)
            targets = self._spatial_objects(doc, j)
            if not subjects or not targets:
                graph.warnings.append(
                    f"relation '{doc[i:j].text}' could not be attached to two objects; ignored"
                )
                graph.needs_clarification = True
                i = j
                continue

            start = i                          # keep a directly preceding verb: "sitting next to"
            if i > 0 and doc[i - 1].pos_ == "VERB" and doc[i - 1].dep_ not in ("amod", "compound"):
                start = i - 1
            text = doc[start:j].text.lower()

            for s_obj in subjects:
                for t_obj in targets:
                    self._add_relation(graph, s_obj, text, t_obj, rtype, pos=start)
            if not by_dependency:
                self._flag_attachment_ambiguity(doc, subjects[0], text, graph)
            i = j

    @staticmethod
    def _match_phrase(doc, i):
        for words, rtype in RELATION_PHRASES:
            span = doc[i:i + len(words)]
            if len(span) == len(words) and tuple(t.lower_ for t in span) == words:
                return len(words), rtype
        return None

    def _verb_subjects(self, verb, depth: int = 0) -> list[SceneObject]:
        """Who performs this verb: its grammatical subject (and coordinated subjects), or the noun it modifies."""
        subs = self._objects_of([c for c in verb.children if c.dep_ in ("nsubj", "nsubjpass")])
        if subs:
            return subs
        if verb.dep_ in ("acl", "relcl") and verb.head.i in self._head_to_obj:
            return [self._head_to_obj[verb.head.i]]
        if verb.dep_ == "conj" and depth < 4 and verb.head.pos_ in ("VERB", "AUX"):
            return self._verb_subjects(verb.head, depth + 1)
        return []

    def _spatial_subjects(self, doc, i: int):
        """(subjects, found_by_dependency). Dependency parse first, nearest-object-before as a fallback."""
        h = doc[i].head
        for _ in range(6):
            if h.i in self._head_to_obj and h.i != i:
                # a modifier after a coordination ("a cat and a dog next to a tree") may belong
                # to the last noun only or to the whole group: take the parser's choice but flag it
                grouped = any(c.i in self._head_to_obj for c in h.conjuncts) or \
                    (h.dep_ == "conj" and h.head.i in self._head_to_obj)
                return [self._head_to_obj[h.i]], not grouped
            if h.lower_ in POSITION_NOUNS:             # parser attached it to "left"/"top": unreliable
                break
            if h.pos_ in ("VERB", "AUX"):
                subs = self._verb_subjects(h)
                if subs:
                    return subs, True
                break
            if h.head.i == h.i:
                break
            h = h.head
        cands = [(k, o) for k, o in self._head_to_obj.items() if k < i]
        return ([max(cands, key=lambda c: c[0])[1]], False) if cands else ([], False)

    def _spatial_objects(self, doc, j: int) -> list[SceneObject]:
        last = doc[j - 1]
        pobjs = [c for c in last.children if c.dep_ in ("pobj", "pcomp")]
        found = self._objects_of(pobjs)
        if found:
            return found
        cands = [(k, o) for k, o in self._head_to_obj.items() if k >= j]
        return [min(cands, key=lambda c: c[0])[1]] if cands else []

    # ---- action relations: "wearing", "holding", "looks at", "displaying", ...
    def _extract_verb_relations(self, doc, graph: SceneGraph) -> None:
        for v in doc:
            if v.pos_ != "VERB" or v.dep_ in ("amod", "compound"):
                continue
            subjects = self._verb_subjects(v)
            if not subjects:
                continue
            particle = [c.lower_ for c in v.children if c.dep_ == "prt"]
            verb_text = " ".join([v.lower_] + particle)
            targets: list[tuple[str, SceneObject]] = []
            for c in v.children:
                if c.dep_ in ("dobj", "obj"):
                    targets += [(verb_text, o) for o in self._objects_of([c])]
                elif c.dep_ == "prep" and c.i not in self._spatial_tokens:
                    pobjs = [g for g in c.children if g.dep_ == "pobj"]
                    targets += [(f"{verb_text} {c.lower_}", o) for o in self._objects_of(pobjs)]
            targets += self._misattached_coordinated_objects(doc, v, subjects, verb_text)
            for s_obj in subjects:
                for text, t_obj in targets:
                    self._add_relation(graph, s_obj, text, t_obj, "action", pos=v.i)

    def _misattached_coordinated_objects(self, doc, v, subjects, verb_text):
        """Small-model parse repair: "a woman holding a baby and a bag" -> spaCy sometimes attaches "bag"
        to the subject (appos). A noun phrase introduced by "and" right after the verb's object,
        but hanging on the verb's subject, is really another object of that verb."""
        if not any(c.dep_ in ("dobj", "obj") for c in v.children):
            return []
        subject_tokens = {i for i, o in self._head_to_obj.items() if o in subjects}
        extra = []
        for t in doc:
            if t.dep_ == "appos" and t.i > v.i and t.head.i in subject_tokens and t.i in self._head_to_obj:
                k = t.left_edge.i - 1
                if k > v.i and doc[k].lower_ == "and":
                    extra.append((verb_text, self._head_to_obj[t.i]))
        return extra

    # ---- noun + preposition: "a map of Mars", "a man with a hat"
    def _extract_noun_prepositions(self, doc, graph: SceneGraph) -> None:
        for p in doc:
            if p.dep_ != "prep" or p.lower_ not in ("of", "with") or p.i in self._spatial_tokens:
                continue
            subj = self._head_to_obj.get(p.head.i)
            if subj is None:
                continue
            for t_obj in self._objects_of([c for c in p.children if c.dep_ == "pobj"]):
                self._add_relation(graph, subj, p.lower_, t_obj, p.lower_, pos=p.i)

    def _flag_attachment_ambiguity(self, doc, subj: SceneObject, rel_text: str, graph: SceneGraph) -> None:
        for i, o in self._head_to_obj.items():
            if o.id == subj.id:
                siblings = [c for c in doc[i].conjuncts if c.i != i and c.i in self._head_to_obj]
                if siblings:
                    names = ", ".join(self._head_to_obj[c.i].name for c in siblings)
                    graph.warnings.append(
                        f"ambiguous attachment: '{rel_text}' was applied to '{subj.name}' only; "
                        f"it may also apply to: {names}"
                    )
                    graph.needs_clarification = True
