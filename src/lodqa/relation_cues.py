from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol
import unicodedata

from .models import RelationCue


_WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", flags=re.UNICODE)
_BOUNDARY_WORDS = {
    "and",
    "as",
    "at",
    "by",
    "for",
    "from",
    "in",
    "of",
    "on",
    "or",
    "that",
    "than",
    "to",
    "when",
    "where",
    "which",
    "who",
    "whose",
    "with",
}
_DROP_WORDS = {
    "a",
    "an",
    "are",
    "did",
    "do",
    "does",
    "has",
    "have",
    "how",
    "is",
    "it",
    "its",
    "the",
    "this",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "whom",
}


class RelationCueExtractor(Protocol):
    def extract(self, question: str, *, entity_label: str = "") -> tuple[RelationCue, ...]:
        ...


@dataclass(frozen=True)
class ClauseRelationCueExtractor:
    """Extract at most two generic relation spans without predicate templates.

    The fallback is deliberately deterministic. It keeps original character
    offsets, removes the linked entity mention, and treats relative words,
    conjunctions and prepositions as possible clause boundaries. A dependency
    parser can later implement the same protocol without changing the planner.
    """

    max_cues: int = 2

    def extract(self, question: str, *, entity_label: str = "") -> tuple[RelationCue, ...]:
        linked_spans = entity_spans(question, entity_label)
        tokens = [
            (match.group(0), match.start(), match.end())
            for match in _WORD.finditer(question)
            if not _inside_any(match.start(), match.end(), linked_spans)
        ]
        groups: list[list[tuple[str, int, int]]] = []
        current: list[tuple[str, int, int]] = []
        for token in tokens:
            normalized = token[0].casefold().removesuffix("'s")
            if normalized in _BOUNDARY_WORDS:
                _finish_group(groups, current)
                current = []
                continue
            if normalized in _DROP_WORDS or not normalized:
                continue
            current.append(token)
        _finish_group(groups, current)

        candidates = [
            RelationCue(
                text=question[group[0][1] : group[-1][2]].strip(),
                start=group[0][1],
                end=group[-1][2],
                role="clause",
            )
            for group in groups
            if any(_informative(token[0]) for token in group)
        ]
        if not candidates:
            stripped = question.strip()
            if not stripped:
                return ()
            start = question.index(stripped)
            return (RelationCue(stripped, start, start + len(stripped), "fallback"),)

        if len(candidates) <= self.max_cues:
            return tuple(candidates)

        if self.max_cues == 1:
            return (candidates[0],)

        # Nested questions normally expose the answer-side relation near the
        # beginning and the anchor-side relation near the end. Selecting only
        # the longest spans loses short but decisive heads such as ``state`` in
        # "the state of the administrative region where X is located". Keep
        # both boundary views and use any remaining capacity for informative
        # interior spans. This is positional and relation-independent.
        selected = [candidates[0], candidates[-1]]
        if self.max_cues > 2:
            interior = sorted(
                candidates[1:-1],
                key=lambda cue: (-len(_WORD.findall(cue.text)), cue.start),
            )
            selected[1:1] = interior[: self.max_cues - 2]
        return tuple(dict.fromkeys(selected))


def _finish_group(
    groups: list[list[tuple[str, int, int]]],
    group: list[tuple[str, int, int]],
) -> None:
    if group:
        groups.append(group[:])


def entity_spans(question: str, entity_label: str) -> tuple[tuple[int, int], ...]:
    normalized = " ".join(entity_label.replace("_", " ").split())
    if not normalized:
        return ()
    variants = tuple(
        dict.fromkeys(
            value.strip()
            for value in (
                normalized,
                re.sub(r"\s*\([^)]*\)\s*$", "", normalized),
            )
            if value.strip()
        )
    )
    spans = [
        (match.start(), match.end())
        for variant in variants
        for match in re.finditer(
            rf"{re.escape(variant)}(?:'s)?",
            question,
            flags=re.IGNORECASE,
        )
    ]
    if spans:
        return _merge_spans(spans)

    question_tokens = [
        (_normalize_token(match.group(0)), match.start(), match.end())
        for match in _WORD.finditer(question)
    ]
    label_tokens = [
        _normalize_token(match.group(0)) for match in _WORD.finditer(variants[-1])
    ]
    minimum = 1 if len(label_tokens) == 1 and len(label_tokens[0]) >= 4 else 2
    for width in range(len(label_tokens), minimum - 1, -1):
        found = []
        for label_start in range(len(label_tokens) - width + 1):
            needle = label_tokens[label_start : label_start + width]
            for question_start in range(len(question_tokens) - width + 1):
                if [
                    token for token, _, _ in question_tokens[question_start : question_start + width]
                ] == needle:
                    found.append(
                        (
                            question_tokens[question_start][1],
                            question_tokens[question_start + width - 1][2],
                        )
                    )
        if found:
            return _merge_spans(found)
    return ()


def strip_entity_mention(question: str, entity_label: str) -> str:
    value = question
    for start, end in reversed(entity_spans(question, entity_label)):
        value = f"{value[:start]} {value[end:]}"
    return " ".join(value.split())


def _normalize_token(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(
        character for character in decomposed if not unicodedata.combining(character)
    ).casefold()


def _merge_spans(spans: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _inside_any(start: int, end: int, spans: tuple[tuple[int, int], ...]) -> bool:
    return any(start >= left and end <= right for left, right in spans)


def _informative(token: str) -> bool:
    normalized = token.casefold().removesuffix("'s")
    return len(normalized) > 1 and normalized not in _DROP_WORDS
