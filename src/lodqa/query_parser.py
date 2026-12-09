from __future__ import annotations

from collections.abc import Iterable
import re

from rdflib import RDF, URIRef, Variable
from rdflib.plugins.sparql.algebra import translateQuery
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue

from .models import QueryPlan, TriplePattern


_UNSUPPORTED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bFILTER\b", re.IGNORECASE), "filter"),
    (re.compile(r"\bUNION\b", re.IGNORECASE), "union"),
    (re.compile(r"\bOPTIONAL\b", re.IGNORECASE), "optional"),
    (re.compile(r"\b(?:COUNT|SUM|AVG|MIN|MAX|GROUP_CONCAT|SAMPLE)\s*\(", re.IGNORECASE), "aggregation"),
    (re.compile(r"\bGROUP\s+BY\b", re.IGNORECASE), "aggregation"),
    (re.compile(r"\bHAVING\b", re.IGNORECASE), "aggregation"),
)


def parse_supported_select(sparql: str) -> QueryPlan:
    """Parse the deliberately small recovery-capable SPARQL subset.

    RDFLib performs syntax parsing and prefix expansion. This function then
    validates the algebra against the supported shape instead of silently
    reducing a complex query to an incorrect one-hop query.
    """

    for pattern, reason in _UNSUPPORTED_PATTERNS:
        if pattern.search(sparql):
            return _unsupported(reason)

    try:
        translated = translateQuery(parseQuery(sparql))
    except Exception as exc:  # RDFLib exposes several parser exception classes.
        return _unsupported(f"parse_error:{type(exc).__name__}")

    if translated.algebra.name != "SelectQuery":
        return _unsupported("not_select")

    projected = tuple(
        str(value)
        for value in (translated.algebra.get("PV") or [])
        if isinstance(value, Variable)
    )
    if len(projected) != 1:
        return _unsupported("single_answer_variable_required")
    answer_variable = projected[0]

    triples = _collect_bgp_triples(translated.algebra)
    type_constraints: list[tuple[str, str]] = []
    relation_triples: list[tuple[object, URIRef, object]] = []
    for subject, predicate, obj in triples:
        if predicate == RDF.type and isinstance(subject, Variable) and isinstance(obj, URIRef):
            type_constraints.append((str(subject), str(obj)))
            continue
        if not isinstance(predicate, URIRef):
            return _unsupported("property_paths_not_supported", answer_variable)
        relation_triples.append((subject, predicate, obj))

    if not 1 <= len(relation_triples) <= 2:
        reason = "three_or_more_hops" if len(relation_triples) > 2 else "no_relation_pattern"
        return _unsupported(reason, answer_variable)

    answer_term = Variable(answer_variable)
    constants = {
        term
        for subject, _, obj in relation_triples
        for term in (subject, obj)
        if isinstance(term, URIRef)
    }
    if len(constants) != 1:
        return _unsupported("single_uri_anchor_required", answer_variable)
    anchor = next(iter(constants))

    ordered = _order_path(relation_triples, anchor, answer_term)
    if ordered is None:
        return _unsupported("patterns_not_connected_anchor_to_answer", answer_variable)

    patterns: list[TriplePattern] = []
    directions: list[str] = []
    predicates: list[str] = []
    for subject, predicate, obj, direction in ordered:
        patterns.append(
            TriplePattern(
                subject=_term_text(subject),
                predicate=str(predicate),
                obj=_term_text(obj),
            )
        )
        directions.append(direction)
        predicates.append(str(predicate))

    return QueryPlan(
        answer_variable=answer_variable,
        patterns=tuple(patterns),
        directions=tuple(directions),  # type: ignore[arg-type]
        candidate_path=tuple(predicates),
        supported=True,
        type_constraints=tuple(sorted(type_constraints)),
        source="gold_sparql",
    )


def _collect_bgp_triples(value: object) -> list[tuple[object, object, object]]:
    triples: list[tuple[object, object, object]] = []

    def visit(node: object) -> None:
        if isinstance(node, CompValue):
            if node.name == "BGP":
                triples.extend(node.get("triples") or [])
            for child in node.values():
                visit(child)
        elif isinstance(node, dict):
            for child in node.values():
                visit(child)
        elif isinstance(node, Iterable) and not isinstance(node, (str, bytes)):
            for child in node:
                visit(child)

    visit(value)
    return triples


def _order_path(
    triples: list[tuple[object, URIRef, object]],
    anchor: URIRef,
    answer: Variable,
) -> list[tuple[object, URIRef, object, str]] | None:
    current: object = anchor
    remaining = list(triples)
    ordered: list[tuple[object, URIRef, object, str]] = []

    while remaining:
        choices = []
        for index, (subject, predicate, obj) in enumerate(remaining):
            if subject == current:
                choices.append((index, subject, predicate, obj, "forward", obj))
            if obj == current:
                choices.append((index, subject, predicate, obj, "reverse", subject))
        if len(choices) != 1:
            return None
        index, subject, predicate, obj, direction, next_term = choices[0]
        ordered.append((subject, predicate, obj, direction))
        remaining.pop(index)
        current = next_term

    if current != answer:
        return None
    return ordered


def _term_text(value: object) -> str:
    if isinstance(value, Variable):
        return f"?{value}"
    return str(value)


def _unsupported(reason: str, answer_variable: str | None = None) -> QueryPlan:
    return QueryPlan(
        answer_variable=answer_variable,
        patterns=(),
        directions=(),
        candidate_path=(),
        supported=False,
        unsupported_reason=reason,
        source="gold_sparql",
    )
