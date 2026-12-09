from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Any, Iterable
from urllib.parse import unquote

from .models import EvidenceRecord, GraphFact, GroundedClaim, QueryPlan, TriplePattern


def query_id(question: str, plan: QueryPlan) -> str:
    payload = f"{question}\n{plan.to_dict()}".encode("utf-8")
    return f"query-{hashlib.sha256(payload).hexdigest()[:12]}"


def source_facts_from_bindings(
    question: str,
    plan: QueryPlan,
    bindings: Iterable[dict[str, Any]],
    *,
    source_uri: str,
    source_version: str,
) -> tuple[GraphFact, ...]:
    collected: dict[tuple[str, str, str], GraphFact] = {}
    run_id = query_id(question, plan)
    retrieved_at = _now()
    for binding in bindings:
        for pattern in plan.patterns:
            triple = _resolve_pattern(pattern, binding)
            if triple is None:
                continue
            fact = _source_fact(
                triple,
                source_uri=source_uri,
                source_version=source_version,
                retrieved_at=retrieved_at,
                query_id_value=run_id,
            )
            collected[(fact.subject_uri, fact.predicate_uri, fact.object_uri)] = fact
    return tuple(collected.values())


def source_facts_from_triples(
    question: str,
    plan: QueryPlan,
    triples: Iterable[tuple[str, str, str]],
    *,
    source_uri: str,
    source_version: str,
) -> tuple[GraphFact, ...]:
    run_id = query_id(question, plan)
    retrieved_at = _now()
    return tuple(
        _source_fact(
            triple,
            source_uri=source_uri,
            source_version=source_version,
            retrieved_at=retrieved_at,
            query_id_value=run_id,
        )
        for triple in dict.fromkeys(triples)
        if all(_is_uri(value) for value in triple)
    )


def augmentation_facts(
    question: str,
    plan: QueryPlan,
    claims: Iterable[GroundedClaim],
    evidence: Iterable[EvidenceRecord],
) -> tuple[GraphFact, ...]:
    evidence_by_id = {record.evidence_id: record for record in evidence}
    run_id = query_id(question, plan)
    facts: dict[tuple[str, str, str], GraphFact] = {}
    for claim in claims:
        if (
            claim.status != "auto_confirmed"
            or not _is_uri(claim.subject_uri)
            or not claim.object_uri
            or not _is_uri(claim.object_uri)
        ):
            continue
        records = [
            evidence_by_id[evidence_id]
            for evidence_id in claim.evidence_ids
            if evidence_id in evidence_by_id
        ]
        source_uri = records[0].source_uri if records else ""
        source_version = records[0].source_version if records else ""
        retrieved_at = records[0].retrieved_at if records else _now()
        fact = GraphFact(
            fact_id=_fact_id(claim.subject_uri, claim.predicate_uri, claim.object_uri),
            subject_uri=claim.subject_uri,
            predicate_uri=claim.predicate_uri,
            object_uri=claim.object_uri,
            subject_label=_uri_label(claim.subject_uri),
            predicate_label=_uri_label(claim.predicate_uri),
            object_label=claim.answer_text or claim.object_text or _uri_label(claim.object_uri),
            source_kind="augmentation",
            source_uri=source_uri,
            source_version=source_version,
            retrieved_at=retrieved_at,
            evidence_ids=claim.evidence_ids,
            grounding_status=claim.status,
            query_id=run_id,
        )
        facts[(fact.subject_uri, fact.predicate_uri, fact.object_uri)] = fact
    return tuple(facts.values())


def merge_graph_facts(*groups: Iterable[GraphFact]) -> tuple[GraphFact, ...]:
    merged: dict[tuple[str, str, str, str], GraphFact] = {}
    for facts in groups:
        for fact in facts:
            key = (
                fact.subject_uri,
                fact.predicate_uri,
                fact.object_uri,
                fact.source_kind,
            )
            merged[key] = fact
    return tuple(merged.values())


def _resolve_pattern(
    pattern: TriplePattern, binding: dict[str, Any]
) -> tuple[str, str, str] | None:
    subject = _resolve_term(pattern.subject, binding)
    obj = _resolve_term(pattern.obj, binding)
    if not subject or not obj or not _is_uri(subject) or not _is_uri(obj):
        return None
    return subject, pattern.predicate, obj


def _resolve_term(value: str, binding: dict[str, Any]) -> str | None:
    if _is_uri(value):
        return value
    if not value.startswith("?"):
        return None
    bound = binding.get(value[1:])
    if not isinstance(bound, dict):
        return None
    resolved = bound.get("value")
    return resolved if isinstance(resolved, str) else None


def _source_fact(
    triple: tuple[str, str, str],
    *,
    source_uri: str,
    source_version: str,
    retrieved_at: str,
    query_id_value: str,
) -> GraphFact:
    subject, predicate, obj = triple
    return GraphFact(
        fact_id=_fact_id(subject, predicate, obj),
        subject_uri=subject,
        predicate_uri=predicate,
        object_uri=obj,
        subject_label=_uri_label(subject),
        predicate_label=_uri_label(predicate),
        object_label=_uri_label(obj),
        source_kind="source_kg",
        source_uri=source_uri,
        source_version=source_version,
        retrieved_at=retrieved_at,
        grounding_status="existing",
        query_id=query_id_value,
    )


def _fact_id(subject: str, predicate: str, obj: str) -> str:
    digest = hashlib.sha256(f"{subject}\n{predicate}\n{obj}".encode("utf-8")).hexdigest()
    return f"fact-{digest[:16]}"


def _is_uri(value: str) -> bool:
    return value.startswith(("http://", "https://"))


def _uri_label(uri: str) -> str:
    return unquote(uri.rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1]).replace(
        "_", " "
    )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
