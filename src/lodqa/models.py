from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional


@dataclass(frozen=True)
class Triple:
    subject: str
    predicate: str
    obj: str


@dataclass(frozen=True)
class TriplePattern:
    subject: str
    predicate: str
    obj: str

    def is_variable(self, value: str) -> bool:
        return value.startswith("?")


@dataclass(frozen=True)
class NormalizedQuery:
    original_question: str
    sparql: str
    patterns: tuple[TriplePattern, ...]
    entity_uri: str
    relation_chain: tuple[str, ...]

    def primary_result_key(self) -> str | None:
        if not self.patterns:
            return None
        result_key = self.patterns[-1].obj
        if not result_key.startswith("?"):
            return None
        return result_key.lstrip("?")


@dataclass(frozen=True)
class CandidateEvidence:
    candidate: str
    sentence: str
    similarity: float
    full_place_expression: Optional[str] = None
    anchor_target: Optional[str] = None
    place_qualifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class Answer:
    question: str
    entity_uri: str
    relation_chain: tuple[str, ...]
    answer_text: str
    answer_uri: Optional[str]
    evidence: Optional[CandidateEvidence]
    used_augmentation: bool
    raw_candidates: tuple[str, ...]
    grounding_method: Optional[str] = None
    grounding_status: Optional[str] = None
    candidate_uris: tuple[str, ...] = ()
    grounding_candidates: tuple[dict, ...] = ()

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "entity_uri": self.entity_uri,
            "relation_chain": list(self.relation_chain),
            "answer_text": self.answer_text,
            "answer_uri": self.answer_uri,
            "evidence": None
            if self.evidence is None
            else {
                "candidate": self.evidence.candidate,
                "sentence": self.evidence.sentence,
                "similarity": self.evidence.similarity,
                "full_place_expression": self.evidence.full_place_expression,
                "anchor_target": self.evidence.anchor_target,
                "place_qualifiers": list(self.evidence.place_qualifiers),
            },
            "used_augmentation": self.used_augmentation,
            "raw_candidates": list(self.raw_candidates),
            "grounding_method": self.grounding_method,
            "grounding_status": self.grounding_status,
            "candidate_uris": list(self.candidate_uris),
            "grounding_candidates": list(self.grounding_candidates),
        }


@dataclass(frozen=True)
class CandidateResult:
    candidate: str
    sentence: str
    similarity: float


@dataclass(frozen=True)
class SparqlResult:
    bindings: tuple[dict, ...]

    def values(self, key: str) -> Iterable[str]:
        for binding in self.bindings:
            if key in binding:
                yield binding[key]["value"]

    def primary_values(
        self,
        preferred_key: str = "answer",
        fallback_to_first: bool = True,
    ) -> tuple[str, ...]:
        values: list[str] = []
        for binding in self.bindings:
            if preferred_key in binding:
                value = binding[preferred_key].get("value")
                if isinstance(value, str) and value.strip():
                    values.append(value.strip())
                continue
            if not fallback_to_first:
                continue
            if not binding:
                continue
            first = next(iter(binding.values()))
            if isinstance(first, dict):
                value = first.get("value")
                if isinstance(value, str) and value.strip():
                    values.append(value.strip())
        return tuple(values)


ClaimStatus = Literal[
    "auto_confirmed",
    "review_required",
    "ungrounded",
    "rejected",
]

FailureState = Literal[
    "baseline_answer",
    "recovered",
    "no_evidence",
    "source_error",
    "review_required",
    "ungrounded",
    "unsupported",
]


@dataclass(frozen=True)
class EquivalentPropertyProvenance:
    """Source record for an ontology-level equivalent-property assertion."""

    property_uri: str
    source_adapter_id: str
    source_uri: str = ""
    source_revision: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "property_uri": self.property_uri,
            "source_adapter_id": self.source_adapter_id,
            "source_uri": self.source_uri,
            "source_revision": self.source_revision,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EquivalentPropertyProvenance":
        return cls(
            property_uri=str(value["property_uri"]),
            source_adapter_id=str(value.get("source_adapter_id") or ""),
            source_uri=str(value.get("source_uri") or ""),
            source_revision=str(value.get("source_revision") or ""),
        )


@dataclass(frozen=True)
class RelationProfile:
    """Versioned ontology metadata used by the relation planner.

    Labels are represented as ``(language, text)`` pairs so the serialized
    contract stays deterministic across Python versions and JSON writers.
    """

    predicate_uri: str
    labels: tuple[tuple[str, str], ...] = ()
    comments: tuple[tuple[str, str], ...] = ()
    domain_uri: str | None = None
    range_uri: str | None = None
    equivalent_properties: tuple[str, ...] = ()
    ontology_snapshot_id: str = ""
    ontology_id: str = ""
    source_adapter_id: str = "dbpedia"
    equivalent_property_provenance: tuple[EquivalentPropertyProvenance, ...] = ()

    def search_text(self) -> str:
        values = [text for _, text in (*self.labels, *self.comments)]
        return " ".join(values)

    def preferred_label(self, language: str = "en") -> str:
        for lang, text in self.labels:
            if lang == language:
                return text
        return self.labels[0][1] if self.labels else self.predicate_uri.rsplit("/", 1)[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate_uri": self.predicate_uri,
            "labels": [{"language": lang, "text": text} for lang, text in self.labels],
            "comments": [
                {"language": lang, "text": text} for lang, text in self.comments
            ],
            "domain_uri": self.domain_uri,
            "range_uri": self.range_uri,
            "equivalent_properties": list(self.equivalent_properties),
            "ontology_snapshot_id": self.ontology_snapshot_id,
            "ontology_id": self.ontology_id,
            "source_adapter_id": self.source_adapter_id,
            "equivalent_property_provenance": [
                item.to_dict() for item in self.equivalent_property_provenance
            ],
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RelationProfile":
        def language_pairs(key: str) -> tuple[tuple[str, str], ...]:
            pairs = []
            for item in value.get(key, []) or []:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    pairs.append((str(item.get("language") or ""), item["text"]))
            return tuple(pairs)

        return cls(
            predicate_uri=str(value["predicate_uri"]),
            labels=language_pairs("labels"),
            comments=language_pairs("comments"),
            domain_uri=value.get("domain_uri"),
            range_uri=value.get("range_uri"),
            equivalent_properties=tuple(value.get("equivalent_properties", []) or []),
            ontology_snapshot_id=str(value.get("ontology_snapshot_id") or ""),
            ontology_id=str(value.get("ontology_id") or ""),
            source_adapter_id=str(value.get("source_adapter_id") or "dbpedia"),
            equivalent_property_provenance=tuple(
                EquivalentPropertyProvenance.from_dict(item)
                for item in value.get("equivalent_property_provenance", []) or []
                if isinstance(item, dict) and item.get("property_uri")
            ),
        )


@dataclass(frozen=True)
class RelationCue:
    """Relation-bearing text span retained from the original question."""

    text: str
    start: int
    end: int
    role: str = "clause"

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "role": self.role,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "RelationCue":
        return cls(
            text=str(value.get("text") or ""),
            start=int(value.get("start") or 0),
            end=int(value.get("end") or 0),
            role=str(value.get("role") or "clause"),
        )


@dataclass(frozen=True)
class QueryPlan:
    """Supported one/two-hop query shape or a conservative abstention."""

    answer_variable: str | None
    patterns: tuple[TriplePattern, ...]
    directions: tuple[Literal["forward", "reverse"], ...]
    candidate_path: tuple[str, ...]
    mapping_score: float = 0.0
    retrieval_score: float = 0.0
    alternatives: tuple[tuple[str, float], ...] = ()
    supported: bool = True
    unsupported_reason: str | None = None
    type_constraints: tuple[tuple[str, str], ...] = ()
    source: Literal["gold_sparql", "ontology_planner"] = "ontology_planner"
    relation_cues: tuple[RelationCue, ...] = ()
    edge_scores: tuple[dict[str, float], ...] = ()
    rerank_score: float = 0.0
    direction_score: float = 0.0
    path_confidence: float = 0.0
    calibration_profile_id: str = ""
    source_adapter_id: str = "dbpedia"
    confidence_features: dict[str, float] = field(default_factory=dict)

    @property
    def hop_count(self) -> int:
        return len(self.patterns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_variable": self.answer_variable,
            "patterns": [
                {"subject": p.subject, "predicate": p.predicate, "object": p.obj}
                for p in self.patterns
            ],
            "directions": list(self.directions),
            "candidate_path": list(self.candidate_path),
            "mapping_score": self.mapping_score,
            "retrieval_score": self.retrieval_score,
            "alternatives": [
                {"path": path, "score": score} for path, score in self.alternatives
            ],
            "supported": self.supported,
            "unsupported_reason": self.unsupported_reason,
            "type_constraints": [
                {"variable": variable, "type_uri": type_uri}
                for variable, type_uri in self.type_constraints
            ],
            "source": self.source,
            "hop_count": self.hop_count,
            "relation_cues": [cue.to_dict() for cue in self.relation_cues],
            "edge_scores": list(self.edge_scores),
            "rerank_score": self.rerank_score,
            "direction_score": self.direction_score,
            "path_confidence": self.path_confidence,
            "calibration_profile_id": self.calibration_profile_id,
            "source_adapter_id": self.source_adapter_id,
            "confidence_features": self.confidence_features,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "QueryPlan":
        """Restore a frozen plan without reparsing or replanning the question."""

        patterns = tuple(
            TriplePattern(
                subject=str(pattern["subject"]),
                predicate=str(pattern["predicate"]),
                obj=str(pattern["object"]),
            )
            for pattern in value.get("patterns", []) or []
            if isinstance(pattern, dict)
            and all(key in pattern for key in ("subject", "predicate", "object"))
        )
        alternatives = tuple(
            (str(item.get("path") or ""), float(item.get("score") or 0.0))
            for item in value.get("alternatives", []) or []
            if isinstance(item, dict)
        )
        type_constraints = tuple(
            (str(item["variable"]), str(item["type_uri"]))
            for item in value.get("type_constraints", []) or []
            if isinstance(item, dict)
            and item.get("variable")
            and item.get("type_uri")
        )
        return cls(
            answer_variable=(
                str(value["answer_variable"])
                if value.get("answer_variable") is not None
                else None
            ),
            patterns=patterns,
            directions=tuple(value.get("directions", []) or []),
            candidate_path=tuple(value.get("candidate_path", []) or []),
            mapping_score=float(value.get("mapping_score") or 0.0),
            retrieval_score=float(value.get("retrieval_score") or 0.0),
            alternatives=alternatives,
            supported=bool(value.get("supported", True)),
            unsupported_reason=value.get("unsupported_reason"),
            type_constraints=type_constraints,
            source=str(value.get("source") or "ontology_planner"),
            relation_cues=tuple(
                RelationCue.from_dict(item)
                for item in value.get("relation_cues", []) or []
                if isinstance(item, dict)
            ),
            edge_scores=tuple(
                {
                    str(key): float(score)
                    for key, score in item.items()
                    if isinstance(score, (int, float))
                }
                for item in value.get("edge_scores", []) or []
                if isinstance(item, dict)
            ),
            rerank_score=float(value.get("rerank_score") or 0.0),
            direction_score=float(value.get("direction_score") or 0.0),
            path_confidence=float(value.get("path_confidence") or 0.0),
            calibration_profile_id=str(value.get("calibration_profile_id") or ""),
            source_adapter_id=str(value.get("source_adapter_id") or "dbpedia"),
            confidence_features={
                str(key): float(score)
                for key, score in (value.get("confidence_features") or {}).items()
                if isinstance(score, (int, float))
            },
        )


@dataclass(frozen=True)
class EvidenceRecord:
    evidence_id: str
    source_kind: Literal["wikipedia", "medlineplus"]
    source_uri: str
    source_version: str
    retrieved_at: str
    sentence: str
    subject_span: tuple[int, int] | None = None
    relation_span: tuple[int, int] | None = None
    object_span: tuple[int, int] | None = None
    retrieval_method: str = ""
    candidate_surface: str | None = None
    candidate_target: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def span(value: tuple[int, int] | None) -> list[int] | None:
            return list(value) if value else None

        return {
            "evidence_id": self.evidence_id,
            "source_kind": self.source_kind,
            "source_uri": self.source_uri,
            "source_version": self.source_version,
            "retrieved_at": self.retrieved_at,
            "sentence": self.sentence,
            "subject_span": span(self.subject_span),
            "relation_span": span(self.relation_span),
            "object_span": span(self.object_span),
            "retrieval_method": self.retrieval_method,
            "candidate_surface": self.candidate_surface,
            "candidate_target": self.candidate_target,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "EvidenceRecord":
        def span(key: str) -> tuple[int, int] | None:
            raw = value.get(key)
            if not isinstance(raw, (list, tuple)) or len(raw) != 2:
                return None
            return int(raw[0]), int(raw[1])

        return cls(
            evidence_id=str(value["evidence_id"]),
            source_kind=str(value["source_kind"]),
            source_uri=str(value["source_uri"]),
            source_version=str(value.get("source_version") or ""),
            retrieved_at=str(value.get("retrieved_at") or ""),
            sentence=str(value.get("sentence") or ""),
            subject_span=span("subject_span"),
            relation_span=span("relation_span"),
            object_span=span("object_span"),
            retrieval_method=str(value.get("retrieval_method") or ""),
            candidate_surface=value.get("candidate_surface"),
            candidate_target=value.get("candidate_target"),
            metadata=dict(value.get("metadata") or {}),
        )


@dataclass(frozen=True)
class GroundedClaim:
    subject_uri: str
    predicate_uri: str
    object_uri: str | None
    object_text: str
    evidence_ids: tuple[str, ...]
    grounding_method: str | None
    stage_scores: dict[str, float]
    status: ClaimStatus
    rejection_reason: str | None = None
    answer_uri: str | None = None
    answer_text: str | None = None
    aligned_object_uris: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_uri": self.subject_uri,
            "predicate_uri": self.predicate_uri,
            "object_uri": self.object_uri,
            "object_text": self.object_text,
            "evidence_ids": list(self.evidence_ids),
            "grounding_method": self.grounding_method,
            "stage_scores": self.stage_scores,
            "status": self.status,
            "rejection_reason": self.rejection_reason,
            "answer_uri": self.answer_uri,
            "answer_text": self.answer_text,
            "aligned_object_uris": list(self.aligned_object_uris),
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class EntityAlignment:
    """Versioned cross-KG identity alignment used by federated recovery."""

    dbpedia_uri: str | None
    wikidata_uri: str | None
    wikipedia_uri: str | None
    alignment_method: str
    source_revision: str
    confidence: float = 0.0
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dbpedia_uri": self.dbpedia_uri,
            "wikidata_uri": self.wikidata_uri,
            "wikipedia_uri": self.wikipedia_uri,
            "alignment_method": self.alignment_method,
            "source_revision": self.source_revision,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class KnowledgeGraphResult:
    """Baseline result and source status for one KG adapter."""

    adapter_id: str
    answers: tuple[str, ...]
    status: Literal["answer", "empty", "source_error"]
    snapshot_id: str = ""
    query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "answers": list(self.answers),
            "status": self.status,
            "snapshot_id": self.snapshot_id,
            "query": self.query,
        }


@dataclass(frozen=True)
class GraphFact:
    """A provenance-bearing RDF edge safe to expose in the session graph."""

    fact_id: str
    subject_uri: str
    predicate_uri: str
    object_uri: str
    subject_label: str
    predicate_label: str
    object_label: str
    subject_type: str = "entity"
    object_type: str = "entity"
    source_kind: Literal["source_kg", "augmentation"] = "source_kg"
    source_uri: str = ""
    source_version: str = ""
    retrieved_at: str = ""
    evidence_ids: tuple[str, ...] = ()
    grounding_status: str = "existing"
    query_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "subject_uri": self.subject_uri,
            "predicate_uri": self.predicate_uri,
            "object_uri": self.object_uri,
            "subject_label": self.subject_label,
            "predicate_label": self.predicate_label,
            "object_label": self.object_label,
            "subject_type": self.subject_type,
            "object_type": self.object_type,
            "source_kind": self.source_kind,
            "source_uri": self.source_uri,
            "source_version": self.source_version,
            "retrieved_at": self.retrieved_at,
            "evidence_ids": list(self.evidence_ids),
            "grounding_status": self.grounding_status,
            "query_id": self.query_id,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GraphFact":
        return cls(
            fact_id=str(value["fact_id"]),
            subject_uri=str(value["subject_uri"]),
            predicate_uri=str(value["predicate_uri"]),
            object_uri=str(value["object_uri"]),
            subject_label=str(value.get("subject_label") or ""),
            predicate_label=str(value.get("predicate_label") or ""),
            object_label=str(value.get("object_label") or ""),
            subject_type=str(value.get("subject_type") or "entity"),
            object_type=str(value.get("object_type") or "entity"),
            source_kind=str(value.get("source_kind") or "source_kg"),
            source_uri=str(value.get("source_uri") or ""),
            source_version=str(value.get("source_version") or ""),
            retrieved_at=str(value.get("retrieved_at") or ""),
            evidence_ids=tuple(value.get("evidence_ids") or ()),
            grounding_status=str(value.get("grounding_status") or "existing"),
            query_id=str(value.get("query_id") or ""),
        )


@dataclass(frozen=True)
class AnswerSet:
    question: str
    query_plan: QueryPlan
    baseline_answers: tuple[str, ...]
    claims: tuple[GroundedClaim, ...]
    evidence: tuple[EvidenceRecord, ...]
    final_uris: tuple[str, ...]
    failure_state: FailureState
    stage_trace: tuple[dict[str, Any], ...] = ()
    baseline_results: tuple[KnowledgeGraphResult, ...] = ()
    entity_alignments: tuple[EntityAlignment, ...] = ()
    graph_facts: tuple[GraphFact, ...] = ()
    schema_version: str = "swat-v2"

    @property
    def answer_text(self) -> str:
        if self.final_uris:
            for claim in self.claims:
                claim_uri = claim.answer_uri or claim.object_uri
                if claim_uri == self.final_uris[0]:
                    return claim.answer_text or claim.object_text
            return self.final_uris[0]
        if self.claims:
            return self.claims[0].answer_text or self.claims[0].object_text
        return "Unknown"

    @property
    def answer_uri(self) -> str | None:
        return self.final_uris[0] if self.final_uris else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "question": self.question,
            "query_plan": self.query_plan.to_dict(),
            "baseline_answers": list(self.baseline_answers),
            "claims": [claim.to_dict() for claim in self.claims],
            "evidence": [record.to_dict() for record in self.evidence],
            "final_uris": list(self.final_uris),
            "failure_state": self.failure_state,
            "stage_trace": list(self.stage_trace),
            "baseline_results": [result.to_dict() for result in self.baseline_results],
            "entity_alignments": [
                alignment.to_dict() for alignment in self.entity_alignments
            ],
            "graph_facts": [fact.to_dict() for fact in self.graph_facts],
            # One-version compatibility fields. They are derived, never sources of truth.
            "answer_text": self.answer_text,
            "answer_uri": self.answer_uri,
        }
