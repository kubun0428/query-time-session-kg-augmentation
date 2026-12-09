from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import quote, unquote, urlparse

from .adapters import EntityCandidate
from .evidence import EvidenceSearchResult, EvidenceSource
from .grounding import GroundingOutcome
from .models import (
    AnswerSet,
    EntityAlignment,
    EvidenceRecord,
    GroundedClaim,
    KnowledgeGraphResult,
    QueryPlan,
    RelationProfile,
    TriplePattern,
)
from .provenance import ProvenanceStore


WIKIDATA_ENTITY_PREFIX = "http://www.wikidata.org/entity/"
WIKIDATA_DIRECT_PREFIX = "http://www.wikidata.org/prop/direct/"


@dataclass(frozen=True)
class MedicalRelation:
    concept: str
    property_id: str
    label: str
    description: str
    question_template: str

    @property
    def predicate_uri(self) -> str:
        return f"{WIKIDATA_DIRECT_PREFIX}{self.property_id}"

    def profile(self, snapshot_id: str) -> RelationProfile:
        return RelationProfile(
            predicate_uri=self.predicate_uri,
            labels=(("en", self.label),),
            comments=(("en", self.description),),
            ontology_snapshot_id=snapshot_id,
            ontology_id="wikidata-properties",
            source_adapter_id="wikidata-json-snapshot",
        )


MEDICAL_RELATIONS = (
    MedicalRelation(
        concept="symptom",
        property_id="P780",
        label="symptoms and signs",
        description="possible symptoms and signs of a medical condition",
        question_template="What symptoms or signs are associated with {disease}?",
    ),
    MedicalRelation(
        concept="treatment",
        property_id="P2176",
        label="drug or therapy used for treatment",
        description="drug, procedure, or therapy used to treat a medical condition",
        question_template="What drug or therapy is used to treat {disease}?",
    ),
    MedicalRelation(
        concept="diagnostic_examination",
        property_id="P923",
        label="medical examinations",
        description="examination or diagnostic procedure used to investigate a medical condition",
        question_template="What examination is used to diagnose {disease}?",
    ),
)

MEDICAL_RELATION_BY_CONCEPT = {item.concept: item for item in MEDICAL_RELATIONS}
MEDICAL_RELATION_BY_PROPERTY = {item.property_id: item for item in MEDICAL_RELATIONS}


@dataclass(frozen=True)
class MedicalAcceptancePolicy:
    """Versioned, relation-independent guards applied after evidence retrieval.

    The default policy preserves the frozen v1 behaviour. A stricter policy can
    be loaded from a tracked JSON artifact for a new evaluation protocol.
    """

    policy_id: str = "medical-acceptance-v1"
    reject_incomplete_anchor_span: bool = False
    reject_unresolved_deictic_reference: bool = False
    reject_hedged_relation_statement: bool = False
    reject_prevention_only_treatment: bool = False
    require_surface_entity_identity: bool = False

    @classmethod
    def load(cls, path: Path) -> "MedicalAcceptancePolicy":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "medical-acceptance-policy-v1":
            raise ValueError("Unsupported medical acceptance policy schema")
        guards = payload.get("guards") or {}
        return cls(
            policy_id=str(payload["policy_id"]),
            reject_incomplete_anchor_span=bool(
                guards.get("reject_incomplete_anchor_span")
            ),
            reject_unresolved_deictic_reference=bool(
                guards.get("reject_unresolved_deictic_reference")
            ),
            reject_hedged_relation_statement=bool(
                guards.get("reject_hedged_relation_statement")
            ),
            reject_prevention_only_treatment=bool(
                guards.get("reject_prevention_only_treatment")
            ),
            require_surface_entity_identity=bool(
                guards.get("require_surface_entity_identity")
            ),
        )


@dataclass(frozen=True)
class WikidataSnapshotEntity:
    qid: str
    label: str
    aliases: tuple[str, ...] = ()
    description: str = ""
    types: tuple[str, ...] = ()
    subclass_of: tuple[str, ...] = ()
    claims: dict[str, tuple[str, ...]] = field(default_factory=dict)
    english_wikipedia_title: str | None = None
    revision_id: str = ""

    @property
    def uri(self) -> str:
        return f"{WIKIDATA_ENTITY_PREFIX}{self.qid}"

    @classmethod
    def from_dict(cls, value: dict) -> "WikidataSnapshotEntity":
        return cls(
            qid=str(value["qid"]),
            label=str(value.get("label") or value["qid"]),
            aliases=tuple(str(item) for item in value.get("aliases", []) or []),
            description=str(value.get("description") or ""),
            types=tuple(str(item) for item in value.get("types", []) or []),
            subclass_of=tuple(str(item) for item in value.get("subclass_of", []) or []),
            claims={
                str(property_id): tuple(str(item) for item in values or [])
                for property_id, values in (value.get("claims") or {}).items()
            },
            english_wikipedia_title=value.get("english_wikipedia_title"),
            revision_id=str(value.get("revision_id") or ""),
        )


@dataclass
class WikidataSnapshotAdapter:
    """Read-only adapter for the compact Wikidata source frozen before prediction."""

    snapshot_id: str
    entities: dict[str, WikidataSnapshotEntity]
    adapter_id: str = "wikidata-json-snapshot"

    @classmethod
    def load(cls, path: Path) -> "WikidataSnapshotAdapter":
        payload = json.loads(path.read_text(encoding="utf-8"))
        entities = {
            item["qid"]: WikidataSnapshotEntity.from_dict(item)
            for item in payload.get("entities", [])
        }
        return cls(snapshot_id=str(payload["snapshot_id"]), entities=entities)

    def entity(self, uri_or_qid: str) -> WikidataSnapshotEntity | None:
        return self.entities.get(_qid(uri_or_qid))

    def relation_values(self, entity_uri: str, property_id: str) -> tuple[str, ...]:
        entity = self.entity(entity_uri)
        if entity is None:
            return ()
        return tuple(
            f"{WIKIDATA_ENTITY_PREFIX}{qid}"
            for qid in entity.claims.get(property_id, ())
        )

    def lookup(self, surface: str) -> tuple[EntityCandidate, ...]:
        normalized = _normalize(surface)
        candidates = []
        for entity in self.entities.values():
            names = (entity.label, *entity.aliases)
            if not any(
                _normalize(name) == normalized
                or normalized in _normalize(name)
                or _normalize(name) in normalized
                for name in names
                if name
            ):
                continue
            candidates.append(
                EntityCandidate(
                    uri=entity.uri,
                    label=entity.label,
                    types=tuple(f"{WIKIDATA_ENTITY_PREFIX}{qid}" for qid in entity.types),
                    description=entity.description,
                    redirect_labels=entity.aliases,
                )
            )
        return tuple(sorted(candidates, key=lambda item: item.uri))

    def qid_for_wikipedia_target(self, target: str) -> str | None:
        title = _wikipedia_title(target)
        if title is None:
            return None
        normalized = _normalize(title.replace("_", " "))
        matches = [
            entity.qid
            for entity in self.entities.values()
            if entity.english_wikipedia_title
            and _normalize(entity.english_wikipedia_title.replace("_", " ")) == normalized
        ]
        return matches[0] if len(matches) == 1 else None

    def dbpedia_uri(self, uri_or_qid: str) -> str | None:
        entity = self.entity(uri_or_qid)
        if not entity or not entity.english_wikipedia_title:
            return None
        title = entity.english_wikipedia_title.replace(" ", "_")
        return f"http://dbpedia.org/resource/{quote(title, safe='()_,!$&\'*-.:;=@_~')}"


@dataclass
class WikidataGrounder:
    snapshot: WikidataSnapshotAdapter
    acceptance_threshold: float = 0.82
    margin_threshold: float = 0.12
    use_page_alignment: bool = True
    use_type_signal: bool = True

    def ground(
        self,
        evidence: EvidenceRecord,
        relation: RelationProfile,
        direction: str = "forward",
    ) -> GroundingOutcome:
        del relation, direction
        surface = (evidence.candidate_surface or "").strip()
        if not surface:
            return GroundingOutcome(
                uri=None,
                method=None,
                status="ungrounded",
                rejection_reason="missing_candidate_surface",
            )

        anchor_qid = (
            self.snapshot.qid_for_wikipedia_target(evidence.candidate_target)
            if evidence.candidate_target and self.use_page_alignment
            else None
        )
        candidates = list(self.snapshot.lookup(surface))
        if anchor_qid and not any(_qid(item.uri) == anchor_qid for item in candidates):
            entity = self.snapshot.entity(anchor_qid)
            if entity:
                candidates.append(
                    EntityCandidate(
                        uri=entity.uri,
                        label=entity.label,
                        types=tuple(
                            f"{WIKIDATA_ENTITY_PREFIX}{qid}" for qid in entity.types
                        ),
                        description=entity.description,
                        redirect_labels=entity.aliases,
                    )
                )
        if not candidates:
            return GroundingOutcome(
                uri=None,
                method=None,
                status="ungrounded",
                rejection_reason="no_wikidata_candidate",
            )

        sentence_tokens = set(_tokens(evidence.sentence))
        scored = []
        for candidate in candidates:
            entity = self.snapshot.entity(candidate.uri)
            if entity is None:
                continue
            exact_label = float(_normalize(entity.label) == _normalize(surface))
            exact_alias = float(
                any(_normalize(alias) == _normalize(surface) for alias in entity.aliases)
            )
            page_alignment = float(anchor_qid == entity.qid)
            description_tokens = set(_tokens(entity.description))
            context = _jaccard(sentence_tokens, description_tokens)
            type_signal = float(bool(entity.types) and self.use_type_signal)
            identity = max(
                0.85 * page_alignment,
                0.78 * max(exact_label, exact_alias),
            )
            score = min(1.0, identity + 0.12 * context + 0.05 * type_signal)
            scored.append((score, candidate, {
                "page_alignment": page_alignment,
                "exact_label": exact_label,
                "exact_alias": exact_alias,
                "description_context": context,
                "type_signal": type_signal,
            }))
        scored.sort(key=lambda item: (-item[0], item[1].uri))
        top_score, top, top_features = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        margin = top_score - runner_up
        trace = ({
            "stage": "wikidata_candidate_scoring",
            "surface": surface,
            "acceptance_threshold": self.acceptance_threshold,
            "margin_threshold": self.margin_threshold,
            "candidates": [
                {
                    "uri": candidate.uri,
                    "score": score,
                    "features": features,
                }
                for score, candidate, features in scored
            ],
            "top_score": top_score,
            "margin": margin,
        },)
        if top_score < self.acceptance_threshold:
            return GroundingOutcome(
                uri=None,
                method="wikidata_context_score",
                status="review_required",
                candidates=tuple(item[1] for item in scored),
                trace=trace,
                rejection_reason="grounding_score_below_threshold",
            )
        if len(scored) > 1 and margin < self.margin_threshold:
            return GroundingOutcome(
                uri=None,
                method="wikidata_context_score",
                status="review_required",
                candidates=tuple(item[1] for item in scored),
                trace=trace,
                rejection_reason="ambiguous_grounding_margin",
            )
        method = (
            "wikipedia_wikibase_alignment"
            if top_features["page_alignment"]
            else "wikidata_label_context_type"
        )
        return GroundingOutcome(
            uri=top.uri,
            method=method,
            status="auto_confirmed",
            candidates=tuple(item[1] for item in scored),
            trace=trace,
        )


@dataclass
class FederatedMedicalPipeline:
    wikidata: WikidataSnapshotAdapter
    evidence_sources: tuple[EvidenceSource, ...]
    grounder: WikidataGrounder
    provenance: ProvenanceStore = field(default_factory=ProvenanceStore)
    evidence_threshold: float = 0.45
    commit_graph: bool = True
    enforce_relation_semantics: bool = True
    acceptance_policy: MedicalAcceptancePolicy = field(
        default_factory=MedicalAcceptancePolicy
    )

    def recover_frame(self, frame: dict) -> AnswerSet:
        relation = MEDICAL_RELATION_BY_CONCEPT[str(frame["relation_concept"])]
        entity_uri = str(frame.get("wikidata_uri") or "")
        disease_label = str(frame.get("disease_label") or _uri_label(frame["disease_uri"]))
        question = relation.question_template.format(disease=disease_label)
        profile = relation.profile(self.wikidata.snapshot_id)
        plan = QueryPlan(
            answer_variable="answer",
            patterns=(TriplePattern(entity_uri, relation.predicate_uri, "?answer"),),
            directions=("forward",),
            candidate_path=(relation.predicate_uri,),
            mapping_score=1.0,
            path_confidence=1.0,
            calibration_profile_id="medical-approved-properties-v1",
            source_adapter_id=self.wikidata.adapter_id,
        )
        alignment = EntityAlignment(
            dbpedia_uri=frame.get("disease_uri"),
            wikidata_uri=entity_uri or None,
            wikipedia_uri=frame.get("wikipedia_uri"),
            alignment_method=str(frame.get("alignment_method") or "unresolved"),
            source_revision=str(frame.get("alignment_revision") or ""),
            confidence=float(frame.get("alignment_confidence") or 0.0),
            evidence=tuple(frame.get("alignment_evidence") or ()),
        )
        trace: list[dict] = [
            {"stage": "query_plan", **plan.to_dict()},
            {
                "stage": "acceptance_policy",
                "policy_id": self.acceptance_policy.policy_id,
            },
        ]
        if not entity_uri:
            return self._answer(
                question, plan, (), (), (), "ungrounded", trace, alignment, ()
            )

        baseline = self.wikidata.relation_values(entity_uri, relation.property_id)
        baseline_result = KnowledgeGraphResult(
            adapter_id=self.wikidata.adapter_id,
            answers=baseline,
            status="answer" if baseline else "empty",
            snapshot_id=self.wikidata.snapshot_id,
            query=f"<{entity_uri}> <{relation.predicate_uri}> ?answer",
        )
        trace.append({
            "stage": "baseline",
            "status": baseline_result.status,
            "answer_count": len(baseline),
            "request_count": 0,
            "snapshot_id": self.wikidata.snapshot_id,
        })
        if baseline:
            return self._answer(
                question,
                plan,
                baseline,
                (),
                baseline,
                "baseline_answer",
                trace,
                alignment,
                (baseline_result,),
            )

        searches = tuple(
            source.search(
                entity_label=disease_label,
                entity_uri=str(frame.get("disease_uri") or entity_uri),
                question=question,
                relation=profile,
                direction="forward",
            )
            for source in self.evidence_sources
        )
        for source, result in zip(self.evidence_sources, searches, strict=True):
            trace.append({
                "stage": "evidence_source",
                "source": type(source).__name__,
                "status": result.status,
                "record_count": len(result.records),
                "request_count": result.request_count,
                "latency_ms": result.latency_ms,
                "cache_hit": result.cache_hit,
                "error": result.error,
            })
        evidence = tuple({
            record.evidence_id: record
            for search in searches
            for record in search.records
        }.values())
        if not evidence:
            state = (
                "source_error"
                if searches and all(item.status == "source_error" for item in searches)
                else "no_evidence"
            )
            return self._answer(
                question,
                plan,
                (),
                (),
                (),
                state,
                trace,
                alignment,
                (baseline_result,),
                evidence,
            )

        claims = tuple(
            self._claim(entity_uri, relation, profile, record)
            for record in evidence
        )
        confirmed = {
            claim.answer_uri: claim
            for claim in claims
            if claim.status == "auto_confirmed" and claim.answer_uri
        }
        if self.commit_graph:
            for claim in confirmed.values():
                self.provenance.add_claim(claim, evidence)
        final = tuple(confirmed)
        state = "recovered" if final else _claim_failure_state(claims)
        trace.append({
            "stage": "commit",
            "named_graph": str(self.provenance.graph_uri),
            "committed_claims": len(confirmed),
        })
        return self._answer(
            question,
            plan,
            (),
            claims,
            final,
            state,
            trace,
            alignment,
            (baseline_result,),
            evidence,
        )

    def _claim(
        self,
        subject_uri: str,
        relation: MedicalRelation,
        profile: RelationProfile,
        evidence: EvidenceRecord,
    ) -> GroundedClaim:
        evidence_score = float(
            (evidence.metadata.get("ranking") or {}).get("combined") or 0.0
        )
        if _is_relation_label_candidate(evidence.candidate_surface, profile):
            return GroundedClaim(
                subject_uri=subject_uri,
                predicate_uri=profile.predicate_uri,
                object_uri=None,
                object_text=evidence.candidate_surface or "",
                evidence_ids=(evidence.evidence_id,),
                grounding_method=None,
                stage_scores={"evidence": evidence_score, "grounding": 0.0},
                status="rejected",
                rejection_reason="candidate_is_relation_label",
                metadata={"source_kind": evidence.source_kind},
            )
        if self.enforce_relation_semantics and not _supports_medical_relation(
            evidence,
            relation,
        ):
            return GroundedClaim(
                subject_uri=subject_uri,
                predicate_uri=profile.predicate_uri,
                object_uri=None,
                object_text=evidence.candidate_surface or "",
                evidence_ids=(evidence.evidence_id,),
                grounding_method=None,
                stage_scores={"evidence": evidence_score, "grounding": 0.0},
                status="rejected",
                rejection_reason="relation_semantics_not_explicit",
                metadata={"source_kind": evidence.source_kind},
            )
        policy_rejection = _medical_policy_evidence_rejection(
            evidence,
            relation,
            self.acceptance_policy,
        )
        if policy_rejection:
            return GroundedClaim(
                subject_uri=subject_uri,
                predicate_uri=profile.predicate_uri,
                object_uri=None,
                object_text=evidence.candidate_surface or "",
                evidence_ids=(evidence.evidence_id,),
                grounding_method=None,
                stage_scores={"evidence": evidence_score, "grounding": 0.0},
                status="rejected",
                rejection_reason=policy_rejection,
                metadata={
                    "source_kind": evidence.source_kind,
                    "acceptance_policy_id": self.acceptance_policy.policy_id,
                },
            )
        if evidence_score < self.evidence_threshold:
            return GroundedClaim(
                subject_uri=subject_uri,
                predicate_uri=profile.predicate_uri,
                object_uri=None,
                object_text=evidence.candidate_surface or "",
                evidence_ids=(evidence.evidence_id,),
                grounding_method=None,
                stage_scores={"evidence": evidence_score, "grounding": 0.0},
                status="rejected",
                rejection_reason="evidence_score_below_threshold",
                metadata={"source_kind": evidence.source_kind},
            )
        outcome = self.grounder.ground(evidence, profile)
        if (
            outcome.status == "auto_confirmed"
            and outcome.uri
            and self.acceptance_policy.require_surface_entity_identity
        ):
            entity = self.wikidata.entity(outcome.uri)
            if entity is None or not _surface_identifies_entity(
                evidence.candidate_surface or "",
                entity,
            ):
                grounding_score = (
                    float(outcome.trace[0].get("top_score") or 0.0)
                    if outcome.trace
                    else 0.0
                )
                return GroundedClaim(
                    subject_uri=subject_uri,
                    predicate_uri=profile.predicate_uri,
                    object_uri=None,
                    object_text=evidence.candidate_surface or "",
                    evidence_ids=(evidence.evidence_id,),
                    grounding_method=outcome.method,
                    stage_scores={
                        "mapping": 1.0,
                        "evidence": evidence_score,
                        "grounding": grounding_score,
                    },
                    status="review_required",
                    rejection_reason="surface_entity_identity_insufficient",
                    answer_text=evidence.candidate_surface,
                    metadata={
                        "source_kind": evidence.source_kind,
                        "candidate_uri": outcome.uri,
                        "grounding_trace": list(outcome.trace),
                        "acceptance_policy_id": self.acceptance_policy.policy_id,
                    },
                )
        aligned = (
            (dbpedia_uri,)
            if outcome.uri
            and (dbpedia_uri := self.wikidata.dbpedia_uri(outcome.uri))
            else ()
        )
        grounding_score = 0.0
        if outcome.trace:
            grounding_score = float(outcome.trace[0].get("top_score") or 0.0)
        return GroundedClaim(
            subject_uri=subject_uri,
            predicate_uri=profile.predicate_uri,
            object_uri=outcome.uri,
            object_text=evidence.candidate_surface or "",
            evidence_ids=(evidence.evidence_id,),
            grounding_method=outcome.method,
            stage_scores={
                "mapping": 1.0,
                "evidence": evidence_score,
                "grounding": grounding_score,
            },
            status=outcome.status,  # type: ignore[arg-type]
            rejection_reason=outcome.rejection_reason,
            answer_uri=outcome.uri,
            answer_text=evidence.candidate_surface,
            aligned_object_uris=aligned,
            metadata={
                "source_kind": evidence.source_kind,
                "grounding_trace": list(outcome.trace),
                "acceptance_policy_id": self.acceptance_policy.policy_id,
            },
        )

    def _answer(
        self,
        question: str,
        plan: QueryPlan,
        baseline: tuple[str, ...],
        claims: tuple[GroundedClaim, ...],
        final: tuple[str, ...],
        state: str,
        trace: list[dict],
        alignment: EntityAlignment,
        baseline_results: tuple[KnowledgeGraphResult, ...],
        evidence: tuple[EvidenceRecord, ...] = (),
    ) -> AnswerSet:
        return AnswerSet(
            question=question,
            query_plan=plan,
            baseline_answers=baseline,
            claims=claims,
            evidence=evidence,
            final_uris=final,
            failure_state=state,  # type: ignore[arg-type]
            stage_trace=tuple(trace),
            baseline_results=baseline_results,
            entity_alignments=(alignment,),
        )


def _claim_failure_state(claims: tuple[GroundedClaim, ...]) -> str:
    if any(claim.status == "review_required" for claim in claims):
        return "review_required"
    return "ungrounded"


def _is_relation_label_candidate(
    candidate_surface: str | None,
    profile: RelationProfile,
) -> bool:
    """Reject ontology headings accidentally extracted as answer entities."""

    candidate = _normalize(candidate_surface or "")
    if not candidate:
        return False
    labels = {
        tuple(sorted(_tokens(label)))
        for _, label in profile.labels
        if label.strip()
    }
    return tuple(sorted(_tokens(candidate))) in labels


def _supports_medical_relation(
    evidence: EvidenceRecord,
    relation: MedicalRelation,
) -> bool:
    """Conservative application guard for the role expressed by source text.

    These cues live in the medical adapter rather than RelationProfile or the
    ontology planner. They decide whether an already retrieved sentence explicitly
    expresses the configured application relation; they never create a fact.
    """

    sentence = _normalize(evidence.sentence)
    section = _normalize(str(evidence.metadata.get("section_heading") or ""))
    if relation.concept == "symptom":
        if re.search(
            r"\b(?:unclear|uncertain|unknown)\b.{0,40}\b(?:symptom|sign)s?\b"
            r"|\b(?:symptom|sign)s?\b.{0,30}\b(?:attributable|due|caused)\s+to\b",
            sentence,
        ):
            return False
        if _candidate_is_nested_symptom_source(evidence):
            return False
        sentence_support = _candidate_follows_relation_trigger(
            evidence,
            (
                r"\b(?:sign|symptom)s?\b.{0,80}?\b(?:include|are|is|comprise|feature)\b",
                r"\b(?:present|presents|presenting|manifest|manifests)\s+with\b",
                r"\bcharacteri[sz]ed\s+by\b",
                r"\b(?:may|can)\s+(?:include|cause)\b",
            ),
        )
        section_support = bool(
            re.search(r"\b(?:sign|symptom|clinical presentation)s?\b", section)
            and _candidate_follows_relation_trigger(
                evidence,
                (
                    r"\b(?:include|comprise|feature)s?\b",
                    r"\b(?:present|manifest)s?\s+with\b",
                    r"\bcharacteri[sz]ed\s+by\b",
                    r"\bexperience[sd]?\b",
                ),
            )
        )
        return sentence_support or section_support
    if relation.concept == "treatment":
        if re.search(
            r"\b(?:caused|induced|triggered)\s+by\b|\badverse effect\b|\bside effect\b"
            r"|\bremains? to be determined\b|\bcould be\b|\bmay be\b"
            r"|\bin vitro\b|\bexperimental\b|\bpotential treatment\b",
            sentence,
        ):
            return False
        if _is_relation_modifier_candidate(
            evidence.candidate_surface,
            modifiers=("curative", "preventive", "prophylactic"),
        ):
            return False
        return bool(
            re.search(
                r"\b(?:treat|treatment|therap|medicat|surgery|resection|manage|management|prevent|prophylactic)\w*\b",
                sentence,
            )
            and (
                re.search(
                    r"\b(?:treatment|management|therapy|therapies|prevention|surgery|medication)s?\b",
                    section,
                )
                or re.search(
                    r"\b(?:used|employed|recommended|administered|approved|available|effective|managed|treated|prevent)\w*\b",
                    sentence,
                )
            )
        )
    if relation.concept == "diagnostic_examination":
        if re.search(
            r"\bnot diagnostic\b|\b(?:rule|rules|ruled|ruling) out\b",
            sentence,
        ):
            return False
        sentence_support = bool(
            re.search(
                r"\b(?:diagnos|test|examin|screen|detect|confirm|imaging|biopsy)\w*\b",
                sentence,
            )
            or (
                re.search(
                    r"\b(?:diagnos|test|examination|investigation|screening)\w*\b",
                    section,
                )
                and re.search(
                    r"\b(?:use|perform|show|reveal|confirm|detect|indicat)\w*\b",
                    sentence,
                )
            )
        )
        return sentence_support and _is_diagnostic_object_candidate(evidence)
    return False


def _medical_policy_evidence_rejection(
    evidence: EvidenceRecord,
    relation: MedicalRelation,
    policy: MedicalAcceptancePolicy,
) -> str | None:
    """Return a generic v2 rejection reason without relation/item exceptions."""

    sentence = _normalize(evidence.sentence)
    if (
        policy.reject_incomplete_anchor_span
        and evidence.object_span is not None
        and _candidate_span_ends_before_noun(evidence)
    ):
        return "candidate_is_incomplete_noun_phrase"
    if (
        policy.reject_unresolved_deictic_reference
        and evidence.subject_span is None
        and re.match(r"^(?:these|those|this|that|they|it|such)\b", sentence)
    ):
        return "unresolved_deictic_subject"
    if policy.reject_hedged_relation_statement and re.search(
        r"\b(?:mixed|conflicting)\s+(?:review|evidence|result)s?\b"
        r"|\b(?:unclear|uncertain|controversial)\b"
        r"|\b(?:insufficient|limited)\s+evidence\b"
        r"|\b(?:not|never)\s+(?:established|proven|confirmed)\b",
        sentence,
    ):
        return "relation_statement_hedged"
    if policy.reject_prevention_only_treatment and relation.concept == "treatment":
        prevention = re.search(r"\b(?:prevent|prevention|prophylactic)\w*\b", sentence)
        treatment = re.search(
            r"\b(?:treat|treatment|manage|management|curative|cure)\w*\b",
            sentence,
        )
        if prevention and not treatment:
            return "prevention_only_not_treatment"
    return None


def _candidate_span_ends_before_noun(evidence: EvidenceRecord) -> bool:
    if evidence.object_span is None:
        return False
    tail = evidence.sentence[evidence.object_span[1] :]
    return bool(
        re.match(
            r"^\s+(?:response|activity|level|rate|result|finding|value|measurement|"
            r"procedure|test|testing|examination|therapy|treatment|syndrome|disease)\b",
            tail,
            flags=re.IGNORECASE,
        )
    )


def _surface_identifies_entity(
    surface: str,
    entity: WikidataSnapshotEntity,
) -> bool:
    """Require label/alias equivalence or an unambiguous initialism.

    Page alignment remains a candidate-generation signal, but under the v2
    policy it is not by itself sufficient to assert entity identity.
    """

    surface_tokens = _identity_tokens(surface)
    if not surface_tokens:
        return False
    names = (entity.label, *entity.aliases)
    if any(_identity_tokens(name) == surface_tokens for name in names if name):
        return True
    compact_surface = "".join(_tokens(surface))
    if not (2 <= len(compact_surface) <= 8 and compact_surface.isalnum()):
        return False
    return any(
        compact_surface == "".join(token[0] for token in _tokens(name) if token)
        for name in names
        if name
    )


def _identity_tokens(value: str) -> tuple[str, ...]:
    normalized = []
    for token in _tokens(value):
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        normalized.append(token)
    return tuple(normalized)


def _qid(value: str) -> str:
    return value.rsplit("/", 1)[-1]


def _candidate_follows_relation_trigger(
    evidence: EvidenceRecord,
    patterns: tuple[str, ...],
    *,
    max_distance: int = 300,
) -> bool:
    if evidence.object_span is None:
        return False
    candidate_start = evidence.object_span[0]
    sentence = evidence.sentence.casefold()
    return any(
        candidate_start >= match.end()
        and candidate_start - match.end() <= max_distance
        for pattern in patterns
        for match in re.finditer(pattern, sentence, flags=re.IGNORECASE)
    )


def _is_diagnostic_object_candidate(evidence: EvidenceRecord) -> bool:
    """Require the candidate to denote a test, not a finding revealed by one."""

    candidate = _normalize(evidence.candidate_surface or "")
    if not candidate or evidence.object_span is None:
        return False
    if re.search(
        r"\b(?:test|testing|examination|exam|screen|screening|scan|imaging|"
        r"biopsy|assay|analysis|endoscopy|electrocardiogra|tomography|"
        r"ultrasound|radiograph)\w*\b",
        candidate,
    ):
        return True

    sentence = _normalize(evidence.sentence)
    candidate_start = evidence.object_span[0]
    preceding = sentence[:candidate_start]
    last_list_trigger = max(
        (
            match.end()
            for pattern in (
                r"\b(?:test|testing|examination)s?\b.{0,80}?\b(?:include|notably|such as)\b",
                r"\b(?:diagnosis|diagnostic workup)\b.{0,80}?\b(?:include|use|require)s?\b",
            )
            for match in re.finditer(pattern, preceding)
        ),
        default=-1,
    )
    if last_list_trigger < 0 or candidate_start - last_list_trigger > 240:
        return False
    intervening = preceding[last_list_trigger:]
    return not re.search(
        r"\b(?:reveal|show|detect|indicate|finding)s?\w*\b",
        intervening,
    )


def _candidate_is_nested_symptom_source(evidence: EvidenceRecord) -> bool:
    """Reject a disease/entity supplying symptoms instead of a symptom itself."""

    if evidence.object_span is None:
        return True
    candidate_start = evidence.object_span[0]
    preceding = _normalize(evidence.sentence[:candidate_start])
    return bool(re.search(r"\b(?:symptom|sign)s?\s+of\s*$", preceding))


def _is_relation_modifier_candidate(
    candidate_surface: str | None,
    *,
    modifiers: tuple[str, ...],
) -> bool:
    candidate = _normalize(candidate_surface or "")
    return candidate in modifiers


def _wikipedia_title(target: str | None) -> str | None:
    if not target:
        return None
    parsed = urlparse(target)
    path = parsed.path if parsed.scheme else target.split("#", 1)[0]
    if path.startswith("./"):
        path = f"/wiki/{path[2:]}"
    if not path.startswith("/wiki/"):
        return None
    return unquote(path.removeprefix("/wiki/"))


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    plain = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return " ".join(re.findall(r"[a-z0-9]+", plain.casefold()))


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", value.casefold()))


def _jaccard(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def _uri_label(uri: str) -> str:
    return unquote(uri.rsplit("/", 1)[-1]).replace("_", " ")
