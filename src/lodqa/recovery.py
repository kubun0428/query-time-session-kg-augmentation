from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Protocol
from urllib.parse import unquote

from .adapters import AdapterResult, DBpediaAdapter, KnowledgeGraphAdapter, render_plan_sparql
from .acceptance import EvidenceAcceptanceModel, acceptance_features, shape_key
from .evidence import EvidenceSearchResult, EvidenceSource
from .grounding import ConservativeGrounder, GroundingOutcome
from .graph_facts import (
    augmentation_facts,
    merge_graph_facts,
    source_facts_from_bindings,
    source_facts_from_triples,
)
from .models import (
    Answer,
    AnswerSet,
    CandidateEvidence,
    EvidenceRecord,
    GraphFact,
    GroundedClaim,
    QueryPlan,
    RelationProfile,
    TriplePattern,
)
from .ontology import OntologyIndex
from .planner import OntologyRelationPlanner
from .provenance import ProvenanceStore, verify_staged_query
from .query_parser import parse_supported_select


class EntityLinker(Protocol):
    def resolve(self, question: str) -> str | None:
        ...


@dataclass
class SpotlightEntityLinker:
    spotlight: object

    def resolve(self, question: str) -> str | None:
        entities = self.spotlight.annotate(question)  # type: ignore[attr-defined]
        if not entities:
            return None
        return max(entities, key=lambda entity: len(entity.surface)).uri


@dataclass
class OntologyDrivenPipeline:
    ontology: OntologyIndex
    planner: OntologyRelationPlanner
    dbpedia: DBpediaAdapter
    evidence_sources: tuple[EvidenceSource, ...]
    grounder: ConservativeGrounder
    provenance: ProvenanceStore
    entity_linker: EntityLinker | None = None
    commit_graph: bool = True
    max_two_hop_mids: int = 50
    evidence_threshold: float = 0.4
    evidence_acceptance: EvidenceAcceptanceModel | None = None

    def plan(self, question: str, entity_uri: str) -> QueryPlan:
        """Plan a question without issuing evidence requests or graph writes."""

        plan, _ = self._plan_with_types(question, entity_uri)
        return plan

    def _plan_with_types(
        self, question: str, entity_uri: str
    ) -> tuple[QueryPlan, AdapterResult]:
        type_result = self.dbpedia.entity_types(entity_uri)
        entity_types = type_result.values if type_result.status == "ok" else ()
        return (
            self.planner.plan(question, entity_uri, entity_types=entity_types),
            type_result,
        )

    def plan_question(
        self, question: str, entity_uri: str | None = None
    ) -> QueryPlan:
        """Resolve the anchor and plan without evidence retrieval or graph writes."""

        plan, _ = self.plan_question_with_trace(question, entity_uri)
        return plan

    def plan_question_with_trace(
        self, question: str, entity_uri: str | None = None
    ) -> tuple[QueryPlan, tuple[dict, ...]]:
        """Return a plan plus request trace for reproducible evaluation metrics."""

        resolved_entity = entity_uri or (
            self.entity_linker.resolve(question) if self.entity_linker else None
        )
        if not resolved_entity:
            return (
                QueryPlan(
                    answer_variable=None,
                    patterns=(),
                    directions=(),
                    candidate_path=(),
                    supported=False,
                    unsupported_reason="entity_uri_required",
                ),
                (),
            )
        plan, type_result = self._plan_with_types(question, resolved_entity)
        return plan, (_adapter_trace("entity_types", type_result),)

    def recover(self, question: str, entity_uri: str | None = None) -> AnswerSet:
        plan, plan_trace = self.plan_question_with_trace(question, entity_uri)
        return self._recover_plan(question, plan, initial_trace=plan_trace)

    def recover_plan(
        self,
        question: str,
        plan: QueryPlan,
        *,
        initial_trace: tuple[dict, ...] = (),
    ) -> AnswerSet:
        """Recover from a prevalidated frozen plan without invoking the planner."""

        return self._recover_plan(question, plan, initial_trace=initial_trace)

    def retrieve_one_hop_evidence(
        self, question: str, plan: QueryPlan
    ) -> tuple[
        tuple[EvidenceRecord, ...],
        tuple[EvidenceSearchResult, ...],
        tuple[dict, ...],
    ]:
        """Retrieve source evidence for grounding baselines without full recovery.

        The caller must supply a previously frozen baseline-empty item. This method
        deliberately performs no source-KG query, URI grounding, or graph insertion.
        """

        trace: list[dict] = []
        if not plan.supported or len(plan.patterns) != 1 or len(plan.directions) != 1:
            trace.append({"stage": "evidence_source", "status": "not_applicable"})
            return (), (), tuple(trace)
        anchor_uri = _anchor_uri(plan.patterns[0], plan.directions[0])
        profile = self._profile(plan.candidate_path[0]) if plan.candidate_path else None
        if not anchor_uri or profile is None:
            trace.append({"stage": "evidence_source", "status": "not_applicable"})
            return (), (), tuple(trace)
        records, searches = self._retrieve_evidence(
            question, anchor_uri, profile, plan.directions[0], trace
        )
        return records, searches, tuple(trace)

    def recover_sparql(self, question: str, sparql: str) -> AnswerSet:
        plan = parse_supported_select(sparql)
        return self._recover_plan(question, plan)

    def answer(self, question: str) -> Answer:
        return self._compat_answer(self.recover(question))

    def answer_with_entity(self, question: str, entity_uri: str) -> Answer:
        return self._compat_answer(self.recover(question, entity_uri))

    def answer_sparql(self, question: str, sparql: str) -> Answer:
        return self._compat_answer(self.recover_sparql(question, sparql))

    def _recover_plan(
        self,
        question: str,
        plan: QueryPlan,
        *,
        initial_trace: tuple[dict, ...] = (),
    ) -> AnswerSet:
        trace: list[dict] = [*initial_trace, {"stage": "query_plan", **plan.to_dict()}]
        if not plan.supported or not plan.patterns or not plan.answer_variable:
            return AnswerSet(
                question=question,
                query_plan=plan,
                baseline_answers=(),
                claims=(),
                evidence=(),
                final_uris=(),
                failure_state="unsupported",
                stage_trace=tuple(trace),
            )
        baseline = self.dbpedia.execute(render_plan_sparql(plan), plan.answer_variable)
        trace.append(_adapter_trace("baseline", baseline))
        if baseline.status == "source_error":
            return self._answer_set(question, plan, (), (), (), "source_error", trace)
        if baseline.values:
            graph_facts = source_facts_from_bindings(
                question,
                plan,
                baseline.bindings,
                source_uri=getattr(self.dbpedia, "endpoint", ""),
                source_version=getattr(self.dbpedia, "snapshot_id", "live"),
            )
            if not graph_facts and len(plan.patterns) == 1:
                anchor_uri = _anchor_uri(plan.patterns[0], plan.directions[0])
                if anchor_uri:
                    graph_facts = source_facts_from_triples(
                        question,
                        plan,
                        (
                            _edge_triple(
                                plan.patterns[0],
                                plan.directions[0],
                                anchor_uri,
                                answer,
                            )
                            for answer in baseline.values
                        ),
                        source_uri=getattr(self.dbpedia, "endpoint", ""),
                        source_version=getattr(self.dbpedia, "snapshot_id", "live"),
                    )
            return self._answer_set(
                question,
                plan,
                baseline.values,
                (),
                baseline.values,
                "baseline_answer",
                trace,
                graph_facts=graph_facts,
            )
        if len(plan.patterns) == 1:
            return self._recover_one_hop(question, plan, trace)
        return self._recover_two_hop(question, plan, trace)

    def _recover_one_hop(
        self, question: str, plan: QueryPlan, trace: list[dict]
    ) -> AnswerSet:
        anchor_uri = _anchor_uri(plan.patterns[0], plan.directions[0])
        profile = self._profile(plan.candidate_path[0])
        if not anchor_uri or profile is None:
            return self._answer_set(question, plan, (), (), (), "unsupported", trace)
        evidence, searches = self._retrieve_evidence(
            question, anchor_uri, profile, plan.directions[0], trace
        )
        if not evidence:
            state = _empty_evidence_state(searches)
            return self._answer_set(question, plan, (), (), (), state, trace, evidence=())
        sentence_counts = Counter(record.sentence for record in evidence)
        surface_counts, surface_sentence_counts = _candidate_surface_counts(evidence)
        claims = tuple(
            self._claim_from_evidence(
                question,
                record,
                anchor_uri,
                profile,
                plan.directions[0],
                hop_count=1,
                sentence_candidate_count=sentence_counts[record.sentence],
                candidate_surface_support_count=surface_counts[
                    _candidate_surface_key(record)
                ],
                candidate_surface_sentence_count=surface_sentence_counts[
                    _candidate_surface_key(record)
                ],
            )
            for record in evidence
        )
        confirmed = _deduplicate_confirmed(claims)
        if self.commit_graph:
            for claim in confirmed:
                self.provenance.add_claim(claim, evidence)
        final = tuple(
            dict.fromkeys(claim.answer_uri for claim in confirmed if claim.answer_uri)
        )
        state = "recovered" if final else _claim_failure_state(claims)
        trace.append(
            {
                "stage": "commit",
                "named_graph": str(self.provenance.graph_uri),
                "committed_claims": len(confirmed),
            }
        )
        return self._answer_set(
            question,
            plan,
            (),
            claims,
            final,
            state,
            trace,
            evidence=evidence,
            graph_facts=augmentation_facts(question, plan, confirmed, evidence),
        )

    def _recover_two_hop(
        self, question: str, plan: QueryPlan, trace: list[dict]
    ) -> AnswerSet:
        first_profile = self._profile(plan.candidate_path[0])
        second_profile = self._profile(plan.candidate_path[1])
        anchor_uri = _anchor_uri(plan.patterns[0], plan.directions[0])
        if not first_profile or not second_profile or not anchor_uri:
            return self._answer_set(question, plan, (), (), (), "unsupported", trace)

        first_plan = _one_edge_plan(
            plan.patterns[0], plan.directions[0], anchor_uri, "mid"
        )
        first_result = self.dbpedia.execute_plan(first_plan)
        trace.append(_adapter_trace("two_hop_first_edge", first_result))
        if first_result.status == "source_error":
            return self._answer_set(question, plan, (), (), (), "source_error", trace)

        if first_result.values:
            if any(not _is_uri_value(value) for value in first_result.values):
                trace.append(
                    {
                        "stage": "two_hop_anchor_type",
                        "candidate_mid_count": len(first_result.values),
                        "reason": "non_uri_mid_outside_grounded_claim_contract",
                        "external_requests_skipped": True,
                    }
                )
                return self._answer_set(
                    question,
                    plan,
                    (),
                    (),
                    (),
                    "unsupported",
                    trace,
                )
            if len(first_result.values) > self.max_two_hop_mids:
                trace.append(
                    {
                        "stage": "two_hop_anchor_overflow",
                        "candidate_mid_count": len(first_result.values),
                        "max_two_hop_mids": self.max_two_hop_mids,
                        "external_requests_skipped": True,
                    }
                )
                return self._answer_set(
                    question,
                    plan,
                    (),
                    (),
                    (),
                    "unsupported",
                    trace,
                )
            return self._recover_missing_second_edge(
                question,
                plan,
                first_result.values,
                second_profile,
                trace,
            )
        return self._recover_missing_first_edge(
            question,
            plan,
            anchor_uri,
            first_profile,
            trace,
        )

    def _recover_missing_second_edge(
        self,
        question: str,
        plan: QueryPlan,
        mids: tuple[str, ...],
        profile: RelationProfile,
        trace: list[dict],
    ) -> AnswerSet:
        all_evidence: list[EvidenceRecord] = []
        all_claims: list[GroundedClaim] = []
        final: list[str] = []
        source_triples = tuple(
            _edge_triple(plan.patterns[0], plan.directions[0], _anchor_uri(plan.patterns[0], plan.directions[0]), mid)
            for mid in mids
        )
        for mid in mids:
            evidence, _ = self._retrieve_evidence(
                question, mid, profile, plan.directions[1], trace
            )
            all_evidence.extend(evidence)
            sentence_counts = Counter(record.sentence for record in evidence)
            surface_counts, surface_sentence_counts = _candidate_surface_counts(
                evidence
            )
            for record in evidence:
                claim = self._claim_from_evidence(
                    question,
                    record,
                    mid,
                    profile,
                    plan.directions[1],
                    hop_count=2,
                    sentence_candidate_count=sentence_counts[record.sentence],
                    candidate_surface_support_count=surface_counts[
                        _candidate_surface_key(record)
                    ],
                    candidate_surface_sentence_count=surface_sentence_counts[
                        _candidate_surface_key(record)
                    ],
                )
                all_claims.append(claim)
                if claim.status != "auto_confirmed":
                    continue
                staged_answers = verify_staged_query(
                    render_plan_sparql(plan),
                    source_triples,
                    claim,
                    plan.answer_variable or "answer",
                )
                trace.append(
                    {
                        "stage": "two_hop_staging",
                        "missing_edge": 2,
                        "candidate": claim.answer_uri,
                        "answers": list(staged_answers),
                    }
                )
                if not staged_answers:
                    all_claims[-1] = _reject_claim(claim, "full_query_reexecution_failed")
                    continue
                if self.commit_graph:
                    self.provenance.add_claim(claim, tuple(all_evidence))
                final.extend(staged_answers)
        state = "recovered" if final else _claim_failure_state(tuple(all_claims))
        confirmed_claims = tuple(
            claim for claim in all_claims if claim.status == "auto_confirmed"
        )
        return self._answer_set(
            question,
            plan,
            (),
            tuple(all_claims),
            tuple(dict.fromkeys(final)),
            state,
            trace,
            evidence=tuple(all_evidence),
            graph_facts=merge_graph_facts(
                source_facts_from_triples(
                    question,
                    plan,
                    source_triples,
                    source_uri=getattr(self.dbpedia, "endpoint", ""),
                    source_version=getattr(self.dbpedia, "snapshot_id", "live"),
                ),
                augmentation_facts(
                    question, plan, confirmed_claims, tuple(all_evidence)
                ),
            ),
        )

    def _recover_missing_first_edge(
        self,
        question: str,
        plan: QueryPlan,
        anchor_uri: str,
        profile: RelationProfile,
        trace: list[dict],
    ) -> AnswerSet:
        evidence, searches = self._retrieve_evidence(
            question, anchor_uri, profile, plan.directions[0], trace
        )
        if not evidence:
            return self._answer_set(
                question,
                plan,
                (),
                (),
                (),
                _empty_evidence_state(searches),
                trace,
            )
        claims = []
        final = []
        verified_source_triples: list[tuple[str, str, str]] = []
        sentence_counts = Counter(record.sentence for record in evidence)
        surface_counts, surface_sentence_counts = _candidate_surface_counts(evidence)
        for record in evidence:
            claim = self._claim_from_evidence(
                question,
                record,
                anchor_uri,
                profile,
                plan.directions[0],
                hop_count=2,
                sentence_candidate_count=sentence_counts[record.sentence],
                candidate_surface_support_count=surface_counts[
                    _candidate_surface_key(record)
                ],
                candidate_surface_sentence_count=surface_sentence_counts[
                    _candidate_surface_key(record)
                ],
            )
            claims.append(claim)
            mid = claim.answer_uri
            if claim.status != "auto_confirmed" or not mid:
                continue
            second_plan = _one_edge_plan(
                plan.patterns[1], plan.directions[1], mid, "answer"
            )
            second_result = self.dbpedia.execute_plan(second_plan)
            trace.append(_adapter_trace("two_hop_second_edge_anchor", second_result))
            if second_result.status == "source_error":
                claims[-1] = _reject_claim(claim, "second_edge_source_error")
                continue
            if not second_result.values:
                # This is the explicit two-missing-edge rollback condition.
                claims[-1] = _reject_claim(claim, "both_edges_missing")
                continue
            source_triples = tuple(
                _edge_triple(plan.patterns[1], plan.directions[1], mid, answer)
                for answer in second_result.values
            )
            staged_answers = verify_staged_query(
                render_plan_sparql(plan),
                source_triples,
                claim,
                plan.answer_variable or "answer",
            )
            trace.append(
                {
                    "stage": "two_hop_staging",
                    "missing_edge": 1,
                    "candidate": mid,
                    "answers": list(staged_answers),
                }
            )
            if not staged_answers:
                claims[-1] = _reject_claim(claim, "full_query_reexecution_failed")
                continue
            if self.commit_graph:
                self.provenance.add_claim(claim, evidence)
            verified_source_triples.extend(source_triples)
            final.extend(staged_answers)
        state = "recovered" if final else _claim_failure_state(tuple(claims))
        confirmed_claims = tuple(
            claim for claim in claims if claim.status == "auto_confirmed"
        )
        return self._answer_set(
            question,
            plan,
            (),
            tuple(claims),
            tuple(dict.fromkeys(final)),
            state,
            trace,
            evidence=evidence,
            graph_facts=merge_graph_facts(
                source_facts_from_triples(
                    question,
                    plan,
                    verified_source_triples,
                    source_uri=getattr(self.dbpedia, "endpoint", ""),
                    source_version=getattr(self.dbpedia, "snapshot_id", "live"),
                ),
                augmentation_facts(question, plan, confirmed_claims, evidence),
            ),
        )

    def _retrieve_evidence(
        self,
        question: str,
        entity_uri: str,
        profile: RelationProfile,
        direction: str,
        trace: list[dict],
    ) -> tuple[tuple[EvidenceRecord, ...], tuple[EvidenceSearchResult, ...]]:
        label = _uri_label(entity_uri)
        searches = tuple(
            source.search(
                entity_label=label,
                entity_uri=entity_uri,
                question=question,
                relation=profile,
                direction=direction,
            )
            for source in self.evidence_sources
        )
        for source, result in zip(self.evidence_sources, searches, strict=True):
            trace.append(
                {
                    "stage": "evidence_source",
                    "source": type(source).__name__,
                    "direction": direction,
                    "status": result.status,
                    "record_count": len(result.records),
                    "request_count": result.request_count,
                    "latency_ms": result.latency_ms,
                    "cache_hit": result.cache_hit,
                    "error": result.error,
                }
            )
        records = tuple(
            {record.evidence_id: record for result in searches for record in result.records}.values()
        )
        return records, searches

    def _claim_from_evidence(
        self,
        question: str,
        evidence: EvidenceRecord,
        anchor_uri: str,
        profile: RelationProfile,
        direction: str,
        *,
        hop_count: int,
        sentence_candidate_count: int = 1,
        candidate_surface_support_count: int = 1,
        candidate_surface_sentence_count: int = 1,
    ) -> GroundedClaim:
        evidence_score = _evidence_score(evidence)
        if evidence_score < self.evidence_threshold:
            if direction == "forward":
                subject_uri, object_uri = anchor_uri, None
            else:
                subject_uri, object_uri = "urn:lodqa:unresolved", anchor_uri
            return GroundedClaim(
                subject_uri=subject_uri,
                predicate_uri=profile.predicate_uri,
                object_uri=object_uri,
                object_text=evidence.candidate_surface or "",
                evidence_ids=(evidence.evidence_id,),
                grounding_method=None,
                stage_scores={
                    "mapping": 1.0,
                    "evidence": evidence_score,
                    "grounding": 0.0,
                },
                status="rejected",
                rejection_reason="evidence_score_below_threshold",
                answer_uri=None,
                answer_text=evidence.candidate_surface,
            )
        outcome: GroundingOutcome = self.grounder.ground(evidence, profile, direction)
        candidate_uri = outcome.uri
        acceptance_score: float | None = None
        acceptance_rejection: str | None = None
        acceptance_status = outcome.status
        if (
            self.evidence_acceptance is not None
            and outcome.status == "auto_confirmed"
            and candidate_uri
        ):
            type_result = self.dbpedia.entity_types(candidate_uri)
            if type_result.status == "source_error":
                acceptance_status = "review_required"
                acceptance_rejection = "acceptance_type_source_error"
            else:
                expected_type = (
                    profile.range_uri if direction == "forward" else profile.domain_uri
                )
                candidate_types = type_result.values
                answer_type = self.ontology.infer_answer_type(
                    question,
                    excluded_entity_label=_uri_label(anchor_uri),
                )
                answer_type_comparable = bool(answer_type and candidate_types)
                answer_type_compatible = bool(
                    answer_type_comparable
                    and self.ontology.is_type_compatible(
                        candidate_types, answer_type
                    )
                )
                scored_evidence = replace(
                    evidence,
                    metadata={
                        **evidence.metadata,
                        "sentence_candidate_count": sentence_candidate_count,
                        "candidate_surface_support_count": (
                            candidate_surface_support_count
                        ),
                        "candidate_surface_sentence_count": (
                            candidate_surface_sentence_count
                        ),
                    },
                )
                acceptance_shape = shape_key(hop_count, direction)
                acceptance_score = self.evidence_acceptance.score(
                    acceptance_features(
                        question=question,
                        evidence=scored_evidence,
                        relation=profile,
                        direction=direction,
                        hop_count=hop_count,
                        answer_type_uri=answer_type,
                        anchor_uri=anchor_uri,
                        candidate_uri=candidate_uri,
                        candidate_type_known=bool(candidate_types),
                        candidate_type_compatible=bool(
                            expected_type
                            and candidate_types
                            and self.ontology.is_type_compatible(
                                candidate_types, expected_type
                            )
                        ),
                        candidate_answer_type_comparable=answer_type_comparable,
                        candidate_answer_type_compatible=answer_type_compatible,
                    ),
                    shape=acceptance_shape,
                )
                required = self.evidence_acceptance.threshold(
                    acceptance_shape
                )
                if acceptance_score < required:
                    acceptance_status = "rejected"
                    acceptance_rejection = "evidence_acceptance_below_threshold"
        if direction == "forward":
            subject_uri, object_uri = anchor_uri, candidate_uri
        else:
            subject_uri, object_uri = candidate_uri or "urn:lodqa:unresolved", anchor_uri
        stage_scores = {
            "mapping": 1.0,
            "evidence": evidence_score,
            "grounding": 1.0 if candidate_uri else 0.0,
        }
        if acceptance_score is not None:
            stage_scores["acceptance"] = acceptance_score
        return GroundedClaim(
            subject_uri=subject_uri,
            predicate_uri=profile.predicate_uri,
            object_uri=object_uri,
            object_text=evidence.candidate_surface or "",
            evidence_ids=(evidence.evidence_id,),
            grounding_method=outcome.method,
            stage_scores=stage_scores,
            status=acceptance_status,  # type: ignore[arg-type]
            rejection_reason=acceptance_rejection or outcome.rejection_reason,
            answer_uri=(candidate_uri if acceptance_status == "auto_confirmed" else None),
            answer_text=evidence.candidate_surface,
        )

    def _profile(self, predicate_uri: str) -> RelationProfile | None:
        return self.ontology.profile(
            predicate_uri,
            allow_uri_fallback=True,
        )

    def _typed_graph_facts(
        self, graph_facts: tuple[GraphFact, ...]
    ) -> tuple[GraphFact, ...]:
        typed = []
        for fact in graph_facts:
            profile = self._profile(fact.predicate_uri)
            typed.append(
                replace(
                    fact,
                    subject_type=(
                        _uri_label(profile.domain_uri)
                        if profile and profile.domain_uri
                        else fact.subject_type
                    ),
                    object_type=(
                        _uri_label(profile.range_uri)
                        if profile and profile.range_uri
                        else fact.object_type
                    ),
                )
            )
        return tuple(typed)

    def _answer_set(
        self,
        question: str,
        plan: QueryPlan,
        baseline: tuple[str, ...],
        claims: tuple[GroundedClaim, ...],
        final: tuple[str, ...],
        state: str,
        trace: list[dict],
        *,
        evidence: tuple[EvidenceRecord, ...] = (),
        graph_facts: tuple[GraphFact, ...] = (),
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
            graph_facts=self._typed_graph_facts(graph_facts),
        )

    def _unsupported(self, question: str, reason: str) -> AnswerSet:
        plan = QueryPlan(
            answer_variable=None,
            patterns=(),
            directions=(),
            candidate_path=(),
            supported=False,
            unsupported_reason=reason,
        )
        return self._answer_set(question, plan, (), (), (), "unsupported", [])

    def _compat_answer(self, answer_set: AnswerSet) -> Answer:
        record = answer_set.evidence[0] if answer_set.evidence else None
        evidence = (
            CandidateEvidence(
                candidate=record.candidate_surface or "",
                sentence=record.sentence,
                similarity=1.0,
                anchor_target=record.candidate_target,
            )
            if record
            else None
        )
        entity_uri = ""
        if answer_set.query_plan.patterns:
            entity_uri = _anchor_uri(
                answer_set.query_plan.patterns[0], answer_set.query_plan.directions[0]
            ) or ""
        return Answer(
            question=answer_set.question,
            entity_uri=entity_uri,
            relation_chain=answer_set.query_plan.candidate_path,
            answer_text=answer_set.answer_text,
            answer_uri=answer_set.answer_uri,
            evidence=evidence,
            used_augmentation=answer_set.failure_state != "baseline_answer",
            raw_candidates=tuple(
                record.candidate_surface or "" for record in answer_set.evidence
            ),
            grounding_method=answer_set.claims[0].grounding_method if answer_set.claims else None,
            grounding_status=answer_set.claims[0].status if answer_set.claims else None,
        )


def _evidence_score(evidence: EvidenceRecord) -> float:
    ranking = evidence.metadata.get("ranking") or {}
    if "combined" not in ranking:
        # Compatibility for deterministic fixture/custom adapters predating the
        # ranked EvidenceRecord contract. Production sources always serialize it.
        return 1.0
    try:
        return max(0.0, min(1.0, float(ranking["combined"])))
    except (TypeError, ValueError):
        return 0.0


def _anchor_uri(pattern: TriplePattern, direction: str) -> str | None:
    value = pattern.subject if direction == "forward" else pattern.obj
    return value if value.startswith(("http://", "https://")) else None


def _one_edge_plan(
    pattern: TriplePattern,
    direction: str,
    anchor_uri: str,
    answer_variable: str,
) -> QueryPlan:
    if direction == "forward":
        edge = TriplePattern(anchor_uri, pattern.predicate, f"?{answer_variable}")
    else:
        edge = TriplePattern(f"?{answer_variable}", pattern.predicate, anchor_uri)
    return QueryPlan(
        answer_variable=answer_variable,
        patterns=(edge,),
        directions=(direction,),  # type: ignore[arg-type]
        candidate_path=(pattern.predicate,),
        source="ontology_planner",
    )


def _edge_triple(
    pattern: TriplePattern,
    direction: str,
    anchor_uri: str | None,
    answer_uri: str,
) -> tuple[str, str, str]:
    if not anchor_uri:
        raise ValueError("Missing edge anchor")
    if direction == "forward":
        return anchor_uri, pattern.predicate, answer_uri
    return answer_uri, pattern.predicate, anchor_uri


def _adapter_trace(stage: str, result: AdapterResult) -> dict:
    return {
        "stage": stage,
        "status": result.status,
        "answer_count": len(result.values),
        "request_count": result.request_count,
        "latency_ms": result.latency_ms,
        "cache_hit": result.cache_hit,
        "error": result.error,
    }


def _empty_evidence_state(results: tuple[EvidenceSearchResult, ...]) -> str:
    if results and all(result.status == "source_error" for result in results):
        return "source_error"
    return "no_evidence"


def _candidate_surface_key(record: EvidenceRecord) -> str:
    return " ".join((record.candidate_surface or "").casefold().split())


def _candidate_surface_counts(
    records: tuple[EvidenceRecord, ...] | list[EvidenceRecord],
) -> tuple[Counter[str], Counter[str]]:
    support = Counter(_candidate_surface_key(record) for record in records)
    sentences: dict[str, set[str]] = defaultdict(set)
    for record in records:
        sentences[_candidate_surface_key(record)].add(record.sentence)
    return support, Counter({key: len(values) for key, values in sentences.items()})


def _claim_failure_state(claims: tuple[GroundedClaim, ...]) -> str:
    if any(
        claim.rejection_reason and "source_error" in claim.rejection_reason
        for claim in claims
    ):
        return "source_error"
    if any(claim.status == "review_required" for claim in claims):
        return "review_required"
    return "ungrounded"


def _deduplicate_confirmed(claims: tuple[GroundedClaim, ...]) -> tuple[GroundedClaim, ...]:
    return tuple(
        {
            claim.answer_uri: claim
            for claim in claims
            if claim.status == "auto_confirmed" and claim.answer_uri
        }.values()
    )


def _reject_claim(claim: GroundedClaim, reason: str) -> GroundedClaim:
    return GroundedClaim(
        subject_uri=claim.subject_uri,
        predicate_uri=claim.predicate_uri,
        object_uri=claim.object_uri,
        object_text=claim.object_text,
        evidence_ids=claim.evidence_ids,
        grounding_method=claim.grounding_method,
        stage_scores=claim.stage_scores,
        status="rejected",
        rejection_reason=reason,
        answer_uri=claim.answer_uri,
        answer_text=claim.answer_text,
        aligned_object_uris=claim.aligned_object_uris,
        metadata=claim.metadata,
    )


def _uri_label(uri: str) -> str:
    return unquote(uri.rsplit("/", 1)[-1]).replace("_", " ")


def _is_uri_value(value: str) -> bool:
    return value.startswith(("http://", "https://"))
