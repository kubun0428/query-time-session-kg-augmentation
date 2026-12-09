from __future__ import annotations

from dataclasses import dataclass, replace
import re
from typing import Protocol

from .local_graph import LocalGraph
from .masking import MaskTemplateGenerator
from .models import Answer, CandidateEvidence, NormalizedQuery, Triple
from .normalizer import QuestionNormalizer, labelize_entity
from .sparql_client import SparqlClient, selected_result_key
from .uri_mapper import DBpediaUriMapper
from .wikipedia import WikipediaEvidenceRetriever, sentence_supports_candidate_relation


class CandidateGenerator(Protocol):
    def generate(self, masked_sentence: str) -> list[str]:
        ...


class SimilarityChecker(Protocol):
    def is_valid(self, sentence: str, evidence: str) -> float | None:
        ...


@dataclass
class LodqaPipeline:
    normalizer: QuestionNormalizer
    sparql: SparqlClient
    mlm: CandidateGenerator
    wikipedia: WikipediaEvidenceRetriever
    verifier: SimilarityChecker
    uri_mapper: DBpediaUriMapper
    local_graph: LocalGraph
    mask_generator: MaskTemplateGenerator
    enable_grounding: bool = True
    enable_local_graph_insert: bool = True
    enable_direct_candidates: bool = True
    enable_mlm_candidates: bool = True
    enable_subject_filter: bool = True
    enable_contextual_place_grounding: bool = False

    def answer(self, question: str) -> Answer:
        normalized = self.normalizer.normalize(question)
        return self._answer_normalized(normalized)

    def answer_with_entity(self, question: str, entity_uri: str) -> Answer:
        normalized = self.normalizer.normalize_with_entity(question, entity_uri)
        return self._answer_normalized(normalized)

    def answer_sparql(self, sparql: str, normalized: NormalizedQuery) -> Answer:
        normalized = NormalizedQuery(
            original_question=normalized.original_question,
            sparql=sparql,
            patterns=normalized.patterns,
            entity_uri=normalized.entity_uri,
            relation_chain=normalized.relation_chain,
        )
        return self._answer_normalized(normalized)

    def _answer_normalized(self, normalized: NormalizedQuery) -> Answer:
        sparql_result = self.sparql.query(normalized.sparql, normalized.patterns)
        answer_key = selected_result_key(normalized.sparql)
        answers = list(sparql_result.primary_values(answer_key, fallback_to_first=False))
        if not answers:
            pattern_key = normalized.primary_result_key()
            if pattern_key and pattern_key != answer_key:
                answers = list(sparql_result.primary_values(pattern_key, fallback_to_first=False))
        if answers:
            return Answer(
                question=normalized.original_question,
                entity_uri=normalized.entity_uri,
                relation_chain=normalized.relation_chain,
                answer_text=answers[0],
                answer_uri=answers[0],
                evidence=None,
                used_augmentation=False,
                raw_candidates=tuple(answers),
            )

        masked = self.mask_generator.generate(normalized)
        extracted_candidates = (
            self.wikipedia.extract_candidates(
                labelize_entity(normalized.entity_uri),
                normalized.relation_chain,
            )
            if self.enable_direct_candidates
            else []
        )
        extracted_candidate_set = {candidate.lower() for candidate in extracted_candidates}
        candidates = _merge_candidates(
            extracted_candidates,
            self.mlm.generate(masked.template) if self.enable_mlm_candidates else [],
        )
        if not candidates:
            return Answer(
                question=normalized.original_question,
                entity_uri=normalized.entity_uri,
                relation_chain=normalized.relation_chain,
                answer_text="Unknown",
                answer_uri=None,
                evidence=None,
                used_augmentation=True,
                raw_candidates=tuple(),
            )

        best = None
        entity_label = labelize_entity(normalized.entity_uri)
        for candidate in candidates:
            sentences = self.wikipedia.search_sentences(
                entity_label,
                candidate,
                relation_chain=normalized.relation_chain,
                limit=2,
            )
            for sentence in sentences:
                score = self.verifier.is_valid(
                    f"{masked.base_sentence} {candidate}",
                    sentence,
                )
                if (
                    score is None
                    and candidate.lower() in extracted_candidate_set
                    and _is_relation_evidence(sentence, candidate, normalized.relation_chain)
                ):
                    score = 0.9
                if score is None:
                    continue
                if self.enable_subject_filter and not _is_subject_consistent_evidence(
                    entity_label, sentence, normalized.relation_chain
                ):
                    continue
                if candidate.lower() in extracted_candidate_set:
                    score = min(score + 0.2, 0.999)
                evidence = CandidateEvidence(
                    candidate=candidate,
                    sentence=sentence,
                    similarity=score,
                )
                if best is None or evidence.similarity > best.similarity:
                    best = evidence

        if best is None:
            return Answer(
                question=normalized.original_question,
                entity_uri=normalized.entity_uri,
                relation_chain=normalized.relation_chain,
                answer_text="Unknown",
                answer_uri=None,
                evidence=None,
                used_augmentation=True,
                raw_candidates=tuple(candidates),
            )

        if best.candidate.strip().lower() == "unknown":
            return Answer(
                question=normalized.original_question,
                entity_uri=normalized.entity_uri,
                relation_chain=normalized.relation_chain,
                answer_text="Unknown",
                answer_uri=None,
                evidence=None,
                used_augmentation=True,
                raw_candidates=tuple(candidates),
            )

        grounding_method = None
        grounding_status = None
        grounding_candidates: tuple[dict, ...] = ()
        candidate_uris: tuple[str, ...] = ()
        if self.enable_contextual_place_grounding and _is_place_relation(
            normalized.relation_chain
        ):
            context = self.wikipedia.find_place_context(
                entity_label,
                best.candidate,
                best.sentence,
            )
            best = replace(
                best,
                full_place_expression=context.full_expression,
                anchor_target=context.anchor_target,
                place_qualifiers=context.qualifiers,
            )
            decision = self.uri_mapper.resolve_place(
                best.candidate,
                full_expression=context.full_expression,
                anchor_target=context.anchor_target,
                qualifiers=context.qualifiers,
            ) if self.enable_grounding else None
            uri = decision.uri if decision else None
            grounding_method = decision.method if decision else None
            grounding_status = decision.status if decision else "ungrounded"
            grounding_candidates = tuple(
                candidate.to_dict() for candidate in decision.candidates
            ) if decision else ()
            candidate_uris = tuple(
                candidate["uri"] for candidate in grounding_candidates
            )
        else:
            uri = self.uri_mapper.map_label(best.candidate) if self.enable_grounding else None
            grounding_status = "auto_confirmed" if uri else "ungrounded"
        if uri and self.enable_local_graph_insert and len(normalized.relation_chain) == 1:
            triple = Triple(
                subject=normalized.entity_uri,
                predicate=normalized.relation_chain[0],
                obj=uri,
            )
            self.local_graph.add(triple)

        return Answer(
            question=normalized.original_question,
            entity_uri=normalized.entity_uri,
            relation_chain=normalized.relation_chain,
            answer_text=best.candidate,
            answer_uri=uri,
            evidence=best,
            used_augmentation=True,
            raw_candidates=tuple(candidates),
            grounding_method=grounding_method,
            grounding_status=grounding_status,
            candidate_uris=candidate_uris,
            grounding_candidates=grounding_candidates,
        )


def _merge_candidates(primary: list[str], secondary: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for candidate in [*primary, *secondary]:
        normalized = candidate.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        merged.append(candidate)
    return merged


def _is_relation_evidence(sentence: str, candidate: str, relation_chain: tuple[str, ...]) -> bool:
    return sentence_supports_candidate_relation(
        sentence,
        candidate,
        relation_chain,
    )


def _is_place_relation(relation_chain: tuple[str, ...]) -> bool:
    if not relation_chain:
        return False
    predicate = relation_chain[0]
    return any(
        predicate.endswith(suffix)
        for suffix in (
            "birthPlace",
            "placeOfBirth",
            "birthplace",
            "deathPlace",
            "placeOfDeath",
        )
    )


_RELATED_PERSON_PATTERN = re.compile(
    r"\b("
    r"mother|father|parent|parents|stepmother|stepfather|"
    r"son|daughter|brother|sister|wife|husband|spouse|partner"
    r")\b",
    re.IGNORECASE,
)


def _is_subject_consistent_evidence(
    entity_label: str,
    sentence: str,
    relation_chain: tuple[str, ...],
) -> bool:
    if not relation_chain:
        return True

    predicate = relation_chain[0]
    if not (
        predicate.endswith("birthPlace")
        or predicate.endswith("placeOfBirth")
        or predicate.endswith("birthplace")
        or predicate.endswith("deathPlace")
        or predicate.endswith("placeOfDeath")
    ):
        return True

    relation_index = _relation_cue_index(sentence, predicate)
    if relation_index == -1:
        return True

    prefix = _without_subject_label(sentence[:relation_index], entity_label)
    if _RELATED_PERSON_PATTERN.search(prefix):
        return False
    return True


def _without_subject_label(value: str, entity_label: str) -> str:
    if not entity_label.strip():
        return value
    return re.sub(
        re.escape(entity_label),
        " ",
        value,
        flags=re.IGNORECASE,
    )


def _relation_cue_index(sentence: str, predicate: str) -> int:
    lowered = sentence.lower()
    if (
        predicate.endswith("birthPlace")
        or predicate.endswith("placeOfBirth")
        or predicate.endswith("birthplace")
    ):
        indexes = [
            index
            for token in ("born", "birth")
            if (index := lowered.find(token)) != -1
        ]
        return min(indexes) if indexes else -1
    if predicate.endswith("deathPlace") or predicate.endswith("placeOfDeath"):
        indexes = [
            index
            for token in ("died", "death")
            if (index := lowered.find(token)) != -1
        ]
        return min(indexes) if indexes else -1
    return -1
