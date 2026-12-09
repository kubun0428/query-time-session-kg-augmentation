from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from .adapters import DBpediaAdapter, EntityCandidate
from .models import EvidenceRecord, RelationProfile


@dataclass(frozen=True)
class GroundingOutcome:
    uri: str | None
    method: str | None
    status: str
    candidates: tuple[EntityCandidate, ...] = ()
    trace: tuple[dict, ...] = ()
    rejection_reason: str | None = None


@dataclass
class ConservativeGrounder:
    dbpedia: DBpediaAdapter
    wikidata_prefix: str = "http://www.wikidata.org/entity/"
    use_anchor_context: bool = True
    enforce_range_type: bool = True

    def ground(
        self,
        evidence: EvidenceRecord,
        relation: RelationProfile,
        direction: str,
    ) -> GroundingOutcome:
        surface = (evidence.candidate_surface or "").strip()
        if not surface:
            return GroundingOutcome(
                uri=None,
                method=None,
                status="ungrounded",
                rejection_reason="missing_candidate_surface",
            )
        expected_type = relation.range_uri if direction == "forward" else relation.domain_uri
        trace: list[dict] = []

        if evidence.candidate_target and self.use_anchor_context:
            anchor_uri = self.dbpedia.canonicalize_wikipedia_target(
                evidence.candidate_target
            )
            trace.append(
                {
                    "stage": "wikipedia_anchor",
                    "target": evidence.candidate_target,
                    "uri": anchor_uri,
                }
            )
            if anchor_uri:
                redirect = self.dbpedia.redirect_target(anchor_uri)
                trace.append(
                    {
                        "stage": "dbpedia_redirect",
                        "uri": anchor_uri,
                        "values": list(redirect.values),
                        "source_status": redirect.status,
                        "error": redirect.error,
                    }
                )
                if redirect.status == "source_error":
                    return GroundingOutcome(
                        uri=None,
                        method="wikipedia_anchor",
                        status="review_required",
                        candidates=(EntityCandidate(anchor_uri, surface),),
                        trace=tuple(trace),
                        rejection_reason="redirect_source_error",
                    )
                if len(redirect.values) > 1:
                    return GroundingOutcome(
                        uri=None,
                        method="wikipedia_anchor",
                        status="review_required",
                        candidates=tuple(
                            EntityCandidate(uri, surface) for uri in redirect.values
                        ),
                        trace=tuple(trace),
                        rejection_reason="ambiguous_redirect",
                    )
                if redirect.values:
                    anchor_uri = redirect.values[0]
                validated = self._validate(anchor_uri, expected_type, trace)
                if validated == "valid":
                    self._append_same_as(anchor_uri, trace)
                    return GroundingOutcome(
                        uri=anchor_uri,
                        method="wikipedia_anchor",
                        status="auto_confirmed",
                        candidates=(EntityCandidate(anchor_uri, surface),),
                        trace=tuple(trace),
                    )
                if validated == "source_error":
                    return GroundingOutcome(
                        uri=None,
                        method="wikipedia_anchor",
                        status="review_required",
                        candidates=(EntityCandidate(anchor_uri, surface),),
                        trace=tuple(trace),
                        rejection_reason="type_check_source_error",
                    )

        lookup_result = self.dbpedia.lookup(surface, limit=10)
        lookup_candidates = lookup_result.candidates
        trace.append(
            {
                "stage": "dbpedia_lookup_request",
                "status": lookup_result.status,
                "request_count": lookup_result.request_count,
                "cache_hit": lookup_result.cache_hit,
                "error": lookup_result.error,
            }
        )
        if lookup_result.status == "source_error":
            return GroundingOutcome(
                uri=None,
                method=None,
                status="review_required",
                trace=tuple(trace),
                rejection_reason="lookup_source_error",
            )
        exact = tuple(
            candidate
            for candidate in lookup_candidates
            if _labels_equal(candidate.label, surface)
            or any(_labels_equal(label, surface) for label in candidate.redirect_labels)
        )
        trace.append(
            {
                "stage": "exact_label_redirect",
                "surface": surface,
                "candidates": [candidate.uri for candidate in exact],
            }
        )
        exact_valid, exact_source_error = self._type_filter(exact, expected_type, trace)
        if len(exact_valid) == 1:
            uri = exact_valid[0].uri
            self._append_same_as(uri, trace)
            return GroundingOutcome(
                uri=uri,
                method="exact_label_redirect",
                status="auto_confirmed",
                candidates=exact_valid,
                trace=tuple(trace),
            )
        if len(exact_valid) > 1:
            return GroundingOutcome(
                uri=None,
                method=None,
                status="review_required",
                candidates=exact_valid,
                trace=tuple(trace),
                rejection_reason="ambiguous_exact_label",
            )

        broader_valid, broader_source_error = self._type_filter(
            lookup_candidates, expected_type, trace
        )
        trace.append(
            {
                "stage": "dbpedia_lookup",
                "surface": surface,
                "candidates": [candidate.uri for candidate in broader_valid],
            }
        )
        if len(broader_valid) == 1:
            uri = broader_valid[0].uri
            self._append_same_as(uri, trace)
            return GroundingOutcome(
                uri=uri,
                method="dbpedia_lookup_type_unique",
                status="auto_confirmed",
                candidates=broader_valid,
                trace=tuple(trace),
            )
        if broader_valid or exact_source_error or broader_source_error:
            return GroundingOutcome(
                uri=None,
                method=None,
                status="review_required",
                candidates=broader_valid or exact or lookup_candidates,
                trace=tuple(trace),
                rejection_reason=(
                    "type_check_source_error"
                    if exact_source_error or broader_source_error
                    else "ambiguous_lookup"
                ),
            )
        if lookup_candidates:
            return GroundingOutcome(
                uri=None,
                method=None,
                status="rejected",
                candidates=lookup_candidates,
                trace=tuple(trace),
                rejection_reason="range_type_mismatch",
            )
        return GroundingOutcome(
            uri=None,
            method=None,
            status="ungrounded",
            trace=tuple(trace),
            rejection_reason="no_dbpedia_candidate",
        )

    def _type_filter(
        self,
        candidates: tuple[EntityCandidate, ...],
        expected_type: str | None,
        trace: list[dict],
    ) -> tuple[tuple[EntityCandidate, ...], bool]:
        valid = []
        source_error = False
        for candidate in candidates:
            decision = self._validate(candidate.uri, expected_type, trace)
            if decision == "valid":
                valid.append(candidate)
            elif decision == "source_error":
                source_error = True
        return tuple(valid), source_error

    def _validate(
        self,
        uri: str,
        expected_type: str | None,
        trace: list[dict],
    ) -> str:
        if not self.enforce_range_type:
            trace.append(
                {
                    "stage": "range_type",
                    "uri": uri,
                    "expected_type": expected_type,
                    "valid": True,
                    "source_status": "disabled",
                }
            )
            return "valid"
        valid, result = self.dbpedia.validate_type(uri, expected_type)
        trace.append(
            {
                "stage": "range_type",
                "uri": uri,
                "expected_type": expected_type,
                "valid": valid,
                "source_status": result.status,
            }
        )
        if result.status == "source_error":
            return "source_error"
        return "valid" if valid else "mismatch"

    def _append_same_as(self, uri: str, trace: list[dict]) -> None:
        result = self.dbpedia.same_as(uri, target_prefix=self.wikidata_prefix)
        trace.append(
            {
                "stage": "wikidata_same_as",
                "uri": uri,
                "values": list(result.values),
                "source_status": result.status,
            }
        )


def _labels_equal(left: str, right: str) -> bool:
    return _normalize_label(left) == _normalize_label(right)


def _normalize_label(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    without_marks = "".join(
        character for character in decomposed if not unicodedata.combining(character)
    )
    return " ".join(re.findall(r"[a-z0-9]+", without_marks.casefold()))
