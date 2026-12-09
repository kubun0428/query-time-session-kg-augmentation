from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

from .models import EvidenceRecord, RelationProfile
from .planner import profile_text, tokenize


FEATURE_NAMES_V1 = (
    "retrieval_combined",
    "question_lexical",
    "relation_lexical",
    "question_semantic",
    "relation_semantic",
    "subject_alignment",
    "anchor_signal",
    "has_object_span",
    "has_relation_span",
    "has_subject_span",
    "relation_object_distance",
    "object_before_relation",
    "object_after_relation",
    "object_overlaps_relation",
    "object_relative_position",
    "candidate_token_count",
    "candidate_length",
    "candidate_question_overlap",
    "candidate_relation_overlap",
    "candidate_answer_type_overlap",
    "answer_type_available",
    "candidate_is_anchor",
    "sentence_has_negation",
    "reverse_direction",
    "two_hop",
    "sentence_candidate_count",
)

FEATURE_NAMES_V2 = FEATURE_NAMES_V1 + (
    "retrieval_is_infobox",
    "relation_alignment_lexical",
    "relation_alignment_semantic",
    "infobox_field_relation_overlap",
    "infobox_field_question_overlap",
    "candidate_type_known",
    "candidate_type_compatible",
)

FEATURE_NAMES_V3 = FEATURE_NAMES_V2 + (
    "retrieval_is_reverse_page_title",
    "reverse_search_rank_reciprocal",
)

FEATURE_NAMES_V4 = FEATURE_NAMES_V3 + (
    "candidate_answer_type_comparable",
    "candidate_answer_type_compatible",
)

FEATURE_NAMES_V5 = FEATURE_NAMES_V4 + (
    "candidate_surface_support_count",
    "candidate_surface_sentence_count",
)

FEATURE_NAMES_V6 = FEATURE_NAMES_V5 + (
    "relation_candidate_gap_token_count",
    "relation_candidate_adjacent",
)

FEATURE_NAMES = FEATURE_NAMES_V6 + (
    "relation_between_arguments",
    "candidate_anchor_gap_token_count",
    "candidate_anchor_overlap",
)


@dataclass(frozen=True)
class EvidenceAcceptanceEstimator:
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float


@dataclass(frozen=True)
class EvidenceAcceptanceModel:
    model_id: str
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    coefficients: tuple[float, ...]
    intercept: float
    thresholds: dict[str, float]
    calibration_profile_id: str
    shape_estimators: dict[str, EvidenceAcceptanceEstimator] = field(
        default_factory=dict
    )

    @classmethod
    def load(cls, path: Path) -> "EvidenceAcceptanceModel":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") not in {
            "evidence-acceptance-model-v1",
            "evidence-acceptance-model-v2",
            "evidence-acceptance-model-v3",
            "evidence-acceptance-model-v4",
        }:
            raise ValueError("Unsupported evidence acceptance model schema")
        return cls(
            model_id=str(payload["model_id"]),
            feature_names=tuple(payload["feature_names"]),
            means=tuple(float(value) for value in payload["means"]),
            scales=tuple(float(value) for value in payload["scales"]),
            coefficients=tuple(float(value) for value in payload["coefficients"]),
            intercept=float(payload["intercept"]),
            thresholds={
                str(key): float(value)
                for key, value in payload.get("thresholds", {}).items()
            },
            calibration_profile_id=str(payload["calibration_profile_id"]),
            shape_estimators={
                str(shape): EvidenceAcceptanceEstimator(
                    means=tuple(float(value) for value in estimator["means"]),
                    scales=tuple(float(value) for value in estimator["scales"]),
                    coefficients=tuple(
                        float(value) for value in estimator["coefficients"]
                    ),
                    intercept=float(estimator["intercept"]),
                )
                for shape, estimator in (payload.get("shape_models") or {}).items()
            },
        )

    def score(
        self,
        features: tuple[float, ...],
        *,
        shape: str | None = None,
    ) -> float:
        supported_schema = self.feature_names in {
            FEATURE_NAMES_V1,
            FEATURE_NAMES_V2,
            FEATURE_NAMES_V3,
            FEATURE_NAMES_V4,
            FEATURE_NAMES_V5,
            FEATURE_NAMES_V6,
            FEATURE_NAMES,
        }
        if not supported_schema or len(features) < len(self.feature_names):
            raise ValueError("Evidence acceptance feature schema mismatch")
        features = features[: len(self.feature_names)]
        estimator = self.shape_estimators.get(shape or "")
        means = estimator.means if estimator else self.means
        scales = estimator.scales if estimator else self.scales
        coefficients = estimator.coefficients if estimator else self.coefficients
        intercept = estimator.intercept if estimator else self.intercept
        if not (
            len(means)
            == len(scales)
            == len(coefficients)
            == len(self.feature_names)
        ):
            raise ValueError("Evidence acceptance estimator size mismatch")
        logit = intercept
        for value, mean, scale, coefficient in zip(
            features,
            means,
            scales,
            coefficients,
            strict=True,
        ):
            logit += ((value - mean) / (scale or 1.0)) * coefficient
        if logit >= 0:
            return 1.0 / (1.0 + math.exp(-logit))
        exp_value = math.exp(logit)
        return exp_value / (1.0 + exp_value)

    def threshold(self, shape: str) -> float:
        return self.thresholds.get(shape, self.thresholds.get("overall", math.inf))


def acceptance_features(
    *,
    question: str,
    evidence: EvidenceRecord,
    relation: RelationProfile,
    direction: str,
    hop_count: int,
    answer_type_uri: str | None,
    anchor_uri: str,
    candidate_uri: str | None,
    candidate_type_known: bool = False,
    candidate_type_compatible: bool = False,
    candidate_answer_type_comparable: bool = False,
    candidate_answer_type_compatible: bool = False,
) -> tuple[float, ...]:
    ranking = evidence.metadata.get("ranking") or {}
    sentence_length = max(1, len(evidence.sentence))
    candidate_span = acceptance_candidate_span(evidence)
    anchor_span = acceptance_anchor_span(evidence)
    relation_span = evidence.relation_span
    distance = 1.0
    gap_token_count = 10.0
    candidate_anchor_gap_token_count = 10.0
    relation_between_arguments = 0.0
    candidate_anchor_overlap = 0.0
    before = after = overlap = 0.0
    if candidate_span and relation_span:
        if candidate_span[1] <= relation_span[0]:
            before = 1.0
            distance = (relation_span[0] - candidate_span[1]) / sentence_length
            gap_token_count = float(
                len(tokenize(evidence.sentence[candidate_span[1] : relation_span[0]]))
            )
        elif relation_span[1] <= candidate_span[0]:
            after = 1.0
            distance = (candidate_span[0] - relation_span[1]) / sentence_length
            gap_token_count = float(
                len(tokenize(evidence.sentence[relation_span[1] : candidate_span[0]]))
            )
        else:
            overlap = 1.0
            distance = 0.0
            gap_token_count = 0.0
    if candidate_span and anchor_span:
        if candidate_span[1] <= anchor_span[0]:
            candidate_anchor_gap_token_count = float(
                len(tokenize(evidence.sentence[candidate_span[1] : anchor_span[0]]))
            )
            if relation_span and (
                candidate_span[1] <= relation_span[0]
                and relation_span[1] <= anchor_span[0]
            ):
                relation_between_arguments = 1.0
        elif anchor_span[1] <= candidate_span[0]:
            candidate_anchor_gap_token_count = float(
                len(tokenize(evidence.sentence[anchor_span[1] : candidate_span[0]]))
            )
            if relation_span and (
                anchor_span[1] <= relation_span[0]
                and relation_span[1] <= candidate_span[0]
            ):
                relation_between_arguments = 1.0
        else:
            candidate_anchor_gap_token_count = 0.0
            candidate_anchor_overlap = 1.0

    candidate_tokens = set(tokenize(evidence.candidate_surface or ""))
    question_tokens = set(tokenize(question))
    relation_tokens = set(tokenize(profile_text(relation)))
    relation_key_tokens = set(
        tokenize(
            " ".join(
                (
                    _uri_local_label(relation.predicate_uri),
                    *(text for _, text in relation.labels),
                )
            )
        )
    )
    answer_type_tokens = set(
        tokenize(_uri_local_label(answer_type_uri)) if answer_type_uri else ()
    )
    infobox_field_tokens = set(
        tokenize(str(evidence.metadata.get("infobox_field") or ""))
    )
    relation_alignment = str(evidence.metadata.get("relation_alignment") or "")
    denominator = max(1, len(candidate_tokens))
    base_features = (
        _number(ranking.get("combined")),
        _number(ranking.get("question_lexical")),
        _number(ranking.get("relation_lexical")),
        _number(ranking.get("question_semantic")),
        _number(ranking.get("relation_semantic")),
        _number(ranking.get("subject_alignment")),
        _number(ranking.get("anchor_signal")),
        float(candidate_span is not None),
        float(relation_span is not None),
        float(evidence.subject_span is not None),
        min(1.0, distance),
        before,
        after,
        overlap,
        candidate_span[0] / sentence_length if candidate_span else 0.0,
        min(10.0, float(len(candidate_tokens))),
        min(2.0, len(evidence.candidate_surface or "") / 50.0),
        len(candidate_tokens & question_tokens) / denominator,
        len(candidate_tokens & relation_tokens) / denominator,
        len(candidate_tokens & answer_type_tokens) / denominator,
        float(answer_type_uri is not None),
        float(bool(candidate_uri) and candidate_uri == anchor_uri),
        float(bool(re.search(r"\b(?:no|not|never|without)\b", evidence.sentence, re.I))),
        float(direction == "reverse"),
        float(hop_count == 2),
        min(10.0, _number(evidence.metadata.get("sentence_candidate_count"), 1.0)),
    )
    v2_features = base_features + (
        float(evidence.retrieval_method == "entity_page_infobox_anchor"),
        float("lexical" in relation_alignment),
        float("semantic" in relation_alignment),
        _overlap(infobox_field_tokens, relation_key_tokens),
        _overlap(infobox_field_tokens, question_tokens),
        float(candidate_type_known),
        float(candidate_type_compatible),
    )
    is_reverse_page_title = (
        evidence.retrieval_method == "mediawiki_reverse_page_title"
    )
    search_rank = _number(evidence.metadata.get("search_rank"))
    v3_features = v2_features + (
        float(is_reverse_page_title),
        1.0 / max(1.0, search_rank) if is_reverse_page_title and search_rank else 0.0,
    )
    v4_features = v3_features + (
        float(candidate_answer_type_comparable),
        float(candidate_answer_type_compatible),
    )
    v5_features = v4_features + (
        min(
            10.0,
            _number(evidence.metadata.get("candidate_surface_support_count"), 1.0),
        ),
        min(
            10.0,
            _number(evidence.metadata.get("candidate_surface_sentence_count"), 1.0),
        ),
    )
    v6_features = v5_features + (
        min(10.0, gap_token_count),
        float(gap_token_count <= 1.0),
    )
    return v6_features + (
        relation_between_arguments,
        min(10.0, candidate_anchor_gap_token_count),
        candidate_anchor_overlap,
    )


def acceptance_candidate_span(
    evidence: EvidenceRecord,
) -> tuple[int, int] | None:
    """Return the span occupied by the candidate represented by an evidence row."""
    if evidence.retrieval_method == "mediawiki_reverse_page_title":
        return evidence.subject_span
    return evidence.object_span


def acceptance_anchor_span(
    evidence: EvidenceRecord,
) -> tuple[int, int] | None:
    """Return the known query-anchor span represented by an evidence row."""
    if evidence.retrieval_method == "mediawiki_reverse_page_title":
        return evidence.object_span
    return evidence.subject_span


def shape_key(hop_count: int, direction: str) -> str:
    return "2hop" if hop_count == 2 else f"1hop-{direction}"


def model_id(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return f"evidence-acceptance-sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _uri_local_label(uri: str | None) -> str:
    if not uri:
        return ""
    local = uri.rsplit("/", 1)[-1].replace("_", " ")
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", local)


def _overlap(left: set[str], right: set[str]) -> float:
    if not left:
        return 0.0
    return len(left & right) / len(left)
