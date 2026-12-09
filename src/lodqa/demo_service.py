from __future__ import annotations

from dataclasses import asdict, dataclass, fields as dataclass_fields, replace
from datetime import datetime, timezone
from enum import Enum
import json
import re
from typing import Iterable
import unicodedata
from urllib.error import URLError
from urllib.parse import quote

import requests

from .models import Answer, CandidateEvidence
from .models import Triple
from .normalizer import labelize_entity
from .pipeline import LodqaPipeline

DBPEDIA_RESOURCE_PREFIX = "http://dbpedia.org/resource/"
DBO_BIRTH_PLACE = "http://dbpedia.org/ontology/birthPlace"


class DemoStatus(str, Enum):
    EXISTING = "existing_dbpedia_answer"
    AUGMENTED_GROUNDED = "augmented_grounded"
    AUGMENTED_UNGROUNDED = "augmented_ungrounded"
    REVIEW_REQUIRED = "review_required"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


class DemoServiceError(RuntimeError):
    def __init__(self, kind: str, user_message: str) -> None:
        super().__init__(user_message)
        self.kind = kind
        self.user_message = user_message


@dataclass(frozen=True)
class StoryMaterial:
    question: str
    person_name: str
    subject_uri: str
    predicate_uri: str
    answer_text: str
    object_uri: str | None
    evidence_sentence: str | None
    evidence_source_url: str | None
    similarity: float | None
    status: str
    used_augmentation: bool
    retrieved_at: str
    grounding_method: str | None = None
    grounding_status: str | None = None
    candidate_uris: tuple[str, ...] = ()
    candidate_details: tuple[dict, ...] = ()
    evidence_anchor_target: str | None = None
    full_place_expression: str | None = None
    place_qualifiers: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)

    def turtle_statement(self) -> str | None:
        if not self.object_uri:
            return None
        return (
            f"<{self.subject_uri}> "
            f"<{self.predicate_uri}> "
            f"<{self.object_uri}> ."
        )


@dataclass(frozen=True)
class DemoResult:
    answer: Answer
    material: StoryMaterial | None
    status: DemoStatus
    display_answer: str

    @property
    def rdf_triple(self) -> str | None:
        if not self.material:
            return None
        return self.material.turtle_statement()


class DemoService:
    def __init__(self, pipeline: LodqaPipeline) -> None:
        self.pipeline = pipeline

    def run(
        self,
        person_name: str,
        *,
        entity_uri: str | None = None,
    ) -> DemoResult:
        normalized_name = _normalize_person_name(person_name)
        normalized_uri = _normalize_entity_uri(entity_uri)
        question = f"Where was {normalized_name} born?"

        try:
            answer = (
                self.pipeline.answer_with_entity(question, normalized_uri)
                if normalized_uri
                else self.pipeline.answer(question)
            )
        except (requests.Timeout, TimeoutError) as exc:
            raise DemoServiceError(
                "external_timeout",
                "The DBpedia or Wikipedia response timed out. Please try again shortly.",
            ) from exc
        except (requests.RequestException, URLError) as exc:
            raise DemoServiceError(
                "external_service",
                "The system could not connect to DBpedia or Wikipedia. Please try again shortly.",
            ) from exc
        except ValueError as exc:
            raise DemoServiceError(
                "entity_linking",
                "The person could not be identified in DBpedia. Check the English name or use a verified example.",
            ) from exc

        status = _classify_answer(answer)
        if normalized_uri is None and not _entity_label_is_compatible(
            normalized_name,
            labelize_entity(answer.entity_uri),
        ):
            recognized = labelize_entity(answer.entity_uri)
            raise DemoServiceError(
                "entity_linking_mismatch",
                f"The system may have misidentified the person as '{recognized}', so it abstained. "
                "Check the English name or provide the exact DBpedia person URI in the advanced options.",
            )
        display_answer = _display_answer(answer)
        material = _build_material(normalized_name, answer, status)
        return DemoResult(
            answer=answer,
            material=material,
            status=status,
            display_answer=display_answer,
        )

    def confirm_grounding(
        self,
        material: StoryMaterial,
        selected_uri: str,
    ) -> StoryMaterial:
        if material.grounding_status != "review_required":
            raise DemoServiceError(
                "invalid_grounding_state",
                "A URI can be selected only for a result that requires user confirmation.",
            )
        if selected_uri not in material.candidate_uris:
            raise DemoServiceError(
                "invalid_grounding_candidate",
                "Select one of the proposed candidates.",
            )
        self.pipeline.local_graph.add(
            Triple(
                subject=material.subject_uri,
                predicate=material.predicate_uri,
                obj=selected_uri,
            )
        )
        return replace(
            material,
            object_uri=selected_uri,
            status=DemoStatus.AUGMENTED_GROUNDED.value,
            grounding_method="user_confirmed",
            grounding_status="user_confirmed",
        )

    def reject_grounding(self, material: StoryMaterial) -> StoryMaterial:
        if material.grounding_status != "review_required":
            raise DemoServiceError(
                "invalid_grounding_state",
                "Only a result that requires user confirmation can be rejected.",
            )
        return replace(
            material,
            object_uri=None,
            status=DemoStatus.REJECTED.value,
            grounding_method=None,
            grounding_status="rejected",
        )

    def confirm_result(
        self,
        result: DemoResult,
        selected_uri: str,
    ) -> DemoResult:
        if result.material is None:
            raise DemoServiceError(
                "invalid_grounding_state",
                "No fact material is available for URI confirmation.",
            )
        material = self.confirm_grounding(result.material, selected_uri)
        answer = replace(
            result.answer,
            answer_uri=selected_uri,
            grounding_method="user_confirmed",
            grounding_status="user_confirmed",
        )
        return DemoResult(
            answer=answer,
            material=material,
            status=DemoStatus.AUGMENTED_GROUNDED,
            display_answer=result.display_answer,
        )

    def reject_result(self, result: DemoResult) -> DemoResult:
        if result.material is None:
            raise DemoServiceError(
                "invalid_grounding_state",
                "No URI candidate is available to reject.",
            )
        material = self.reject_grounding(result.material)
        answer = replace(
            result.answer,
            answer_uri=None,
            grounding_method=None,
            grounding_status="rejected",
        )
        return DemoResult(
            answer=answer,
            material=material,
            status=DemoStatus.REJECTED,
            display_answer=result.display_answer,
        )


def materials_to_json(materials: Iterable[StoryMaterial]) -> str:
    return json.dumps(
        [material.to_dict() for material in materials],
        ensure_ascii=False,
        indent=2,
    )


def materials_to_turtle(materials: Iterable[StoryMaterial]) -> str:
    statements: list[str] = []
    seen: set[str] = set()
    for material in materials:
        statement = material.turtle_statement()
        if not statement or statement in seen:
            continue
        seen.add(statement)
        statements.append(statement)
    header = (
        "@prefix dbo: <http://dbpedia.org/ontology/> .\n"
        "@prefix dbr: <http://dbpedia.org/resource/> .\n"
    )
    if not statements:
        return header
    return f"{header}\n" + "\n".join(statements) + "\n"


def story_material_from_dict(data: dict) -> StoryMaterial:
    """Restore a browser-persisted story material from JSON-safe data."""
    allowed = {field.name for field in dataclass_fields(StoryMaterial)}
    payload = {key: value for key, value in data.items() if key in allowed}
    for field_name in ("candidate_uris", "candidate_details", "place_qualifiers"):
        payload[field_name] = tuple(payload.get(field_name) or ())
    return StoryMaterial(**payload)


def demo_result_to_dict(result: DemoResult) -> dict:
    return {
        "answer": result.answer.to_dict(),
        "material": result.material.to_dict() if result.material else None,
        "status": result.status.value,
        "display_answer": result.display_answer,
    }


def demo_result_from_dict(data: dict) -> DemoResult:
    answer_data = dict(data["answer"])
    evidence_data = answer_data.get("evidence")
    evidence = None
    if evidence_data:
        evidence = CandidateEvidence(
            candidate=evidence_data["candidate"],
            sentence=evidence_data["sentence"],
            similarity=float(evidence_data["similarity"]),
            full_place_expression=evidence_data.get("full_place_expression"),
            anchor_target=evidence_data.get("anchor_target"),
            place_qualifiers=tuple(evidence_data.get("place_qualifiers") or ()),
        )
    answer = Answer(
        question=answer_data["question"],
        entity_uri=answer_data["entity_uri"],
        relation_chain=tuple(answer_data.get("relation_chain") or ()),
        answer_text=answer_data["answer_text"],
        answer_uri=answer_data.get("answer_uri"),
        evidence=evidence,
        used_augmentation=bool(answer_data["used_augmentation"]),
        raw_candidates=tuple(answer_data.get("raw_candidates") or ()),
        grounding_method=answer_data.get("grounding_method"),
        grounding_status=answer_data.get("grounding_status"),
        candidate_uris=tuple(answer_data.get("candidate_uris") or ()),
        grounding_candidates=tuple(answer_data.get("grounding_candidates") or ()),
    )
    material_data = data.get("material")
    return DemoResult(
        answer=answer,
        material=(story_material_from_dict(material_data) if material_data else None),
        status=DemoStatus(data["status"]),
        display_answer=data["display_answer"],
    )


def _normalize_person_name(person_name: str) -> str:
    normalized = " ".join(person_name.split())
    if not normalized:
        raise DemoServiceError(
            "invalid_input",
            "Enter the person's English name.",
        )
    if len(normalized) > 200:
        raise DemoServiceError(
            "invalid_input",
            "The person's name must be 200 characters or fewer.",
        )
    return normalized


def _normalize_entity_uri(entity_uri: str | None) -> str | None:
    if entity_uri is None or not entity_uri.strip():
        return None
    normalized = entity_uri.strip()
    if not normalized.startswith(DBPEDIA_RESOURCE_PREFIX):
        raise DemoServiceError(
            "invalid_entity_uri",
            "The URI in the advanced options must start with http://dbpedia.org/resource/.",
        )
    return normalized


def _entity_label_is_compatible(input_name: str, resolved_label: str) -> bool:
    input_tokens = set(_normalized_label_tokens(input_name))
    resolved_tokens = set(_normalized_label_tokens(resolved_label))
    if not input_tokens or not resolved_tokens:
        return False
    overlap = len(input_tokens & resolved_tokens)
    longer = max(len(input_tokens), len(resolved_tokens))
    return overlap / longer >= 0.6


def _normalized_label_tokens(value: str) -> tuple[str, ...]:
    decomposed = unicodedata.normalize("NFKD", value)
    without_marks = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    return tuple(re.findall(r"[a-z0-9]+", without_marks.casefold()))


def _classify_answer(answer: Answer) -> DemoStatus:
    if not answer.used_augmentation:
        return DemoStatus.EXISTING
    if answer.answer_text.strip().lower() == "unknown":
        return DemoStatus.UNKNOWN
    if answer.grounding_status == "review_required":
        return DemoStatus.REVIEW_REQUIRED
    if answer.answer_uri:
        return DemoStatus.AUGMENTED_GROUNDED
    return DemoStatus.AUGMENTED_UNGROUNDED


def _display_answer(answer: Answer) -> str:
    if answer.answer_uri and answer.answer_text.startswith("http"):
        return labelize_entity(answer.answer_uri)
    return answer.answer_text


def _build_material(
    person_name: str,
    answer: Answer,
    status: DemoStatus,
) -> StoryMaterial | None:
    if status == DemoStatus.UNKNOWN:
        return None
    evidence = answer.evidence
    wikipedia_url = None
    if evidence:
        title = answer.entity_uri.rsplit("/", maxsplit=1)[-1]
        wikipedia_url = f"https://en.wikipedia.org/wiki/{quote(title, safe='()_,')}"
    return StoryMaterial(
        question=answer.question,
        person_name=person_name,
        subject_uri=answer.entity_uri,
        predicate_uri=DBO_BIRTH_PLACE,
        answer_text=_display_answer(answer),
        object_uri=answer.answer_uri,
        evidence_sentence=evidence.sentence if evidence else None,
        evidence_source_url=wikipedia_url,
        similarity=evidence.similarity if evidence else None,
        status=status.value,
        used_augmentation=answer.used_augmentation,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        grounding_method=answer.grounding_method,
        grounding_status=answer.grounding_status,
        candidate_uris=answer.candidate_uris,
        candidate_details=answer.grounding_candidates,
        evidence_anchor_target=evidence.anchor_target if evidence else None,
        full_place_expression=(
            evidence.full_place_expression if evidence else None
        ),
        place_qualifiers=evidence.place_qualifiers if evidence else (),
    )
