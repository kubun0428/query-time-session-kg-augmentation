from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import requests

from .models import NormalizedQuery, TriplePattern

_RELATION_HINTS = [
    "birth country",
    "birth nation",
    "birth place",
    "birthplace",
    "born",
    "birth",
    "death place",
    "deathplace",
    "spouse",
    "wife",
    "husband",
]


@dataclass(frozen=True)
class SpotlightEntity:
    surface: str
    uri: str


class SpotlightClient:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    def annotate(self, text: str) -> list[SpotlightEntity]:
        response = requests.get(
            self.endpoint,
            headers={"Accept": "application/json"},
            params={"text": text, "confidence": 0.4, "support": 20},
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        resources = payload.get("Resources", []) or []
        entities: list[SpotlightEntity] = []
        for resource in resources:
            uri = resource.get("@URI")
            surface = resource.get("@surfaceForm")
            if uri and surface:
                entities.append(SpotlightEntity(surface=surface, uri=uri))
        return entities


class LookupFallbackSpotlightClient(SpotlightClient):
    def __init__(self, endpoint: str, lookup_endpoint: str) -> None:
        super().__init__(endpoint)
        self.lookup_endpoint = lookup_endpoint

    def annotate(self, text: str) -> list[SpotlightEntity]:
        expected_label = _expected_person_label(text)
        try:
            entities = super().annotate(text)
        except requests.RequestException:
            entities = []

        if expected_label:
            exact_spotlight = [
                entity
                for entity in entities
                if _labels_equivalent(
                    labelize_entity(entity.uri),
                    expected_label,
                )
            ]
            if exact_spotlight:
                return exact_spotlight
        elif entities:
            return entities

        try:
            response = requests.get(
                self.lookup_endpoint,
                headers={
                    "Accept": "application/json",
                    "User-Agent": "query-time-kg-augmentation/2.0",
                },
                params={
                    "query": expected_label or text,
                    "maxResults": 5 if expected_label else 1,
                    "format": "json",
                },
                timeout=30,
            )
            response.raise_for_status()
            documents = response.json().get("docs", []) or []
        except (requests.RequestException, ValueError):
            return []
        fallback_entities: list[SpotlightEntity] = []
        for document in documents:
            resources = document.get("resource", []) or []
            labels = document.get("label", []) or []
            if not resources:
                continue
            uri = resources[0]
            surface = (
                re.sub(r"</?B>", "", labels[0], flags=re.IGNORECASE)
                if labels
                else labelize_entity(uri)
            )
            fallback_entities.append(SpotlightEntity(surface=surface, uri=uri))
        if not expected_label:
            return fallback_entities
        return [
            entity
            for entity in fallback_entities
            if _labels_equivalent(entity.surface, expected_label)
            or _labels_equivalent(labelize_entity(entity.uri), expected_label)
        ]


class RelationResolver:
    def __init__(self, mapping_path: Path) -> None:
        raw = json.loads(mapping_path.read_text())
        self.mapping = {key.lower(): value for key, value in raw.items()}

    def resolve(self, question: str) -> tuple[str, ...]:
        lowered = question.lower()
        for hint in _RELATION_HINTS:
            if hint in lowered:
                mapping = self.mapping.get(hint)
                if mapping:
                    return tuple(mapping.split("|"))
        return ("dbo:abstract",)


class QuestionNormalizer:
    def __init__(self, spotlight: SpotlightClient, relation_resolver: RelationResolver) -> None:
        self.spotlight = spotlight
        self.relation_resolver = relation_resolver

    def _pick_main_entity(self, entities: Iterable[SpotlightEntity]) -> SpotlightEntity:
        entities = list(entities)
        if not entities:
            raise ValueError("No entity found by Spotlight for the question.")
        return max(entities, key=lambda ent: len(ent.surface))

    def normalize(self, question: str) -> NormalizedQuery:
        entities = self.spotlight.annotate(question)
        entity = self._pick_main_entity(entities)
        return self.normalize_with_entity(question, entity.uri)

    def normalize_with_entity(self, question: str, entity_uri: str) -> NormalizedQuery:
        relation_chain = self.relation_resolver.resolve(question)

        if len(relation_chain) == 1:
            predicate = relation_chain[0]
            patterns = (
                TriplePattern(subject=entity_uri, predicate=predicate, obj="?answer"),
            )
            sparql = (
                "SELECT ?answer WHERE {"
                f" <{entity_uri}> {predicate} ?answer ."
                " }"
            )
        else:
            first, second = relation_chain
            patterns = (
                TriplePattern(subject=entity_uri, predicate=first, obj="?mid"),
                TriplePattern(subject="?mid", predicate=second, obj="?answer"),
            )
            sparql = (
                "SELECT ?answer WHERE {"
                f" <{entity_uri}> {first} ?mid ."
                f" ?mid {second} ?answer ."
                " }"
            )

        return NormalizedQuery(
            original_question=question,
            sparql=sparql,
            patterns=patterns,
            entity_uri=entity_uri,
            relation_chain=relation_chain,
        )


_CAMEL_CASE_PATTERN = re.compile(r"(?<!^)(?=[A-Z])")


def labelize_predicate(predicate: str) -> str:
    trimmed = predicate.split(":")[-1]
    words = _CAMEL_CASE_PATTERN.sub(" ", trimmed).lower()
    return words.replace("_", " ")



def labelize_entity(entity_uri: str) -> str:
    if entity_uri.startswith("http"):
        label = entity_uri.rsplit("/", maxsplit=1)[-1]
    else:
        label = entity_uri.split(":")[-1]
    return label.replace("_", " ")


_BIRTH_QUESTION_PATTERN = re.compile(
    r"^\s*where\s+was\s+(.+?)\s+born\s*\??\s*$",
    flags=re.IGNORECASE,
)


def _expected_person_label(text: str) -> str | None:
    match = _BIRTH_QUESTION_PATTERN.match(text)
    if not match:
        return None
    return " ".join(match.group(1).split())


def _labels_equivalent(left: str, right: str) -> bool:
    return _normalize_label(left) == _normalize_label(right)


def _normalize_label(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    ascii_like = "".join(
        character
        for character in decomposed
        if not unicodedata.combining(character)
    )
    return " ".join(re.findall(r"[a-z0-9]+", ascii_like.casefold()))
