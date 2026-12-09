from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable
from urllib.parse import quote

import requests

from .cache import LruCache
from .normalizer import labelize_entity

DBPEDIA_RESOURCE_PREFIX = "http://dbpedia.org/resource/"
DBPEDIA_DATA_BASE = "https://dbpedia.org/data"
DBO_SUBDIVISION = "http://dbpedia.org/ontology/subdivision"


@dataclass(frozen=True)
class GeographicRelation:
    child_uri: str
    parent_uri: str
    child_label: str
    parent_label: str
    predicate_uri: str
    source_uri: str
    retrieved_at: str
    retrieval_method: str


@dataclass(frozen=True)
class GeographicHierarchyResolution:
    relations: tuple[GeographicRelation, ...]
    failed_uris: tuple[str, ...]


class DBpediaGeographicHierarchyClient:
    """Read explicit DBpedia administrative-containment edges for places."""

    def __init__(
        self,
        *,
        data_base: str = DBPEDIA_DATA_BASE,
        sparql_endpoint: str = "https://dbpedia.org/sparql",
        timeout_sec: int = 20,
        cache: LruCache[str, tuple[GeographicRelation, ...]] | None = None,
    ) -> None:
        self.data_base = data_base.rstrip("/")
        self.sparql_endpoint = sparql_endpoint
        self.timeout_sec = timeout_sec
        self.cache = cache or LruCache(maxsize=256)

    def resolve_many(
        self,
        place_uris: Iterable[str],
    ) -> tuple[GeographicRelation, ...]:
        return self.resolve_many_with_failures(place_uris).relations

    def resolve_many_with_failures(
        self,
        place_uris: Iterable[str],
    ) -> GeographicHierarchyResolution:
        relations: list[GeographicRelation] = []
        seen: set[tuple[str, str, str]] = set()
        failed_uris: list[str] = []
        for place_uri in dict.fromkeys(place_uris):
            try:
                resolved = self.resolve(place_uri)
            except requests.RequestException:
                failed_uris.append(place_uri)
                continue
            for relation in resolved:
                key = (
                    relation.child_uri,
                    relation.predicate_uri,
                    relation.parent_uri,
                )
                if key in seen:
                    continue
                seen.add(key)
                relations.append(relation)
        return GeographicHierarchyResolution(
            relations=tuple(relations),
            failed_uris=tuple(failed_uris),
        )

    def resolve(self, place_uri: str) -> tuple[GeographicRelation, ...]:
        if not place_uri.startswith(DBPEDIA_RESOURCE_PREFIX):
            return ()
        if self.cache.has(place_uri):
            return self.cache.get(place_uri) or ()

        local_name = place_uri.removeprefix(DBPEDIA_RESOURCE_PREFIX)
        document_url = f"{self.data_base}/{quote(local_name, safe='(),_-')}.json"
        try:
            response = requests.get(
                document_url,
                headers={"Accept": "application/json"},
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            values = response.json().get(place_uri, {}).get(
                DBO_SUBDIVISION,
                (),
            )
            parent_uris = tuple(
                value["value"]
                for value in values
                if value.get("type") == "uri"
                and value.get("value", "").startswith(
                    DBPEDIA_RESOURCE_PREFIX
                )
                and value["value"] != place_uri
            )
            retrieval_method = "resource_document"
        except requests.RequestException:
            parent_uris = self._resolve_via_sparql(place_uri)
            retrieval_method = "sparql_fallback"
        retrieved_at = datetime.now(timezone.utc).isoformat()
        relations = tuple(
            GeographicRelation(
                child_uri=place_uri,
                parent_uri=parent_uri,
                child_label=labelize_entity(place_uri),
                parent_label=labelize_entity(parent_uri),
                predicate_uri=DBO_SUBDIVISION,
                source_uri=place_uri,
                retrieved_at=retrieved_at,
                retrieval_method=retrieval_method,
            )
            for parent_uri in parent_uris
        )
        self.cache.set(place_uri, relations)
        return relations

    def _resolve_via_sparql(self, place_uri: str) -> tuple[str, ...]:
        query = (
            "SELECT DISTINCT ?parent WHERE { "
            f"<{place_uri}> <{DBO_SUBDIVISION}> ?parent . "
            "FILTER(isIRI(?parent)) "
            f'FILTER(STRSTARTS(STR(?parent), "{DBPEDIA_RESOURCE_PREFIX}")) '
            "} ORDER BY ?parent"
        )
        response = requests.get(
            self.sparql_endpoint,
            params={
                "query": query,
                "format": "application/sparql-results+json",
            },
            headers={"Accept": "application/sparql-results+json"},
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        return tuple(
            binding["parent"]["value"]
            for binding in response.json()["results"]["bindings"]
            if binding.get("parent", {}).get("type") == "uri"
        )
