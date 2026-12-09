from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter
from typing import Iterable

from .demo_service import StoryMaterial
from .geography import GeographicRelation
from .models import GraphFact

DBO_BIRTH_PLACE = "http://dbpedia.org/ontology/birthPlace"
OWL_SAME_AS = "http://www.w3.org/2002/07/owl#sameAs"
WDT_P569 = "http://www.wikidata.org/prop/direct/P569"
WDT_P106 = "http://www.wikidata.org/prop/direct/P106"
WDT_P17 = "http://www.wikidata.org/prop/direct/P17"


class StoryGraphError(ValueError):
    pass


@dataclass(frozen=True)
class StoryNode:
    id: str
    label: str
    kind: str
    source_uri: str | None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StoryLink:
    source: str
    target: str
    predicate: str
    claim_id: str
    provenance: dict
    grounding_status: str

    def __post_init__(self) -> None:
        required = {"source_uri", "property_uri", "retrieved_at"}
        if not required.issubset(self.provenance):
            missing = ", ".join(sorted(required - set(self.provenance)))
            raise StoryGraphError(f"link provenance is missing: {missing}")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StoryPath:
    source: str
    target: str
    node_ids: tuple[str, ...]
    link_claim_ids: tuple[str, ...]

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "target": self.target,
            "node_ids": list(self.node_ids),
            "link_claim_ids": list(self.link_claim_ids),
        }


@dataclass(frozen=True)
class StoryGraph:
    nodes: tuple[StoryNode, ...]
    links: tuple[StoryLink, ...]

    def to_component_data(self) -> dict[str, list[dict]]:
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "links": [link.to_dict() for link in self.links],
        }

    def filter_predicates(self, predicates: Iterable[str]) -> "StoryGraph":
        """Keep the graph scope but remove non-selected relations."""
        allowed = set(predicates)
        return StoryGraph(
            nodes=self.nodes,
            links=tuple(
                link for link in self.links if link.predicate in allowed
            ),
        )

    def filter(
        self,
        *,
        predicates: Iterable[str],
        node_types: Iterable[str],
        source_kinds: Iterable[str],
    ) -> "StoryGraph":
        allowed_predicates = set(predicates)
        allowed_types = set(node_types)
        allowed_sources = set(source_kinds)
        links = tuple(
            link
            for link in self.links
            if link.predicate in allowed_predicates
            and str(link.provenance.get("source_kind") or "source_kg")
            in allowed_sources
        )
        linked_nodes = {value for link in links for value in (link.source, link.target)}
        nodes = tuple(
            node
            for node in self.nodes
            if node.id in linked_nodes and node.kind in allowed_types
        )
        node_ids = {node.id for node in nodes}
        return StoryGraph(
            nodes=nodes,
            links=tuple(
                link
                for link in links
                if link.source in node_ids and link.target in node_ids
            ),
        )


@dataclass(frozen=True)
class StoryGraphExploration:
    graph: StoryGraph
    paths: tuple[StoryPath, ...]
    elapsed_ms: float
    selected_uris: tuple[str, ...]
    pair_count: int
    truncated: bool


class StoryGraphService:
    def __init__(
        self,
        *,
        max_depth: int = 3,
        max_nodes: int = 100,
        max_links: int = 200,
        max_paths: int = 100,
        max_selected_uris: int = 20,
    ) -> None:
        if not 1 <= max_depth <= 3:
            raise StoryGraphError("max_depth must be between 1 and 3")
        if max_selected_uris < 2:
            raise StoryGraphError("max_selected_uris must be at least 2")
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.max_links = max_links
        self.max_paths = max_paths
        self.max_selected_uris = max_selected_uris

    def build_fact_graph(self, facts: Iterable[GraphFact]) -> StoryGraph:
        """Build a bounded graph from generic, already verified RDF facts."""

        nodes: dict[str, StoryNode] = {}
        links: list[StoryLink] = []
        for fact in facts:
            nodes.setdefault(
                fact.subject_uri,
                StoryNode(
                    id=fact.subject_uri,
                    label=fact.subject_label,
                    kind=fact.subject_type,
                    source_uri=fact.subject_uri,
                ),
            )
            nodes.setdefault(
                fact.object_uri,
                StoryNode(
                    id=fact.object_uri,
                    label=fact.object_label,
                    kind=fact.object_type,
                    source_uri=fact.object_uri,
                ),
            )
            links.append(
                StoryLink(
                    source=fact.subject_uri,
                    target=fact.object_uri,
                    predicate=fact.predicate_uri,
                    claim_id=fact.fact_id,
                    provenance={
                        "source_uri": fact.source_uri or fact.subject_uri,
                        "property_uri": fact.predicate_uri,
                        "retrieved_at": fact.retrieved_at,
                        "source_version": fact.source_version,
                        "source_kind": fact.source_kind,
                        "evidence_ids": list(fact.evidence_ids),
                        "query_id": fact.query_id,
                    },
                    grounding_status=fact.grounding_status,
                )
            )
        return self._bounded_graph(nodes.values(), links)

    def build_session_graph(
        self,
        materials: Iterable[StoryMaterial],
        geographic_relations: Iterable[GeographicRelation] = (),
    ) -> StoryGraph:
        nodes: dict[str, StoryNode] = {}
        links: list[StoryLink] = []
        for index, material in enumerate(materials, start=1):
            if not material.object_uri:
                continue
            nodes.setdefault(
                material.subject_uri,
                StoryNode(
                    id=material.subject_uri,
                    label=material.person_name,
                    kind="person",
                    source_uri=material.evidence_source_url or material.subject_uri,
                ),
            )
            nodes.setdefault(
                material.object_uri,
                StoryNode(
                    id=material.object_uri,
                    label=material.answer_text,
                    kind="place",
                    source_uri=material.object_uri,
                ),
            )
            links.append(
                StoryLink(
                    source=material.subject_uri,
                    target=material.object_uri,
                    predicate=material.predicate_uri,
                    claim_id=f"session-S{index:02d}",
                    provenance={
                        "source_uri": material.evidence_source_url
                        or material.subject_uri,
                        "property_uri": material.predicate_uri,
                        "retrieved_at": material.retrieved_at,
                        "evidence_sentence": material.evidence_sentence,
                    },
                    grounding_status=material.grounding_status
                    or (
                        "existing"
                        if not material.used_augmentation
                        else "auto_confirmed"
                    ),
                )
            )
        for relation in geographic_relations:
            nodes.setdefault(
                relation.child_uri,
                StoryNode(
                    id=relation.child_uri,
                    label=relation.child_label,
                    kind="place",
                    source_uri=relation.child_uri,
                ),
            )
            nodes.setdefault(
                relation.parent_uri,
                StoryNode(
                    id=relation.parent_uri,
                    label=relation.parent_label,
                    kind="administrative_area",
                    source_uri=relation.parent_uri,
                ),
            )
            claim_suffix = _stable_claim_suffix(
                relation.child_uri,
                relation.parent_uri,
            )
            links.append(
                StoryLink(
                    source=relation.child_uri,
                    target=relation.parent_uri,
                    predicate=relation.predicate_uri,
                    claim_id=f"geo-subdivision-{claim_suffix}",
                    provenance={
                        "source_uri": relation.source_uri,
                        "property_uri": relation.predicate_uri,
                        "retrieved_at": relation.retrieved_at,
                        "retrieval_method": relation.retrieval_method,
                        "fact": (
                            f"{relation.child_label} has DBpedia subdivision "
                            f"{relation.parent_label}."
                        ),
                    },
                    grounding_status="verified_enrichment",
                )
            )
        return self._bounded_graph(nodes.values(), links)

    def build_case_study_graph(self, artifact_path: Path) -> StoryGraph:
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        access_date = artifact["access_date"]
        entities = {entity["claim_id"]: entity for entity in artifact["entities"]}
        claims = {claim["claim_id"]: claim for claim in artifact["atomic_claims"]}
        nodes: dict[str, StoryNode] = {}
        links: list[StoryLink] = []

        for record_id, entity in entities.items():
            dbpedia_uri = entity["dbpedia_uri"]
            wikidata_uri = entity["wikidata_uri"]
            entity_kind = "city" if record_id.startswith("C") else "person"
            nodes[dbpedia_uri] = StoryNode(
                dbpedia_uri,
                entity["name"],
                entity_kind,
                dbpedia_uri,
            )
            nodes[wikidata_uri] = StoryNode(
                wikidata_uri,
                f"{entity['name']} (Wikidata)",
                "wikidata_entity",
                wikidata_uri,
            )
            links.append(
                StoryLink(
                    source=dbpedia_uri,
                    target=wikidata_uri,
                    predicate=OWL_SAME_AS,
                    claim_id=f"identity-{record_id}",
                    provenance={
                        "source_uri": dbpedia_uri,
                        "property_uri": OWL_SAME_AS,
                        "retrieved_at": access_date,
                    },
                    grounding_status="verified_enrichment",
                )
            )

        for record_id, entity in entities.items():
            if record_id.startswith("P"):
                birth_claim = next(
                    claim
                    for claim in claims.values()
                    if claim["record_id"] == record_id
                    and claim["statement_property"] == "dbo:birthPlace"
                )
                place_uri = entity["birth_place"]["dbpedia_uri"]
                links.append(
                    StoryLink(
                        source=entity["dbpedia_uri"],
                        target=place_uri,
                        predicate=DBO_BIRTH_PLACE,
                        claim_id=birth_claim["claim_id"],
                        provenance=_claim_provenance(birth_claim),
                        grounding_status="auto_confirmed",
                    )
                )

                date_claim = next(
                    claim
                    for claim in claims.values()
                    if claim["record_id"] == record_id
                    and claim["statement_property"] == "P569"
                )
                date_node_id = f"urn:date:{record_id}:{entity['birth_date']}"
                nodes[date_node_id] = StoryNode(
                    date_node_id,
                    entity["birth_date"],
                    "date",
                    date_claim["source_uri"],
                )
                links.append(
                    StoryLink(
                        source=entity["wikidata_uri"],
                        target=date_node_id,
                        predicate=WDT_P569,
                        claim_id=date_claim["claim_id"],
                        provenance=_claim_provenance(date_claim),
                        grounding_status="verified_enrichment",
                    )
                )

                occupation_claims = [
                    claim
                    for claim in claims.values()
                    if claim["record_id"] == record_id
                    and claim["statement_property"] == "P106"
                ]
                for occupation, claim in zip(
                    entity["occupations"], occupation_claims, strict=True
                ):
                    occupation_uri = occupation["wikidata_uri"]
                    nodes.setdefault(
                        occupation_uri,
                        StoryNode(
                            occupation_uri,
                            occupation["label"],
                            "occupation",
                            occupation_uri,
                        ),
                    )
                    links.append(
                        StoryLink(
                            source=entity["wikidata_uri"],
                            target=occupation_uri,
                            predicate=WDT_P106,
                            claim_id=claim["claim_id"],
                            provenance=_claim_provenance(claim),
                            grounding_status="verified_enrichment",
                        )
                    )
            else:
                country_claim = next(
                    claim
                    for claim in claims.values()
                    if claim["record_id"] == record_id
                    and claim["statement_property"] == "P17"
                )
                country = entity["country"]
                nodes.setdefault(
                    country["wikidata_uri"],
                    StoryNode(
                        country["wikidata_uri"],
                        country["label"],
                        "country",
                        country["wikidata_uri"],
                    ),
                )
                links.append(
                    StoryLink(
                        source=entity["wikidata_uri"],
                        target=country["wikidata_uri"],
                        predicate=WDT_P17,
                        claim_id=country_claim["claim_id"],
                        provenance=_claim_provenance(country_claim),
                        grounding_status="verified_enrichment",
                    )
                )

        return self._bounded_graph(nodes.values(), links)

    def explore(
        self,
        graph: StoryGraph,
        selected_uris: Iterable[str],
    ) -> StoryGraphExploration:
        selected = tuple(dict.fromkeys(selected_uris))
        if not 2 <= len(selected) <= self.max_selected_uris:
            raise StoryGraphError(
                "select between 2 and "
                f"{self.max_selected_uris} resource URIs"
            )
        node_ids = {node.id for node in graph.nodes}
        missing = [uri for uri in selected if uri not in node_ids]
        if missing:
            raise StoryGraphError(f"selected URI is absent from graph: {missing[0]}")

        started = perf_counter()
        adjacency = _adjacency(graph.links)
        paths: list[StoryPath] = []
        seen_paths: set[tuple[str, ...]] = set()
        truncated = False
        for source, target in combinations(selected, 2):
            for node_ids_path, claim_ids in _simple_paths(
                adjacency,
                source,
                target,
                self.max_depth,
            ):
                canonical = min(node_ids_path, tuple(reversed(node_ids_path)))
                if canonical in seen_paths:
                    continue
                seen_paths.add(canonical)
                paths.append(
                    StoryPath(source, target, node_ids_path, claim_ids)
                )
                if len(paths) > self.max_paths:
                    paths.pop()
                    truncated = True
                    break
            if truncated:
                break

        elapsed_ms = (perf_counter() - started) * 1000
        return StoryGraphExploration(
            graph=graph,
            paths=tuple(paths),
            elapsed_ms=elapsed_ms,
            selected_uris=selected,
            pair_count=len(selected) * (len(selected) - 1) // 2,
            truncated=truncated,
        )

    def _bounded_graph(
        self,
        nodes: Iterable[StoryNode],
        links: Iterable[StoryLink],
    ) -> StoryGraph:
        unique_nodes = {node.id: node for node in nodes}
        unique_links: dict[tuple[str, str, str, str], StoryLink] = {}
        for link in links:
            unique_links[
                (link.source, link.target, link.predicate, link.claim_id)
            ] = link
        if len(unique_nodes) > self.max_nodes:
            raise StoryGraphError(f"graph exceeds {self.max_nodes} nodes")
        if len(unique_links) > self.max_links:
            raise StoryGraphError(f"graph exceeds {self.max_links} links")
        return StoryGraph(
            nodes=tuple(unique_nodes.values()),
            links=tuple(unique_links.values()),
        )


def _claim_provenance(claim: dict) -> dict:
    return {
        "source_uri": claim["source_uri"],
        "property_uri": claim["statement_property"],
        "retrieved_at": claim["access_date"],
        "fact": claim["fact"],
    }


def _stable_claim_suffix(child_uri: str, parent_uri: str) -> str:
    value = f"{child_uri}\n{parent_uri}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:12]


def _adjacency(
    links: tuple[StoryLink, ...],
) -> dict[str, list[tuple[str, str]]]:
    adjacency: dict[str, list[tuple[str, str]]] = {}
    for link in links:
        adjacency.setdefault(link.source, []).append((link.target, link.claim_id))
        adjacency.setdefault(link.target, []).append((link.source, link.claim_id))
    return adjacency


def _simple_paths(
    adjacency: dict[str, list[tuple[str, str]]],
    source: str,
    target: str,
    max_depth: int,
) -> Iterable[tuple[tuple[str, ...], tuple[str, ...]]]:
    stack = [(source, (source,), ())]
    while stack:
        current, node_path, claim_path = stack.pop()
        if len(claim_path) >= max_depth:
            continue
        for neighbor, claim_id in reversed(adjacency.get(current, [])):
            if neighbor in node_path:
                continue
            next_nodes = (*node_path, neighbor)
            next_claims = (*claim_path, claim_id)
            if neighbor == target:
                yield next_nodes, next_claims
                continue
            stack.append((neighbor, next_nodes, next_claims))
