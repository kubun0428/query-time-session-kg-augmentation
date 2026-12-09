from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Callable, Protocol
from urllib.parse import quote, unquote, urlparse

import requests
from rdflib import Graph

from .cache import TtlLruCache
from .models import QueryPlan, RelationProfile
from .ontology import OntologyIndex


@dataclass(frozen=True)
class AdapterResult:
    values: tuple[str, ...]
    status: str
    request_count: int = 0
    latency_ms: float = 0.0
    cache_hit: bool = False
    error: str | None = None
    bindings: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class EntityCandidate:
    uri: str
    label: str
    types: tuple[str, ...] = ()
    description: str | None = None
    redirect_labels: tuple[str, ...] = ()


@dataclass(frozen=True)
class LookupResult:
    candidates: tuple[EntityCandidate, ...]
    status: str
    request_count: int = 0
    cache_hit: bool = False
    error: str | None = None


class KnowledgeGraphAdapter(Protocol):
    def execute(self, sparql: str, answer_variable: str) -> AdapterResult:
        ...

    def entity_types(self, uri: str) -> AdapterResult:
        ...

    def lookup(self, label: str, limit: int = 10) -> LookupResult:
        ...

    def canonicalize_wikipedia_target(self, target: str) -> str | None:
        ...

    def same_as(self, uri: str, target_prefix: str | None = None) -> AdapterResult:
        ...

    def redirect_target(self, uri: str) -> AdapterResult:
        ...

    def ontology_profile(self, predicate_uri: str) -> RelationProfile | None:
        ...


@dataclass
class DBpediaAdapter:
    endpoint: str = "https://dbpedia.org/sparql"
    lookup_endpoint: str = "https://lookup.dbpedia.org/api/search"
    timeout_sec: int = 20
    retries: int = 1
    ontology: OntologyIndex | None = None
    cache: TtlLruCache[str, AdapterResult] = field(
        default_factory=lambda: TtlLruCache(maxsize=512, ttl_seconds=3600)
    )
    lookup_cache: TtlLruCache[str, LookupResult] = field(
        default_factory=lambda: TtlLruCache(maxsize=512, ttl_seconds=86_400)
    )
    http_get: Callable[..., Any] = requests.get
    adapter_id: str = "dbpedia-live"
    snapshot_id: str = "live"

    def execute(self, sparql: str, answer_variable: str) -> AdapterResult:
        cache_key = f"sparql::{sparql}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return AdapterResult(
                values=cached.values,
                status=cached.status,
                request_count=0,
                latency_ms=0.0,
                cache_hit=True,
                error=cached.error,
                bindings=cached.bindings,
            )

        started = time.perf_counter()
        last_error: str | None = None
        request_count = 0
        for attempt in range(self.retries + 1):
            request_count += 1
            try:
                response = self.http_get(
                    self.endpoint,
                    params={"query": sparql, "format": "application/sparql-results+json"},
                    headers={
                        "Accept": "application/sparql-results+json",
                        "User-Agent": "query-time-kg-augmentation/2.0",
                    },
                    timeout=self.timeout_sec,
                )
                response.raise_for_status()
                bindings = tuple(response.json().get("results", {}).get("bindings", []) or [])
                values = tuple(
                    binding[answer_variable]["value"]
                    for binding in bindings
                    if isinstance(binding.get(answer_variable), dict)
                    and isinstance(binding[answer_variable].get("value"), str)
                )
                result = AdapterResult(
                    values=tuple(dict.fromkeys(values)),
                    status="ok",
                    request_count=request_count,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    bindings=bindings,
                )
                self.cache.set(cache_key, result)
                return result
            except (requests.RequestException, ValueError, KeyError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt >= self.retries:
                    break
        return AdapterResult(
            values=(),
            status="source_error",
            request_count=request_count,
            latency_ms=(time.perf_counter() - started) * 1000,
            error=last_error,
        )

    def execute_plan(self, plan: QueryPlan) -> AdapterResult:
        if not plan.supported or not plan.answer_variable:
            return AdapterResult(values=(), status="unsupported")
        return self.execute(render_plan_sparql(plan), plan.answer_variable)

    def entity_types(self, uri: str) -> AdapterResult:
        sparql = (
            "SELECT DISTINCT ?type WHERE { "
            f"<{uri}> a ?type . "
            "FILTER(STRSTARTS(STR(?type), \"http://dbpedia.org/ontology/\")) }"
        )
        return self.execute(sparql, "type")

    def ontology_profile(self, predicate_uri: str) -> RelationProfile | None:
        if self.ontology is None:
            return None
        return self.ontology.profile(
            predicate_uri,
            allow_uri_fallback=True,
        )

    def lookup(self, label: str, limit: int = 10) -> LookupResult:
        cache_key = f"lookup::{label.casefold()}::{limit}"
        cached = self.lookup_cache.get(cache_key)
        if cached is not None:
            return LookupResult(
                candidates=cached.candidates,
                status=cached.status,
                request_count=0,
                cache_hit=True,
                error=cached.error,
            )
        try:
            response = self.http_get(
                self.lookup_endpoint,
                params={"query": label, "maxResults": limit, "format": "json"},
                headers={
                    "Accept": "application/json",
                    "User-Agent": "query-time-kg-augmentation/2.0",
                },
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            documents = response.json().get("docs", []) or []
        except (requests.RequestException, ValueError) as exc:
            return LookupResult(
                candidates=(),
                status="source_error",
                request_count=1,
                error=f"{type(exc).__name__}: {exc}",
            )
        candidates = []
        for document in documents:
            resources = document.get("resource", []) or []
            if not resources:
                continue
            labels = document.get("label", []) or []
            redirects = document.get("redirectlabel", []) or []
            comments = document.get("comment", []) or []
            types = tuple(document.get("type", []) or document.get("typeName", []) or [])
            candidates.append(
                EntityCandidate(
                    uri=resources[0],
                    label=_strip_lookup_markup(labels[0]) if labels else _uri_label(resources[0]),
                    types=types,
                    description=_strip_lookup_markup(comments[0]) if comments else None,
                    redirect_labels=tuple(_strip_lookup_markup(value) for value in redirects),
                )
            )
        result = LookupResult(
            candidates=tuple(candidates), status="ok", request_count=1
        )
        self.lookup_cache.set(cache_key, result)
        return result

    def canonicalize_wikipedia_target(self, target: str) -> str | None:
        parsed = urlparse(target)
        if parsed.scheme and parsed.netloc and parsed.netloc != "en.wikipedia.org":
            return None
        path = parsed.path if parsed.scheme else target.split("#", 1)[0]
        if path.startswith("./"):
            path = f"/wiki/{path[2:]}"
        if not path.startswith("/wiki/"):
            return None
        title = unquote(path.removeprefix("/wiki/"))
        if not title or ":" in title:
            return None
        return f"http://dbpedia.org/resource/{quote(title.replace(' ', '_'), safe='()_,!$&\'*-.:;=@_~')}"

    def same_as(self, uri: str, target_prefix: str | None = None) -> AdapterResult:
        target_filter = (
            f'FILTER(STRSTARTS(STR(?same), "{target_prefix}"))'
            if target_prefix
            else ""
        )
        sparql = (
            "SELECT DISTINCT ?same WHERE { "
            f"<{uri}> <http://www.w3.org/2002/07/owl#sameAs> ?same . {target_filter} }}"
        )
        return self.execute(sparql, "same")

    def redirect_target(self, uri: str) -> AdapterResult:
        sparql = (
            "SELECT DISTINCT ?canonical WHERE { "
            f"<{uri}> <http://dbpedia.org/ontology/wikiPageRedirects> ?canonical . "
            "} LIMIT 2"
        )
        return self.execute(sparql, "canonical")

    def from_same_as(self, uri: str, target_prefix: str | None = None) -> AdapterResult:
        target_filter = (
            f'FILTER(STRSTARTS(STR(?same), "{target_prefix}"))'
            if target_prefix
            else ""
        )
        sparql = (
            "SELECT DISTINCT ?same WHERE { "
            f"?same <http://www.w3.org/2002/07/owl#sameAs> <{uri}> . {target_filter} }}"
        )
        return self.execute(sparql, "same")

    def validate_type(self, uri: str, expected_type: str | None) -> tuple[bool, AdapterResult]:
        if not expected_type:
            return True, AdapterResult(values=(), status="not_applicable")
        sparql = (
            "ASK WHERE { "
            f"<{uri}> "
            "<http://www.w3.org/1999/02/22-rdf-syntax-ns#type>/"
            "<http://www.w3.org/2000/01/rdf-schema#subClassOf>* "
            f"<{expected_type}> . "
            "}"
        )
        # ASK is intentionally not used through execute(), whose contract is SELECT.
        try:
            response = self.http_get(
                self.endpoint,
                params={"query": sparql, "format": "application/sparql-results+json"},
                headers={"Accept": "application/sparql-results+json", "User-Agent": "query-time-kg-augmentation/2.0"},
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            valid = bool(response.json().get("boolean"))
            return valid, AdapterResult(values=(), status="ok", request_count=1)
        except (requests.RequestException, ValueError):
            return False, AdapterResult(values=(), status="source_error", request_count=1)


@dataclass
class QLeverDBpediaAdapter(DBpediaAdapter):
    """DBpedia adapter whose query and lookup views share one local snapshot."""

    endpoint: str = "http://127.0.0.1:7012"
    lookup_endpoint: str = ""
    retries: int = 0
    adapter_id: str = "dbpedia-qlever"
    snapshot_id: str = "dbpedia-2016-10-core-en-qald"

    def lookup(self, label: str, limit: int = 10) -> LookupResult:
        cache_key = f"local-lookup::{label.casefold()}::{limit}"
        cached = self.lookup_cache.get(cache_key)
        if cached is not None:
            return LookupResult(
                candidates=cached.candidates,
                status=cached.status,
                request_count=0,
                cache_hit=True,
                error=cached.error,
            )
        literal = _sparql_string(label)
        english_literal = f"{literal}@en"
        sparql = (
            "SELECT DISTINCT ?resource ?label WHERE { "
            f"VALUES ?label {{ {english_literal} {literal} }} "
            "{ ?resource <http://www.w3.org/2000/01/rdf-schema#label> ?label . } UNION { "
            "?redirect <http://www.w3.org/2000/01/rdf-schema#label> ?label . "
            "?redirect <http://dbpedia.org/ontology/wikiPageRedirects> ?resource . } "
            f"}} LIMIT {int(limit) * 5}"
        )
        result = self.execute(sparql, "resource")
        if result.status != "ok":
            return LookupResult(
                candidates=(),
                status=result.status,
                request_count=result.request_count,
                error=result.error,
            )
        grouped: dict[str, dict[str, Any]] = {}
        for binding in result.bindings:
            resource = (binding.get("resource") or {}).get("value")
            if not isinstance(resource, str):
                continue
            record = grouped.setdefault(
                resource,
                {"label": _uri_label(resource), "types": set()},
            )
            value_label = (binding.get("label") or {}).get("value")
            if isinstance(value_label, str):
                record["label"] = value_label
        candidates = tuple(
            EntityCandidate(
                uri=uri,
                label=str(record["label"]),
                types=tuple(sorted(record["types"])),
            )
            for uri, record in sorted(grouped.items())[:limit]
        )
        lookup = LookupResult(
            candidates=candidates,
            status="ok",
            request_count=result.request_count,
        )
        self.lookup_cache.set(cache_key, lookup)
        return lookup

    def validate_type(
        self, uri: str, expected_type: str | None
    ) -> tuple[bool, AdapterResult]:
        """Validate against direct snapshot types and the local ontology closure.

        A transitive SPARQL property path over the full DBpedia snapshot is both
        unnecessary and pathologically expensive in QLever. The ontology class
        hierarchy is already versioned with this adapter, so only the entity's
        direct types need to be queried from the source snapshot.
        """

        if not expected_type:
            return True, AdapterResult(values=(), status="not_applicable")
        result = self.entity_types(uri)
        if result.status != "ok":
            return False, result
        if self.ontology is None:
            return expected_type in result.values, result
        return self.ontology.is_type_compatible(result.values, expected_type), result


@dataclass
class MaskedEdgeDBpediaAdapter:
    """Evaluation-only DBpedia view that removes one frozen query edge.

    The wrapper does not alter the local snapshot. It returns an empty result for
    every supported query containing the selected edge pattern and delegates all
    other operations to the same pinned adapter. Variable names are part of the
    frozen edge identity so repeated-predicate paths do not mask both edges.
    """

    delegate: DBpediaAdapter
    masked_pattern: TriplePattern
    adapter_id: str = "dbpedia-controlled-mask"

    @property
    def snapshot_id(self) -> str:
        return self.delegate.snapshot_id

    @property
    def ontology(self) -> OntologyIndex | None:
        return self.delegate.ontology

    def execute(self, sparql: str, answer_variable: str) -> AdapterResult:
        from .query_parser import parse_supported_select

        plan = parse_supported_select(sparql)
        if plan.supported and any(
            _pattern_matches_mask(pattern, self.masked_pattern)
            for pattern in plan.patterns
        ):
            return AdapterResult(values=(), status="ok")
        return self.delegate.execute(sparql, answer_variable)

    def execute_plan(self, plan: QueryPlan) -> AdapterResult:
        if not plan.supported or not plan.answer_variable:
            return AdapterResult(values=(), status="unsupported")
        return self.execute(render_plan_sparql(plan), plan.answer_variable)

    def entity_types(self, uri: str) -> AdapterResult:
        return self.delegate.entity_types(uri)

    def lookup(self, label: str, limit: int = 10) -> LookupResult:
        return self.delegate.lookup(label, limit)

    def canonicalize_wikipedia_target(self, target: str) -> str | None:
        return self.delegate.canonicalize_wikipedia_target(target)

    def same_as(self, uri: str, target_prefix: str | None = None) -> AdapterResult:
        return self.delegate.same_as(uri, target_prefix)

    def redirect_target(self, uri: str) -> AdapterResult:
        return self.delegate.redirect_target(uri)

    def from_same_as(self, uri: str, target_prefix: str | None = None) -> AdapterResult:
        return self.delegate.from_same_as(uri, target_prefix)

    def validate_type(
        self, uri: str, expected_type: str | None
    ) -> tuple[bool, AdapterResult]:
        return self.delegate.validate_type(uri, expected_type)

    def ontology_profile(self, predicate_uri: str) -> RelationProfile | None:
        return self.delegate.ontology_profile(predicate_uri)


@dataclass
class WikidataAdapter:
    endpoint: str = "https://query.wikidata.org/sparql"
    timeout_sec: int = 30
    http_get: Callable[..., Any] = requests.get

    def execute(self, sparql: str, answer_variable: str) -> AdapterResult:
        started = time.perf_counter()
        try:
            response = self.http_get(
                self.endpoint,
                params={"query": sparql, "format": "json"},
                headers={
                    "Accept": "application/sparql-results+json",
                    "User-Agent": "query-time-kg-augmentation/2.0 (research)",
                },
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            bindings = tuple(response.json().get("results", {}).get("bindings", []) or [])
            values = tuple(
                binding[answer_variable]["value"]
                for binding in bindings
                if isinstance(binding.get(answer_variable), dict)
                and isinstance(binding[answer_variable].get("value"), str)
            )
            return AdapterResult(
                values=tuple(dict.fromkeys(values)),
                status="ok",
                request_count=1,
                latency_ms=(time.perf_counter() - started) * 1000,
                bindings=bindings,
            )
        except (requests.RequestException, ValueError, KeyError) as exc:
            return AdapterResult(
                values=(),
                status="source_error",
                request_count=1,
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )

    def equivalent_property_values(
        self,
        wikidata_entity_uri: str,
        profile: RelationProfile,
        direction: str,
    ) -> AdapterResult:
        properties = [
            uri
            for uri in profile.equivalent_properties
            if uri.startswith("http://www.wikidata.org/prop/direct/")
            or uri.startswith("https://www.wikidata.org/prop/direct/")
        ]
        if not properties:
            return AdapterResult(values=(), status="not_applicable")
        property_uri = properties[0]
        if direction == "forward":
            triple = f"<{wikidata_entity_uri}> <{property_uri}> ?answer"
        else:
            triple = f"?answer <{property_uri}> <{wikidata_entity_uri}>"
        return self.execute(f"SELECT DISTINCT ?answer WHERE {{ {triple} }}", "answer")


@dataclass
class LocalRdfAdapter:
    """Pinned local RDF snapshot adapter used when the public endpoint is unhealthy."""

    graph: Graph
    snapshot_id: str

    def execute(self, sparql: str, answer_variable: str) -> AdapterResult:
        started = time.perf_counter()
        try:
            rows = self.graph.query(sparql)
            bindings = []
            values = []
            for row in rows:
                row_dict = row.asdict()
                binding = {
                    str(key): {"value": str(value)}
                    for key, value in row_dict.items()
                    if value is not None
                }
                bindings.append(binding)
                value = row_dict.get(answer_variable)
                if value is not None:
                    values.append(str(value))
            return AdapterResult(
                values=tuple(dict.fromkeys(values)),
                status="ok",
                latency_ms=(time.perf_counter() - started) * 1000,
                bindings=tuple(bindings),
            )
        except Exception as exc:
            return AdapterResult(
                values=(),
                status="source_error",
                latency_ms=(time.perf_counter() - started) * 1000,
                error=f"{type(exc).__name__}: {exc}",
            )

    def execute_plan(self, plan: QueryPlan) -> AdapterResult:
        if not plan.answer_variable:
            return AdapterResult((), "unsupported")
        return self.execute(render_plan_sparql(plan), plan.answer_variable)


def render_plan_sparql(plan: QueryPlan) -> str:
    if not plan.supported or not plan.answer_variable:
        raise ValueError("Cannot render an unsupported query plan")
    triples = []
    for pattern in plan.patterns:
        triples.append(
            f"{_sparql_term(pattern.subject)} <{pattern.predicate}> {_sparql_term(pattern.obj)} ."
        )
    for variable, type_uri in plan.type_constraints:
        variable_term = variable if variable.startswith("?") else f"?{variable}"
        triples.append(
            f"{variable_term} <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "
            f"<{type_uri}> ."
        )
    return f"SELECT DISTINCT ?{plan.answer_variable} WHERE {{ {' '.join(triples)} }}"


def _pattern_matches_mask(pattern: TriplePattern, mask: TriplePattern) -> bool:
    return (
        pattern.predicate == mask.predicate
        and pattern.subject == mask.subject
        and pattern.obj == mask.obj
    )


def _sparql_term(value: str) -> str:
    if value.startswith("?"):
        return value
    if value.startswith("http://") or value.startswith("https://"):
        return f"<{value}>"
    raise ValueError(f"Unsupported RDF term in query plan: {value}")


def _sparql_string(value: str) -> str:
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def _strip_lookup_markup(value: str) -> str:
    import re

    return re.sub(r"</?B>", "", value, flags=re.IGNORECASE).strip()


def _uri_label(uri: str) -> str:
    return unquote(uri.rsplit("/", 1)[-1]).replace("_", " ")
