from __future__ import annotations

import re
import html
from dataclasses import dataclass
from urllib.error import URLError
from urllib.parse import quote

import requests
from SPARQLWrapper import JSON, SPARQLWrapper

from .cache import LruCache
from .local_graph import LocalGraph
from .models import SparqlResult, TriplePattern


@dataclass
class SparqlClient:
    endpoint: str
    local_graph: LocalGraph | None = None
    offline: bool = False
    result_cache: LruCache[str, SparqlResult] | None = None
    timeout_sec: int = 20
    resource_document_fallback: bool = False

    def query(self, sparql: str, patterns: tuple[TriplePattern, ...]) -> SparqlResult:
        if self.local_graph:
            local_results = self.local_graph.query(patterns)
            if local_results:
                bindings = tuple(
                    {
                        key: {"value": value}
                        for key, value in result.items()
                    }
                    for result in local_results
                )
                return SparqlResult(bindings=bindings)

        if self.offline:
            return SparqlResult(bindings=tuple())

        if self.result_cache:
            cached = self.result_cache.get(sparql)
            if cached is not None:
                return cached

        wrapper = SPARQLWrapper(self.endpoint)
        wrapper.setTimeout(self.timeout_sec)
        wrapper.setQuery(sparql)
        wrapper.setReturnFormat(JSON)
        try:
            response = wrapper.query().convert()
            bindings = tuple(response.get("results", {}).get("bindings", []))
        except URLError:
            if not self.resource_document_fallback:
                raise
            bindings = self._query_resource_document(patterns)
        result = SparqlResult(bindings=bindings)
        if self.result_cache:
            self.result_cache.set(sparql, result)
        return result

    def _query_resource_document(
        self,
        patterns: tuple[TriplePattern, ...],
    ) -> tuple[dict, ...]:
        if len(patterns) != 1:
            return tuple()
        pattern = patterns[0]
        if pattern.subject.startswith("?") or not pattern.obj.startswith("?"):
            return tuple()

        predicate = _expand_predicate(pattern.predicate)
        if predicate is None:
            return tuple()
        title = pattern.subject.rsplit("/", maxsplit=1)[-1]
        data_url = f"https://dbpedia.org/data/{quote(title, safe='()_,')}.json"
        try:
            response = requests.get(
                data_url,
                headers={"User-Agent": "query-time-kg-augmentation/1.0"},
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
            properties = response.json().get(pattern.subject, {})
            values = properties.get(predicate, []) or []
        except requests.RequestException:
            return self._query_resource_page(pattern, predicate)
        result_key = pattern.obj.lstrip("?")
        return tuple(
            {result_key: {"value": item["value"]}}
            for item in values
            if isinstance(item, dict) and isinstance(item.get("value"), str)
        )

    def _query_resource_page(
        self,
        pattern: TriplePattern,
        predicate: str,
    ) -> tuple[dict, ...]:
        title = pattern.subject.rsplit("/", maxsplit=1)[-1]
        page_url = f"https://dbpedia.org/page/{quote(title, safe='()_,')}"
        response = requests.get(
            page_url,
            headers={"User-Agent": "query-time-kg-augmentation/1.0"},
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        page = response.text
        if f'about="{pattern.subject}"' not in page:
            return tuple()
        accepted_relations = {predicate}
        compact = _compact_predicate(predicate)
        if compact:
            accepted_relations.add(compact)
        values: list[str] = []
        for raw_attributes in re.findall(r"<a\b([^>]*)>", page, flags=re.I):
            attributes = {
                key.casefold(): html.unescape(value)
                for key, _, value in re.findall(
                    r"([\w:-]+)\s*=\s*([\"'])(.*?)\2",
                    raw_attributes,
                    flags=re.S,
                )
            }
            relations = set(attributes.get("rel", "").split())
            if not relations & accepted_relations:
                continue
            value = attributes.get("resource") or attributes.get("href")
            if value and value.startswith(("http://", "https://")):
                values.append(value)
        result_key = pattern.obj.lstrip("?")
        return tuple(
            {result_key: {"value": value}}
            for value in dict.fromkeys(values)
        )


_SIMPLE_PATTERN = re.compile(
    r"SELECT\s+(?:DISTINCT\s+|REDUCED\s+)?\?(\w+)\s+WHERE\s*\{\s*"
    r"<([^>]+)>\s+(?:<([^>]+)>|(\w+:\w+))\s+\?(\w+)\s*\.\s*\}",
    re.IGNORECASE,
)

_SELECT_VARIABLE_PATTERN = re.compile(
    r"SELECT\s+(?:DISTINCT\s+|REDUCED\s+)?(?:\([^)]+\)\s+AS\s+)?\?(\w+)",
    re.IGNORECASE,
)

_PREFIX_URIS = {
    "dbo": "http://dbpedia.org/ontology/",
    "dbp": "http://dbpedia.org/property/",
}


def _expand_predicate(predicate: str) -> str | None:
    if predicate.startswith("http://") or predicate.startswith("https://"):
        return predicate
    if ":" not in predicate:
        return None
    prefix, local_name = predicate.split(":", maxsplit=1)
    namespace = _PREFIX_URIS.get(prefix)
    if not namespace:
        return None
    return f"{namespace}{local_name}"


def _compact_predicate(predicate: str) -> str | None:
    for prefix, namespace in _PREFIX_URIS.items():
        if predicate.startswith(namespace):
            return f"{prefix}:{predicate.removeprefix(namespace)}"
    return None



def parse_simple_select(sparql: str) -> tuple[str, str, str] | None:
    match = _SIMPLE_PATTERN.search(sparql)
    if not match:
        return None
    predicate = match.group(3) or match.group(4)
    return match.group(1), match.group(2), predicate


def selected_result_key(sparql: str) -> str:
    match = _SELECT_VARIABLE_PATTERN.search(sparql)
    if not match:
        return "answer"
    return match.group(1)
