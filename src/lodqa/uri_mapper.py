from __future__ import annotations

from dataclasses import dataclass
import re
from urllib.error import URLError
from urllib.parse import quote, unquote

import requests
from SPARQLWrapper import JSON, SPARQLWrapper

from .cache import LruCache


@dataclass(frozen=True)
class _LabelVariant:
    label: str
    require_place: bool = False


@dataclass(frozen=True)
class GroundingCandidate:
    uri: str
    label: str
    parent_region: str | None = None
    description: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "uri": self.uri,
            "label": self.label,
            "parent_region": self.parent_region,
            "description": self.description,
        }


@dataclass(frozen=True)
class GroundingDecision:
    uri: str | None
    method: str | None
    status: str
    candidates: tuple[GroundingCandidate, ...] = ()


@dataclass
class DBpediaUriMapper:
    endpoint: str
    offline: bool = False
    cache: LruCache[str, str | None] | None = None
    enable_place_normalization: bool = True
    lookup_endpoint: str | None = None
    timeout_sec: int = 20

    def map_label(self, label: str) -> str | None:
        if self.offline:
            return None

        if self.cache:
            if self.cache.has(label):
                return self.cache.get(label)

        variants = (
            _label_variant_specs(label)
            if self.enable_place_normalization
            else (_LabelVariant(label),)
        )
        for variant in variants:
            uri = self._query_label(variant.label, require_place=variant.require_place)
            if uri:
                if self.cache:
                    self.cache.set(label, uri)
                    self.cache.set(variant.label, uri)
                return uri

        if self.cache:
            self.cache.set(label, None)
        return None

    def resolve_place(
        self,
        label: str,
        *,
        full_expression: str | None = None,
        anchor_target: str | None = None,
        qualifiers: tuple[str, ...] = (),
    ) -> GroundingDecision:
        if self.offline:
            return GroundingDecision(None, None, "ungrounded")

        if anchor_target:
            anchor_uri = _dbpedia_uri_from_wikipedia_target(anchor_target)
            if anchor_uri:
                anchor_query = _label_from_resource_uri(anchor_uri)
                anchor_candidates = self.lookup_place_candidates(anchor_query)
                matched_anchor = next(
                    (
                        candidate
                        for candidate in anchor_candidates
                        if candidate.uri == anchor_uri
                    ),
                    None,
                )
                if matched_anchor is None:
                    matched_anchor = self._validate_anchor_place(
                        anchor_uri,
                        anchor_query,
                    )
                if matched_anchor:
                    return GroundingDecision(
                        uri=anchor_uri,
                        method="wikipedia_anchor",
                        status="auto_confirmed",
                        candidates=(matched_anchor,),
                    )

        lookup_query = full_expression or label
        candidates = self.lookup_place_candidates(lookup_query)
        if not candidates and lookup_query.casefold() != label.casefold():
            candidates = self.lookup_place_candidates(label)

        qualified = _qualified_candidates(
            candidates,
            surface=label,
            full_expression=full_expression,
            qualifiers=qualifiers,
        )
        if (
            not qualified
            and full_expression
            and full_expression.casefold() != label.casefold()
        ):
            base_candidates = self.lookup_place_candidates(label)
            base_qualified = _qualified_candidates(
                base_candidates,
                surface=label,
                full_expression=full_expression,
                qualifiers=qualifiers,
            )
            candidates = base_candidates or candidates
            qualified = base_qualified
        if len(qualified) == 1:
            return GroundingDecision(
                uri=qualified[0].uri,
                method="qualified_label",
                status="auto_confirmed",
                candidates=qualified,
            )
        review_candidates = qualified or _surface_candidates(candidates, label)
        if review_candidates:
            return GroundingDecision(
                uri=None,
                method=None,
                status="review_required",
                candidates=review_candidates[:10],
            )
        return GroundingDecision(None, None, "ungrounded")

    def _validate_anchor_place(
        self,
        uri: str,
        label: str,
    ) -> GroundingCandidate | None:
        title = uri.rsplit("/", maxsplit=1)[-1]
        page_url = f"https://dbpedia.org/page/{quote(title, safe='()_,')}"
        try:
            response = requests.get(
                page_url,
                headers={"User-Agent": "query-time-kg-augmentation/1.0"},
                timeout=self.timeout_sec,
            )
            response.raise_for_status()
        except requests.RequestException:
            return None
        page = response.text
        exact_subject_marker = f'about="{uri}"'
        place_type_markers = (
            'resource="http://dbpedia.org/ontology/Place"',
            'resource="http://dbpedia.org/ontology/Location"',
            'resource="http://www.w3.org/2003/01/geo/wgs84_pos#SpatialThing"',
        )
        if exact_subject_marker not in page:
            return None
        if 'rel="dbo:wikiPageDisambiguates"' in page:
            return None
        if not any(marker in page for marker in place_type_markers):
            return None
        return GroundingCandidate(uri=uri, label=label)

    def lookup_place_candidates(self, query: str) -> tuple[GroundingCandidate, ...]:
        if not self.lookup_endpoint:
            uri = self._query_label(query, require_place=True)
            if not uri:
                return ()
            return (
                GroundingCandidate(uri=uri, label=_label_from_resource_uri(uri)),
            )

        response = requests.get(
            self.lookup_endpoint,
            headers={
                "Accept": "application/json",
                "User-Agent": "query-time-kg-augmentation/1.0",
            },
            params={"query": query, "maxResults": 20, "format": "json"},
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        candidates: list[GroundingCandidate] = []
        seen: set[str] = set()
        for document in response.json().get("docs", []) or []:
            type_names = document.get("typeName", []) or []
            if "Place" not in type_names:
                continue
            resources = document.get("resource", []) or []
            if not resources or resources[0] in seen:
                continue
            uri = resources[0]
            seen.add(uri)
            labels = document.get("label", []) or []
            display_label = (
                _strip_lookup_markup(labels[0])
                if labels
                else _label_from_resource_uri(uri)
            )
            comments = document.get("comment", []) or []
            description = (
                _strip_lookup_markup(comments[0]) if comments else None
            )
            candidates.append(
                GroundingCandidate(
                    uri=uri,
                    label=display_label,
                    parent_region=_infer_parent_region(display_label, description),
                    description=description,
                )
            )
        return tuple(candidates)

    def find_homonymous_place_candidates(
        self,
        label: str,
    ) -> tuple[GroundingCandidate, ...]:
        candidates = self.lookup_place_candidates(label)
        normalized_surface = _normalized_place_text(label)
        homonyms = []
        for candidate in candidates:
            normalized_label = _normalized_place_text(candidate.label)
            raw_label = candidate.label.casefold().strip()
            raw_surface = label.casefold().strip()
            if normalized_label == normalized_surface or raw_label.startswith(
                (f"{raw_surface},", f"{raw_surface} (")
            ):
                homonyms.append(candidate)
        return tuple(homonyms)

    def _query_label(self, label: str, require_place: bool = False) -> str | None:
        sparql = _build_redirect_aware_label_query(label, require_place=require_place)
        wrapper = SPARQLWrapper(self.endpoint)
        wrapper.setTimeout(self.timeout_sec)
        wrapper.setQuery(sparql)
        wrapper.setReturnFormat(JSON)
        try:
            response = wrapper.query().convert()
        except URLError:
            if not self.lookup_endpoint:
                raise
            return self._lookup_label(label, require_place=require_place)
        bindings = response.get("results", {}).get("bindings", [])
        if not bindings:
            return None
        return bindings[0]["resolved"]["value"]

    def _lookup_label(self, label: str, require_place: bool = False) -> str | None:
        response = requests.get(
            self.lookup_endpoint,
            headers={
                "Accept": "application/json",
                "User-Agent": "query-time-kg-augmentation/1.0",
            },
            params={"query": label, "maxResults": 10, "format": "json"},
            timeout=self.timeout_sec,
        )
        response.raise_for_status()
        documents = response.json().get("docs", []) or []
        normalized_label = _strip_lookup_markup(label).casefold()
        for document in documents:
            type_names = document.get("typeName", []) or []
            if require_place and "Place" not in type_names:
                continue
            labels = (document.get("label", []) or []) + (
                document.get("redirectlabel", []) or []
            )
            if not any(
                _strip_lookup_markup(candidate).casefold() == normalized_label
                for candidate in labels
            ):
                continue
            resources = document.get("resource", []) or []
            if resources:
                return resources[0]
        return None


def _escape_sparql_string_literal(value: str) -> str:
    # Minimal escaping for SPARQL string literals inside double quotes.
    return (
        value.replace("\\", "\\\\")
        .replace("\"", "\\\"")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def _strip_lookup_markup(value: str) -> str:
    return re.sub(r"</?B>", "", value, flags=re.IGNORECASE).strip()


def _dbpedia_uri_from_wikipedia_target(target: str) -> str | None:
    normalized = target.split("#", maxsplit=1)[0]
    if normalized.startswith("https://en.wikipedia.org/wiki/"):
        normalized = "/wiki/" + normalized.split("/wiki/", maxsplit=1)[1]
    if not normalized.startswith("/wiki/"):
        return None
    title = unquote(normalized.removeprefix("/wiki/"))
    if not title or ":" in title:
        return None
    return f"http://dbpedia.org/resource/{title.replace(' ', '_')}"


def _label_from_resource_uri(uri: str) -> str:
    return unquote(uri.rsplit("/", maxsplit=1)[-1]).replace("_", " ")


def _normalized_place_text(value: str | None) -> str:
    if not value:
        return ""
    return " ".join(re.findall(r"[a-z0-9]+", value.casefold()))


def _surface_candidates(
    candidates: tuple[GroundingCandidate, ...],
    surface: str,
) -> tuple[GroundingCandidate, ...]:
    normalized_surface = _normalized_place_text(surface)
    matches = tuple(
        candidate
        for candidate in candidates
        if _normalized_place_text(candidate.label) == normalized_surface
        or _normalized_place_text(candidate.label).startswith(f"{normalized_surface} ")
    )
    return matches or candidates


def _qualified_candidates(
    candidates: tuple[GroundingCandidate, ...],
    *,
    surface: str,
    full_expression: str | None,
    qualifiers: tuple[str, ...],
) -> tuple[GroundingCandidate, ...]:
    if not candidates:
        return ()
    normalized_surface = _normalized_place_text(surface)
    normalized_full = _normalized_place_text(full_expression)
    normalized_qualifiers = tuple(
        value for qualifier in qualifiers if (value := _normalized_place_text(qualifier))
    )
    exact_full_matches = tuple(
        candidate
        for candidate in candidates
        if normalized_full
        and _normalized_place_text(candidate.label) == normalized_full
    )
    if exact_full_matches:
        return exact_full_matches
    matched: list[GroundingCandidate] = []
    for candidate in candidates:
        candidate_label = _normalized_place_text(candidate.label)
        searchable = _normalized_place_text(
            " ".join(
                value
                for value in (
                    candidate.label,
                    candidate.parent_region,
                    candidate.description,
                )
                if value
            )
        )
        surface_matches = (
            candidate_label == normalized_surface
            or candidate_label.startswith(f"{normalized_surface} ")
        )
        full_matches = bool(
            normalized_full
            and (
                candidate_label == normalized_full
                or normalized_full in searchable
            )
        )
        qualifiers_match = bool(normalized_qualifiers) and all(
            qualifier in searchable for qualifier in normalized_qualifiers
        )
        if surface_matches and (full_matches or qualifiers_match):
            matched.append(candidate)
    if matched:
        return tuple(matched)
    surface_matches = _surface_candidates(candidates, surface)
    return surface_matches if len(surface_matches) == 1 else ()


def _infer_parent_region(label: str, description: str | None) -> str | None:
    if "," in label:
        parent = label.split(",", maxsplit=1)[1].strip()
        return parent or None
    if not description:
        return None
    match = re.search(
        r"\b(?:in|of)\s+(?:the\s+)?(?:U\.S\.\s+state\s+of\s+)?([A-Z][A-Za-z .'-]+?)(?:[.,]|\s+and\b)",
        description,
    )
    return match.group(1).strip() if match else None


def _build_redirect_aware_label_query(label: str, require_place: bool = False) -> str:
    escaped = _escape_sparql_string_literal(label)
    place_constraint = (
        "  ?resolved a/rdfs:subClassOf* dbo:Place .\n"
        if require_place
        else ""
    )
    return (
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "PREFIX dbo: <http://dbpedia.org/ontology/>\n"
        "SELECT ?resolved WHERE {\n"
        f"  ?s rdfs:label \"{escaped}\"@en .\n"
        "  OPTIONAL { ?s dbo:wikiPageRedirects ?target . }\n"
        "  BIND(COALESCE(?target, ?s) AS ?resolved)\n"
        f"{place_constraint}"
        "  FILTER(STRSTARTS(STR(?resolved), \"http://dbpedia.org/resource/\"))\n"
        "  FILTER(!STRSTARTS(STR(?resolved), \"http://dbpedia.org/resource/Category:\"))\n"
        "} LIMIT 5"
    )


_FINE_GRAINED_PLACE_WORDS = (
    "neighborhood",
    "neighbourhood",
    "district",
    "suburb",
    "borough",
    "quarter",
    "area",
    "community",
)
_POSSESSIVE_PLACE_PATTERN = re.compile(
    rf"^(.+?)'s\s+.+\b({'|'.join(_FINE_GRAINED_PLACE_WORDS)})\b",
    re.IGNORECASE,
)
_AMBIGUOUS_POSSESSIVE_OWNERS = {
    "king",
    "queen",
    "prince",
    "princess",
    "saint",
    "st",
    "st.",
}


def _label_variants(label: str) -> tuple[str, ...]:
    return tuple(variant.label for variant in _label_variant_specs(label))


def _label_variant_specs(label: str) -> tuple[_LabelVariant, ...]:
    variants: list[_LabelVariant] = []
    seen: set[str] = set()

    def add(value: str, require_place: bool = False) -> None:
        normalized = " ".join(value.strip(" ,").split())
        key = normalized.lower()
        if normalized and key not in seen:
            seen.add(key)
            variants.append(_LabelVariant(normalized, require_place=require_place))

    add(label)

    if "," in label:
        add(label.split(",", maxsplit=1)[0])

    possessive_match = _POSSESSIVE_PLACE_PATTERN.search(label)
    if possessive_match and _looks_like_parent_place_owner(possessive_match.group(1)):
        add(possessive_match.group(1), require_place=True)

    return tuple(variants)


def _looks_like_parent_place_owner(value: str) -> bool:
    normalized = " ".join(value.strip(" ,").split())
    if not normalized:
        return False
    return normalized.lower() not in _AMBIGUOUS_POSSESSIVE_OWNERS
