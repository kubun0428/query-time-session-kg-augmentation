from __future__ import annotations

import html
import re
from dataclasses import dataclass
from urllib.parse import quote, unquote, urlparse

import requests

from .cache import LruCache

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_HTML_PARAGRAPH_PATTERN = re.compile(r"<p\b[^>]*>(.*?)</p>", re.S)
_HTML_ANCHOR_PATTERN = re.compile(
    r"<a\b[^>]*?href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
    re.I | re.S,
)
_DEFAULT_HEADERS = {
    "User-Agent": "lodqa-eval/0.1 (research prototype; contact: local-dev)",
}
_BIRTH_HINTS = ("born", "birth")
_DEATH_HINTS = ("died", "death")
_SPOUSE_HINTS = ("spouse", "wife", "husband", "married")
_GENERIC_LOCATION_WORDS = {
    "city",
    "country",
    "county",
    "district",
    "province",
    "region",
    "state",
    "territory",
}


@dataclass(frozen=True)
class PlaceEvidenceContext:
    surface: str
    full_expression: str
    anchor_target: str | None = None
    qualifiers: tuple[str, ...] = ()


@dataclass
class WikipediaEvidenceRetriever:
    api_endpoint: str
    extract_cache: LruCache[str, str] | None = None
    sentence_cache: LruCache[str, list[str]] | None = None
    page_cache: LruCache[str, list[str]] | None = None
    html_cache: LruCache[str, str] | None = None

    def search_sentences(
        self,
        entity: str,
        candidate: str,
        relation_chain: tuple[str, ...] = (),
        limit: int = 3,
    ) -> list[str]:
        relation_key = "|".join(relation_chain)
        cache_key = f"{entity.lower()}||{candidate.lower()}||{relation_key}"
        if self.sentence_cache:
            cached = self.sentence_cache.get(cache_key)
            if cached is not None:
                return cached[:limit]

        page_sentences = self._fetch_page_sentences(entity)
        if page_sentences:
            direct_sentences = [
                sentence
                for sentence in page_sentences
                if sentence_supports_candidate_relation(
                    sentence,
                    candidate,
                    relation_chain,
                )
            ]
            if direct_sentences:
                if self.sentence_cache:
                    self.sentence_cache.set(cache_key, direct_sentences)
                return direct_sentences[:limit]
            if self.sentence_cache and self.sentence_cache.has(cache_key) is False:
                self.sentence_cache.set(cache_key, direct_sentences)

        query = f"\"{entity}\" \"{candidate}\""
        try:
            response = requests.get(
                self.api_endpoint,
                params={
                    "action": "query",
                    "list": "search",
                    "format": "json",
                    "srsearch": query,
                    "srlimit": 5,
                },
                headers=_DEFAULT_HEADERS,
                timeout=30,
            )
            response.raise_for_status()
        except requests.RequestException:
            if self.sentence_cache:
                self.sentence_cache.set(cache_key, [])
            return []

        search_results = response.json().get("query", {}).get("search", [])
        sentences: list[str] = []
        for result in search_results:
            title = result.get("title")
            if not title:
                continue
            extract = self._fetch_extract(title)
            for sentence in _split_sentences(extract):
                if (
                    entity.lower() in sentence.lower()
                    and sentence_supports_candidate_relation(
                        sentence,
                        candidate,
                        relation_chain,
                    )
                ):
                    sentences.append(sentence.strip())
                    if len(sentences) >= limit:
                        if self.sentence_cache:
                            self.sentence_cache.set(cache_key, sentences)
                        return sentences
        if self.sentence_cache:
            self.sentence_cache.set(cache_key, sentences)
        return sentences

    def extract_candidates(
        self,
        entity: str,
        relation_chain: tuple[str, ...],
        limit: int = 5,
    ) -> list[str]:
        page_sentences = self._fetch_page_sentences(entity)
        if not page_sentences:
            return []

        candidates: list[str] = []
        seen: set[str] = set()
        for sentence in page_sentences:
            if not _sentence_matches_relation(sentence, relation_chain):
                continue
            for candidate in _extract_candidates_from_sentence(sentence, relation_chain):
                normalized = candidate.lower()
                if normalized in seen:
                    continue
                seen.add(normalized)
                candidates.append(candidate)
                if len(candidates) >= limit:
                    return candidates
        return candidates

    def find_place_context(
        self,
        entity: str,
        candidate: str,
        evidence_sentence: str,
    ) -> PlaceEvidenceContext:
        full_expression, qualifiers = _qualified_place_expression(
            evidence_sentence,
            candidate,
        )
        anchor_target = None
        page_html = self._fetch_page_html(entity)
        for raw_paragraph in _HTML_PARAGRAPH_PATTERN.findall(page_html):
            paragraph = _strip_html(raw_paragraph)
            if candidate.casefold() not in paragraph.casefold():
                continue
            if not _sentences_overlap(paragraph, evidence_sentence):
                continue
            anchor_target = _candidate_anchor_target(raw_paragraph, candidate)
            if anchor_target:
                break
        return PlaceEvidenceContext(
            surface=candidate,
            full_expression=full_expression,
            anchor_target=anchor_target,
            qualifiers=qualifiers,
        )

    def _fetch_extract(self, title: str) -> str:
        if self.extract_cache:
            cached = self.extract_cache.get(title)
            if cached is not None:
                return cached
        try:
            response = requests.get(
                self.api_endpoint,
                params={
                    "action": "query",
                    "prop": "extracts",
                    "explaintext": 1,
                    "exintro": 1,
                    "titles": title,
                    "format": "json",
                },
                headers=_DEFAULT_HEADERS,
                timeout=30,
            )
            response.raise_for_status()
        except requests.RequestException:
            if self.extract_cache:
                self.extract_cache.set(title, "")
            return ""

        pages = response.json().get("query", {}).get("pages", {})
        for page in pages.values():
            extract = page.get("extract", "")
            if self.extract_cache:
                self.extract_cache.set(title, extract)
            return extract
        if self.extract_cache:
            self.extract_cache.set(title, "")
        return ""

    def _fetch_page_sentences(self, title: str) -> list[str]:
        page_title = title.replace(" ", "_")
        if self.page_cache:
            cached = self.page_cache.get(page_title)
            if cached is not None:
                return cached

        page_html = self._fetch_page_html(title)
        if not page_html:
            if self.page_cache:
                self.page_cache.set(page_title, [])
            return []

        paragraphs = []
        for raw_paragraph in _HTML_PARAGRAPH_PATTERN.findall(page_html):
            cleaned = _strip_html(raw_paragraph)
            if cleaned:
                paragraphs.append(cleaned)
            if len(paragraphs) >= 8:
                break

        sentences: list[str] = []
        for paragraph in paragraphs:
            sentences.extend(_split_sentences(paragraph))

        if self.page_cache:
            self.page_cache.set(page_title, sentences)
        return sentences

    def _fetch_page_html(self, title: str) -> str:
        page_title = title.replace(" ", "_")
        if self.html_cache:
            cached = self.html_cache.get(page_title)
            if cached is not None:
                return cached
        try:
            parsed_endpoint = urlparse(self.api_endpoint)
            base_url = f"{parsed_endpoint.scheme}://{parsed_endpoint.netloc}"
            response = requests.get(
                f"{base_url}/wiki/{quote(page_title)}",
                headers=_DEFAULT_HEADERS,
                timeout=30,
            )
            response.raise_for_status()
            page_html = response.text
        except requests.RequestException:
            page_html = ""
        if self.html_cache:
            self.html_cache.set(page_title, page_html)
        return page_html



def _split_sentences(text: str) -> list[str]:
    if not text:
        return []
    return [chunk.strip() for chunk in _SENTENCE_SPLIT.split(text) if chunk.strip()]


def _strip_html(value: str) -> str:
    without_sup = re.sub(r"<sup.*?</sup>", "", value, flags=re.S)
    without_tags = re.sub(r"<.*?>", "", without_sup)
    return " ".join(html.unescape(without_tags).split())


def _candidate_anchor_target(raw_html: str, candidate: str) -> str | None:
    for href, raw_label in _HTML_ANCHOR_PATTERN.findall(raw_html):
        label = _strip_html(raw_label)
        if label.casefold().strip() != candidate.casefold().strip():
            continue
        normalized = html.unescape(href).split("#", maxsplit=1)[0]
        if normalized.startswith("./"):
            normalized = f"/wiki/{normalized[2:]}"
        elif normalized.startswith("//en.wikipedia.org/wiki/"):
            normalized = urlparse(f"https:{normalized}").path
        elif normalized.startswith("https://en.wikipedia.org/wiki/"):
            normalized = urlparse(normalized).path
        if not normalized.startswith("/wiki/"):
            continue
        title = unquote(normalized.removeprefix("/wiki/"))
        if not title or ":" in title:
            continue
        return f"/wiki/{quote(title, safe='(),_')}"
    return None


def _qualified_place_expression(
    sentence: str,
    candidate: str,
) -> tuple[str, tuple[str, ...]]:
    match = re.search(re.escape(candidate), sentence, flags=re.IGNORECASE)
    if not match:
        return candidate, ()
    remainder = sentence[match.end() :]
    qualifiers: list[str] = []
    qualifier_pattern = re.compile(
        r"^\s*,\s*([A-Z][A-Za-z.' -]{1,60}?)(?=\s*,|[.;)]|\s+-|\s+(?:and|to|who|where)\b|$)"
    )
    while (qualifier_match := qualifier_pattern.match(remainder)) is not None:
        qualifier = " ".join(qualifier_match.group(1).split()).strip(" ,")
        if not qualifier:
            break
        qualifiers.append(qualifier)
        remainder = remainder[qualifier_match.end() :]
        if len(qualifiers) >= 2:
            break
    if not qualifiers:
        return candidate, ()
    return ", ".join((candidate, *qualifiers)), tuple(qualifiers)


def _sentences_overlap(paragraph: str, evidence_sentence: str) -> bool:
    normalized_paragraph = " ".join(paragraph.casefold().split())
    normalized_sentence = " ".join(evidence_sentence.casefold().split())
    if normalized_sentence in normalized_paragraph:
        return True
    sentence_words = set(re.findall(r"[a-z0-9]+", normalized_sentence))
    if not sentence_words:
        return False
    paragraph_words = set(re.findall(r"[a-z0-9]+", normalized_paragraph))
    return len(sentence_words & paragraph_words) / len(sentence_words) >= 0.8


def _sentence_matches_relation(sentence: str, relation_chain: tuple[str, ...]) -> bool:
    if not relation_chain:
        return True

    lowered = sentence.lower()
    predicate = relation_chain[0]
    if predicate.endswith("birthPlace") or predicate.endswith("placeOfBirth") or predicate.endswith("birthplace"):
        return any(token in lowered for token in _BIRTH_HINTS)
    if predicate.endswith("deathPlace") or predicate.endswith("placeOfDeath"):
        return any(token in lowered for token in _DEATH_HINTS)
    if predicate.endswith("spouse") or predicate.endswith("partner"):
        return any(token in lowered for token in _SPOUSE_HINTS)
    return True


def _extract_candidates_from_sentence(sentence: str, relation_chain: tuple[str, ...]) -> list[str]:
    if not relation_chain:
        return []

    predicate = relation_chain[0]
    lowered = sentence.lower()
    if predicate.endswith("birthPlace") or predicate.endswith("placeOfBirth") or predicate.endswith("birthplace"):
        tails = _location_tails(lowered, sentence, ("born in ", "born on ", "born and raised in "))
        return _extract_location_candidates(tails)
    if predicate.endswith("deathPlace") or predicate.endswith("placeOfDeath"):
        tails = _location_tails(lowered, sentence, ("died in ", "death in "))
        return _extract_location_candidates(tails)
    return []


def sentence_supports_candidate_relation(
    sentence: str,
    candidate: str,
    relation_chain: tuple[str, ...],
) -> bool:
    if candidate.casefold() not in sentence.casefold():
        return False
    if not relation_chain:
        return True

    predicate = relation_chain[0]
    if (
        predicate.endswith("birthPlace")
        or predicate.endswith("placeOfBirth")
        or predicate.endswith("birthplace")
        or predicate.endswith("deathPlace")
        or predicate.endswith("placeOfDeath")
    ):
        normalized_candidate = candidate.casefold().strip()
        return normalized_candidate in {
            extracted.casefold().strip()
            for extracted in _extract_candidates_from_sentence(
                sentence,
                relation_chain,
            )
        }
    return _sentence_matches_relation(sentence, relation_chain)


def _location_tails(lowered: str, original: str, anchors: tuple[str, ...]) -> list[str]:
    tails: list[str] = []
    for anchor in anchors:
        start = lowered.find(anchor)
        if start == -1:
            continue
        tail = original[start + len(anchor) :]
        if anchor == "born on ":
            in_index = tail.lower().find(", in ")
            if in_index == -1:
                continue
            tail = tail[in_index + 5 :]
        tails.append(tail)
    return tails


def _extract_location_candidates(tails: list[str]) -> list[str]:
    candidates: list[str] = []
    for tail in tails:
        trimmed = tail.strip()
        stop_indexes = [
            stop_index
            for stop_marker in (".", ";", " and ", ", and ", ", to ", ", where ", ", who ", ", before ")
            if (stop_index := trimmed.lower().find(stop_marker)) != -1
        ]
        if stop_indexes:
            trimmed = trimmed[: min(stop_indexes)]
        trimmed = trimmed.strip(" ,")
        if not trimmed:
            continue
        segments = [segment.strip(" ,") for segment in trimmed.split(",") if segment.strip(" ,")]
        if not segments:
            continue
        first = re.sub(r"\s+in\s+\d{4}\b.*$", "", segments[0]).strip(" ,")
        if _looks_like_location(first):
            candidates.append(first)
    return candidates


def _looks_like_location(value: str) -> bool:
    if not value:
        return False
    lowered = value.lower()
    if any(char.isdigit() for char in value):
        return False
    if lowered in {"u.s.", "us", "u.s", "usa"}:
        return False
    if any(token in lowered for token in ("graduated", "moved", "raised", "child", "career", "politician")):
        return False
    if value[0].islower():
        return False
    tokens = [token for token in re.split(r"\s+", value) if token]
    if not tokens:
        return False
    if len(tokens) == 1:
        return True
    return any(token[0].isupper() for token in tokens) or any(word in lowered for word in _GENERIC_LOCATION_WORDS)
