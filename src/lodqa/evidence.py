from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Protocol, Sequence
from urllib.parse import quote, urlparse
import xml.etree.ElementTree as ET

import requests
from lxml import html as lxml_html
from lxml.etree import ParserError

from .cache import TtlLruCache
from .models import EvidenceRecord, RelationProfile
from .planner import EmbeddingEncoder, profile_text, tokenize


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH = re.compile(r"<p\b[^>]*>(.*?)</p>", re.IGNORECASE | re.DOTALL)
_CONTENT_BLOCK = re.compile(
    r"<(h[2-4]|p)\b[^>]*>(.*?)</\1>", re.IGNORECASE | re.DOTALL
)
_ANCHOR = re.compile(
    r"<a\b[^>]*?href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>",
    re.IGNORECASE | re.DOTALL,
)
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "have", "in", "is", "of", "on", "or", "the", "to", "what",
    "which", "who", "with",
}


class NoHistoricalRevisionError(ValueError):
    pass


@dataclass(frozen=True)
class EvidenceSearchResult:
    records: tuple[EvidenceRecord, ...]
    status: str
    request_count: int
    latency_ms: float
    cache_hit: bool = False
    error: str | None = None


class EvidenceSource(Protocol):
    def search(
        self,
        *,
        entity_label: str,
        entity_uri: str,
        question: str,
        relation: RelationProfile,
        direction: str = "forward",
        limit: int = 10,
    ) -> EvidenceSearchResult:
        ...


class CandidateExtractor(Protocol):
    def extract(self, sentence: str, relation: RelationProfile) -> tuple[str, ...]:
        ...


@dataclass
class EvidenceRanker:
    """Ranks source-derived records; it never creates evidence or factual claims."""

    encoder: EmbeddingEncoder | None = None

    def rank(
        self,
        records: Sequence[EvidenceRecord],
        *,
        question: str,
        relation: RelationProfile,
        entity_label: str,
        limit: int,
    ) -> tuple[EvidenceRecord, ...]:
        if not records:
            return ()
        question_tokens = set(tokenize(question)) - _STOPWORDS
        relation_tokens = set(tokenize(profile_text(relation))) - _STOPWORDS
        embeddings: list[list[float]] = []
        if self.encoder is not None:
            embeddings = self.encoder.encode(
                [question, profile_text(relation), *(record.sentence for record in records)]
            )
        ranked = []
        for index, record in enumerate(records):
            sentence_tokens = set(tokenize(record.sentence)) - _STOPWORDS
            question_lexical = _overlap_score(sentence_tokens, question_tokens)
            relation_lexical = _overlap_score(sentence_tokens, relation_tokens)
            question_semantic = (
                _cosine(embeddings[0], embeddings[index + 2]) if embeddings else 0.0
            )
            relation_semantic = (
                _cosine(embeddings[1], embeddings[index + 2]) if embeddings else 0.0
            )
            subject_alignment = float(
                record.subject_span is not None
                or entity_label.casefold()
                == str(record.metadata.get("page_title") or "").casefold()
            )
            anchor_signal = float(bool(record.candidate_target))
            score = (
                0.25 * question_lexical
                + 0.20 * relation_lexical
                + 0.20 * max(question_semantic, 0.0)
                + 0.15 * max(relation_semantic, 0.0)
                + 0.10 * subject_alignment
                + 0.10 * anchor_signal
            )
            metadata = {
                **record.metadata,
                "ranking": {
                    "question_lexical": question_lexical,
                    "relation_lexical": relation_lexical,
                    "question_semantic": question_semantic,
                    "relation_semantic": relation_semantic,
                    "subject_alignment": subject_alignment,
                    "anchor_signal": anchor_signal,
                    "combined": score,
                },
            }
            ranked.append((score, record.evidence_id, replace(record, metadata=metadata)))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return tuple(item[2] for item in ranked[:limit])


class BiomedicalNerExtractor:
    """Candidate proposer only; its output is never treated as factual evidence."""

    _ACCEPTED = {
        "SIGN_SYMPTOM",
        "DIAGNOSTIC_PROCEDURE",
        "THERAPEUTIC_PROCEDURE",
        "MEDICATION",
        "DISEASE_DISORDER",
    }

    def __init__(
        self,
        model_name: str = "d4data/biomedical-ner-all",
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self._pipeline = None

    def extract(self, sentence: str, relation: RelationProfile) -> tuple[str, ...]:
        if self._pipeline is None:
            from transformers import pipeline

            self._pipeline = pipeline(
                "token-classification",
                model=self.model_name,
                revision=self.revision,
                aggregation_strategy="simple",
            )
        candidates = []
        for item in self._pipeline(sentence):
            group = str(item.get("entity_group") or "").upper()
            word = str(item.get("word") or "").strip()
            if group in self._ACCEPTED and word:
                candidates.append(word)
        return tuple(dict.fromkeys(candidates))


@dataclass
class WikipediaEvidenceSource:
    api_endpoint: str = "https://en.wikipedia.org/w/api.php"
    history_endpoint: str = "https://en.wikipedia.org/w/index.php"
    timeout_sec: int = 20
    retries: int = 1
    max_retry_delay_sec: float = 30.0
    requests_per_minute: int = 30
    enable_search_fallback: bool = True
    enable_directional_search: bool = False
    search_result_limit: int = 5
    revision_at_or_before: str | None = None
    historical_html_fallback: bool = False
    pinned_revisions: dict[str, tuple[str, str]] = field(default_factory=dict)
    cache: TtlLruCache[str, dict[str, Any]] = field(
        default_factory=lambda: TtlLruCache(maxsize=256, ttl_seconds=86_400)
    )
    http_get: Callable[..., Any] = requests.get
    ranker: EvidenceRanker = field(default_factory=EvidenceRanker)
    _limiter: _RateLimiter | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.search_result_limit <= 0:
            raise ValueError("search_result_limit must be positive")
        self._limiter = _RateLimiter(self.requests_per_minute)

    def search(
        self,
        *,
        entity_label: str,
        entity_uri: str,
        question: str,
        relation: RelationProfile,
        direction: str = "forward",
        limit: int = 10,
    ) -> EvidenceSearchResult:
        if direction not in {"forward", "reverse"}:
            raise ValueError(f"Unsupported evidence direction: {direction}")
        started = time.perf_counter()
        page, requests_used, cache_hit, error = self._fetch_page(entity_label)
        needs_directional_search = (
            direction == "reverse" and self.enable_directional_search
        )
        if page is None:
            if error == "no_historical_revision" and needs_directional_search:
                records: tuple[EvidenceRecord, ...] = ()
            else:
                return EvidenceSearchResult(
                    records=(),
                    status="ok" if error == "no_historical_revision" else "source_error",
                    request_count=requests_used,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    cache_hit=cache_hit,
                    error=error,
                )
        else:
            records = self.ranker.rank(
                self._page_records(
                    page,
                    entity_label=entity_label,
                    question=question,
                    relation=relation,
                    method="entity_page_anchor",
                    direction=direction,
                ),
                question=question,
                relation=relation,
                entity_label=entity_label,
                limit=limit,
            )
        if records and not needs_directional_search:
            return EvidenceSearchResult(
                records=records,
                status="ok",
                request_count=requests_used,
                latency_ms=(time.perf_counter() - started) * 1000,
                cache_hit=cache_hit,
            )

        if not self.enable_search_fallback and not needs_directional_search:
            return EvidenceSearchResult(
                records=(),
                status="ok",
                request_count=requests_used,
                latency_ms=(time.perf_counter() - started) * 1000,
                cache_hit=cache_hit,
            )

        return self._supplement_search_records(
            inherited_records=records,
            entity_label=entity_label,
            question=question,
            relation=relation,
            direction=direction,
            limit=limit,
            started=started,
            initial_request_count=requests_used,
            cache_hit=cache_hit,
        )

    def supplement_reverse(
        self,
        *,
        inherited_records: Sequence[EvidenceRecord],
        entity_label: str,
        question: str,
        relation: RelationProfile,
        limit: int = 10,
    ) -> EvidenceSearchResult:
        """Add bounded reverse-page evidence to frozen anchor-page records."""

        if not self.enable_directional_search:
            raise ValueError("Directional search is disabled")
        return self._supplement_search_records(
            inherited_records=inherited_records,
            entity_label=entity_label,
            question=question,
            relation=relation,
            direction="reverse",
            limit=limit,
            started=time.perf_counter(),
            initial_request_count=0,
            cache_hit=False,
        )

    def _supplement_search_records(
        self,
        *,
        inherited_records: Sequence[EvidenceRecord],
        entity_label: str,
        question: str,
        relation: RelationProfile,
        direction: str,
        limit: int,
        started: float,
        initial_request_count: int,
        cache_hit: bool,
    ) -> EvidenceSearchResult:
        fallback_pages, fallback_requests, fallback_error = self._search_fallback(
            entity_label,
            relation,
            direction=direction,
            limit=self.search_result_limit,
        )
        fallback_records: list[EvidenceRecord] = []
        for fallback_page in fallback_pages:
            if direction == "reverse":
                fallback_records.extend(
                    self._reverse_page_title_records(
                        fallback_page,
                        entity_label=entity_label,
                        question=question,
                        relation=relation,
                    )
                )
            else:
                fallback_records.extend(
                    self._page_records(
                        fallback_page,
                        entity_label=entity_label,
                        question=question,
                        relation=relation,
                        method="mediawiki_search_fallback",
                        direction=direction,
                    )
                )
        ranked_fallback = self.ranker.rank(
            (*inherited_records, *fallback_records),
            question=question,
            relation=relation,
            entity_label=entity_label,
            limit=limit,
        )
        return EvidenceSearchResult(
            records=ranked_fallback,
            status="source_error" if fallback_error is not None else "ok",
            request_count=initial_request_count + fallback_requests,
            latency_ms=(time.perf_counter() - started) * 1000,
            cache_hit=cache_hit,
            error=fallback_error,
        )

    def prefetch_historical_revisions(
        self,
        titles: Sequence[str],
        *,
        batch_size: int = 50,
    ) -> tuple[int, tuple[str, ...]]:
        """Resolve one revision per title in batches before fetching page HTML."""

        if not self.revision_at_or_before:
            return 0, ()
        request_count = 0
        errors = []
        unique_titles = tuple(dict.fromkeys(title for title in titles if title))
        for offset in range(0, len(unique_titles), batch_size):
            batch = unique_titles[offset : offset + batch_size]
            last_error = None
            for attempt in range(self.retries + 1):
                try:
                    assert self._limiter is not None
                    self._limiter.wait()
                    request_count += 1
                    response = self.http_get(
                        self.api_endpoint,
                        params={
                            "action": "query",
                            "titles": "|".join(batch),
                            "prop": "revisions",
                            "rvprop": "ids|timestamp",
                            "rvlimit": 1,
                            "rvstart": self.revision_at_or_before,
                            "rvdir": "older",
                            "redirects": 1,
                            "format": "json",
                            "formatversion": 2,
                        },
                        headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                        timeout=self.timeout_sec,
                    )
                    response.raise_for_status()
                    resolved, missing = _historical_revision_batch(
                        response.json(), batch
                    )
                    self.pinned_revisions.update(resolved)
                    errors.extend(
                        f"missing_historical_revision:{title}" for title in missing
                    )
                    last_error = None
                    break
                except (requests.RequestException, ValueError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                    if attempt < self.retries:
                        time.sleep(
                            _retry_delay(
                                response if "response" in locals() else None,
                                attempt,
                                max_delay=self.max_retry_delay_sec,
                            )
                        )
            if last_error:
                errors.append(f"batch_offset_{offset}:{last_error}")
        return request_count, tuple(errors)

    def _fetch_page(self, title: str) -> tuple[dict[str, Any] | None, int, bool, str | None]:
        revision_key = self.revision_at_or_before or "latest"
        cache_key = f"page::{revision_key}::{title.casefold()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached, 0, True, None
        last_error = None
        request_count = 0
        for attempt in range(self.retries + 1):
            try:
                assert self._limiter is not None
                if self.revision_at_or_before and self.historical_html_fallback:
                    self._limiter.wait()
                    request_count += 1
                    history_response = self.http_get(
                        self.history_endpoint,
                        params={
                            "title": title,
                            "action": "history",
                            "offset": _mediawiki_history_offset(
                                self.revision_at_or_before
                            ),
                            "limit": 1,
                        },
                        headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                        timeout=self.timeout_sec,
                    )
                    history_response.raise_for_status()
                    revision_id = _history_html_revision(history_response.text)
                    self._limiter.wait()
                    request_count += 1
                    render_response = self.http_get(
                        self.history_endpoint,
                        params={
                            "title": title,
                            "oldid": revision_id,
                            "action": "render",
                        },
                        headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                        timeout=self.timeout_sec,
                    )
                    render_response.raise_for_status()
                    payload = {
                        "title": title,
                        "html": render_response.text,
                        "revision": revision_id,
                    }
                    self.cache.set(cache_key, payload)
                    return payload, request_count, False, None
                parse_params: dict[str, Any] = {
                    "action": "parse",
                    "prop": "text|revid|displaytitle",
                    "redirects": 1,
                    "format": "json",
                    "formatversion": 2,
                }
                canonical_title = title
                if self.revision_at_or_before:
                    page = self.pinned_revisions.get(title.casefold())
                    if page is None:
                        self._limiter.wait()
                        request_count += 1
                        revision_response = self.http_get(
                            self.api_endpoint,
                            params={
                                "action": "query",
                                "titles": title,
                                "prop": "revisions",
                                "rvprop": "ids|timestamp",
                                "rvlimit": 1,
                                "rvstart": self.revision_at_or_before,
                                "rvdir": "older",
                                "redirects": 1,
                                "format": "json",
                                "formatversion": 2,
                            },
                            headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                            timeout=self.timeout_sec,
                        )
                        revision_response.raise_for_status()
                        historical_page = _historical_revision_page(
                            revision_response.json()
                        )
                        page = (
                            historical_page["title"],
                            historical_page["revision"],
                        )
                        self.pinned_revisions[title.casefold()] = page
                    canonical_title, revision_id = page
                    parse_params["oldid"] = revision_id
                else:
                    parse_params["page"] = title
                self._limiter.wait()
                request_count += 1
                response = self.http_get(
                    self.api_endpoint,
                    params=parse_params,
                    headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                    timeout=self.timeout_sec,
                )
                response.raise_for_status()
                parse = response.json().get("parse")
                if not isinstance(parse, dict):
                    raise ValueError("MediaWiki response has no parse object")
                payload = {
                    "title": parse.get("title") or canonical_title,
                    "html": parse.get("text") or "",
                    "revision": str(parse.get("revid") or ""),
                }
                self.cache.set(cache_key, payload)
                return payload, request_count, False, None
            except NoHistoricalRevisionError:
                return None, request_count, False, "no_historical_revision"
            except (requests.RequestException, ValueError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    time.sleep(
                        _retry_delay(
                            response if "response" in locals() else None,
                            attempt,
                            max_delay=self.max_retry_delay_sec,
                        )
                    )
        return None, request_count, False, last_error

    def _search_fallback(
        self,
        entity_label: str,
        relation: RelationProfile,
        *,
        direction: str,
        limit: int,
    ) -> tuple[tuple[dict[str, Any], ...], int, str | None]:
        relation_label = relation.preferred_label()
        query = (
            f'"{entity_label}" {relation_label}'
            if direction == "reverse"
            else f'"{entity_label}" "{relation_label}"'
        )
        requests_used = 0
        results: list[dict[str, Any]] = []
        search_error = None
        for attempt in range(self.retries + 1):
            response = None
            try:
                assert self._limiter is not None
                self._limiter.wait()
                requests_used += 1
                response = self.http_get(
                    self.api_endpoint,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": limit,
                        "srprop": "snippet|titlesnippet",
                        "format": "json",
                        "formatversion": 2,
                    },
                    headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                    timeout=self.timeout_sec,
                )
                response.raise_for_status()
                payload = response.json()
                raw_results = payload.get("query", {}).get("search", []) or []
                if not isinstance(raw_results, list):
                    raise ValueError("MediaWiki search response has no result list")
                results = raw_results
                search_error = None
                break
            except (requests.RequestException, ValueError) as exc:
                search_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.retries:
                    time.sleep(
                        _retry_delay(
                            response,
                            attempt,
                            max_delay=self.max_retry_delay_sec,
                        )
                    )
        if search_error is not None:
            return (), requests_used, search_error
        pages = []
        page_errors = []
        for rank, result in enumerate(results, start=1):
            title = result.get("title")
            if not title:
                continue
            page, count, _, page_error = self._fetch_page(title)
            requests_used += count
            if page:
                pages.append(
                    {
                        **page,
                        "search_query": query,
                        "search_rank": rank,
                        "search_snippet": result.get("snippet") or "",
                    }
                )
            elif page_error != "no_historical_revision":
                page_errors.append(f"{title}:{page_error or 'unknown_page_error'}")
        return tuple(pages), requests_used, "; ".join(page_errors) or None

    def _page_records(
        self,
        page: dict[str, Any],
        *,
        entity_label: str,
        question: str,
        relation: RelationProfile,
        method: str,
        direction: str = "forward",
    ) -> tuple[EvidenceRecord, ...]:
        records = []
        page_title = str(page["title"])
        source_uri = f"https://en.wikipedia.org/wiki/{quote(page_title.replace(' ', '_'))}"
        source_version = page.get("revision") or _content_hash(str(page.get("html") or ""))
        relation_terms = _relation_terms(question, relation)
        for field_label, field_value, anchors in _infobox_fields(
            str(page.get("html") or "")
        ):
            sentence = f"{page_title} — {field_label}: {field_value}."
            relation_span = infobox_field_relation_span(
                sentence, field_label, relation
            )
            for target, candidate in anchors:
                object_span = _casefold_span(sentence, candidate)
                if object_span is None or candidate.casefold() == entity_label.casefold():
                    continue
                evidence_id = _evidence_id(
                    source_uri, str(source_version), sentence, candidate
                )
                records.append(
                    EvidenceRecord(
                        evidence_id=evidence_id,
                        source_kind="wikipedia",
                        source_uri=source_uri,
                        source_version=str(source_version),
                        retrieved_at=_utc_now(),
                        sentence=sentence,
                        subject_span=_casefold_span(sentence, page_title),
                        relation_span=relation_span,
                        object_span=object_span,
                        retrieval_method="entity_page_infobox_anchor",
                        candidate_surface=candidate,
                        candidate_target=target,
                        metadata={
                            "page_title": page_title,
                            "infobox_field": field_label,
                            "relation_alignment": (
                                "infobox_field_lexical"
                                if relation_span is not None
                                else "infobox_field_semantic_candidate"
                            ),
                        },
                    )
                )
        for section_heading, raw_paragraph in _html_sections(
            str(page.get("html") or "")
        ):
            paragraph = _strip_html(raw_paragraph)
            for sentence in _split_sentences(paragraph):
                relation_span = _first_term_span(sentence, relation_terms)
                section_relation_span = _first_term_span(
                    section_heading, relation_terms
                )
                if relation_span is None and section_relation_span is None:
                    continue
                subject_span = _casefold_span(sentence, entity_label)
                if subject_span is None and page_title.casefold() != entity_label.casefold():
                    continue
                for target, raw_label in _ANCHOR.findall(raw_paragraph):
                    candidate = _strip_html(raw_label)
                    object_span = _casefold_span(sentence, candidate)
                    if object_span is None or not _is_article_target(target):
                        continue
                    if candidate.casefold() == entity_label.casefold():
                        continue
                    evidence_id = _evidence_id(source_uri, source_version, sentence, candidate)
                    records.append(
                        EvidenceRecord(
                            evidence_id=evidence_id,
                            source_kind="wikipedia",
                            source_uri=source_uri,
                            source_version=str(source_version),
                            retrieved_at=_utc_now(),
                            sentence=sentence,
                            subject_span=subject_span,
                            relation_span=relation_span,
                            object_span=object_span,
                            retrieval_method=method,
                            candidate_surface=candidate,
                            candidate_target=target,
                            metadata={
                                "page_title": page_title,
                                "section_heading": section_heading,
                                "relation_alignment": (
                                    "sentence"
                                    if relation_span is not None
                                    else "section_heading"
                                ),
                            },
                        )
                    )
        return tuple(_deduplicate_records(records))

    def _reverse_page_title_records(
        self,
        page: dict[str, Any],
        *,
        entity_label: str,
        question: str,
        relation: RelationProfile,
    ) -> tuple[EvidenceRecord, ...]:
        """Extract reverse-edge candidates without using the expected answer.

        A search-result page is a candidate subject only when the unchanged source
        sentence explicitly contains both its page title and the known anchor, and
        relation language occurs in the sentence or its section heading.
        """

        page_title = str(page["title"])
        if page_title.casefold() == entity_label.casefold():
            return ()
        source_uri = f"https://en.wikipedia.org/wiki/{quote(page_title.replace(' ', '_'))}"
        source_version = page.get("revision") or _content_hash(
            str(page.get("html") or "")
        )
        relation_terms = _relation_terms(question, relation)
        records = []
        for section_heading, raw_paragraph in _html_sections(
            str(page.get("html") or "")
        ):
            for sentence in _split_sentences(_strip_html(raw_paragraph)):
                candidate_span = _casefold_span(sentence, page_title)
                anchor_span = _casefold_span(sentence, entity_label)
                if candidate_span is None or anchor_span is None:
                    continue
                relation_span = _first_term_span(sentence, relation_terms)
                section_relation_span = _first_term_span(
                    section_heading, relation_terms
                )
                if relation_span is None and section_relation_span is None:
                    continue
                evidence_id = _evidence_id(
                    source_uri, str(source_version), sentence, page_title
                )
                records.append(
                    EvidenceRecord(
                        evidence_id=evidence_id,
                        source_kind="wikipedia",
                        source_uri=source_uri,
                        source_version=str(source_version),
                        retrieved_at=_utc_now(),
                        sentence=sentence,
                        subject_span=candidate_span,
                        relation_span=relation_span,
                        object_span=anchor_span,
                        retrieval_method="mediawiki_reverse_page_title",
                        candidate_surface=page_title,
                        candidate_target=f"/wiki/{quote(page_title.replace(' ', '_'))}",
                        metadata={
                            "page_title": page_title,
                            "anchor_span": list(anchor_span),
                            "section_heading": section_heading,
                            "relation_alignment": (
                                "sentence"
                                if relation_span is not None
                                else "section_heading"
                            ),
                            "search_query": page.get("search_query"),
                            "search_rank": page.get("search_rank"),
                            "search_snippet": page.get("search_snippet"),
                        },
                    )
                )
        return tuple(records)


class _RateLimiter:
    def __init__(self, requests_per_minute: int) -> None:
        self.interval = 60.0 / requests_per_minute
        self._lock = threading.Lock()
        self._last_request = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            remaining = self.interval - (now - self._last_request)
            if remaining > 0:
                time.sleep(remaining)
            self._last_request = time.monotonic()


def _retry_delay(
    response: Any | None,
    attempt: int,
    *,
    max_delay: float = 30.0,
) -> float:
    retry_after = None
    if response is not None:
        headers = getattr(response, "headers", {}) or {}
        raw = headers.get("Retry-After") if hasattr(headers, "get") else None
        try:
            retry_after = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            retry_after = None
    return min(max_delay, max(1.0, retry_after or (2.0**attempt)))


@dataclass
class RecordedEvidenceSource:
    """Read-only evidence adapter backed by a compact source snapshot."""

    snapshot_id: str
    entries: dict[str, dict[str, Any]]
    source_kind: str = "wikipedia"

    @classmethod
    def load(
        cls,
        path: Path,
        *,
        source_kind: str = "wikipedia",
    ) -> "RecordedEvidenceSource":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") not in {
            "medical-evidence-source-v1",
            "qald-evidence-source-v1",
            "qald-evidence-source-v2",
        }:
            raise ValueError("Unsupported recorded evidence snapshot schema")
        entries = {
            str(item["lookup_key"]): item
            for item in payload.get("entries", []) or []
            if item.get("lookup_key") and item.get("source_kind") == source_kind
        }
        return cls(
            snapshot_id=str(payload["snapshot_id"]),
            entries=entries,
            source_kind=source_kind,
        )

    def search(
        self,
        *,
        entity_label: str,
        entity_uri: str,
        question: str,
        relation: RelationProfile,
        direction: str = "forward",
        limit: int = 10,
    ) -> EvidenceSearchResult:
        del entity_label, question
        directional_key = evidence_snapshot_key(
            entity_uri, relation.predicate_uri, direction=direction
        )
        legacy_key = evidence_snapshot_key(entity_uri, relation.predicate_uri)
        key = directional_key if directional_key in self.entries else legacy_key
        entry = self.entries.get(key)
        if entry is None:
            return EvidenceSearchResult(
                records=(),
                status="source_error",
                request_count=0,
                latency_ms=0.0,
                cache_hit=False,
                error="recorded_evidence_key_missing",
            )
        records = tuple(
            EvidenceRecord.from_dict(record)
            for record in entry.get("records", []) or []
        )[:limit]
        return EvidenceSearchResult(
            records=records,
            status=str(entry.get("status") or "ok"),
            request_count=0,
            latency_ms=0.0,
            cache_hit=True,
            error=entry.get("error"),
        )


def evidence_snapshot_key(
    entity_uri: str,
    predicate_uri: str,
    *,
    direction: str | None = None,
) -> str:
    suffix = f"\0{direction}" if direction is not None else ""
    return hashlib.sha256(
        f"{entity_uri}\0{predicate_uri}{suffix}".encode("utf-8")
    ).hexdigest()


def _historical_revision_page(payload: dict[str, Any]) -> dict[str, str]:
    pages = ((payload.get("query") or {}).get("pages") or [])
    if not pages or not isinstance(pages[0], dict):
        raise ValueError("MediaWiki revision response has no page")
    page = pages[0]
    revisions = page.get("revisions") or []
    if not revisions or not revisions[0].get("revid"):
        raise NoHistoricalRevisionError(
            "MediaWiki page has no revision at the requested time"
        )
    return {
        "title": str(page.get("title") or ""),
        "revision": str(revisions[0]["revid"]),
    }


def _historical_revision_batch(
    payload: dict[str, Any], requested_titles: Sequence[str]
) -> tuple[dict[str, tuple[str, str]], tuple[str, ...]]:
    query = payload.get("query") or {}
    aliases = {}
    for record in (*(query.get("normalized") or []), *(query.get("redirects") or [])):
        if record.get("from") and record.get("to"):
            aliases[str(record["from"]).casefold()] = str(record["to"])
    pages = {}
    for page in query.get("pages") or []:
        revisions = page.get("revisions") or []
        if page.get("title") and revisions and revisions[0].get("revid"):
            pages[str(page["title"]).casefold()] = (
                str(page["title"]),
                str(revisions[0]["revid"]),
            )
    resolved = {}
    missing = []
    for requested in requested_titles:
        current = requested
        seen = set()
        while current.casefold() in aliases and current.casefold() not in seen:
            seen.add(current.casefold())
            current = aliases[current.casefold()]
        revision = pages.get(current.casefold())
        if revision is None:
            missing.append(requested)
            continue
        resolved[requested.casefold()] = revision
        resolved[revision[0].casefold()] = revision
    return resolved, tuple(missing)


def _mediawiki_history_offset(value: str) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc).strftime("%Y%m%d%H%M%S")


def _history_html_revision(value: str) -> str:
    match = re.search(r'<li\b[^>]*data-mw-revid="(\d+)"', value, re.IGNORECASE)
    if not match:
        raise NoHistoricalRevisionError(
            "MediaWiki history HTML has no revision before cutoff"
        )
    return match.group(1)


@dataclass
class MedlinePlusEvidenceSource:
    endpoint: str = "https://wsearch.nlm.nih.gov/ws/query"
    tool: str = "query-time-kg-augmentation"
    timeout_sec: int = 20
    extractor: CandidateExtractor | None = None
    requests_per_minute: int = 80
    cache: TtlLruCache[str, str] = field(
        default_factory=lambda: TtlLruCache(maxsize=256, ttl_seconds=86_400)
    )
    http_get: Callable[..., Any] = requests.get
    ranker: EvidenceRanker = field(default_factory=EvidenceRanker)
    _limiter: _RateLimiter | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._limiter = _RateLimiter(self.requests_per_minute)

    def search(
        self,
        *,
        entity_label: str,
        entity_uri: str,
        question: str,
        relation: RelationProfile,
        direction: str = "forward",
        limit: int = 10,
    ) -> EvidenceSearchResult:
        del direction
        started = time.perf_counter()
        cache_key = f"healthTopics::{entity_label.casefold()}"
        xml_text = self.cache.get(cache_key)
        cache_hit = xml_text is not None
        request_count = 0
        if xml_text is None:
            assert self._limiter is not None
            self._limiter.wait()
            try:
                response = self.http_get(
                    self.endpoint,
                    params={
                        "db": "healthTopics",
                        "term": entity_label,
                        "retmax": 10,
                        "tool": self.tool,
                    },
                    headers={"User-Agent": "query-time-kg-augmentation/2.0"},
                    timeout=self.timeout_sec,
                )
                request_count = 1
                response.raise_for_status()
                xml_text = response.text
                self.cache.set(cache_key, xml_text)
            except requests.RequestException as exc:
                return EvidenceSearchResult(
                    records=(),
                    status="source_error",
                    request_count=1,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=f"{type(exc).__name__}: {exc}",
                )

        try:
            documents = _medline_documents(xml_text)
        except ET.ParseError as exc:
            return EvidenceSearchResult(
                records=(),
                status="source_error",
                request_count=request_count,
                latency_ms=(time.perf_counter() - started) * 1000,
                cache_hit=cache_hit,
                error=f"ParseError: {exc}",
            )

        records = []
        relation_terms = _relation_terms(question, relation)
        for document in documents:
            if not _topic_aligned(entity_label, document):
                continue
            source_text = " ".join(
                document.get(key, "")
                for key in ("full-summary", "snippet")
                if document.get(key)
            )
            for xml_field in ("full-summary", "snippet"):
                field_text = document.get(xml_field, "")
                if not field_text:
                    continue
                sections = _html_sections(field_text)
                if not sections:
                    sections = (("", field_text),)
                for section_heading, raw_paragraph in sections:
                    for sentence in _split_sentences(_strip_html(raw_paragraph)):
                        relation_span = _first_term_span(sentence, relation_terms)
                        section_relation_span = _first_term_span(
                            section_heading, relation_terms
                        )
                        if (
                            relation_span is None
                            and section_relation_span is None
                        ) or self.extractor is None:
                            continue
                        for candidate in self.extractor.extract(sentence, relation):
                            object_span = _casefold_span(sentence, candidate)
                            if object_span is None:
                                continue
                            source_uri = document.get("url") or "https://medlineplus.gov/"
                            source_version = _content_hash(source_text)
                            records.append(
                                EvidenceRecord(
                                    evidence_id=_evidence_id(source_uri, source_version, sentence, candidate),
                                    source_kind="medlineplus",
                                    source_uri=source_uri,
                                    source_version=source_version,
                                    retrieved_at=_utc_now(),
                                    sentence=sentence,
                                    subject_span=_casefold_span(sentence, entity_label),
                                    relation_span=relation_span,
                                    object_span=object_span,
                                    retrieval_method="health_topic_ner",
                                    candidate_surface=candidate,
                                    metadata={
                                        "title": document.get("title"),
                                        "mesh": document.get("mesh", ""),
                                        "health_topic_section": section_heading,
                                        "xml_field": xml_field,
                                        "relation_alignment": (
                                            "sentence"
                                            if relation_span is not None
                                            else "section_heading"
                                        ),
                                        "attribution": "MedlinePlus.gov, U.S. National Library of Medicine",
                                    },
                                )
                            )
        ranked = self.ranker.rank(
            _deduplicate_records(records),
            question=question,
            relation=relation,
            entity_label=entity_label,
            limit=limit,
        )
        return EvidenceSearchResult(
            records=ranked,
            status="ok",
            request_count=request_count,
            latency_ms=(time.perf_counter() - started) * 1000,
            cache_hit=cache_hit,
        )


def _medline_documents(xml_text: str) -> tuple[dict[str, str], ...]:
    root = ET.fromstring(xml_text)
    documents = []
    for element in root.findall(".//document"):
        document = {"url": element.attrib.get("url", "")}
        for content in element.findall(".//content"):
            name = content.attrib.get("name", "")
            document[name] = "".join(content.itertext()).strip()
        documents.append(document)
    return tuple(documents)


def _topic_aligned(entity_label: str, document: dict[str, str]) -> bool:
    normalized = set(tokenize(entity_label))
    title_tokens = set(tokenize(" ".join((document.get("title", ""), document.get("alt-title", "")))))
    return bool(normalized) and normalized.issubset(title_tokens)


def _relation_terms(question: str, relation: RelationProfile) -> tuple[str, ...]:
    local = relation.predicate_uri.rsplit("/", 1)[-1]
    relation_tokens = tokenize(" ".join((local, relation.preferred_label(), relation.search_text())))
    question_tokens = tokenize(question)
    preferred = [token for token in relation_tokens if token not in _STOPWORDS and len(token) > 2]
    overlap = [token for token in preferred if token in question_tokens]
    return tuple(dict.fromkeys((*overlap, *preferred)))


def _first_term_span(sentence: str, terms: Sequence[str]) -> tuple[int, int] | None:
    lowered = sentence.casefold()
    for term in terms:
        match = re.search(rf"\b{re.escape(term.casefold())}\w*\b", lowered)
        if match:
            return match.span()
    return None


def _casefold_span(sentence: str, value: str) -> tuple[int, int] | None:
    if not value:
        return None
    start = sentence.casefold().find(value.casefold())
    return None if start < 0 else (start, start + len(value))


def infobox_field_relation_span(
    sentence: str,
    field_label: str,
    relation: RelationProfile,
) -> tuple[int, int] | None:
    """Locate relation language only inside the field label, never its values."""

    field_span = _casefold_span(sentence, field_label)
    local_span = _first_term_span(field_label, _relation_terms("", relation))
    if field_span is None or local_span is None:
        return None
    return (field_span[0] + local_span[0], field_span[0] + local_span[1])


def _split_sentences(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in _SENTENCE_SPLIT.split(value) if part.strip())


def _html_sections(value: str) -> tuple[tuple[str, str], ...]:
    """Return paragraph HTML with the nearest preceding section heading."""

    heading = ""
    sections = []
    for tag, content in _CONTENT_BLOCK.findall(value):
        if tag.casefold().startswith("h"):
            heading = _strip_html(content)
        else:
            sections.append((heading, content))
    if sections:
        return tuple(sections)
    return tuple(("", paragraph) for paragraph in _PARAGRAPH.findall(value))


def _infobox_fields(
    value: str,
) -> tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...]:
    """Extract linked values with their visible field label from page infoboxes."""

    if not value:
        return ()
    try:
        root = lxml_html.fromstring(value)
    except (ParserError, ValueError):
        return ()
    fields = []
    tables = root.xpath(
        "//table[contains(concat(' ', normalize-space(@class), ' '), ' infobox ')]"
    )
    for table in tables[:1]:
        for row in table.xpath(".//tr"):
            nearest = row.xpath(
                "ancestor::table["
                "contains(concat(' ', normalize-space(@class), ' '), ' infobox ')"
                "][1]"
            )
            if not nearest or nearest[0] is not table:
                continue
            headers = row.xpath("./th[1]")
            values = row.xpath("./td[1]")
            if not headers or not values:
                continue
            field_label = " ".join(headers[0].text_content().split())
            field_value = " ".join(values[0].text_content().split())
            if not field_label or not field_value:
                continue
            anchors = []
            for anchor in values[0].xpath(".//a[@href]"):
                target = str(anchor.get("href") or "")
                candidate = " ".join(anchor.text_content().split())
                if candidate and _is_article_target(target):
                    anchors.append((target, candidate))
            if anchors:
                fields.append(
                    (field_label, field_value, tuple(dict.fromkeys(anchors)))
                )
    return tuple(fields)


def _strip_html(value: str) -> str:
    value = re.sub(r"<sup\b.*?</sup>", "", value, flags=re.IGNORECASE | re.DOTALL)
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", value)).split())


def _is_article_target(target: str) -> bool:
    parsed = urlparse(html.unescape(target))
    path = parsed.path if parsed.scheme else target
    if path.startswith("./"):
        path = f"/wiki/{path[2:]}"
    if not path.startswith("/wiki/"):
        return False
    title = path.removeprefix("/wiki/")
    return bool(title) and ":" not in title


def _evidence_id(source_uri: str, version: str, sentence: str, candidate: str) -> str:
    value = "\0".join((source_uri, version, sentence, candidate)).encode("utf-8")
    return f"ev-{hashlib.sha256(value).hexdigest()[:16]}"


def _content_hash(value: str) -> str:
    return f"sha256:{hashlib.sha256(value.encode('utf-8')).hexdigest()}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _deduplicate_records(records: Sequence[EvidenceRecord]) -> list[EvidenceRecord]:
    return list({record.evidence_id: record for record in records}.values())


def _overlap_score(left: set[str], right: set[str]) -> float:
    return len(left & right) / len(left | right) if left and right else 0.0


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sum(value * value for value in left) ** 0.5
    right_norm = sum(value * value for value in right) ** 0.5
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0
