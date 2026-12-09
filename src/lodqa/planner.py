from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
import re
from typing import Protocol, Sequence
from urllib.parse import unquote

from .calibration import ShapeCalibrationSet, prediction_shape
from .models import QueryPlan, RelationCue, RelationProfile, TriplePattern
from .ontology import OntologyIndex
from .relation_cues import (
    ClauseRelationCueExtractor,
    RelationCueExtractor,
    strip_entity_mention,
)


_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_MAX_REPEATED_HEAD_DOCUMENT_FREQUENCY = 5
_RELATION_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "by",
    "for",
    "from",
    "has",
    "in",
    "is",
    "of",
    "on",
    "the",
    "to",
    "was",
    "what",
    "where",
    "which",
    "who",
    "with",
}


class EmbeddingEncoder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        ...


class MiniLMEncoder:
    """Lazy local encoder; model output is used for ranking only."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        revision: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self._model = None

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, revision=self.revision)
        embeddings = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [list(map(float, row)) for row in embeddings]


class PathReranker(Protocol):
    def score(self, question: str, verbalized_paths: Sequence[str]) -> list[float]:
        ...


class ShapeScorer(Protocol):
    profile_id: str

    def probabilities(
        self,
        question: str,
        entity_label: str,
        entity_types: Sequence[str] = (),
    ) -> dict[str, float]:
        ...


class CrossEncoderPathReranker:
    """Lazy local cross-encoder used only to discriminate candidate paths."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
        revision: str | None = None,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self._model = None

    def score(self, question: str, verbalized_paths: Sequence[str]) -> list[float]:
        if not verbalized_paths:
            return []
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                revision=self.revision,
                activation_fn=torch.nn.Identity(),
            )
        logits = self._model.predict(
            [(question, path) for path in verbalized_paths],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [_sigmoid(float(value)) for value in logits]


@dataclass(frozen=True)
class RankedRelation:
    profile: RelationProfile
    lexical_score: float
    embedding_score: float
    fused_score: float


@dataclass(frozen=True)
class PathCandidate:
    profiles: tuple[RelationProfile, ...]
    directions: tuple[str, ...]
    edge_scores: tuple[dict[str, float], ...]
    retrieval_score: float
    direction_score: float
    schema_score: float
    answer_type_score: float
    shape_score: float
    pre_rerank_score: float
    rerank_score: float = 0.0
    edge_alignment_score: float = 0.0
    total_score: float = 0.0

    @property
    def path(self) -> tuple[str, ...]:
        return tuple(profile.predicate_uri for profile in self.profiles)


class BM25Index:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents = [tokenize(document) for document in documents]
        self.lengths = [len(document) for document in self.documents]
        self.average_length = sum(self.lengths) / len(self.lengths) if self.lengths else 0.0
        document_frequency: Counter[str] = Counter()
        for document in self.documents:
            document_frequency.update(set(document))
        total = len(self.documents)
        self.idf = {
            term: math.log(1.0 + (total - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }
        self.postings: dict[str, tuple[tuple[int, int], ...]] = {}
        posting_builder: dict[str, list[tuple[int, int]]] = {}
        for index, document in enumerate(self.documents):
            for term, frequency in Counter(document).items():
                posting_builder.setdefault(term, []).append((index, frequency))
        self.postings = {
            term: tuple(values) for term, values in posting_builder.items()
        }

    def score(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        scores = [0.0] * len(self.documents)
        for term in query_terms:
            for index, frequency in self.postings.get(term, ()):
                length = self.lengths[index]
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / (self.average_length or 1.0)
                )
                scores[index] += (
                    self.idf.get(term, 0.0)
                    * frequency
                    * (self.k1 + 1)
                    / denominator
                )
        return scores


class OntologyRelationPlanner:
    def __init__(
        self,
        ontology: OntologyIndex,
        *,
        encoder: EmbeddingEncoder | None = None,
        mode: str = "rrf",
        threshold: float = 0.0,
        top_k: int = 50,
        rrf_k: int = 60,
        cue_extractor: RelationCueExtractor | None = None,
        relation_reranker: PathReranker | None = None,
        path_reranker: PathReranker | None = None,
        shape_scorer: ShapeScorer | None = None,
        shape_candidate_floor_ratio: float = 0.5,
        path_beam_size: int = 1024,
        path_rerank_weight: float = 0.45,
        edge_alignment_weight: float = 0.0,
        calibration: ShapeCalibrationSet | None = None,
        relation_prototypes: dict[str, tuple[str, ...]] | None = None,
    ) -> None:
        if mode not in {"lexical", "embedding", "rrf"}:
            raise ValueError(f"Unknown planner mode: {mode}")
        self.ontology = ontology
        self.profiles = ontology.profiles
        self.encoder = encoder
        self.mode = mode
        self.threshold = threshold
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.cue_extractor = cue_extractor or ClauseRelationCueExtractor()
        self.relation_reranker = relation_reranker
        self.path_reranker = path_reranker
        self.shape_scorer = shape_scorer
        if not 0.0 <= shape_candidate_floor_ratio <= 1.0:
            raise ValueError("shape_candidate_floor_ratio must be between 0 and 1")
        self.shape_candidate_floor_ratio = shape_candidate_floor_ratio
        self.path_beam_size = path_beam_size
        if not 0.0 <= path_rerank_weight <= 1.0:
            raise ValueError("path_rerank_weight must be between 0 and 1")
        self.path_rerank_weight = path_rerank_weight
        if not 0.0 <= edge_alignment_weight <= 1.0:
            raise ValueError("edge_alignment_weight must be between 0 and 1")
        self.edge_alignment_weight = edge_alignment_weight
        self.calibration = calibration
        self.relation_prototypes = relation_prototypes or {}
        self._documents = [profile_text(profile) for profile in self.profiles]
        self._bm25 = BM25Index(self._documents)
        self._prototype_texts: list[str] = []
        self._prototype_profile_indexes: list[int] = []
        profile_indexes = {
            profile.predicate_uri: index for index, profile in enumerate(self.profiles)
        }
        for predicate_uri, texts in sorted(self.relation_prototypes.items()):
            profile_index = profile_indexes.get(predicate_uri)
            if profile_index is None:
                continue
            for text in texts:
                if text.strip():
                    self._prototype_texts.append(text)
                    self._prototype_profile_indexes.append(profile_index)
        self._prototype_bm25 = (
            BM25Index(self._prototype_texts) if self._prototype_texts else None
        )
        self._head_token_document_frequency = Counter(
            token
            for profile in self.profiles
            for token in _profile_head_tokens(profile)
        )
        self._document_embeddings: list[list[float]] | None = None
        self._prototype_embeddings: list[list[float]] | None = None
        self._document_embedding_matrix = None
        self._document_embedding_norms = None

    def rank(
        self,
        question: str,
        *,
        query_embedding: Sequence[float] | None = None,
    ) -> tuple[RankedRelation, ...]:
        profile_lexical = self._bm25.score(question)
        lexical = profile_lexical
        prototype_lexical: list[float] = []
        if self._prototype_bm25 is not None:
            prototype_lexical = self._prototype_bm25.score(question)
            lexical = _combine_profile_and_prototype_scores(
                lexical,
                prototype_lexical,
                self._prototype_profile_indexes,
            )
        profile_embedding = [0.0] * len(self.profiles)
        prototype_embedding: list[float] = []
        embedding = profile_embedding
        if self.mode in {"embedding", "rrf"}:
            if self.encoder is None:
                raise RuntimeError("Embedding mode requires an encoder")
            if self._document_embeddings is None:
                self._document_embeddings = self.encoder.encode(self._documents)
            if self._prototype_texts and self._prototype_embeddings is None:
                self._prototype_embeddings = self.encoder.encode(self._prototype_texts)
            query_vector = (
                list(query_embedding)
                if query_embedding is not None
                else self.encoder.encode([question])[0]
            )
            profile_embedding = self._embedding_scores(query_vector)
            embedding = profile_embedding
            if self._prototype_embeddings:
                prototype_embedding = [
                    _cosine(query_vector, vector)
                    for vector in self._prototype_embeddings
                ]
                embedding = _combine_profile_and_prototype_scores(
                    embedding,
                    prototype_embedding,
                    self._prototype_profile_indexes,
                )

        lexical_ranks = _rank_positions(lexical)
        embedding_ranks = _rank_positions(embedding)
        ranked: list[RankedRelation] = []
        for index, profile in enumerate(self.profiles):
            if self.mode == "lexical":
                fused = lexical[index]
            elif self.mode == "embedding":
                fused = embedding[index]
            else:
                fused = 1 / (self.rrf_k + lexical_ranks[index]) + 1 / (
                    self.rrf_k + embedding_ranks[index]
                )
            ranked.append(
                RankedRelation(
                    profile=profile,
                    lexical_score=lexical[index],
                    embedding_score=embedding[index],
                    fused_score=fused,
                )
            )
        ranked.sort(key=lambda item: (-item.fused_score, item.profile.predicate_uri))
        if not prototype_lexical:
            selected = tuple(ranked[: self.top_k])
            return self._rerank_relations(question, selected)

        # Each retriever contributes its own bounded top-k before fusion. This
        # prevents a strong training-derived prototype score from displacing an
        # ontology-only candidate (and vice versa) before the path reranker can
        # compare them. ``top_k`` therefore remains a per-branch bound.
        selected_uris = {
            self.profiles[index].predicate_uri
            for index in _top_score_indexes(profile_lexical, self.top_k)
        }
        selected_uris.update(
            self.profiles[self._prototype_profile_indexes[index]].predicate_uri
            for index in _top_score_indexes(prototype_lexical, self.top_k)
        )
        if self.mode in {"embedding", "rrf"}:
            selected_uris.update(
                self.profiles[index].predicate_uri
                for index in _top_score_indexes(profile_embedding, self.top_k)
            )
            selected_uris.update(
                self.profiles[self._prototype_profile_indexes[index]].predicate_uri
                for index in _top_score_indexes(prototype_embedding, self.top_k)
            )
        selected = tuple(
            item for item in ranked if item.profile.predicate_uri in selected_uris
        )
        return self._rerank_relations(question, selected)

    def _rerank_relations(
        self,
        question: str,
        relations: tuple[RankedRelation, ...],
    ) -> tuple[RankedRelation, ...]:
        if not self.relation_reranker or not relations:
            return relations
        scores = self.relation_reranker.score(
            question,
            [profile_text(relation.profile) for relation in relations],
        )
        if len(scores) != len(relations):
            raise ValueError("Relation reranker returned an unexpected number of scores")
        maximum = max((relation.fused_score for relation in relations), default=1.0)
        reranked = [
            RankedRelation(
                profile=relation.profile,
                lexical_score=relation.lexical_score,
                embedding_score=relation.embedding_score,
                fused_score=(relation.fused_score / (maximum or 1.0)) * 0.35
                + float(score) * 0.65,
            )
            for relation, score in zip(relations, scores, strict=True)
        ]
        reranked.sort(
            key=lambda item: (-item.fused_score, item.profile.predicate_uri)
        )
        return tuple(reranked)

    def plan(
        self,
        question: str,
        entity_uri: str,
        *,
        entity_types: tuple[str, ...] = (),
        allow_two_hop: bool = True,
        query_embedding: Sequence[float] | None = None,
    ) -> QueryPlan:
        unsupported_reason = _question_unsupported_reason(question)
        if unsupported_reason:
            return QueryPlan(
                answer_variable="answer",
                patterns=(),
                directions=(),
                candidate_path=(),
                supported=False,
                unsupported_reason=unsupported_reason,
                source="ontology_planner",
            )
        relation_query = _relation_query(question, entity_uri)
        entity_label = unquote(entity_uri.rsplit("/", 1)[-1]).replace("_", " ")
        cues = self.cue_extractor.extract(question, entity_label=entity_label)
        ranked = self.rank_cues(
            relation_query,
            cues,
            query_embedding=query_embedding,
        )
        cue_rankings = tuple(self.rank(cue.text) for cue in cues)
        shape_scores = (
            self.shape_scorer.probabilities(question, entity_label, entity_types)
            if self.shape_scorer
            else {}
        )
        candidates = self._shape_candidates(
            ranked,
            cue_rankings,
            entity_types,
            allow_two_hop,
            question,
            cues,
            shape_scores,
        )
        alternatives = tuple(
            (_candidate_key(candidate), candidate.total_score)
            for candidate in candidates[:10]
        )
        features = confidence_features(candidates)
        shape = (
            prediction_shape(len(candidates[0].path), candidates[0].directions)
            if candidates
            else "unsupported"
        )
        if self.calibration:
            confidence = self.calibration.probability(shape, features)
            required_threshold = max(self.threshold, self.calibration.threshold(shape))
            calibration_profile_id = self.calibration.profile_id
        else:
            confidence = _candidate_confidence(candidates)
            required_threshold = self.threshold
            calibration_profile_id = ""
        if not candidates or confidence < required_threshold:
            return QueryPlan(
                answer_variable="answer",
                patterns=(),
                directions=(),
                candidate_path=(),
                mapping_score=confidence,
                retrieval_score=candidates[0].retrieval_score if candidates else 0.0,
                alternatives=alternatives,
                supported=False,
                unsupported_reason="mapping_below_threshold",
                source="ontology_planner",
                relation_cues=cues,
                path_confidence=confidence,
                calibration_profile_id=calibration_profile_id,
                confidence_features=features,
            )

        winner = candidates[0]
        path = winner.path
        directions = winner.directions
        if len(path) == 1:
            if directions[0] == "forward":
                patterns = (TriplePattern(entity_uri, path[0], "?answer"),)
            else:
                patterns = (TriplePattern("?answer", path[0], entity_uri),)
        else:
            first = (
                TriplePattern(entity_uri, path[0], "?mid")
                if directions[0] == "forward"
                else TriplePattern("?mid", path[0], entity_uri)
            )
            second = (
                TriplePattern("?mid", path[1], "?answer")
                if directions[1] == "forward"
                else TriplePattern("?answer", path[1], "?mid")
            )
            patterns = (first, second)
        return QueryPlan(
            answer_variable="answer",
            patterns=patterns,
            directions=directions,  # type: ignore[arg-type]
            candidate_path=path,
            mapping_score=confidence,
            retrieval_score=winner.retrieval_score,
            alternatives=alternatives,
            supported=True,
            source="ontology_planner",
            relation_cues=cues,
            edge_scores=winner.edge_scores,
            rerank_score=winner.rerank_score,
            direction_score=winner.direction_score,
            path_confidence=confidence,
            calibration_profile_id=calibration_profile_id,
            confidence_features=features,
        )

    def rank_cues(
        self,
        relation_query: str,
        cues: tuple[RelationCue, ...],
        *,
        query_embedding: Sequence[float] | None = None,
    ) -> tuple[RankedRelation, ...]:
        """Fuse full-question and clause-level relation retrieval.

        The full relation query remains a retrieval view so that a noisy clause
        boundary cannot remove useful context. Distinct clause spans contribute
        independent reciprocal ranks, which makes two-relation questions less
        likely to be dominated by only one predicate.
        """

        views: list[tuple[str, float, Sequence[float] | None]] = [
            (relation_query, 1.0, query_embedding)
        ]
        seen = {relation_query.casefold().strip()}
        for cue in cues:
            normalized = cue.text.casefold().strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            views.append((cue.text, 1.0, None))

        rankings = [
            (self.rank(text, query_embedding=embedding), weight)
            for text, weight, embedding in views
        ]
        combined: dict[str, dict[str, object]] = {}
        for ranking, weight in rankings:
            for position, item in enumerate(ranking, start=1):
                uri = item.profile.predicate_uri
                record = combined.setdefault(
                    uri,
                    {
                        "profile": item.profile,
                        "lexical": item.lexical_score,
                        "embedding": item.embedding_score,
                        "score": 0.0,
                    },
                )
                record["lexical"] = max(float(record["lexical"]), item.lexical_score)
                record["embedding"] = max(
                    float(record["embedding"]), item.embedding_score
                )
                record["score"] = float(record["score"]) + weight / (
                    self.rrf_k + position
                )

        fused = [
            RankedRelation(
                profile=record["profile"],  # type: ignore[arg-type]
                lexical_score=float(record["lexical"]),
                embedding_score=float(record["embedding"]),
                fused_score=float(record["score"]),
            )
            for record in combined.values()
        ]
        fused.sort(key=lambda item: (-item.fused_score, item.profile.predicate_uri))
        branch_union_limit = max(
            (len(ranking) for ranking, _ in rankings),
            default=self.top_k,
        )
        return tuple(fused[:branch_union_limit])

    def _shape_candidates(
        self,
        ranked: tuple[RankedRelation, ...],
        cue_rankings: tuple[tuple[RankedRelation, ...], ...],
        entity_types: tuple[str, ...],
        allow_two_hop: bool,
        question: str,
        cues: tuple[RelationCue, ...],
        shape_scores: dict[str, float] | None = None,
    ) -> list[PathCandidate]:
        shape_scores = shape_scores or {}
        shaped: dict[tuple[tuple[str, ...], tuple[str, ...]], PathCandidate] = {}
        two_hop_view_keys: list[
            set[tuple[tuple[str, ...], tuple[str, ...]]]
        ] = []
        maximum = max((candidate.fused_score for candidate in ranked), default=1.0)
        for candidate in ranked:
            profile = candidate.profile
            for direction in self._directions(profile, entity_types):
                retrieval = candidate.fused_score / (maximum or 1.0)
                direction_score = self._anchor_direction_score(
                    profile, direction, entity_types, question, cues
                )
                answer_type_score = _answer_type_score(
                    question, _edge_output_type(profile, direction)
                )
                shape_name = prediction_shape(1, (direction,))
                shape_prior = shape_scores.get(
                    shape_name,
                    1.0 if len(cues) <= 1 else 0.35,
                )
                pre_score = _pre_rerank_score(
                    retrieval,
                    direction_score,
                    1.0,
                    answer_type_score,
                    shape_prior,
                    learned_shape=bool(shape_scores),
                )
                item = PathCandidate(
                    profiles=(profile,),
                    directions=(direction,),
                    edge_scores=(_relation_score_payload(candidate, retrieval),),
                    retrieval_score=retrieval,
                    direction_score=direction_score,
                    schema_score=1.0,
                    answer_type_score=answer_type_score,
                    shape_score=shape_prior,
                    pre_rerank_score=pre_score,
                    total_score=pre_score,
                )
                shaped[(item.path, item.directions)] = item

        if allow_two_hop:
            for first_ranking, second_ranking, view_weight in self._edge_retrieval_views(
                ranked, cue_rankings
            ):
                view_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
                first_max = max(
                    (candidate.fused_score for candidate in first_ranking), default=1.0
                )
                second_max = max(
                    (candidate.fused_score for candidate in second_ranking), default=1.0
                )
                for first in first_ranking:
                    first_score = first.fused_score / (first_max or 1.0)
                    for first_direction in self._directions(first.profile, entity_types):
                        anchor_direction = self._anchor_direction_score(
                            first.profile, first_direction, entity_types, question, cues
                        )
                        for second in second_ranking:
                            second_score = second.fused_score / (second_max or 1.0)
                            for second_direction in ("forward", "reverse"):
                                schema_score = self._schema_connection_score(
                                    first.profile,
                                    first_direction,
                                    second.profile,
                                    second_direction,
                                )
                                if schema_score is None:
                                    continue
                                retrieval = (
                                    (first_score + second_score) / 2
                                ) * view_weight
                                answer_type_score = _answer_type_score(
                                    question,
                                    _edge_output_type(second.profile, second_direction),
                                )
                                shape_prior = shape_scores.get(
                                    "2hop",
                                    1.0 if len(cues) >= 2 else 0.10,
                                )
                                pre_score = _pre_rerank_score(
                                    retrieval,
                                    anchor_direction,
                                    schema_score,
                                    answer_type_score,
                                    shape_prior,
                                    learned_shape=bool(shape_scores),
                                )
                                item = PathCandidate(
                                    profiles=(first.profile, second.profile),
                                    directions=(first_direction, second_direction),
                                    edge_scores=(
                                        _relation_score_payload(first, first_score),
                                        _relation_score_payload(second, second_score),
                                    ),
                                    retrieval_score=retrieval,
                                    direction_score=anchor_direction,
                                    schema_score=schema_score,
                                    answer_type_score=answer_type_score,
                                    shape_score=shape_prior,
                                    pre_rerank_score=pre_score,
                                    total_score=pre_score,
                                )
                                key = (item.path, item.directions)
                                view_keys.add(key)
                                previous = shaped.get(key)
                                if (
                                    previous is None
                                    or item.pre_rerank_score > previous.pre_rerank_score
                                ):
                                    shaped[key] = item
                two_hop_view_keys.append(view_keys)

        eligible = list(shaped.values())
        if shape_scores:
            coarse_probabilities = {
                name: shape_scores.get(name, 0.0)
                for name in ("forward_1hop", "reverse_1hop", "2hop")
            }
            maximum_shape_probability = max(coarse_probabilities.values())
            probability_floor = (
                maximum_shape_probability * self.shape_candidate_floor_ratio
            )
            eligible = [
                candidate
                for candidate in eligible
                if coarse_probabilities[
                    prediction_shape(len(candidate.path), candidate.directions)
                ]
                >= probability_floor
            ]
        globally_ranked = sorted(
            eligible,
            key=lambda item: (
                -item.pre_rerank_score,
                len(item.path),
                item.path,
                item.directions,
            ),
        )
        candidates = _stratified_path_beam(
            globally_ranked,
            two_hop_view_keys,
            self.path_beam_size,
        )
        if self.path_reranker and candidates:
            rerank_scores = self.path_reranker.score(
                question,
                [verbalize_path(candidate) for candidate in candidates],
            )
            if len(rerank_scores) != len(candidates):
                raise ValueError("Path reranker returned an unexpected number of scores")
            edge_alignment_scores = self._edge_alignment_scores(
                question,
                candidates,
                cues,
                rerank_scores,
            )
            candidates = [
                PathCandidate(
                    profiles=candidate.profiles,
                    directions=candidate.directions,
                    edge_scores=tuple(
                        {
                            **edge_score,
                            "edge_alignment": edge_alignment_score,
                        }
                        for edge_score in candidate.edge_scores
                    ),
                    retrieval_score=candidate.retrieval_score,
                    direction_score=candidate.direction_score,
                    schema_score=candidate.schema_score,
                    answer_type_score=candidate.answer_type_score,
                    shape_score=candidate.shape_score,
                    pre_rerank_score=candidate.pre_rerank_score,
                    rerank_score=(
                        score * (1.0 - self.edge_alignment_weight)
                        + edge_alignment_score * self.edge_alignment_weight
                    ),
                    edge_alignment_score=edge_alignment_score,
                    total_score=(
                        candidate.pre_rerank_score * (1.0 - self.path_rerank_weight)
                        + (
                            score * (1.0 - self.edge_alignment_weight)
                            + edge_alignment_score * self.edge_alignment_weight
                        )
                        * self.path_rerank_weight
                    ),
                )
                for candidate, score, edge_alignment_score in zip(
                    candidates,
                    rerank_scores,
                    edge_alignment_scores,
                    strict=True,
                )
            ]
        candidates.sort(
            key=lambda item: (
                -item.total_score,
                len(item.path),
                item.path,
                item.directions,
            )
        )
        return candidates

    def _edge_alignment_scores(
        self,
        question: str,
        candidates: Sequence[PathCandidate],
        cues: tuple[RelationCue, ...],
        fallback_scores: Sequence[float],
    ) -> list[float]:
        """Score both generic clause-to-edge assignments for two-hop paths.

        Clause extraction is intentionally relation-independent, so surface
        order does not reliably equal anchor-to-answer edge order. Both orders
        are serialized and the reranker selects the stronger alignment. One-hop
        candidates retain their whole-path score and are therefore unaffected.
        """

        if self.edge_alignment_weight <= 0.0 or len(cues) < 2:
            return list(fallback_scores)
        flattened: list[str] = []
        candidate_ranges: list[tuple[int, int] | None] = []
        cue_texts = (cues[0].text, cues[1].text)
        for candidate in candidates:
            if len(candidate.path) != 2:
                candidate_ranges.append(None)
                continue
            start = len(flattened)
            flattened.append(verbalize_path_with_cues(candidate, cue_texts))
            flattened.append(
                verbalize_path_with_cues(candidate, tuple(reversed(cue_texts)))
            )
            candidate_ranges.append((start, len(flattened)))
        if not flattened:
            return list(fallback_scores)
        scores = self.path_reranker.score(question, flattened)
        if len(scores) != len(flattened):
            raise ValueError(
                "Path reranker returned an unexpected number of edge-alignment scores"
            )
        aligned = []
        for bounds, fallback in zip(
            candidate_ranges, fallback_scores, strict=True
        ):
            if bounds is None:
                aligned.append(float(fallback))
                continue
            start, end = bounds
            aligned.append(max(scores[start:end]))
        return aligned

    def _edge_retrieval_views(
        self,
        ranked: tuple[RankedRelation, ...],
        cue_rankings: tuple[tuple[RankedRelation, ...], ...],
    ) -> tuple[
        tuple[
            tuple[RankedRelation, ...],
            tuple[RankedRelation, ...],
            float,
        ],
        ...,
    ]:
        if len(cue_rankings) >= 2:
            first, second = cue_rankings[:2]
            # Clause boundaries are deliberately relation-independent and can
            # therefore omit a short verbal cue or reverse its semantic edge
            # order. Keep both clause orders, but also retain the fused
            # full-question view as a bounded fallback. The path reranker, not
            # this retrieval fallback, decides the final edge ordering.
            return (
                (first, second, 1.0),
                (second, first, 1.0),
                (ranked, ranked, 0.72),
            )
        return ((ranked, ranked, 1.0),)

    def _anchor_direction_score(
        self,
        profile: RelationProfile,
        direction: str,
        entity_types: tuple[str, ...],
        question: str,
        cues: tuple[RelationCue, ...],
    ) -> float:
        target = profile.domain_uri if direction == "forward" else profile.range_uri
        if not entity_types or not target:
            score = 0.5
        elif self.ontology.is_type_compatible(entity_types, target):
            score = 1.0
        else:
            score = 0.0
        if re.search(r"\bby\b", question, flags=re.IGNORECASE):
            score += 0.1 if direction == "reverse" else 0.0
        if entity_types:
            forward = self.ontology.is_type_compatible(
                entity_types, profile.domain_uri
            )
            reverse = self.ontology.is_type_compatible(
                entity_types, profile.range_uri
            )
            if forward and reverse and cues:
                # The linked mention normally follows a relation cue when it is
                # the grammatical object of an otherwise symmetric predicate.
                cue_end = max(cue.end for cue in cues)
                # Exact entity offsets are unavailable here; use the text after
                # the last cue as a conservative role signal.
                trailing_text = question[cue_end:].strip(" ?.!,:;")
                if trailing_text:
                    score += 0.12 if direction == "reverse" else 0.0
        return min(score, 1.0)

    def _schema_connection_score(
        self,
        first: RelationProfile,
        first_direction: str,
        second: RelationProfile,
        second_direction: str,
    ) -> float | None:
        output_type = _edge_output_type(first, first_direction)
        input_type = _edge_input_type(second, second_direction)
        if not output_type or not input_type:
            return 0.45
        if self.ontology.is_subclass(
            output_type, input_type
        ) or self.ontology.is_subclass(input_type, output_type):
            return 1.0
        return None

    def prepare_embeddings(self, relation_queries: Sequence[str]) -> list[list[float]]:
        if self.mode not in {"embedding", "rrf"}:
            return [[] for _ in relation_queries]
        if self.encoder is None:
            raise RuntimeError("Embedding mode requires an encoder")
        if self._document_embeddings is None:
            self._document_embeddings = self.encoder.encode(self._documents)
        return self.encoder.encode(relation_queries)

    def _embedding_scores(self, query_vector: Sequence[float]) -> list[float]:
        if self._document_embeddings is None:
            return []
        try:
            import numpy as np

            if self._document_embedding_matrix is None:
                self._document_embedding_matrix = np.asarray(
                    self._document_embeddings, dtype=np.float32
                )
                self._document_embedding_norms = np.linalg.norm(
                    self._document_embedding_matrix, axis=1
                )
            query = np.asarray(query_vector, dtype=np.float32)
            query_norm = float(np.linalg.norm(query)) or 1.0
            denominators = self._document_embedding_norms * query_norm
            safe_denominators = np.where(denominators == 0, 1.0, denominators)
            return (
                (self._document_embedding_matrix @ query) / safe_denominators
            ).astype(float).tolist()
        except ImportError:
            return [
                _cosine(query_vector, vector)
                for vector in self._document_embeddings
            ]

    def _directions(
        self,
        profile: RelationProfile,
        entity_types: tuple[str, ...],
    ) -> tuple[str, ...]:
        del profile, entity_types
        # DBpedia domain/range declarations and instance types are incomplete,
        # and LC-QuAD contains valid source edges that do not satisfy those
        # declarations. Absence of a subclass path therefore cannot establish
        # an OWL-level contradiction. Keep both directions and let
        # ``_anchor_direction_score`` use compatible types as positive evidence
        # rather than turning a non-match into a hard filter.
        return ("forward", "reverse")


def _stratified_path_beam(
    globally_ranked: Sequence[PathCandidate],
    two_hop_view_keys: Sequence[
        set[tuple[tuple[str, ...], tuple[str, ...]]]
    ],
    beam_size: int,
) -> list[PathCandidate]:
    """Keep evidence from each generic retrieval view before global pruning.

    Clause extraction is deliberately predicate-independent, so either clause
    order can be noisy. A single global pre-rerank sort can consequently erase
    every path contributed by one view before the cross-encoder sees it. Each
    two-hop view receives an equal bounded reserve; remaining slots follow the
    global score. This changes candidate coverage, not the final path decision.
    """

    if beam_size <= 0 or not globally_ranked:
        return []
    if len(two_hop_view_keys) <= 1:
        return list(globally_ranked[:beam_size])

    by_key = {
        (candidate.path, candidate.directions): candidate
        for candidate in globally_ranked
    }
    reserve = max(1, beam_size // (len(two_hop_view_keys) + 1))
    selected: list[PathCandidate] = []
    selected_keys: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()

    for view_keys in two_hop_view_keys:
        view_candidates = (
            candidate
            for candidate in globally_ranked
            if (candidate.path, candidate.directions) in view_keys
        )
        added = 0
        for candidate in view_candidates:
            key = (candidate.path, candidate.directions)
            if key in selected_keys:
                continue
            selected.append(by_key[key])
            selected_keys.add(key)
            added += 1
            if added >= reserve or len(selected) >= beam_size:
                break

    if len(selected) < beam_size:
        for candidate in globally_ranked:
            key = (candidate.path, candidate.directions)
            if key in selected_keys:
                continue
            selected.append(candidate)
            selected_keys.add(key)
            if len(selected) >= beam_size:
                break
    return selected


def profile_text(profile: RelationProfile) -> str:
    local_name = profile.predicate_uri.rsplit("/", 1)[-1]
    local_name = _CAMEL_BOUNDARY.sub(" ", local_name).replace("_", " ")
    domain = profile.domain_uri.rsplit("/", 1)[-1] if profile.domain_uri else ""
    range_name = profile.range_uri.rsplit("/", 1)[-1] if profile.range_uri else ""
    label_text = " ".join(text for _, text in profile.labels)
    primary = " ".join(value for value in (local_name, label_text) if value)
    return " ".join(
        value
        for value in (
            primary,
            primary,
            primary,
            primary,
            profile.search_text(),
            domain,
            range_name,
        )
        if value
    )


def tokenize(value: str) -> list[str]:
    expanded = _CAMEL_BOUNDARY.sub(" ", value)
    return _TOKEN_PATTERN.findall(expanded.casefold())


def _combine_profile_and_prototype_scores(
    profile_scores: Sequence[float],
    prototype_scores: Sequence[float],
    prototype_profile_indexes: Sequence[int],
) -> list[float]:
    """Fuse automatic training cues without turning them into relation rules."""

    profile_normalized = _normalize_scores(profile_scores)
    prototype_by_profile = [0.0] * len(profile_scores)
    prototype_normalized = _normalize_scores(prototype_scores)
    for score, profile_index in zip(
        prototype_normalized, prototype_profile_indexes, strict=True
    ):
        prototype_by_profile[profile_index] = max(
            prototype_by_profile[profile_index], score
        )
    return [
        max(profile_score, prototype_score)
        for profile_score, prototype_score in zip(
            profile_normalized, prototype_by_profile, strict=True
        )
    ]


def _normalize_scores(scores: Sequence[float]) -> list[float]:
    if not scores:
        return []
    minimum = min(scores)
    maximum = max(scores)
    if maximum <= minimum:
        return [1.0 if score > 0 else 0.0 for score in scores]
    return [(score - minimum) / (maximum - minimum) for score in scores]


def _top_score_indexes(scores: Sequence[float], limit: int) -> tuple[int, ...]:
    return tuple(
        sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:limit]
    )


def _profile_cue_tokens(profile: RelationProfile) -> set[str]:
    local_name = profile.predicate_uri.rsplit("/", 1)[-1]
    labels = " ".join(text for _, text in profile.labels)
    return set(tokenize(f"{local_name} {labels}")) - _RELATION_STOPWORDS


def _has_repeated_relation_cue(
    relation_tokens: Sequence[str],
    profile: RelationProfile,
    *,
    head_document_frequency: Counter[str] | None = None,
) -> bool:
    """Require lexical evidence before proposing the same edge twice.

    This covers paths such as ``successor/successor`` without making arbitrary
    duplicate-edge paths available for every highly ranked predicate. A repeated
    single-word head must also be specific within the ontology; a repeated full
    multi-word label is accepted directly.
    """

    counts = Counter(relation_tokens)
    unique_head_repeats = any(
        counts[token] >= 2
        and (
            head_document_frequency is None
            or head_document_frequency.get(token, 0)
            <= _MAX_REPEATED_HEAD_DOCUMENT_FREQUENCY
        )
        for token in _profile_head_tokens(profile)
    )
    repeated_phrase = any(
        len(phrase) >= 2 and _count_phrase(relation_tokens, phrase) >= 2
        for phrase in _profile_phrases(profile)
    )
    return unique_head_repeats or repeated_phrase


def _profile_head_tokens(profile: RelationProfile) -> set[str]:
    heads = set()
    for phrase in _profile_phrases(profile):
        heads.add(phrase[-1])
    return heads - _RELATION_STOPWORDS


def _profile_phrases(profile: RelationProfile) -> set[tuple[str, ...]]:
    values = [profile.predicate_uri.rsplit("/", 1)[-1]]
    values.extend(text for _, text in profile.labels)
    return {tuple(tokens) for value in values if (tokens := tokenize(value))}


def _count_phrase(tokens: Sequence[str], phrase: Sequence[str]) -> int:
    width = len(phrase)
    return sum(
        tuple(tokens[index : index + width]) == tuple(phrase)
        for index in range(len(tokens) - width + 1)
    )


def _candidate_confidence(candidates: Sequence[PathCandidate]) -> float:
    if not candidates:
        return 0.0
    winner = candidates[0]
    for candidate in candidates[1:]:
        if candidate.path != winner.path or candidate.directions != winner.directions:
            top_score = winner.total_score
            score = candidate.total_score
            denominator = max(abs(top_score), 1e-12)
            return max(0.0, (top_score - score) / denominator)
    return 1.0


def confidence_features(candidates: Sequence[PathCandidate]) -> dict[str, float]:
    if not candidates:
        return {
            "top_score": 0.0,
            "margin": 0.0,
            "retrieval_score": 0.0,
            "rerank_score": 0.0,
            "direction_score": 0.0,
            "schema_score": 0.0,
            "answer_type_score": 0.0,
            "shape_score": 0.0,
            "log_candidate_count": 0.0,
        }
    winner = candidates[0]
    runner_up = next(
        (
            candidate
            for candidate in candidates[1:]
            if candidate.path != winner.path
            or candidate.directions != winner.directions
        ),
        None,
    )
    margin = winner.total_score - (runner_up.total_score if runner_up else 0.0)
    return {
        "top_score": winner.total_score,
        "margin": margin,
        "retrieval_score": winner.retrieval_score,
        "rerank_score": winner.rerank_score,
        "direction_score": winner.direction_score,
        "schema_score": winner.schema_score,
        "answer_type_score": winner.answer_type_score,
        "shape_score": winner.shape_score,
        "log_candidate_count": math.log1p(len(candidates)),
    }


def verbalize_path(candidate: PathCandidate) -> str:
    return verbalize_path_with_cues(candidate, ())


def verbalize_path_with_cues(
    candidate: PathCandidate,
    edge_cues: Sequence[str],
) -> str:
    edges = []
    for index, (profile, direction) in enumerate(
        zip(candidate.profiles, candidate.directions, strict=True),
        start=1,
    ):
        domain = _local_name(profile.domain_uri) or "unknown input type"
        range_name = _local_name(profile.range_uri) or "unknown output type"
        comment = next(
            (text for language, text in profile.comments if language == "en"), ""
        )
        edges.append(
            " ".join(
                part
                for part in (
                    f"edge {index}",
                    (
                        f"cue {edge_cues[index - 1]}"
                        if index <= len(edge_cues) and edge_cues[index - 1]
                        else ""
                    ),
                    f"{direction} {profile.preferred_label()}",
                    f"domain {domain}",
                    f"range {range_name}",
                    comment,
                )
                if part
            )
        )
    middle = _edge_output_type(candidate.profiles[0], candidate.directions[0])
    middle_text = f"middle type {_local_name(middle)}" if len(edges) == 2 else ""
    return " ; ".join(part for part in (*edges, middle_text) if part)


def _candidate_key(candidate: PathCandidate) -> str:
    return "|".join(
        f"{direction}:{predicate}"
        for predicate, direction in zip(
            candidate.path, candidate.directions, strict=True
        )
    )


def _relation_score_payload(
    relation: RankedRelation,
    normalized_retrieval: float,
) -> dict[str, float]:
    return {
        "lexical": relation.lexical_score,
        "embedding": relation.embedding_score,
        "fused": relation.fused_score,
        "normalized_retrieval": normalized_retrieval,
    }


def _edge_input_type(profile: RelationProfile, direction: str) -> str | None:
    return profile.domain_uri if direction == "forward" else profile.range_uri


def _edge_output_type(profile: RelationProfile, direction: str) -> str | None:
    return profile.range_uri if direction == "forward" else profile.domain_uri


def _answer_type_score(question: str, answer_type: str | None) -> float:
    if not answer_type:
        return 0.5
    local = _local_name(answer_type).casefold()
    lowered = question.casefold().strip()
    expected: tuple[str, ...] = ()
    if lowered.startswith(("who ", "whom ", "whose ")):
        expected = ("person", "agent", "organisation", "organization")
    elif lowered.startswith("where "):
        expected = ("place", "location", "settlement", "country", "city")
    elif lowered.startswith("when "):
        expected = ("date", "year", "time")
    if not expected:
        return 0.5
    return 1.0 if any(value in local for value in expected) else 0.0


def _pre_rerank_score(
    retrieval: float,
    direction: float,
    schema: float,
    answer_type: float,
    shape: float,
    *,
    learned_shape: bool,
) -> float:
    if learned_shape:
        return (
            retrieval * 0.40
            + direction * 0.15
            + schema * 0.10
            + answer_type * 0.05
            + shape * 0.30
        )
    return (
        retrieval * 0.55
        + direction * 0.20
        + answer_type * 0.10
        + shape * 0.15
    )


def _local_name(uri: str | None) -> str:
    if not uri:
        return ""
    return _CAMEL_BOUNDARY.sub(" ", uri.rsplit("/", 1)[-1]).replace("_", " ")


def _sigmoid(value: float) -> float:
    if value >= 0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def _rank_positions(scores: Sequence[float]) -> list[int]:
    try:
        import numpy as np

        order = np.argsort(-np.asarray(scores), kind="stable").tolist()
    except ImportError:
        order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    ranks = [0] * len(scores)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return ranks


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match")
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


def _question_unsupported_reason(question: str) -> str | None:
    lowered = question.casefold()
    if re.search(r"\bhow many\b|\bnumber of\b|\bcount of\b", lowered):
        return "aggregation_cue"
    return None


def _relation_query(question: str, entity_uri: str) -> str:
    entity_label = unquote(entity_uri.rsplit("/", 1)[-1]).replace("_", " ")
    return strip_entity_mention(question, entity_label)
