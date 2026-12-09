from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal

from .cache import LruCache
from .adapters import DBpediaAdapter, QLeverDBpediaAdapter
from .acceptance import EvidenceAcceptanceModel
from .config import Settings
from .evidence import (
    BiomedicalNerExtractor,
    EvidenceRanker,
    MedlinePlusEvidenceSource,
    RecordedEvidenceSource,
    WikipediaEvidenceSource,
)
from .grounding import ConservativeGrounder
from .local_graph import LocalGraph
from .masking import MaskTemplateGenerator
from .models import SparqlResult
from .ontology import OntologyIndex
from .planner import (
    CrossEncoderPathReranker,
    MiniLMEncoder,
    OntologyRelationPlanner,
)
from .provenance import ProvenanceStore
from .shape import QuestionShapeClassifier
from .recovery import OntologyDrivenPipeline, SpotlightEntityLinker
from .normalizer import (
    LookupFallbackSpotlightClient,
    QuestionNormalizer,
    RelationResolver,
    SpotlightClient,
)
from .pipeline import LodqaPipeline, SimilarityChecker
from .sparql_client import SparqlClient
from .uri_mapper import DBpediaUriMapper
from .wikipedia import WikipediaEvidenceRetriever

CandidateSource = Literal["full", "direct", "mlm"]


@dataclass(frozen=True)
class PipelineConfig:
    relation_map: Path = Path("configs/relation_map.json")
    bert_model: str = "bert-base-cased"
    sbert_model: str = "bert-base-nli-mean-tokens"
    top_k: int = 10
    threshold: float = 0.62
    mock: bool = False
    offline: bool = False
    sparql_offline: bool = False
    grounding: bool = True
    local_graph_insert: bool = True
    candidate_source: CandidateSource = "full"
    subject_filter: bool = True
    place_normalization: bool = True
    entity_lookup_fallback: bool = False
    dbpedia_rest_fallback: bool = False
    contextual_place_grounding: bool = False


@dataclass(frozen=True)
class OntologyPipelineConfig:
    ontology_index: Path
    planner_mode: Literal["lexical", "embedding", "rrf"] = "rrf"
    mapping_threshold: float = 0.0
    minilm_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    minilm_revision: str | None = None
    enable_semantic_evidence: bool = True
    cross_encoder_model: str | None = None
    cross_encoder_revision: str | None = None
    relation_prototypes: Path | None = None
    shape_classifier: Path | None = None
    relation_top_k: int = 50
    path_beam_size: int = 1024
    shape_candidate_floor_ratio: float = 0.5
    path_rerank_weight: float = 0.45
    edge_alignment_weight: float = 0.0
    biomedical_ner_model: str = "d4data/biomedical-ner-all"
    biomedical_ner_revision: str | None = None
    enable_medlineplus: bool = True
    enable_biomedical_ner: bool = True
    medlineplus_tool: str = "query-time-kg-augmentation"
    timeout_sec: int = 20
    max_two_hop_mids: int = 50
    evidence_threshold: float = 0.4
    evidence_acceptance_model: Path | None = None
    use_anchor_context: bool = True
    enforce_range_type: bool = True
    commit_graph: bool = True
    dbpedia_endpoint: str | None = None
    dbpedia_lookup_endpoint: str | None = None
    dbpedia_snapshot_id: str | None = None
    recorded_evidence_snapshot: Path | None = None


def create_pipeline(
    config: PipelineConfig,
    *,
    verifier: SimilarityChecker | None = None,
) -> LodqaPipeline:
    settings = Settings()
    full_offline = config.offline
    sparql_offline = full_offline or config.sparql_offline
    spotlight = (
        LookupFallbackSpotlightClient(
            settings.el_endpoint,
            settings.dbpedia_lookup_endpoint,
        )
        if config.entity_lookup_fallback
        else SpotlightClient(settings.el_endpoint)
    )
    relation_resolver = RelationResolver(config.relation_map)
    normalizer = QuestionNormalizer(spotlight, relation_resolver)
    local_graph = LocalGraph()
    sparql_cache = LruCache[str, SparqlResult](maxsize=256)
    sparql = SparqlClient(
        settings.dbpedia_sparql_endpoint,
        local_graph=local_graph,
        offline=sparql_offline,
        result_cache=sparql_cache,
        timeout_sec=settings.sparql_timeout_sec,
        resource_document_fallback=config.dbpedia_rest_fallback,
    )

    if config.mock:
        from .mock_components import (
            MockMLMCandidateGenerator,
            MockSimilarityVerifier,
            MockWikipediaEvidenceRetriever,
        )

        mlm = MockMLMCandidateGenerator(top_k=config.top_k)
        wikipedia = MockWikipediaEvidenceRetriever()
        selected_verifier: SimilarityChecker = MockSimilarityVerifier(
            threshold=config.threshold
        )
    else:
        from .mlm import DisabledCandidateGenerator, MLMCandidateGenerator
        from .verification import SimilarityVerifier

        extract_cache = LruCache[str, str](maxsize=256)
        sentence_cache = LruCache[str, list[str]](maxsize=256)
        page_cache = LruCache[str, list[str]](maxsize=128)
        html_cache = LruCache[str, str](maxsize=128)
        mlm = (
            DisabledCandidateGenerator()
            if config.candidate_source == "direct"
            else MLMCandidateGenerator(config.bert_model, top_k=config.top_k)
        )
        wikipedia = WikipediaEvidenceRetriever(
            settings.wikipedia_api_endpoint,
            extract_cache=extract_cache,
            sentence_cache=sentence_cache,
            page_cache=page_cache,
            html_cache=html_cache,
        )
        selected_verifier = verifier or SimilarityVerifier(
            config.sbert_model,
            threshold=config.threshold,
        )

    uri_cache = LruCache[str, str | None](maxsize=512)
    mapper = DBpediaUriMapper(
        settings.dbpedia_sparql_endpoint,
        offline=full_offline,
        cache=uri_cache,
        enable_place_normalization=config.place_normalization,
        lookup_endpoint=(
            settings.dbpedia_lookup_endpoint
            if config.dbpedia_rest_fallback
            else None
        ),
        timeout_sec=settings.sparql_timeout_sec,
    )
    return LodqaPipeline(
        normalizer=normalizer,
        sparql=sparql,
        mlm=mlm,
        wikipedia=wikipedia,
        verifier=selected_verifier,
        uri_mapper=mapper,
        local_graph=local_graph,
        mask_generator=MaskTemplateGenerator(),
        enable_grounding=config.grounding,
        enable_local_graph_insert=config.local_graph_insert,
        enable_direct_candidates=config.candidate_source != "mlm",
        enable_mlm_candidates=config.candidate_source != "direct",
        enable_subject_filter=config.subject_filter,
        enable_contextual_place_grounding=config.contextual_place_grounding,
    )


def create_ontology_pipeline(config: OntologyPipelineConfig) -> OntologyDrivenPipeline:
    settings = Settings()
    ontology = OntologyIndex.load(config.ontology_index)
    encoder = (
        MiniLMEncoder(config.minilm_model, revision=config.minilm_revision)
        if config.planner_mode in {"embedding", "rrf"}
        else None
    )
    reranker = (
        CrossEncoderPathReranker(
            config.cross_encoder_model,
            revision=config.cross_encoder_revision,
        )
        if config.cross_encoder_model
        else None
    )
    shape_scorer = (
        QuestionShapeClassifier.load(config.shape_classifier)
        if config.shape_classifier
        else None
    )
    relation_prototypes = _load_relation_prototypes(config.relation_prototypes)
    planner = OntologyRelationPlanner(
        ontology,
        encoder=encoder,
        mode=config.planner_mode,
        threshold=config.mapping_threshold,
        top_k=config.relation_top_k,
        path_reranker=reranker,
        shape_scorer=shape_scorer,
        shape_candidate_floor_ratio=config.shape_candidate_floor_ratio,
        path_beam_size=config.path_beam_size,
        path_rerank_weight=config.path_rerank_weight,
        edge_alignment_weight=config.edge_alignment_weight,
        relation_prototypes=relation_prototypes,
    )
    evidence_encoder = encoder
    if evidence_encoder is None and config.enable_semantic_evidence:
        evidence_encoder = MiniLMEncoder(
            config.minilm_model, revision=config.minilm_revision
        )
    evidence_ranker = EvidenceRanker(evidence_encoder)
    if config.dbpedia_snapshot_id:
        dbpedia = QLeverDBpediaAdapter(
            endpoint=config.dbpedia_endpoint or "http://127.0.0.1:7012",
            timeout_sec=config.timeout_sec,
            ontology=ontology,
            snapshot_id=config.dbpedia_snapshot_id,
        )
    else:
        dbpedia = DBpediaAdapter(
            endpoint=config.dbpedia_endpoint or settings.dbpedia_sparql_endpoint,
            lookup_endpoint=(
                config.dbpedia_lookup_endpoint or settings.dbpedia_lookup_endpoint
            ),
            timeout_sec=config.timeout_sec,
            ontology=ontology,
        )
    sources: list = (
        [RecordedEvidenceSource.load(config.recorded_evidence_snapshot)]
        if config.recorded_evidence_snapshot
        else [
            WikipediaEvidenceSource(
                api_endpoint=settings.wikipedia_api_endpoint,
                timeout_sec=config.timeout_sec,
                ranker=evidence_ranker,
            )
        ]
    )
    if config.enable_medlineplus:
        extractor = (
            BiomedicalNerExtractor(
                config.biomedical_ner_model,
                revision=config.biomedical_ner_revision,
            )
            if config.enable_biomedical_ner
            else None
        )
        sources.append(
            MedlinePlusEvidenceSource(
                tool=config.medlineplus_tool,
                timeout_sec=config.timeout_sec,
                extractor=extractor,
                ranker=evidence_ranker,
            )
        )
    spotlight = LookupFallbackSpotlightClient(
        settings.el_endpoint,
        config.dbpedia_lookup_endpoint or settings.dbpedia_lookup_endpoint,
    )
    return OntologyDrivenPipeline(
        ontology=ontology,
        planner=planner,
        dbpedia=dbpedia,
        evidence_sources=tuple(sources),
        grounder=ConservativeGrounder(
            dbpedia,
            use_anchor_context=config.use_anchor_context,
            enforce_range_type=config.enforce_range_type,
        ),
        provenance=ProvenanceStore(),
        entity_linker=SpotlightEntityLinker(spotlight),
        commit_graph=config.commit_graph,
        max_two_hop_mids=config.max_two_hop_mids,
        evidence_threshold=config.evidence_threshold,
        evidence_acceptance=(
            EvidenceAcceptanceModel.load(config.evidence_acceptance_model)
            if config.evidence_acceptance_model
            else None
        ),
    )


def _load_relation_prototypes(
    path: Path | None,
) -> dict[str, tuple[str, ...]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "relation-prototypes-v1":
        raise ValueError("Expected relation-prototypes-v1")
    return {
        str(predicate_uri): tuple(str(text) for text in texts)
        for predicate_uri, texts in payload.get("predicates", {}).items()
    }
