"""Configuration defaults for local development."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    dbpedia_sparql_endpoint: str = "https://dbpedia.org/sparql"
    wikipedia_api_endpoint: str = "https://en.wikipedia.org/w/api.php"
    el_endpoint: str = "https://api.dbpedia-spotlight.org/en/annotate"
    dbpedia_lookup_endpoint: str = "https://lookup.dbpedia.org/api/search"
    sparql_timeout_sec: int = 20
    bert_model_name: str = "bert-base-cased"
    sbert_model_name: str = "bert-base-nli-mean-tokens"
    top_k: int = 10
    similarity_threshold: float = 0.62
