from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MockMLMCandidateGenerator:
    top_k: int = 5

    def generate(self, masked_sentence: str) -> list[str]:
        lowered = masked_sentence.lower()
        if "birth" in lowered or "born" in lowered:
            return ["Honolulu", "Chicago", "Washington"][: self.top_k]
        if "death" in lowered:
            return ["Los Angeles", "New York"][: self.top_k]
        return ["Unknown"][: self.top_k]


@dataclass
class MockSimilarityVerifier:
    threshold: float = 0.6

    def is_valid(self, sentence: str, evidence: str) -> float | None:
        if evidence and any(token.lower() in evidence.lower() for token in sentence.split()):
            return 0.75
        return None


@dataclass
class MockWikipediaEvidenceRetriever:
    def search_sentences(
        self,
        entity: str,
        candidate: str,
        relation_chain: tuple[str, ...] = (),
        limit: int = 2,
    ) -> list[str]:
        if entity and candidate:
            return [f"{entity} was born in {candidate}."]
        return []

    def extract_candidates(self, entity: str, relation_chain: tuple[str, ...], limit: int = 5) -> list[str]:
        if relation_chain and relation_chain[0].endswith("birthPlace"):
            return ["Honolulu", "Chicago"][:limit]
        return []
