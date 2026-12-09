from __future__ import annotations

from dataclasses import dataclass
from threading import Lock

from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim


@dataclass
class SimilarityVerifier:
    model_name: str
    threshold: float

    def __post_init__(self) -> None:
        self._model = SentenceTransformer(self.model_name)

    def score(self, sentence: str, evidence: str) -> float:
        embeddings = self._model.encode([sentence, evidence], convert_to_tensor=True)
        similarity = cos_sim(embeddings[0], embeddings[1]).item()
        return float(similarity)

    def is_valid(self, sentence: str, evidence: str) -> float | None:
        similarity = self.score(sentence, evidence)
        if similarity >= self.threshold:
            return similarity
        return None


class ThreadSafeSimilarityVerifier(SimilarityVerifier):
    def __post_init__(self) -> None:
        super().__post_init__()
        self._lock = Lock()

    def score(self, sentence: str, evidence: str) -> float:
        with self._lock:
            return super().score(sentence, evidence)
