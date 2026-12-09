from __future__ import annotations

from dataclasses import dataclass
import re

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer, pipeline

_DISALLOWED_TOKENS = {
    "a",
    "an",
    "and",
    "at",
    "by",
    "for",
    "from",
    "in",
    "into",
    "is",
    "of",
    "on",
    "or",
    "the",
    "to",
    "with",
}
_WORDLIKE_PATTERN = re.compile(r"[A-Za-z0-9]")


@dataclass
class MLMCandidateGenerator:
    model_name: str
    top_k: int = 10

    def __post_init__(self) -> None:
        device = _resolve_device()
        tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForMaskedLM.from_pretrained(self.model_name)
        model.to(device)
        self._pipeline = pipeline(
            "fill-mask",
            model=model,
            tokenizer=tokenizer,
            device=device,
        )
        self._tokenizer = tokenizer

    def generate(self, masked_sentence: str) -> list[str]:
        predictions = self._pipeline(masked_sentence, top_k=self.top_k)
        candidates = []
        seen = set()
        for item in predictions:
            token = item.get("token_str", "").strip()
            if not token:
                continue
            if not _is_single_token(self._tokenizer, token):
                continue
            if not _is_valid_candidate(token):
                continue
            normalized = token.lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            candidates.append(token)
        return candidates


class DisabledCandidateGenerator:
    """No-op generator used by direct-extraction ablations."""

    def generate(self, masked_sentence: str) -> list[str]:
        return []



def _resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")



def _is_single_token(tokenizer: AutoTokenizer, token: str) -> bool:
    tokens = tokenizer.tokenize(token)
    return len(tokens) == 1


def _is_valid_candidate(token: str) -> bool:
    if token.startswith("##"):
        return False
    if token.lower() in _DISALLOWED_TOKENS:
        return False
    if len(token) <= 1:
        return False
    if not _WORDLIKE_PATTERN.search(token):
        return False
    return True
