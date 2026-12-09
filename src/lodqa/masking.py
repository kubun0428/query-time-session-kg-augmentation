from __future__ import annotations

from dataclasses import dataclass

from .models import NormalizedQuery
from .normalizer import labelize_entity, labelize_predicate


@dataclass(frozen=True)
class MaskedSentence:
    template: str
    base_sentence: str


class MaskTemplateGenerator:
    def generate(self, normalized: NormalizedQuery) -> MaskedSentence:
        subject_label = labelize_entity(normalized.entity_uri)
        base_sentence = _build_base_sentence(subject_label, normalized.relation_chain)
        template = f"{base_sentence} [MASK]"
        return MaskedSentence(template=template, base_sentence=base_sentence)


def _build_base_sentence(subject_label: str, relation_chain: tuple[str, ...]) -> str:
    if len(relation_chain) == 1:
        predicate = relation_chain[0]
        if predicate.endswith("birthPlace"):
            return f"{subject_label} was born in"
        if predicate.endswith("placeOfBirth"):
            return f"{subject_label} was born in"
        if predicate.endswith("birthplace"):
            return f"{subject_label} was born in"
        if predicate.endswith("deathPlace"):
            return f"{subject_label} died in"
        if predicate.endswith("placeOfDeath"):
            return f"{subject_label} died in"
        if predicate.endswith("spouse") or predicate.endswith("partner"):
            return f"{subject_label}'s spouse is"

    predicate_labels = [labelize_predicate(pred) for pred in relation_chain]
    return " ".join([subject_label, *predicate_labels, "is"])
