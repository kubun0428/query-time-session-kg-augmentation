from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import unquote

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

from .artifacts import sha256_file, write_json
from .relation_cues import entity_spans, strip_entity_mention


SHAPE_LABELS = ("forward_1hop", "reverse_1hop", "2hop")


@dataclass
class QuestionShapeClassifier:
    """Local discriminative scorer for query shape, never factual evidence."""

    vectorizer: FeatureUnion
    classifier: LinearSVC
    profile_id: str
    feature_schema: str = "question-anchor-type-v2"

    @classmethod
    def fit(
        cls,
        items: Sequence[dict[str, Any]],
        *,
        c: float = 0.3,
        seed: int = 42,
    ) -> "QuestionShapeClassifier":
        supported = [
            item
            for item in items
            if (item.get("gold_query_plan") or {}).get("supported")
        ]
        texts = [_item_text(item) for item in supported]
        labels = [_gold_shape(item["gold_query_plan"]) for item in supported]
        if set(labels) != set(SHAPE_LABELS):
            raise ValueError("Shape training requires all supported shape labels")
        vectorizer = _vectorizer()
        features = vectorizer.fit_transform(texts)
        classifier = LinearSVC(C=c, class_weight="balanced", random_state=seed)
        classifier.fit(features, labels)
        feature_schema = "question-anchor-type-v2"
        canonical = json.dumps(
            {
                "c": c,
                "seed": seed,
                "feature_schema": feature_schema,
                "training_labels": sorted(
                    (str(item.get("id") or ""), label)
                    for item, label in zip(supported, labels, strict=True)
                ),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        profile_id = (
            "question-shape-"
            f"{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"
        )
        return cls(vectorizer, classifier, profile_id, feature_schema)

    def probabilities(
        self,
        question: str,
        entity_label: str,
        entity_types: Sequence[str] = (),
    ) -> dict[str, float]:
        if getattr(self, "feature_schema", "question-only-v1") == "question-only-v1":
            text = strip_entity_mention(question, entity_label).casefold()
        else:
            text = _feature_text(question, entity_label, entity_types)
        decision = self.classifier.decision_function(
            self.vectorizer.transform([text])
        )[0]
        values = [float(value) for value in decision]
        maximum = max(values)
        exponentials = [math.exp(value - maximum) for value in values]
        total = sum(exponentials) or 1.0
        return {
            str(label): value / total
            for label, value in zip(
                self.classifier.classes_, exponentials, strict=True
            )
        }

    def save(
        self,
        model_path: Path,
        manifest_path: Path,
        *,
        training_pool: Path,
        oof_manifest: Path,
        fold: int,
        training_item_count: int,
        seed: int = 42,
    ) -> None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, model_path)
        write_json(
            manifest_path,
            {
                "schema_version": "question-shape-classifier-v1",
                "profile_id": self.profile_id,
                "feature_schema": getattr(
                    self, "feature_schema", "question-only-v1"
                ),
                "fold": fold,
                "training_pool": str(training_pool),
                "training_pool_sha256": sha256_file(training_pool),
                "oof_manifest": str(oof_manifest),
                "oof_manifest_sha256": sha256_file(oof_manifest),
                "training_item_count": training_item_count,
                "seed": seed,
                "labels": list(SHAPE_LABELS),
                "model": str(model_path),
                "model_sha256": sha256_file(model_path),
                "test_prediction_generated": False,
            },
        )

    @classmethod
    def load(cls, path: Path) -> "QuestionShapeClassifier":
        model = joblib.load(path)
        if not isinstance(model, cls):
            raise ValueError("Expected a QuestionShapeClassifier artifact")
        return model


def _item_text(item: dict[str, Any]) -> str:
    entity_uri = str(item.get("entity_uri") or "")
    entity_label = unquote(entity_uri.rsplit("/", 1)[-1]).replace("_", " ")
    return _feature_text(
        str(item.get("question") or ""),
        entity_label,
        tuple(str(value) for value in item.get("entity_types") or ()),
    )


def _feature_text(
    question: str,
    entity_label: str,
    entity_types: Sequence[str],
) -> str:
    """Build relation-independent shape features from observable input only."""

    stripped = strip_entity_mention(question, entity_label).casefold()
    spans = entity_spans(question, entity_label)
    if not spans:
        anchor_position = "anchor_position_unknown"
    else:
        midpoint = (spans[0][0] + spans[-1][1]) / 2
        ratio = midpoint / max(1, len(question))
        anchor_position = (
            "anchor_position_initial"
            if ratio < 0.34
            else "anchor_position_middle"
            if ratio < 0.67
            else "anchor_position_final"
        )
    type_features = " ".join(
        f"anchor_type_{_local_tokens(value)}"
        for value in sorted(set(entity_types))
        if value
    )
    return " ".join(
        value for value in (stripped, anchor_position, type_features) if value
    )


def _local_tokens(uri: str) -> str:
    local = unquote(uri.rsplit("/", 1)[-1]).replace("_", " ")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", local).casefold()


def _gold_shape(plan: dict[str, Any]) -> str:
    if int(plan.get("hop_count") or 0) == 2:
        return "2hop"
    return (
        "forward_1hop"
        if list(plan.get("directions") or []) == ["forward"]
        else "reverse_1hop"
    )


def _vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(ngram_range=(1, 3), min_df=1, sublinear_tf=True),
            ),
            (
                "character",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
