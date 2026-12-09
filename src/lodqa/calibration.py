from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


FEATURE_NAMES = (
    "top_score",
    "margin",
    "retrieval_score",
    "rerank_score",
    "direction_score",
    "schema_score",
    "answer_type_score",
    "shape_score",
    "log_candidate_count",
)


@dataclass(frozen=True)
class ShapeCalibrationProfile:
    shape: str
    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    weights: tuple[float, ...]
    bias: float
    threshold: float
    target_precision: float
    fitted_items: int
    selected_items: int
    selected_precision: float
    selected_coverage: float

    def predict(self, features: dict[str, float]) -> float:
        standardized = [
            (float(features.get(name, 0.0)) - mean) / scale
            for name, mean, scale in zip(
                self.feature_names, self.means, self.scales, strict=True
            )
        ]
        logit = self.bias + sum(
            weight * value
            for weight, value in zip(self.weights, standardized, strict=True)
        )
        return _sigmoid(logit)

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "feature_names": list(self.feature_names),
            "means": list(self.means),
            "scales": list(self.scales),
            "weights": list(self.weights),
            "bias": self.bias,
            "threshold": None if math.isinf(self.threshold) else self.threshold,
            "target_precision": self.target_precision,
            "fitted_items": self.fitted_items,
            "selected_items": self.selected_items,
            "selected_precision": self.selected_precision,
            "selected_coverage": self.selected_coverage,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ShapeCalibrationProfile":
        return cls(
            shape=str(value["shape"]),
            feature_names=tuple(value["feature_names"]),
            means=tuple(float(item) for item in value["means"]),
            scales=tuple(float(item) for item in value["scales"]),
            weights=tuple(float(item) for item in value["weights"]),
            bias=float(value["bias"]),
            threshold=(
                math.inf if value.get("threshold") is None else float(value["threshold"])
            ),
            target_precision=float(value["target_precision"]),
            fitted_items=int(value["fitted_items"]),
            selected_items=int(value["selected_items"]),
            selected_precision=float(value["selected_precision"]),
            selected_coverage=float(value["selected_coverage"]),
        )


@dataclass(frozen=True)
class ShapeCalibrationSet:
    profile_id: str
    profiles: dict[str, ShapeCalibrationProfile]
    source_hashes: tuple[str, ...] = ()

    def probability(self, shape: str, features: dict[str, float]) -> float:
        profile = self.profiles.get(shape)
        return profile.predict(features) if profile else 0.0

    def threshold(self, shape: str) -> float:
        profile = self.profiles.get(shape)
        return profile.threshold if profile else math.inf

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "shape-calibration-v1",
            "profile_id": self.profile_id,
            "source_hashes": list(self.source_hashes),
            "profiles": {
                shape: profile.to_dict()
                for shape, profile in sorted(self.profiles.items())
            },
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ShapeCalibrationSet":
        if value.get("schema_version") != "shape-calibration-v1":
            raise ValueError("Unsupported calibration profile schema")
        return cls(
            profile_id=str(value["profile_id"]),
            source_hashes=tuple(value.get("source_hashes", []) or []),
            profiles={
                shape: ShapeCalibrationProfile.from_dict(profile)
                for shape, profile in (value.get("profiles", {}) or {}).items()
            },
        )

    @classmethod
    def load(cls, path: Path) -> "ShapeCalibrationSet":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def fit_shape_calibration(
    rows: Iterable[dict[str, Any]],
    *,
    target_precision: float = 0.90,
    source_hashes: tuple[str, ...] = (),
    iterations: int = 2000,
    learning_rate: float = 0.05,
    l2: float = 0.01,
) -> ShapeCalibrationSet:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(str(row["shape"]), []).append(row)
    profiles = {
        shape: _fit_profile(
            shape,
            items,
            target_precision=target_precision,
            iterations=iterations,
            learning_rate=learning_rate,
            l2=l2,
        )
        for shape, items in sorted(grouped.items())
        if items
    }
    canonical = json.dumps(
        {
            "source_hashes": source_hashes,
            "profiles": {
                shape: profile.to_dict() for shape, profile in profiles.items()
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    profile_id = f"shape-calibration-{hashlib.sha256(canonical.encode()).hexdigest()[:12]}"
    return ShapeCalibrationSet(profile_id, profiles, source_hashes)


def prediction_shape(hop_count: int, directions: Iterable[str]) -> str:
    values = tuple(directions)
    if hop_count == 1 and values == ("forward",):
        return "forward_1hop"
    if hop_count == 1 and values == ("reverse",):
        return "reverse_1hop"
    if hop_count == 2:
        return "2hop"
    return "unsupported"


def _fit_profile(
    shape: str,
    rows: list[dict[str, Any]],
    *,
    target_precision: float,
    iterations: int,
    learning_rate: float,
    l2: float,
) -> ShapeCalibrationProfile:
    matrix = [
        [float(row.get("features", {}).get(name, 0.0)) for name in FEATURE_NAMES]
        for row in rows
    ]
    labels = [1.0 if row.get("correct") else 0.0 for row in rows]
    means = [sum(column) / len(column) for column in zip(*matrix, strict=True)]
    scales = []
    for index, mean in enumerate(means):
        variance = sum((row[index] - mean) ** 2 for row in matrix) / len(matrix)
        scales.append(max(math.sqrt(variance), 1e-6))
    standardized = [
        [(value - means[index]) / scales[index] for index, value in enumerate(row)]
        for row in matrix
    ]
    prevalence = min(max(sum(labels) / len(labels), 1e-6), 1 - 1e-6)
    bias = math.log(prevalence / (1 - prevalence))
    weights = [0.0] * len(FEATURE_NAMES)
    for _ in range(iterations):
        predictions = [
            _sigmoid(bias + sum(w * x for w, x in zip(weights, row, strict=True)))
            for row in standardized
        ]
        errors = [prediction - label for prediction, label in zip(predictions, labels, strict=True)]
        bias -= learning_rate * sum(errors) / len(errors)
        for index in range(len(weights)):
            gradient = (
                sum(error * row[index] for error, row in zip(errors, standardized, strict=True))
                / len(errors)
                + l2 * weights[index]
            )
            weights[index] -= learning_rate * gradient

    probabilities = [
        _sigmoid(bias + sum(w * x for w, x in zip(weights, row, strict=True)))
        for row in standardized
    ]
    threshold, selected, precision, coverage = _select_threshold(
        probabilities, labels, target_precision
    )
    return ShapeCalibrationProfile(
        shape=shape,
        feature_names=FEATURE_NAMES,
        means=tuple(means),
        scales=tuple(scales),
        weights=tuple(weights),
        bias=bias,
        threshold=threshold,
        target_precision=target_precision,
        fitted_items=len(rows),
        selected_items=selected,
        selected_precision=precision,
        selected_coverage=coverage,
    )


def _select_threshold(
    probabilities: list[float],
    labels: list[float],
    target_precision: float,
) -> tuple[float, int, float, float]:
    best = (math.inf, 0, 0.0, 0.0)
    for threshold in sorted(set(probabilities)):
        selected = [
            label
            for probability, label in zip(probabilities, labels, strict=True)
            if probability >= threshold
        ]
        if not selected:
            continue
        precision = sum(selected) / len(selected)
        coverage = len(selected) / len(labels)
        if precision >= target_precision and coverage > best[3]:
            best = (threshold, len(selected), precision, coverage)
    return best


def _sigmoid(value: float) -> float:
    if value >= 0:
        inverse = math.exp(-value)
        return 1.0 / (1.0 + inverse)
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)
