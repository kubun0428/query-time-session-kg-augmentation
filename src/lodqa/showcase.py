from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from .artifacts import sha256_file


SHOWCASE_SCHEMA_VERSION = "swat4hcls-showcase-v1"
SHOWCASE_MANIFEST_VERSION = "swat4hcls-showcase-manifest-v1"
ShowcaseKind = Literal["baseline", "recovered", "abstained"]


@dataclass(frozen=True)
class ShowcaseCase:
    case_id: str
    title: str
    kind: ShowcaseKind
    question: str
    disease: dict[str, Any]
    relation: dict[str, Any]
    baseline: dict[str, Any]
    evidence: tuple[dict[str, Any], ...]
    claims: tuple[dict[str, Any], ...]
    failure_state: str
    provenance: dict[str, Any]
    review: dict[str, Any]
    limitations: tuple[str, ...]
    origin: dict[str, Any]

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ShowcaseCase":
        return cls(
            case_id=str(value["case_id"]),
            title=str(value["title"]),
            kind=str(value["kind"]),  # type: ignore[arg-type]
            question=str(value["question"]),
            disease=dict(value.get("disease") or {}),
            relation=dict(value.get("relation") or {}),
            baseline=dict(value.get("baseline") or {}),
            evidence=tuple(dict(item) for item in value.get("evidence", []) or []),
            claims=tuple(dict(item) for item in value.get("claims", []) or []),
            failure_state=str(value.get("failure_state") or ""),
            provenance=dict(value.get("provenance") or {}),
            review=dict(value.get("review") or {}),
            limitations=tuple(str(item) for item in value.get("limitations", []) or []),
            origin=dict(value.get("origin") or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "title": self.title,
            "kind": self.kind,
            "question": self.question,
            "disease": self.disease,
            "relation": self.relation,
            "baseline": self.baseline,
            "evidence": list(self.evidence),
            "claims": list(self.claims),
            "failure_state": self.failure_state,
            "provenance": self.provenance,
            "review": self.review,
            "limitations": list(self.limitations),
            "origin": self.origin,
        }


@dataclass(frozen=True)
class ShowcaseBundle:
    title: str
    subtitle: str
    source_commit: str
    source_snapshot_id: str
    preliminary_observations: dict[str, Any]
    cases: tuple[ShowcaseCase, ...]
    schema_version: str = SHOWCASE_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "ShowcaseBundle":
        return cls(
            title=str(value["title"]),
            subtitle=str(value.get("subtitle") or ""),
            source_commit=str(value.get("source_commit") or ""),
            source_snapshot_id=str(value.get("source_snapshot_id") or ""),
            preliminary_observations=dict(
                value.get("preliminary_observations") or {}
            ),
            cases=tuple(
                ShowcaseCase.from_dict(item) for item in value.get("cases", []) or []
            ),
            schema_version=str(value.get("schema_version") or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "title": self.title,
            "subtitle": self.subtitle,
            "source_commit": self.source_commit,
            "source_snapshot_id": self.source_snapshot_id,
            "preliminary_observations": self.preliminary_observations,
            "cases": [case.to_dict() for case in self.cases],
        }

    def case(self, case_id: str) -> ShowcaseCase:
        matches = [case for case in self.cases if case.case_id == case_id]
        if len(matches) != 1:
            raise KeyError(case_id)
        return matches[0]


def load_showcase_bundle(
    bundle_path: Path,
    manifest_path: Path | None = None,
) -> ShowcaseBundle:
    manifest_path = manifest_path or bundle_path.with_name("manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SHOWCASE_MANIFEST_VERSION:
        raise ValueError("Unsupported showcase manifest schema")
    expected_hash = manifest.get("bundle_sha256")
    if not expected_hash or sha256_file(bundle_path) != expected_hash:
        raise ValueError("Showcase bundle hash mismatch")

    bundle = ShowcaseBundle.from_dict(
        json.loads(bundle_path.read_text(encoding="utf-8"))
    )
    validate_showcase_bundle(bundle, bundle_path.parent, manifest)
    return bundle


def validate_showcase_bundle(
    bundle: ShowcaseBundle,
    root: Path,
    manifest: dict[str, Any] | None = None,
) -> None:
    if bundle.schema_version != SHOWCASE_SCHEMA_VERSION:
        raise ValueError("Unsupported showcase bundle schema")
    if not bundle.cases:
        raise ValueError("Showcase bundle must contain at least one case")
    identifiers = [case.case_id for case in bundle.cases]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Showcase case IDs must be unique")

    artifact_hashes = (manifest or {}).get("artifact_sha256", {})
    for case in bundle.cases:
        _validate_case(case)
        for key in ("trig_path", "json_path"):
            relative = case.provenance.get(key)
            if not relative:
                raise ValueError(f"{case.case_id} has no {key}")
            artifact = (root / str(relative)).resolve()
            if root.resolve() not in artifact.parents:
                raise ValueError("Showcase provenance path escapes artifact root")
            if not artifact.is_file():
                raise ValueError(f"Missing showcase artifact: {relative}")
            expected = artifact_hashes.get(str(relative))
            if manifest is not None and (
                not expected or sha256_file(artifact) != expected
            ):
                raise ValueError(f"Showcase artifact hash mismatch: {relative}")


def _validate_case(case: ShowcaseCase) -> None:
    if case.kind not in {"baseline", "recovered", "abstained"}:
        raise ValueError(f"Unsupported showcase kind: {case.kind}")
    evidence_ids = {
        str(item.get("evidence_id"))
        for item in case.evidence
        if item.get("evidence_id")
    }
    confirmed = [
        claim for claim in case.claims if claim.get("status") == "auto_confirmed"
    ]
    if case.kind == "recovered" and not confirmed:
        raise ValueError(f"{case.case_id} has no recovered claim")
    if case.kind == "abstained" and confirmed:
        raise ValueError(f"{case.case_id} commits a claim despite abstention")
    if case.kind == "baseline":
        if case.baseline.get("status") != "answer":
            raise ValueError(f"{case.case_id} is not a baseline-answer case")
        if int(case.baseline.get("external_request_count") or 0) != 0:
            raise ValueError(f"{case.case_id} violates baseline short-circuit")
    for claim in confirmed:
        if not claim.get("object_uri"):
            raise ValueError(f"{case.case_id} has an ungrounded confirmed claim")
        referenced = set(claim.get("evidence_ids") or [])
        if not referenced or not referenced.issubset(evidence_ids):
            raise ValueError(f"{case.case_id} claim evidence is incomplete")
    if case.review.get("first_author_status") not in {
        "pending",
        "verified",
        "rejected",
        "not_applicable",
    }:
        raise ValueError(f"{case.case_id} has invalid review state")
