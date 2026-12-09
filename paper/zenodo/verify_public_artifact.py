#!/usr/bin/env python3
"""Verify the extracted SWAT4HCLS artifact and recompute the paper table."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent


def load_json(relative: str) -> Any:
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"verification failed: {message}")


def strict_review_index(review: dict[str, Any]) -> set[tuple[str, str]]:
    strict: set[tuple[str, str]] = set()
    for row in review["claims"]:
        retained = (
            row["evidence_support"] == "supports"
            and row["wikidata_uri_identity"] == "correct"
            and row["dbpedia_uri_identity"] == "correct"
        )
        require(
            row["showcase_decision"] == ("retain" if retained else "exclude"),
            f"review decision differs from the stated rule for {row['case_id']}",
        )
        if retained:
            strict.add((str(row["case_id"]), str(row["object_uri"])))
    return strict


def main() -> None:
    artifact_manifest = load_json("manifest.json")
    for relative, expected in artifact_manifest["public_archive_sha256"].items():
        path = ROOT / relative
        require(path.is_file(), f"missing archive member {relative}")
        require(sha256_file(path) == expected, f"SHA-256 mismatch for {relative}")

    frames = load_json("frozen_inputs/medical_frames_v2.json")
    frame_manifest = load_json("frozen_inputs/medical_frames_v3_manifest.json")
    source_snapshot_path = ROOT / "frozen_inputs/wikidata_medical_source_snapshot_v2.json"
    evidence_snapshot_path = ROOT / "frozen_inputs/wikipedia_evidence_snapshot_v1.json"
    require(len(frames) == frame_manifest["frame_count"] == 300, "frozen frame count")
    require(
        sha256_file(ROOT / "frozen_inputs/medical_frames_v2.json")
        == frame_manifest["frame_sha256"],
        "frozen frame hash",
    )
    require(
        sha256_file(source_snapshot_path) == frame_manifest["source_snapshot_sha256"],
        "Wikidata source snapshot hash",
    )
    require(
        sha256_file(evidence_snapshot_path)
        == frame_manifest["evidence_source_snapshot_sha256"],
        "Wikipedia evidence snapshot hash",
    )

    run_manifest = load_json("canonical_run/manifest.json")
    require(run_manifest["git_dirty"] is False, "canonical run was not clean")
    require(
        (ROOT / "canonical_run/provenance.trig").is_file()
        and (ROOT / "canonical_run/provenance.json").is_file(),
        "canonical provenance files",
    )
    archived_inputs = {
        "medical_frames_v2.json": ROOT / "frozen_inputs/medical_frames_v2.json",
        "medical_frames_v3_manifest.json": ROOT
        / "frozen_inputs/medical_frames_v3_manifest.json",
        "wikidata_medical_source_snapshot_v2.json": source_snapshot_path,
        "wikipedia_evidence_snapshot_v1.json": evidence_snapshot_path,
    }
    for item in run_manifest["inputs"]:
        name = Path(item["path"]).name
        require(name in archived_inputs, f"unpackaged canonical input {name}")
        require(
            sha256_file(archived_inputs[name]) == item["sha256"],
            f"canonical input hash for {name}",
        )

    summary = load_json("canonical_run/summary.json")
    details = load_json("canonical_run/details.json")
    review = load_json("reviews/first_author_review.json")
    review_frame = load_json("reviews/development_claim_review_frame.json")
    development_ids = {
        str(frame["frame_id"]) for frame in frames if frame["split"] == "development"
    }
    detail_ids = {str(item["frame_id"]) for item in details}
    require(len(details) == 180 and detail_ids == development_ids, "development frame population")

    baseline = sum(item["failure_state"] == "baseline_answer" for item in details)
    source_empty = len(details) - baseline
    recovered = sum(item["failure_state"] == "recovered" for item in details)
    answer_frames = sum(bool(item["final_uris"]) for item in details)
    no_answer = len(details) - answer_frames
    accepted = [
        (str(item["frame_id"]), str(claim["object_uri"]))
        for item in details
        for claim in item["claims"]
        if claim["status"] == "auto_confirmed"
    ]
    strict = strict_review_index(review)
    accepted_keys = set(accepted)
    review_frame_keys = {
        (str(row["frame_id"]), str(row["wikidata_uri"]))
        for row in review_frame["claims"]
    }
    require(len(accepted) == len(accepted_keys), "duplicate accepted claim key")
    require(accepted_keys == review_frame_keys, "review frame and canonical claims differ")
    require(strict.issubset(accepted_keys), "strict-pass review includes a non-canonical claim")
    strict_recovered_frames = {
        frame_id
        for frame_id, object_uri in strict
        if any(
            item["frame_id"] == frame_id
            and item["failure_state"] == "recovered"
            and any(
                claim.get("object_uri") == object_uri
                and claim.get("status") == "auto_confirmed"
                for claim in item["claims"]
            )
            for item in details
        )
    }

    recomputed = {
        "frames": len(details),
        "source_kg_answer_frames": baseline,
        "source_empty_frames": source_empty,
        "system_recovered_frames": recovered,
        "frames_with_source_or_system_output": answer_frames,
        "no_answer_frames": no_answer,
        "system_accepted_claims": len(accepted),
        "strict_pass_claims": len(strict),
        "strict_pass_recovered_frames": len(strict_recovered_frames),
    }
    expected = {
        "frames": 180,
        "source_kg_answer_frames": 18,
        "source_empty_frames": 162,
        "system_recovered_frames": 7,
        "frames_with_source_or_system_output": 25,
        "no_answer_frames": 155,
        "system_accepted_claims": 16,
        "strict_pass_claims": 8,
        "strict_pass_recovered_frames": 6,
    }
    require(recomputed == expected, f"paper totals changed: {recomputed}")
    require(summary["frame_count"] == recomputed["frames"], "summary frame count")
    require(
        summary["baseline_answer_frames"] == recomputed["source_kg_answer_frames"],
        "summary baseline count",
    )
    require(
        summary["recovered_frames"] == recomputed["system_recovered_frames"],
        "summary recovered count",
    )
    require(
        summary["auto_confirmed_claims"] == recomputed["system_accepted_claims"],
        "summary accepted-claim count",
    )

    relation_rows = []
    for relation in sorted({str(item["relation_concept"]) for item in details}):
        items = [item for item in details if item["relation_concept"] == relation]
        relation_rows.append(
            (
                relation,
                len(items),
                sum(item["failure_state"] == "baseline_answer" for item in items),
                sum(item["failure_state"] == "recovered" for item in items),
                sum(
                    claim["status"] == "auto_confirmed"
                    for item in items
                    for claim in item["claims"]
                ),
            )
        )
    require(
        Counter(row[0] for row in relation_rows)
        == Counter({"diagnostic_examination": 1, "symptom": 1, "treatment": 1}),
        "relation population",
    )

    print("Public artifact verification: PASS")
    print(f"Clean canonical commit: {run_manifest['git_commit']}")
    print("\n| Observation | Recomputed value |")
    print("| --- | ---: |")
    print(f"| Source-KG answer frames | {baseline}/180 |")
    print(f"| System-recovered frames among source-empty | {recovered}/{source_empty} ({recovered/source_empty:.2%}) |")
    print(f"| Frames with source/system output | {answer_frames}/180 ({answer_frames/180:.2%}) |")
    print(f"| No-answer frames | {no_answer}/180 ({no_answer/180:.2%}) |")
    print(f"| System-accepted claims | {len(accepted)} |")
    print(f"| First-author strict-pass claims | {len(strict)}/{len(accepted)} ({len(strict)/len(accepted):.2%}) |")
    print(f"| Strict-pass recovered frames among source-empty | {len(strict_recovered_frames)}/{source_empty} ({len(strict_recovered_frames)/source_empty:.2%}) |")
    print("\n| Relation | Frames | Source answer | System recovered | Auto claims |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for relation, count, relation_baseline, relation_recovered, relation_claims in relation_rows:
        print(
            f"| {relation} | {count} | {relation_baseline} | "
            f"{relation_recovered} | {relation_claims} |"
        )


if __name__ == "__main__":
    main()
