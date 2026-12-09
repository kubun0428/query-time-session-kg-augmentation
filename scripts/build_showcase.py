from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any
import zipfile

from rdflib import Dataset, Literal, Namespace, RDF

from lodqa.artifacts import sha256_file, write_json
from lodqa.medical import MEDICAL_RELATION_BY_CONCEPT
from lodqa.showcase import SHOWCASE_MANIFEST_VERSION, SHOWCASE_SCHEMA_VERSION


ROOT = Path(__file__).resolve().parents[1]
RECOVERED_CASES = (
    ("medical-001-diagnostic_examination", "Dysautonomia: diagnostic examinations"),
    ("medical-001-treatment", "Dysautonomia: treatment"),
    ("medical-004-treatment", "Heterotopic ossification: treatment"),
    ("medical-010-symptom", "Stroke: signs and symptoms"),
    ("medical-013-treatment", "Cholera: treatment"),
    ("medical-042-symptom", "Malignant histiocytosis: signs and symptoms"),
)
ABSTENTION_FRAME = "medical-001-symptom"
ALZHEIMER_FRAME = "medical-100-symptom"
DEFAULT_DEVELOPMENT_REVIEW_FRAME = Path(
    "data/processed/swat2027/showcase/development_claim_review_frame.json"
)
DEFAULT_FRAME_MANIFEST = Path(
    "data/processed/swat2027/medical/medical_frames_v3_manifest.json"
)
DEFAULT_EVIDENCE_SNAPSHOT = Path(
    "data/processed/swat2027/medical/wikipedia_evidence_snapshot_v1.json"
)
DEFAULT_VERIFY_SCRIPT = Path("paper/zenodo/verify_public_artifact.py")
PROV = Namespace("http://www.w3.org/ns/prov#")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the deterministic SWAT4HCLS public showcase bundle."
    )
    parser.add_argument("--details", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--source-snapshot", required=True)
    parser.add_argument(
        "--frame-manifest",
        default=str(DEFAULT_FRAME_MANIFEST),
        help="Manifest that freezes the complete 300-frame population.",
    )
    parser.add_argument(
        "--evidence-snapshot",
        default=str(DEFAULT_EVIDENCE_SNAPSHOT),
        help="Frozen evidence snapshot used by the canonical run.",
    )
    parser.add_argument(
        "--run-manifest",
        help="Clean canonical run manifest; defaults to manifest.json beside --details.",
    )
    parser.add_argument(
        "--run-provenance",
        help="Canonical TriG; defaults to provenance.trig beside --details.",
    )
    parser.add_argument("--first-author-review", required=True)
    parser.add_argument(
        "--development-review-frame",
        default=str(DEFAULT_DEVELOPMENT_REVIEW_FRAME),
        help="Frozen population of all system-accepted claims (artifact status auto_confirmed).",
    )
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    details_path = Path(args.details)
    summary_path = Path(args.summary)
    frames_path = Path(args.frames)
    source_snapshot_path = Path(args.source_snapshot)
    frame_manifest_path = Path(args.frame_manifest)
    evidence_snapshot_path = Path(args.evidence_snapshot)
    run_manifest_path = (
        Path(args.run_manifest)
        if args.run_manifest
        else details_path.parent / "manifest.json"
    )
    run_provenance_path = (
        Path(args.run_provenance)
        if args.run_provenance
        else details_path.parent / "provenance.trig"
    )
    run_provenance_json_path = run_provenance_path.with_suffix(".json")
    review_path = Path(args.first_author_review)
    development_review_frame_path = Path(args.development_review_frame)
    output_dir = Path(args.output_dir)
    provenance_dir = output_dir / "provenance"
    provenance_dir.mkdir(parents=True, exist_ok=True)

    details = json.loads(details_path.read_text(encoding="utf-8"))
    detail_by_id = {item["frame_id"]: item for item in details}
    frames = json.loads(frames_path.read_text(encoding="utf-8"))
    frame_by_id = {item["frame_id"]: item for item in frames}
    source_snapshot = json.loads(source_snapshot_path.read_text(encoding="utf-8"))
    source_by_qid = {item["qid"]: item for item in source_snapshot["entities"]}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    canonical_claim_times = _canonical_claim_times(run_provenance_path)
    review = json.loads(review_path.read_text(encoding="utf-8"))
    development_review_frame = json.loads(
        development_review_frame_path.read_text(encoding="utf-8")
    )
    review_population = development_review_frame["summary"]
    review_by_claim = _review_index(review)
    _validate_canonical_run(
        run_manifest,
        frames_path=frames_path,
        frame_manifest_path=frame_manifest_path,
        source_snapshot_path=source_snapshot_path,
        evidence_snapshot_path=evidence_snapshot_path,
    )

    cases = [
        _baseline_alzheimer_case(
            frame_by_id[ALZHEIMER_FRAME], source_snapshot, source_by_qid
        )
    ]
    cases.extend(
        _recovered_case(detail_by_id[frame_id], title, review_by_claim)
        for frame_id, title in RECOVERED_CASES
    )
    cases.append(_abstention_case(detail_by_id[ABSTENTION_FRAME]))

    artifact_hashes: dict[str, str] = {}
    for case in cases:
        trig_relative = f"provenance/{case['case_id']}.trig"
        json_relative = f"provenance/{case['case_id']}.json"
        trig, provenance_json = _provenance(case, canonical_claim_times)
        trig_path = output_dir / trig_relative
        json_path = output_dir / json_relative
        trig_path.write_text(trig, encoding="utf-8")
        write_json(json_path, provenance_json)
        case["provenance"] = {
            "trig_path": trig_relative,
            "json_path": json_relative,
            "named_graph": provenance_json["named_graph"],
            "claim_count": len(provenance_json["claims"]),
        }
        artifact_hashes[trig_relative] = sha256_file(trig_path)
        artifact_hashes[json_relative] = sha256_file(json_path)

    bundle = {
        "schema_version": SHOWCASE_SCHEMA_VERSION,
        "title": "Evidence-Preserving HCLS Knowledge Graph Augmentation",
        "subtitle": "A deterministic replay of preliminary disease-knowledge cases",
        "source_commit": _source_commit(source_snapshot_path),
        "source_snapshot_id": source_snapshot["snapshot_id"],
        "preliminary_observations": {
            "split": "development",
            "frame_count": summary["frame_count"],
            "baseline_answer_frames": summary["baseline_answer_frames"],
            "source_empty_frames": (
                summary["frame_count"] - summary["baseline_answer_frames"]
            ),
            "recovered_frames": summary["recovered_frames"],
            "source_empty_recovery_rate": (
                summary["recovered_frames"]
                / (summary["frame_count"] - summary["baseline_answer_frames"])
            ),
            "answer_frames": (
                summary["baseline_answer_frames"] + summary["recovered_frames"]
            ),
            "no_answer_frames": (
                summary["frame_count"]
                - summary["baseline_answer_frames"]
                - summary["recovered_frames"]
            ),
            "auto_confirmed_claims": summary["auto_confirmed_claims"],
            "auto_confirmed_semantics": (
                "system_accepted_by_configured_gates_not_human_approval"
            ),
            "strict_pass_semantics": (
                "post_run_first_author_supports_correct_correct"
            ),
            "evidence_record_semantics": (
                "attributable_versioned_sentence_not_clinical_validation"
            ),
            "frame_coverage": summary["frame_coverage"],
            "abstention_rate": summary["abstention_rate"],
            "human_precision_status": (
                "single_first_author_development_review_completed; "
                "no_independent_second_review"
            ),
            "first_author_full_development_review": dict(review["summary"]),
            "development_claim_review": dict(review_population),
            "strict_pass_claims": review["summary"]["retained_claims"],
            "strict_pass_claim_rate": (
                review["summary"]["retained_claims"]
                / review["summary"]["reviewed_claims"]
            ),
            "strict_pass_recovered_frames": _strict_pass_recovered_frames(
                details, review_by_claim
            ),
        },
        "cases": cases,
    }
    bundle_path = output_dir / "showcase_bundle.json"
    write_json(bundle_path, bundle)
    public_archive_members = _public_archive_members(
        output_dir=output_dir,
        summary_path=summary_path,
        details_path=details_path,
        run_manifest_path=run_manifest_path,
        run_provenance_path=run_provenance_path,
        run_provenance_json_path=run_provenance_json_path,
        frames_path=frames_path,
        frame_manifest_path=frame_manifest_path,
        source_snapshot_path=source_snapshot_path,
        evidence_snapshot_path=evidence_snapshot_path,
        review_path=review_path,
        development_review_frame_path=development_review_frame_path,
    )
    manifest = {
        "schema_version": SHOWCASE_MANIFEST_VERSION,
        "bundle_sha256": sha256_file(bundle_path),
        "artifact_sha256": artifact_hashes,
        "inputs": {
            str(path): sha256_file(path)
            for path in (
                details_path,
                summary_path,
                frames_path,
                frame_manifest_path,
                source_snapshot_path,
                evidence_snapshot_path,
                run_manifest_path,
                run_provenance_path,
                run_provenance_json_path,
                review_path,
                development_review_frame_path,
            )
        },
        "case_ids": [case["case_id"] for case in cases],
        "case_count": len(cases),
        "source_commit": bundle["source_commit"],
        "canonical_run": {
            "run_id": run_manifest["run_id"],
            "git_commit": run_manifest["git_commit"],
            "git_dirty": run_manifest["git_dirty"],
            "code_tree_sha256": run_manifest["code_tree_sha256"],
        },
        "public_archive_sha256": {
            arcname: sha256_file(path)
            for arcname, path in public_archive_members
        },
        "review_policy": {
            "technical_validation": "required",
            "first_author_selected_showcase_review": "completed",
            "first_author_full_development_review": (
                "completed"
                if review_population["first_author_review_pending"] == 0
                else "pending"
            ),
            "independent_second_review": "not_performed",
            "reviewer_description": "single first-author development quality-control review",
            "performance_interpretation": "descriptive_showcase_only",
            "development_review_population": (
                f"{review_population['auto_confirmed_claims']} frozen; "
                f"{review_population['first_author_review_completed']} completed; "
                f"{review_population['first_author_review_pending']} pending"
            ),
        },
    }
    manifest_path = output_dir / "manifest.json"
    write_json(manifest_path, manifest)
    _write_public_artifact_zip(output_dir, public_archive_members)


def _baseline_alzheimer_case(
    frame: dict[str, Any],
    source_snapshot: dict[str, Any],
    source_by_qid: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    relation = MEDICAL_RELATION_BY_CONCEPT[frame["relation_concept"]]
    disease_qid = frame["wikidata_uri"].rsplit("/", 1)[-1]
    disease = source_by_qid[disease_qid]
    answer_qids = disease.get("claims", {}).get(relation.property_id, [])
    answers = [
        {
            "uri": f"http://www.wikidata.org/entity/{qid}",
            "label": source_by_qid.get(qid, {}).get("label") or qid,
            "description": source_by_qid.get(qid, {}).get("description") or "",
        }
        for qid in answer_qids
    ]
    return {
        "case_id": "alzheimer-baseline-symptom",
        "title": "Alzheimer's disease: source-KG baseline",
        "kind": "baseline",
        "question": relation.question_template.format(disease=frame["disease_label"]),
        "disease": _disease(frame),
        "relation": _relation(relation),
        "baseline": {
            "adapter_id": "wikidata-json-snapshot",
            "status": "answer",
            "answers": answers,
            "answer_count": len(answers),
            "query": (
                f"<{frame['wikidata_uri']}> <{relation.predicate_uri}> ?answer"
            ),
            "snapshot_id": source_snapshot["snapshot_id"],
            "external_request_count": 0,
        },
        "evidence": [],
        "claims": [],
        "failure_state": "baseline_answer",
        "review": _review("not_applicable", "demo_only_excluded_from_performance"),
        "limitations": [
            "This walkthrough is excluded from every reported performance aggregate.",
            "The listed objects are source-KG statements, not medical advice.",
            "No external evidence source is called because the baseline is non-empty.",
        ],
        "origin": {
            "frame_id": frame["frame_id"],
            "origin_split": frame["split"],
            "walkthrough_preselected": True,
            "performance_use": "excluded_demo_only",
        },
    }


def _recovered_case(
    item: dict[str, Any],
    title: str,
    review_by_claim: dict[tuple[str, str], dict[str, Any]],
) -> dict[str, Any]:
    relation = MEDICAL_RELATION_BY_CONCEPT[item["relation_concept"]]
    generated = [claim for claim in item["claims"] if claim["status"] == "auto_confirmed"]
    reviewed: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for claim in generated:
        key = (item["frame_id"], str(claim["object_uri"]))
        if key not in review_by_claim:
            raise ValueError(f"Missing first-author review for {key}")
        reviewed.append((claim, review_by_claim[key]))
    claims = [
        _compact_claim(claim) | {"human_review": _compact_human_review(verdict)}
        for claim, verdict in reviewed
        if verdict["showcase_decision"] == "retain"
    ]
    evidence_ids = {
        evidence_id for claim in claims for evidence_id in claim.get("evidence_ids", [])
    }
    evidence = [
        _compact_evidence(record)
        for record in item["evidence"]
        if record["evidence_id"] in evidence_ids
    ]
    return {
        "case_id": item["frame_id"],
        "title": title,
        "kind": "recovered",
        "question": item["question"],
        "disease": _disease(item),
        "relation": _relation(relation),
        "baseline": {
            **item["baseline_results"][0],
            "answers": [],
            "answer_count": 0,
            "external_request_count": item["external_request_count"],
        },
        "evidence": evidence,
        "claims": claims,
        "failure_state": item["failure_state"],
        "review": {
            **_review("verified", "descriptive_development_showcase"),
            "reviewed_claim_count": len(reviewed),
            "retained_claim_count": len(claims),
            "excluded_claim_count": len(reviewed) - len(claims),
        },
        "limitations": [
            "This is a selected development example, not an accuracy estimate.",
            "The first author retained only claims with supporting evidence and correct Wikidata and DBpedia identity labels.",
            "The quality-control review was performed by the first author only.",
            "The system does not assess clinical appropriateness or completeness.",
        ],
        "origin": {
            "frame_id": item["frame_id"],
            "origin_split": item["split"],
            "source_run": "wikipedia-recorded-training-dev-v11-e040-object-role-guard",
            "performance_use": "descriptive_showcase_only",
        },
    }


def _abstention_case(item: dict[str, Any]) -> dict[str, Any]:
    relation = MEDICAL_RELATION_BY_CONCEPT[item["relation_concept"]]
    rejected = [
        _compact_claim(claim)
        for claim in item["claims"]
        if claim["status"] != "auto_confirmed"
    ][:3]
    evidence_ids = {
        evidence_id for claim in rejected for evidence_id in claim.get("evidence_ids", [])
    }
    evidence = [
        _compact_evidence(record)
        for record in item["evidence"]
        if record["evidence_id"] in evidence_ids
    ]
    return {
        "case_id": "dysautonomia-safe-abstention",
        "title": "Dysautonomia: conservative abstention",
        "kind": "abstained",
        "question": item["question"],
        "disease": _disease(item),
        "relation": _relation(relation),
        "baseline": {
            **item["baseline_results"][0],
            "answers": [],
            "answer_count": 0,
            "external_request_count": item["external_request_count"],
        },
        "evidence": evidence,
        "claims": rejected,
        "failure_state": item["failure_state"],
        "review": _review("not_applicable", "negative_safety_showcase"),
        "limitations": [
            "Candidate sentences were retrieved but did not explicitly support P780.",
            "No RDF claim is committed for this case.",
            "Abstention demonstrates policy behavior, not overall safety performance.",
        ],
        "origin": {
            "frame_id": item["frame_id"],
            "origin_split": item["split"],
            "source_run": "wikipedia-recorded-training-dev-v11-e040-object-role-guard",
            "performance_use": "negative_safety_showcase",
        },
    }


def _disease(item: dict[str, Any]) -> dict[str, str]:
    return {
        "label": str(item["disease_label"]),
        "dbpedia_uri": str(item["disease_uri"]),
        "wikidata_uri": str(item["wikidata_uri"]),
        "wikipedia_uri": str(item["wikipedia_uri"]),
        "alignment_method": str(item["alignment_method"]),
        "alignment_revision": str(item["alignment_revision"]),
    }


def _relation(relation: Any) -> dict[str, str]:
    return {
        "concept": relation.concept,
        "property_id": relation.property_id,
        "predicate_uri": relation.predicate_uri,
        "label": relation.label,
        "description": relation.description,
    }


def _review(status: str, performance_use: str) -> dict[str, str]:
    return {
        "technical_validation": "passed",
        "first_author_status": status,
        "evidence_label": "verified" if status == "verified" else "not_applicable",
        "uri_label": "verified" if status == "verified" else "not_applicable",
        "performance_use": performance_use,
    }


def _review_index(review: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    if review.get("schema_version") != "swat4hcls-showcase-human-review-v1":
        raise ValueError("Unsupported first-author review schema")
    if review.get("status") != "completed":
        raise ValueError("First-author review is incomplete")
    rows = review.get("claims") or []
    index = {
        (str(row["case_id"]), str(row["object_uri"])): dict(row)
        for row in rows
    }
    if len(index) != len(rows):
        raise ValueError("Duplicate first-author review claim")
    for row in rows:
        strict_retain = (
            row.get("evidence_support") == "supports"
            and row.get("wikidata_uri_identity") == "correct"
            and row.get("dbpedia_uri_identity") == "correct"
        )
        expected = "retain" if strict_retain else "exclude"
        if row.get("showcase_decision") != expected:
            raise ValueError(f"Review retention policy mismatch: {row.get('object_text')}")
    return index


def _compact_human_review(verdict: dict[str, Any]) -> dict[str, str]:
    return {
        "reviewer_role": "first_author",
        "evidence_support": str(verdict["evidence_support"]),
        "wikidata_uri_identity": str(verdict["wikidata_uri_identity"]),
        "dbpedia_uri_identity": str(verdict["dbpedia_uri_identity"]),
        "showcase_decision": str(verdict["showcase_decision"]),
    }


def _public_archive_members(
    *,
    output_dir: Path,
    summary_path: Path,
    details_path: Path,
    run_manifest_path: Path,
    run_provenance_path: Path,
    run_provenance_json_path: Path,
    frames_path: Path,
    frame_manifest_path: Path,
    source_snapshot_path: Path,
    evidence_snapshot_path: Path,
    review_path: Path,
    development_review_frame_path: Path,
) -> list[tuple[str, Path]]:
    return [
        ("showcase_bundle.json", output_dir / "showcase_bundle.json"),
        ("reviews/first_author_review.json", review_path),
        (
            "reviews/development_claim_review_frame.json",
            development_review_frame_path,
        ),
        ("canonical_run/summary.json", summary_path),
        ("canonical_run/details.json", details_path),
        ("canonical_run/manifest.json", run_manifest_path),
        ("canonical_run/provenance.trig", run_provenance_path),
        ("canonical_run/provenance.json", run_provenance_json_path),
        ("frozen_inputs/medical_frames_v2.json", frames_path),
        ("frozen_inputs/medical_frames_v3_manifest.json", frame_manifest_path),
        (
            "frozen_inputs/wikidata_medical_source_snapshot_v2.json",
            source_snapshot_path,
        ),
        (
            "frozen_inputs/wikipedia_evidence_snapshot_v1.json",
            evidence_snapshot_path,
        ),
        ("verify_public_artifact.py", ROOT / DEFAULT_VERIFY_SCRIPT),
        ("ARTIFACT_LICENSE.txt", ROOT / "paper/zenodo/ARTIFACT_LICENSE.txt"),
        ("CITATION.cff", ROOT / "paper/zenodo/CITATION.cff"),
        *[
            (str(path.relative_to(output_dir)), path)
            for path in sorted((output_dir / "provenance").glob("*.json"))
        ],
        *[
            (str(path.relative_to(output_dir)), path)
            for path in sorted((output_dir / "provenance").glob("*.trig"))
        ],
    ]


def _write_public_artifact_zip(
    output_dir: Path,
    members: list[tuple[str, Path]],
) -> None:
    archive_path = output_dir / "swat4hcls2027_public_artifact.zip"
    readme = (
        "SWAT4HCLS 2027 public demonstration artifact\n\n"
        "showcase_bundle.json contains the eight replay cases. manifest.json records "
        "SHA-256 hashes for the bundle, provenance files, canonical run, and frozen inputs. "
        "canonical_run contains the v1 summary, details, and clean run manifest. "
        "frozen_inputs contains the complete 300-frame population, its manifest, and both "
        "source snapshots. Run `python verify_public_artifact.py` after extraction to verify "
        "hashes and recompute every paper-table quantity. reviews/first_author_review.json "
        "records the completed first-author labels for all "
        "16 development system-accepted claims (artifact status auto_confirmed); "
        "that status is an automatic gate outcome, not human approval. "
        "reviews/development_claim_review_frame.json "
        "freezes the same review population and records completion status. "
        "The provenance directory contains per-case PROV-O TriG serializations and "
        "provenance JSON summaries. Preserved evidence sentences provide attribution, "
        "not medical or clinical validation. "
        "ARTIFACT_LICENSE.txt and CITATION.cff record reuse and attribution terms.\n"
    )
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        info = zipfile.ZipInfo("README.txt", date_time=(2026, 9, 4, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, readme)
        manifest_path = output_dir / "manifest.json"
        archive.writestr(
            _zip_info("manifest.json"),
            manifest_path.read_bytes(),
        )
        for arcname, path in members:
            info = zipfile.ZipInfo(arcname, date_time=(2026, 9, 4, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())


def _zip_info(arcname: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(arcname, date_time=(2026, 9, 4, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    return info


def _compact_claim(claim: dict[str, Any]) -> dict[str, Any]:
    return {
        key: claim.get(key)
        for key in (
            "subject_uri",
            "predicate_uri",
            "object_uri",
            "object_text",
            "evidence_ids",
            "grounding_method",
            "stage_scores",
            "status",
            "rejection_reason",
            "answer_uri",
            "answer_text",
            "aligned_object_uris",
        )
    }


def _compact_evidence(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata") or {}
    return {
        key: record.get(key)
        for key in (
            "evidence_id",
            "source_kind",
            "source_uri",
            "source_version",
            "retrieved_at",
            "sentence",
            "subject_span",
            "relation_span",
            "object_span",
            "retrieval_method",
            "candidate_surface",
            "candidate_target",
        )
    } | {
        "metadata": {
            "page_title": metadata.get("page_title"),
            "section_heading": metadata.get("section_heading"),
            "relation_alignment": metadata.get("relation_alignment"),
        }
    }


def _provenance(
    case: dict[str, Any],
    canonical_claim_times: dict[str, tuple[str, str]],
) -> tuple[str, dict[str, Any]]:
    graph_uri = f"urn:lodqa:showcase:{case['case_id']}"
    lines = [
        "@prefix prov: <http://www.w3.org/ns/prov#> .",
        "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .",
        "@prefix lodqa: <urn:lodqa:> .",
        "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .",
        "",
        f"<{graph_uri}> {{",
    ]
    records = {item["evidence_id"]: item for item in case["evidence"]}
    claims_json = []
    if case["kind"] == "baseline":
        activity = f"urn:lodqa:activity:{case['case_id']}:baseline-query"
        snapshot = f"urn:lodqa:snapshot:{_short_hash(case['baseline']['snapshot_id'])}"
        lines.extend(
            [
                f"  <{activity}> a prov:Activity ;",
                f"    prov:used <{snapshot}> .",
                f"  <{snapshot}> a prov:Entity ;",
                f"    lodqa:sourceVersion {_literal(case['baseline']['snapshot_id'])} .",
            ]
        )
    for claim in sorted(
        (item for item in case["claims"] if item["status"] == "auto_confirmed"),
        key=lambda item: (item["predicate_uri"], item["object_uri"]),
    ):
        claim_id = _short_hash(
            "\0".join(
                [
                    claim["subject_uri"],
                    claim["predicate_uri"],
                    claim["object_uri"],
                    *claim["evidence_ids"],
                ]
            )
        )
        claim_uri = f"urn:lodqa:claim:{claim_id}"
        activity_uri = f"urn:lodqa:activity:{claim_id}"
        if claim_uri not in canonical_claim_times:
            raise ValueError(f"Canonical provenance is missing {claim_uri}")
        generated_at, ended_at = canonical_claim_times[claim_uri]
        lines.extend(
            [
                f"  <{claim['subject_uri']}> <{claim['predicate_uri']}> <{claim['object_uri']}> .",
                f"  <{claim_uri}> a prov:Entity ;",
                f"    rdf:subject <{claim['subject_uri']}> ;",
                f"    rdf:predicate <{claim['predicate_uri']}> ;",
                f"    rdf:object <{claim['object_uri']}> ;",
                *[
                    f"    lodqa:alignedObject <{aligned_uri}> ;"
                    for aligned_uri in sorted(claim.get("aligned_object_uris") or [])
                ],
                f"    prov:generatedAtTime {_datetime_literal(generated_at)} ;",
                f"    prov:wasGeneratedBy <{activity_uri}> .",
                f"  <{activity_uri}> a prov:Activity ;",
                f"    prov:endedAtTime {_datetime_literal(ended_at)} .",
            ]
        )
        evidence_entities = []
        for evidence_id in claim["evidence_ids"]:
            record = records[evidence_id]
            evidence_uri = f"urn:lodqa:evidence:{evidence_id}"
            evidence_entities.append(evidence_uri)
            lines.extend(
                [
                    f"  <{evidence_uri}> a prov:Entity ;",
                    f"    prov:wasDerivedFrom <{record['source_uri']}> ;",
                    f"    lodqa:sourceVersion {_literal(record['source_version'])} ;",
                    f"    lodqa:sentence {_literal(record['sentence'])} .",
                    f"  <{claim_uri}> prov:wasDerivedFrom <{evidence_uri}> .",
                    f"  <{activity_uri}> prov:used <{evidence_uri}> .",
                ]
            )
        claims_json.append(
            {
                "claim_id": claim_uri,
                "subject_uri": claim["subject_uri"],
                "predicate_uri": claim["predicate_uri"],
                "object_uri": claim["object_uri"],
                "aligned_object_uris": sorted(claim.get("aligned_object_uris") or []),
                "evidence_entities": evidence_entities,
                "generation_activity": activity_uri,
                "generated_at": generated_at,
                "activity_ended_at": ended_at,
            }
        )
    lines.append("}")
    provenance_json = {
        "schema_version": "showcase-provenance-v1",
        "named_graph": graph_uri,
        "prov_o_terms": [
            "prov:Entity",
            "prov:Activity",
            "prov:wasDerivedFrom",
            "prov:wasGeneratedBy",
            "prov:used",
            "prov:generatedAtTime",
            "prov:endedAtTime",
        ],
        "lodqa_terms": ["lodqa:alignedObject"],
        "claims": claims_json,
        "baseline_source": case["baseline"] if case["kind"] == "baseline" else None,
    }
    return "\n".join(lines) + "\n", provenance_json


def _literal(value: str) -> str:
    return Literal(value).n3()


def _datetime_literal(value: str) -> str:
    return f'{_literal(value)}^^xsd:dateTime'


def _canonical_claim_times(path: Path) -> dict[str, tuple[str, str]]:
    dataset = Dataset()
    dataset.parse(path, format="trig")
    result: dict[str, tuple[str, str]] = {}
    for graph in dataset.graphs():
        for claim_uri, _, generated in graph.triples((None, PROV.generatedAtTime, None)):
            if (claim_uri, RDF.type, PROV.Entity) not in graph:
                continue
            activity_uri = graph.value(claim_uri, PROV.wasGeneratedBy)
            ended = (
                graph.value(activity_uri, PROV.endedAtTime)
                if activity_uri is not None
                else None
            )
            if ended is None:
                raise ValueError(f"Canonical activity has no endedAtTime: {claim_uri}")
            result[str(claim_uri)] = (str(generated), str(ended))
    if not result:
        raise ValueError("Canonical provenance contains no generated claims")
    return result


def _strict_pass_recovered_frames(
    details: list[dict[str, Any]],
    review_by_claim: dict[tuple[str, str], dict[str, Any]],
) -> int:
    return sum(
        item.get("failure_state") == "recovered"
        and any(
            claim.get("status") == "auto_confirmed"
            and review_by_claim.get(
                (str(item["frame_id"]), str(claim.get("object_uri"))), {}
            ).get("showcase_decision")
            == "retain"
            for claim in item.get("claims", [])
        )
        for item in details
    )


def _validate_canonical_run(
    manifest: dict[str, Any],
    *,
    frames_path: Path,
    frame_manifest_path: Path,
    source_snapshot_path: Path,
    evidence_snapshot_path: Path,
) -> None:
    if manifest.get("git_dirty") is not False:
        raise ValueError("The public artifact requires a clean canonical run manifest")
    expected_inputs = {
        Path(str(item["path"])).name: str(item["sha256"])
        for item in manifest.get("inputs", [])
    }
    for path in (
        frames_path,
        frame_manifest_path,
        source_snapshot_path,
        evidence_snapshot_path,
    ):
        expected = expected_inputs.get(path.name)
        if not expected or sha256_file(path) != expected:
            raise ValueError(f"Canonical run input mismatch: {path}")


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def _source_commit(path: Path) -> str:
    result = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip()


if __name__ == "__main__":
    main()
