from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from lodqa.artifacts import (
    artifact_directory,
    build_run_manifest,
    verify_frozen_frame,
    write_json,
)
from lodqa.config import Settings
from lodqa.evidence import (
    BiomedicalNerExtractor,
    EvidenceRanker,
    MedlinePlusEvidenceSource,
    RecordedEvidenceSource,
    WikipediaEvidenceSource,
)
from lodqa.medical import (
    FederatedMedicalPipeline,
    MedicalAcceptancePolicy,
    WikidataGrounder,
    WikidataSnapshotAdapter,
)
from lodqa.planner import MiniLMEncoder


CONFIGURATIONS = (
    "full",
    "source-only",
    "no-type",
    "no-context",
    "wikipedia-only",
    "medlineplus-only",
    "no-graph",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the frozen DBpedia-Wikidata medical application."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--input-manifest", required=True)
    parser.add_argument("--source-snapshot", required=True)
    parser.add_argument(
        "--evidence-snapshot",
        help="Optional compact recorded Wikipedia evidence snapshot",
    )
    parser.add_argument("--configuration", choices=CONFIGURATIONS, default="full")
    parser.add_argument("--evidence-threshold", type=float, required=True)
    parser.add_argument("--grounding-threshold", type=float, required=True)
    parser.add_argument("--grounding-margin", type=float, required=True)
    parser.add_argument("--split", choices=("development", "validation", "test", "all"), default="development")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--results-root", default="data/results/swat2027")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--minilm-revision", required=True)
    parser.add_argument("--biomedical-ner-revision", required=True)
    parser.add_argument("--disable-relation-guard", action="store_true")
    parser.add_argument(
        "--acceptance-policy",
        type=Path,
        help="Tracked medical acceptance policy JSON; omitted to preserve v1 behavior",
    )
    parser.add_argument(
        "--promotion-gate",
        type=Path,
        help="Required passing validation-gate JSON before a test-split v2 run",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    input_manifest_path = Path(args.input_manifest)
    snapshot_path = Path(args.source_snapshot)
    manifest_preview = json.loads(input_manifest_path.read_text(encoding="utf-8"))
    expected_schema = (
        "medical-frame-v3"
        if manifest_preview.get("schema_version") == "medical-frame-v3"
        else "medical-frame-v2"
    )
    frame_manifest = verify_frozen_frame(
        input_path,
        input_manifest_path,
        expected_schema=expected_schema,
    )
    if frame_manifest.get("source_snapshot_sha256") != _sha256(snapshot_path):
        raise SystemExit("Medical frame and Wikidata source snapshot hashes differ")
    evidence_snapshot_path = (
        Path(args.evidence_snapshot) if args.evidence_snapshot else None
    )
    if evidence_snapshot_path is not None and (
        frame_manifest.get("evidence_source_snapshot_sha256")
        != _sha256(evidence_snapshot_path)
    ):
        raise SystemExit("Medical frame and recorded evidence snapshot hashes differ")
    acceptance_policy = (
        MedicalAcceptancePolicy.load(args.acceptance_policy)
        if args.acceptance_policy
        else MedicalAcceptancePolicy()
    )
    policy_payload = (
        json.loads(args.acceptance_policy.read_text(encoding="utf-8"))
        if args.acceptance_policy
        else None
    )
    if policy_payload:
        _verify_policy_thresholds(args, policy_payload)
    if args.split == "test" and acceptance_policy.policy_id != "medical-acceptance-v1":
        _verify_promotion_gate(
            args.promotion_gate,
            acceptance_policy.policy_id,
            _sha256(args.acceptance_policy),
        )
    all_frames = json.loads(input_path.read_text(encoding="utf-8"))
    frames = [
        frame
        for frame in all_frames
        if args.split == "all" or frame["split"] == args.split
    ]
    wikidata = WikidataSnapshotAdapter.load(snapshot_path)
    settings = Settings()
    encoder = MiniLMEncoder(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision=args.minilm_revision,
    )
    ranker = EvidenceRanker(encoder)
    sources = []
    if args.configuration != "medlineplus-only" and args.configuration != "source-only":
        if evidence_snapshot_path is not None:
            sources.append(
                RecordedEvidenceSource.load(
                    evidence_snapshot_path,
                    source_kind="wikipedia",
                )
            )
        else:
            sources.append(
                WikipediaEvidenceSource(
                    api_endpoint=settings.wikipedia_api_endpoint,
                    ranker=ranker,
                )
            )
    if args.configuration != "wikipedia-only" and args.configuration != "source-only":
        sources.append(
            MedlinePlusEvidenceSource(
                extractor=BiomedicalNerExtractor(
                    revision=args.biomedical_ner_revision
                ),
                ranker=ranker,
            )
        )
    pipeline = FederatedMedicalPipeline(
        wikidata=wikidata,
        evidence_sources=tuple(sources),
        grounder=WikidataGrounder(
            wikidata,
            acceptance_threshold=args.grounding_threshold,
            margin_threshold=args.grounding_margin,
            use_page_alignment=args.configuration != "no-context",
            use_type_signal=args.configuration != "no-type",
        ),
        evidence_threshold=args.evidence_threshold,
        commit_graph=args.configuration != "no-graph",
        enforce_relation_semantics=not args.disable_relation_guard,
        acceptance_policy=acceptance_policy,
    )

    protocol = (
        "medical-federated-v3"
        if acceptance_policy.policy_id != "medical-acceptance-v1"
        else "medical-federated-v2"
    )

    details = []
    started = time.perf_counter()
    for frame in frames:
        item_started = time.perf_counter()
        answer = pipeline.recover_frame(frame)
        details.append({
            **frame,
            **answer.to_dict(),
            "query_latency_seconds": time.perf_counter() - item_started,
            "external_request_count": sum(
                int(stage.get("request_count") or 0)
                for stage in answer.stage_trace
                if stage.get("stage") == "evidence_source"
            ),
            "cache_hit_count": sum(
                bool(stage.get("cache_hit")) for stage in answer.stage_trace
            ),
        })

    source_counts = Counter(
        record["source_kind"]
        for item in details
        for record in item["evidence"]
    )
    summary = {
        "schema_version": "eval-v4",
        "protocol": protocol,
        "acceptance_policy_id": acceptance_policy.policy_id,
        "configuration": args.configuration,
        "split": args.split,
        "frame_count": len(details),
        "disease_count": len({item["disease_uri"] for item in details}),
        "relation_counts": dict(Counter(item["relation_concept"] for item in details)),
        "baseline_answer_frames": sum(
            item["failure_state"] == "baseline_answer" for item in details
        ),
        "recovered_frames": sum(item["failure_state"] == "recovered" for item in details),
        "frame_coverage": (
            sum(bool(item["final_uris"]) for item in details) / len(details)
            if details else 0.0
        ),
        "auto_confirmed_claims": sum(
            claim["status"] == "auto_confirmed"
            for item in details
            for claim in item["claims"]
        ),
        "abstention_rate": (
            sum(not item["final_uris"] for item in details) / len(details)
            if details else 0.0
        ),
        "failure_states": dict(Counter(item["failure_state"] for item in details)),
        "external_request_count": sum(item["external_request_count"] for item in details),
        "nonempty_baseline_external_request_violations": sum(
            item["failure_state"] == "baseline_answer"
            and item["external_request_count"] != 0
            for item in details
        ),
        "cache_hit_count": sum(item["cache_hit_count"] for item in details),
        "source_evidence_counts": dict(source_counts),
        "claim_status_counts": dict(
            Counter(
                claim["status"]
                for item in details
                for claim in item["claims"]
            )
        ),
        "claim_rejection_reasons": dict(
            Counter(
                claim["rejection_reason"]
                for item in details
                for claim in item["claims"]
                if claim.get("rejection_reason")
            )
        ),
        "by_relation": _relation_summary(details),
        "evidence_supported_claim_precision": "requires_independent_two_annotator_labels",
        "uri_precision": "requires_independent_two_annotator_labels",
        "wrong_grounding_rate": "requires_independent_two_annotator_labels",
        "exact_set_recall": "not_claimed_no_exhaustive_gold",
        "elapsed_seconds": time.perf_counter() - started,
    }
    output_dir = artifact_directory(
        Path(args.results_root), "medical-application", args.run_id
    )
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "details.json", details)
    write_json(
        output_dir / "alzheimer_walkthrough.json",
        [item for item in details if item.get("walkthrough_preselected")],
    )
    (output_dir / "provenance.trig").write_text(
        pipeline.provenance.serialize_trig(), encoding="utf-8"
    )
    write_json(
        output_dir / "provenance.json",
        pipeline.provenance.to_provenance_json(),
    )
    write_json(
        output_dir / "manifest.json",
        build_run_manifest(
            protocol=protocol,
            run_id=args.run_id,
            config={
                "configuration": args.configuration,
                "split": args.split,
                "evidence_threshold": args.evidence_threshold,
                "grounding_threshold": args.grounding_threshold,
                "grounding_margin": args.grounding_margin,
                "relation_semantics_guard": not args.disable_relation_guard,
                "acceptance_policy_id": acceptance_policy.policy_id,
                "acceptance_policy_sha256": (
                    _sha256(args.acceptance_policy) if args.acceptance_policy else None
                ),
            },
            input_paths=tuple(
                path
                for path in (
                    input_path,
                    input_manifest_path,
                    snapshot_path,
                    evidence_snapshot_path,
                    args.acceptance_policy,
                    args.promotion_gate if args.split == "test" else None,
                )
                if path is not None
            ),
            source_snapshots={
                "dbpedia": frame_manifest.get("dbpedia_source_snapshot_id"),
                "wikidata": wikidata.snapshot_id,
                "evidence": (
                    frame_manifest.get("evidence_source_snapshot_id")
                    if evidence_snapshot_path is not None
                    else "live"
                ),
            },
            model_revisions={
                "sentence-transformers/all-MiniLM-L6-v2": args.minilm_revision,
                "d4data/biomedical-ner-all": args.biomedical_ner_revision,
            },
            seed=args.seed,
            threshold=args.evidence_threshold,
        ),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def _verify_policy_thresholds(args: argparse.Namespace, payload: dict) -> None:
    thresholds = payload.get("thresholds") or {}
    expected = {
        "evidence": args.evidence_threshold,
        "grounding": args.grounding_threshold,
        "margin": args.grounding_margin,
    }
    for key, actual in expected.items():
        if key not in thresholds or abs(float(thresholds[key]) - actual) > 1e-12:
            raise SystemExit(
                f"CLI {key} threshold differs from frozen acceptance policy"
            )


def _verify_promotion_gate(
    path: Path | None,
    policy_id: str,
    policy_sha256: str | None = None,
) -> None:
    if path is None or not path.is_file():
        raise SystemExit("A passing validation promotion gate is required for test")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "medical-validation-promotion-gate-v1":
        raise SystemExit("Unsupported medical validation promotion-gate schema")
    if payload.get("acceptance_policy_id") != policy_id:
        raise SystemExit("Promotion gate and acceptance policy differ")
    if policy_sha256 and payload.get("acceptance_policy_sha256") != policy_sha256:
        raise SystemExit("Promotion gate and acceptance policy hashes differ")
    if payload.get("decision") != "pass":
        raise SystemExit("Validation promotion gate did not pass")
    if payload.get("reviewer_role") != "first_author":
        raise SystemExit("Validation promotion gate lacks first-author blind review")
    if int(payload.get("claim_count") or 0) <= 0:
        raise SystemExit("Validation promotion gate has no reviewed claims")
    strict_precision = payload.get("strict_pass_precision")
    minimum_precision = payload.get("minimum_strict_pass_precision")
    if float(0.0 if strict_precision is None else strict_precision) < float(
        1.0 if minimum_precision is None else minimum_precision
    ):
        raise SystemExit("Validation strict-pass precision is below its gate")
    wrong_grounding = payload.get("wrong_grounding_rate")
    maximum_wrong_grounding = payload.get("maximum_wrong_grounding_rate")
    if float(1.0 if wrong_grounding is None else wrong_grounding) > float(
        0.0 if maximum_wrong_grounding is None else maximum_wrong_grounding
    ):
        raise SystemExit("Validation wrong-grounding rate exceeds its gate")


def _sha256(path: Path) -> str:
    from lodqa.artifacts import sha256_file

    return sha256_file(path)


def _relation_summary(details: list[dict]) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    for item in details:
        grouped.setdefault(str(item["relation_concept"]), []).append(item)
    return {
        relation: {
            "frames": len(items),
            "baseline_answer_frames": sum(
                item["failure_state"] == "baseline_answer" for item in items
            ),
            "recovered_frames": sum(
                item["failure_state"] == "recovered" for item in items
            ),
            "frame_coverage": (
                sum(bool(item["final_uris"]) for item in items) / len(items)
            ),
            "auto_confirmed_claims": sum(
                claim["status"] == "auto_confirmed"
                for item in items
                for claim in item["claims"]
            ),
            "abstention_rate": (
                sum(not item["final_uris"] for item in items) / len(items)
            ),
        }
        for relation, items in sorted(grouped.items())
    }


if __name__ == "__main__":
    main()
