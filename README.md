# A System for Query-Time Session-Graph Augmentation from External Text Evidence

*Accepted as a poster at SWAT4HCLS 2027 (February 1--4, 2027, Basel, Switzerland)*

**Authors:** Jihee Lee¹, Sehee Kim², Chaerin Noh¹, Chaehee Lee¹, Jiyun Lee¹, and Seongbin Park¹*  
¹ Korea University, Seoul, Korea · ² KAIST, Seoul, Korea (*Corresponding author)

- **Live Demonstration:** https://query-time-kg-augmentation.streamlit.app/
- **Source Code Repository:** https://github.com/kubun0428/query-time-session-kg-augmentation

## Overview

A query against a knowledge graph (KG) can return an empty answer set even when relevant statements exist in public external documents. This repository contains the standalone source code and reproducible medical demonstration assets for the SWAT4HCLS 2027 poster prototype.

The system never modifies the underlying source KG (DBpedia or Wikidata). Instead:
1. It parses a supported English natural-language question or restricted `SPARQL SELECT` query (single answer variable, single anchor entity URI, forward/reverse one-hop or connected two-hop path) and queries the source KG read-only.
2. Non-empty source answers are returned directly and accumulated as `source_kg` facts in a temporary, user-scoped session graph without invoking external text retrieval.
3. Only when a supported source query executes normally and returns zero bindings does the system retrieve candidate sentences from pre-configured external text, apply a rule-based relation-semantic guard and scoring gates over evidence relevance and entity-URI grounding, and either commit provenance-bearing claims (`augmentation`) to the session graph or explicitly abstain (`no_evidence`, `ungrounded`, or `review_required`).

> **Scope and Disclaimer:** DBpedia, Wikidata, and English Wikipedia are used as an open-access, reproducible testbed for auditing claim-level attribution, entity-URI grounding, and conservative abstention—not as authoritative clinical knowledge bases. Preserved evidence records establish source attribution rather than clinical validity, recency, or completeness. This software is a research prototype and does not provide medical advice, diagnosis, or treatment recommendations.

## Repository Contents and Provenance Relationship

This standalone public repository packages the submitted SWAT4HCLS prototype (`86722444f353` deployment baseline) together with the camera-ready demonstration updates:

- `streamlit_app.py` — Streamlit web interface providing live DBpedia querying, deterministic replay of the eight reviewed medical cases, and one- to three-hop session-graph relationship exploration.
- `src/lodqa/` — Core library modules for ontology-backed query planning, restricted SPARQL parsing, source-KG adapters, Wikipedia evidence retrieval (plus optional MedlinePlus XML adapter), entity-URI grounding, conservative acceptance gates, `PROV-O` serialization, and Murmuration-inspired session path exploration.
- `configs/relation_map.json` — Relation hints and template configuration.
- `scripts/build_showcase.py` & `scripts/evaluate_medical.py` — Deterministic showcase bundle builder and frozen medical evaluation entry point.
- `paper/zenodo/verify_public_artifact.py` — Standalone verification script that checks all SHA-256 digests and recomputes every count reported in Table 1 of the poster from the frozen canonical run (`1439096a6042954e10dc9d2fb60a6a98159f6fbf`, run ID `wikipedia-recorded-training-dev-v11-e040-object-role-guard`).
- `data/processed/swat2027/` — Frozen DBpedia 2016-10 ontology relation index (`ontology/dbpedia_2016-10_index.json`), linear evidence-acceptance weights (`qald/evidence_acceptance_model_v9.json`), and the deterministic medical showcase bundle and public reproducibility archive (`showcase/`).

### Two Execution Modes

| Mode | Source KG | Text Retrieval Scope | Purpose |
| --- | --- | --- | --- |
| **General live DBpedia mode** | Live online DBpedia SPARQL endpoint (planned with local frozen DBpedia 2016-10 ontology index) | Target entity's English Wikipedia page + conditional bounded search (up to 5 pages) | Experimental live querying and live SPARQL recovery (e.g., *Legionnaires' disease* `dbp:treatment` preset) |
| **Frozen Wikidata medical evaluation & replays** | Frozen Wikidata disease snapshot (`P780` symptoms/signs, `P2176` treatment, `P923` medical examination; `2026-08-31` UTC) | Disease-aligned single English Wikipedia page snapshot (`2026-08-31` UTC; Wikipedia-only baseline) | Reproducible Table 1 evaluation (180 development frames) and 8 deterministic replays (1 source answer, 6 strict-pass recoveries covering all 8 strict-pass claims, 1 abstention) |

## Quick Start

### 1. Install dependencies and run the web interface

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

### 2. Verify Table 1 counts and frozen artifact integrity

Extract `data/processed/swat2027/showcase/swat4hcls2027_public_artifact.zip` to a temporary folder and run the bundled verifier:

```bash
unzip -q data/processed/swat2027/showcase/swat4hcls2027_public_artifact.zip -d /tmp/swat4hcls_verify
python3 /tmp/swat4hcls_verify/verify_public_artifact.py
```

Expected recomputed development counts (`60 diseases × 3 properties = 180 frames`):
- Initially answered / source-empty frames: `18 / 162`
- Source-empty frames with system-accepted recovery: `7 / 162 (4.32%)` (`16` system-accepted claims)
- Frames with / without output: `25 / 155`
- System-accepted claims passing single-author strict-pass review: `8 / 16 (50.0%)`
- Source-empty frames with at least one strict-pass claim: `6 / 162 (3.70%)`

### 3. Re-run the 180-frame frozen medical evaluation from scratch

Using the frozen inputs extracted to `/tmp/swat4hcls_verify` above (zero external endpoint calls):

```bash
PYTHONPATH=src python3 scripts/evaluate_medical.py \
  --input /tmp/swat4hcls_verify/frozen_inputs/medical_frames_v2.json \
  --input-manifest /tmp/swat4hcls_verify/frozen_inputs/medical_frames_v3_manifest.json \
  --source-snapshot /tmp/swat4hcls_verify/frozen_inputs/wikidata_medical_source_snapshot_v2.json \
  --evidence-snapshot /tmp/swat4hcls_verify/frozen_inputs/wikipedia_evidence_snapshot_v1.json \
  --configuration wikipedia-only \
  --evidence-threshold 0.40 \
  --grounding-threshold 0.82 \
  --grounding-margin 0.12 \
  --split development \
  --run-id repro-dev-180 \
  --results-root /tmp/swat4hcls_repro \
  --seed 42 \
  --minilm-revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 \
  --biomedical-ner-revision not-used
```

This writes `summary.json`, `details.json`, and `provenance.trig` under `/tmp/swat4hcls_repro/medical-application/repro-dev-180/`, reproducing the exact automatic development totals (`180` frames, `18` source answers, `7` recovered frames, `16` system-accepted claims, and `38 / 115 / 2` terminal abstention states).

## Licensing and Attribution

- **Source code (`src/`, `scripts/`, `streamlit_app.py`):** Released under the [MIT License](LICENSE).
- **Path-explorer component (`third_party/murmuration/`):** Adapted under the [Murmuration MIT License](third_party/murmuration/LICENSE).
- **Medical demonstration bundle, review records, and provenance exports (`data/processed/swat2027/showcase/`):** Released under [CC BY-SA 4.0](paper/zenodo/ARTIFACT_LICENSE.txt). Wikipedia evidence sentences retain their source URLs and permanent revision IDs under Wikipedia's CC BY-SA terms; Wikidata structured statements originate from CC0 data.
