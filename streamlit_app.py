from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from threading import RLock
import sys
from urllib.parse import unquote, urlparse

import requests
import streamlit as st


ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from lodqa.browser_storage_component import load_browser_state, save_browser_state  # noqa: E402
from lodqa.demo_session import browser_state_matches_artifact, versioned_browser_payload  # noqa: E402
from lodqa.factory import OntologyPipelineConfig, create_ontology_pipeline  # noqa: E402
from lodqa.models import AnswerSet, GraphFact  # noqa: E402
from lodqa.murmuration_component import render_path_explorer  # noqa: E402
from lodqa.showcase import ShowcaseBundle, ShowcaseCase, load_showcase_bundle  # noqa: E402
from lodqa.story_graph import StoryGraph, StoryGraphError, StoryGraphService  # noqa: E402


LOGGER = logging.getLogger(__name__)
BUNDLE_PATH = ROOT / "data/processed/swat2027/showcase/showcase_bundle.json"
MANIFEST_PATH = BUNDLE_PATH.parent / "manifest.json"
PUBLIC_ARTIFACT_PATH = BUNDLE_PATH.parent / "swat4hcls2027_public_artifact.zip"
ONTOLOGY_PATH = ROOT / "data/processed/swat2027/ontology/dbpedia_2016-10_index.json"
ACCEPTANCE_PATH = ROOT / "data/processed/swat2027/qald/evidence_acceptance_model_v9.json"
BROWSER_STORAGE_VERSION = 4
BROWSER_STORAGE_KEY = "query-time-kg-augmentation:generic-session:v4"
PIPELINE_LOCK = RLock()
ENABLE_BROWSER_STORAGE = os.getenv("LODQA_DISABLE_BROWSER_STORAGE") != "1"
ENABLE_GRAPH_COMPONENT = os.getenv("LODQA_DISABLE_GRAPH_COMPONENT") != "1"

LIVE_EXAMPLES = {
    "Custom input": {"mode": "Natural-language question", "question": "", "entity_uri": "", "sparql": ""},
    "Medical identifier · Alzheimer's disease": {
        "mode": "Natural-language question",
        "question": "What is the DiseasesDB identifier of Alzheimer's disease?",
        "entity_uri": "http://dbpedia.org/resource/Alzheimer%27s_disease",
        "sparql": "",
    },
    "Reverse one-hop · River flowing into the Dead Sea": {
        "mode": "SPARQL query",
        "question": "Which river has its mouth in the Dead Sea?",
        "entity_uri": "",
        "sparql": (
            "SELECT DISTINCT ?answer WHERE {\n"
            "  ?answer <http://dbpedia.org/ontology/riverMouth> "
            "<http://dbpedia.org/resource/Dead_Sea> .\n}"
        ),
    },
    "Two-hop · Awards won by a film director": {
        "mode": "SPARQL query",
        "question": "What awards did the director of The Haunted House win?",
        "entity_uri": "",
        "sparql": (
            "SELECT DISTINCT ?answer WHERE {\n"
            "  <http://dbpedia.org/resource/The_Haunted_House_(1929_film)> "
            "<http://dbpedia.org/ontology/director> ?mid .\n"
            "  ?mid <http://dbpedia.org/ontology/award> ?answer .\n}"
        ),
    },
    "Live SPARQL recovery · Legionnaires' disease treatment": {
        "mode": "SPARQL query",
        "question": "Which antibiotics are listed as treatment for Legionnaires' disease?",
        "entity_uri": "",
        "sparql": (
            "SELECT DISTINCT ?answer WHERE {\n"
            "  <http://dbpedia.org/resource/Legionnaires%27_disease> "
            "<http://dbpedia.org/property/treatment> ?answer .\n}"
        ),
    },
}

SHOWCASE_EXAMPLES = {
    "Reproducible medical example · Alzheimer's disease symptom": "alzheimer-baseline-symptom",
    "Reproducible medical example · Dysautonomia diagnostic examination": "medical-001-diagnostic_examination",
    "Reproducible medical example · Dysautonomia treatment": "medical-001-treatment",
    "Reproducible medical example · Heterotopic ossification treatment": "medical-004-treatment",
    "Reproducible medical example · Stroke symptom": "medical-010-symptom",
    "Reproducible medical example · Cholera treatment": "medical-013-treatment",
    "Reproducible medical example · Malignant histiocytosis symptom": "medical-042-symptom",
    "Reproducible medical example · Conservative abstention": "dysautonomia-safe-abstention",
}

STATUS_TEXT = {
    "baseline_answer": ("Existing KG answer", "info", "The source KG returned an answer, so external evidence retrieval was not invoked."),
    "recovered": ("System gates passed", "success", "This RDF claim passed the evidence and grounding gates after an empty source-KG result. This is not human fact verification."),
    "review_required": ("Review required", "warning", "The evidence or URI candidates did not converge, so no automatic claim was created."),
    "no_evidence": ("No evidence", "warning", "No evidence explicitly supporting the relation was found within the current retrieval scope."),
    "ungrounded": ("URI unresolved", "warning", "A candidate expression was found, but a safe entity URI could not be confirmed."),
    "source_error": ("External source error", "error", "The source KG or evidence source did not respond. The system does not silently substitute a frozen example."),
    "unsupported": ("Unsupported query", "warning", "The query is outside the supported forward/reverse one-hop or restricted two-hop scope."),
}


st.set_page_config(
    page_title="Query-Time Knowledge Graph Augmentation",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner=False)
def load_live_pipeline():
    return create_ontology_pipeline(
        OntologyPipelineConfig(
            ontology_index=ONTOLOGY_PATH,
            planner_mode="lexical",
            mapping_threshold=0.0,
            enable_semantic_evidence=False,
            evidence_acceptance_model=ACCEPTANCE_PATH,
            enable_medlineplus=True,
            enable_biomedical_ner=False,
            timeout_sec=12,
        )
    )


@st.cache_resource(show_spinner=False)
def load_showcase() -> ShowcaseBundle:
    return load_showcase_bundle(BUNDLE_PATH, MANIFEST_PATH)


@st.cache_data(show_spinner=False)
def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@st.cache_data(ttl=600, max_entries=16, show_spinner=False)
def current_wikipedia_revision(source_uri: str) -> dict[str, str]:
    parsed = urlparse(source_uri)
    if parsed.hostname != "en.wikipedia.org" or not parsed.path.startswith("/wiki/"):
        return {"status": "unsupported"}
    title = unquote(parsed.path.removeprefix("/wiki/")).replace("_", " ")
    try:
        response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "prop": "revisions",
                "rvprop": "ids|timestamp",
                "titles": title,
                "format": "json",
                "formatversion": "2",
            },
            headers={"User-Agent": "LODQA-SWAT4HCLS-showcase/2.0"},
            timeout=6,
        )
        response.raise_for_status()
        revision = response.json()["query"]["pages"][0].get("revisions", [{}])[0]
        return {
            "status": "ok",
            "revision": str(revision.get("revid") or ""),
            "timestamp": str(revision.get("timestamp") or ""),
        }
    except (requests.RequestException, KeyError, IndexError, ValueError) as error:
        return {"status": "source_error", "message": str(error)}


def init_state() -> None:
    defaults = {
        "query_mode": "Natural-language question",
        "live_example": "Custom input",
        "question_input": "",
        "entity_uri_input": "",
        "sparql_input": "",
        "session_facts": [],
        "query_history": [],
        "active_showcase_case_id": "",
        "browser_state_loaded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def restore_browser_state() -> None:
    if not ENABLE_BROWSER_STORAGE:
        st.session_state.browser_state_loaded = True
        return
    if st.session_state.browser_state_loaded:
        return
    loaded = getattr(load_browser_state(BROWSER_STORAGE_KEY), "loaded", None)
    if loaded is None:
        return
    try:
        if browser_state_matches_artifact(
            loaded,
            schema_version=BROWSER_STORAGE_VERSION,
            showcase_bundle_sha256=str(load_manifest()["bundle_sha256"]),
        ):
            inputs = loaded.get("inputs") or {}
            restored_mode = str(inputs.get("query_mode") or "Natural-language question")
            st.session_state.query_mode = {
                "자연어 질문": "Natural-language question",
                "SPARQL 질의": "SPARQL query",
            }.get(restored_mode, restored_mode)
            st.session_state.question_input = str(inputs.get("question") or "")
            st.session_state.entity_uri_input = str(inputs.get("entity_uri") or "")
            st.session_state.sparql_input = str(inputs.get("sparql") or "")
            st.session_state.session_facts = [
                GraphFact.from_dict(item) for item in (loaded.get("graph_facts") or [])
            ][:200]
    except (KeyError, TypeError, ValueError):
        LOGGER.warning("Ignoring invalid browser-persisted state.")
    st.session_state.browser_state_loaded = True
    st.rerun()


def browser_state_payload() -> dict:
    return versioned_browser_payload(
        schema_version=BROWSER_STORAGE_VERSION,
        showcase_bundle_sha256=str(load_manifest()["bundle_sha256"]),
        inputs={
            "query_mode": st.session_state.query_mode,
            "question": st.session_state.question_input,
            "entity_uri": st.session_state.entity_uri_input,
            "sparql": st.session_state.sparql_input,
        },
        graph_facts=[fact.to_dict() for fact in st.session_state.session_facts[:200]],
    )


def apply_live_example() -> None:
    showcase_case_id = SHOWCASE_EXAMPLES.get(st.session_state.live_example)
    if showcase_case_id:
        case = load_showcase().case(showcase_case_id)
        st.session_state.query_mode = "Natural-language question"
        st.session_state.question_input = case.question
        st.session_state.entity_uri_input = str(case.disease.get("dbpedia_uri") or "")
        st.session_state.sparql_input = ""
        st.session_state.active_showcase_case_id = ""
        return
    example = LIVE_EXAMPLES[st.session_state.live_example]
    st.session_state.query_mode = example["mode"]
    st.session_state.question_input = example["question"]
    st.session_state.entity_uri_input = example["entity_uri"]
    st.session_state.sparql_input = example["sparql"]
    st.session_state.active_showcase_case_id = ""


def showcase_graph_facts(case: ShowcaseCase) -> list[GraphFact]:
    subject_uri = str(case.disease.get("wikidata_uri") or case.disease.get("dbpedia_uri") or "")
    predicate_uri = str(case.relation.get("predicate_uri") or "")
    if not subject_uri or not predicate_uri:
        return []
    subject_label = str(case.disease.get("label") or short_uri(subject_uri))
    predicate_label = str(case.relation.get("label") or short_uri(predicate_uri))
    facts: list[GraphFact] = []
    if case.kind == "baseline":
        for index, answer in enumerate(case.baseline.get("answers") or []):
            object_uri = str(answer.get("uri") or "")
            if not object_uri:
                continue
            facts.append(
                GraphFact(
                    fact_id=f"showcase-{case.case_id}-baseline-{index}",
                    subject_uri=subject_uri,
                    predicate_uri=predicate_uri,
                    object_uri=object_uri,
                    subject_label=subject_label,
                    predicate_label=predicate_label,
                    object_label=str(answer.get("label") or short_uri(object_uri)),
                    subject_type="disease",
                    object_type="medical_concept",
                    source_kind="source_kg",
                    source_uri=str(case.disease.get("wikipedia_uri") or subject_uri),
                    source_version=str(case.baseline.get("snapshot_id") or ""),
                    grounding_status="existing",
                    query_id=case.case_id,
                )
            )
        return facts

    evidence_by_id = {
        str(record.get("evidence_id")): record
        for record in case.evidence
        if record.get("evidence_id")
    }
    for index, claim in enumerate(case.claims):
        if claim.get("status") != "auto_confirmed" or not claim.get("object_uri"):
            continue
        evidence_ids = tuple(str(value) for value in claim.get("evidence_ids") or [])
        evidence = evidence_by_id.get(evidence_ids[0], {}) if evidence_ids else {}
        object_uri = str(claim["object_uri"])
        facts.append(
            GraphFact(
                fact_id=f"showcase-{case.case_id}-claim-{index}",
                subject_uri=subject_uri,
                predicate_uri=predicate_uri,
                object_uri=object_uri,
                subject_label=subject_label,
                predicate_label=predicate_label,
                object_label=str(claim.get("object_text") or short_uri(object_uri)),
                subject_type="disease",
                object_type="medical_concept",
                source_kind="augmentation",
                source_uri=str(evidence.get("source_uri") or case.disease.get("wikipedia_uri") or ""),
                source_version=str(evidence.get("source_version") or ""),
                retrieved_at=str(evidence.get("retrieved_at") or ""),
                evidence_ids=evidence_ids,
                grounding_status="auto_confirmed",
                query_id=case.case_id,
            )
        )
    return facts


def replay_showcase_case(case: ShowcaseCase) -> None:
    facts = {
        (fact.subject_uri, fact.predicate_uri, fact.object_uri, fact.source_kind): fact
        for fact in st.session_state.session_facts
    }
    for fact in showcase_graph_facts(case):
        facts[(fact.subject_uri, fact.predicate_uri, fact.object_uri, fact.source_kind)] = fact
    st.session_state.session_facts = list(facts.values())[-200:]
    st.session_state.active_showcase_case_id = case.case_id


def add_result(result: AnswerSet) -> None:
    history = list(st.session_state.query_history)
    history.append(result)
    st.session_state.query_history = history[-20:]
    facts = {
        (fact.subject_uri, fact.predicate_uri, fact.object_uri, fact.source_kind): fact
        for fact in st.session_state.session_facts
    }
    for fact in result.graph_facts:
        facts[(fact.subject_uri, fact.predicate_uri, fact.object_uri, fact.source_kind)] = fact
    st.session_state.session_facts = list(facts.values())[-200:]


def run_query() -> None:
    question = st.session_state.question_input.strip()
    if not question:
        st.warning("Enter an English question for relation interpretation and evidence retrieval.")
        return
    try:
        with st.spinner("Checking the ontology and evidence sources..."):
            pipeline = load_live_pipeline()
            with PIPELINE_LOCK:
                if st.session_state.query_mode == "SPARQL query":
                    sparql = st.session_state.sparql_input.strip()
                    if not sparql:
                        st.warning("Enter a SPARQL query.")
                        return
                    result = pipeline.recover_sparql(question, sparql)
                else:
                    entity_uri = st.session_state.entity_uri_input.strip() or None
                    result = pipeline.recover(question, entity_uri)
        add_result(result)
    except Exception as error:
        LOGGER.exception("General query execution failed")
        st.error(f"The query could not be executed. Check the external service or model status. ({type(error).__name__})")


def render_answer_set(result: AnswerSet) -> None:
    title, level, message = STATUS_TEXT.get(
        result.failure_state,
        (result.failure_state, "warning", "No status description is available."),
    )
    getattr(st, level)(f"{title} · {message}")
    metrics = st.columns(4)
    metrics[0].metric("hop", result.query_plan.hop_count)
    metrics[1].metric("Existing answers", len(result.baseline_answers))
    metrics[2].metric("Final URIs", len(result.final_uris))
    metrics[3].metric("Graph facts", len(result.graph_facts))
    if result.final_uris:
        st.markdown("#### Answer URIs")
        for uri in result.final_uris:
            st.markdown(f"- [{short_uri(uri)}]({uri})")
    plan_tab, evidence_tab, provenance_tab = st.tabs(("Query plan", "Evidence and URIs", "RDF and trace"))
    with plan_tab:
        if result.query_plan.supported:
            rows = []
            for index, pattern in enumerate(result.query_plan.patterns):
                rows.append(
                    {
                        "Step": index + 1,
                        "Direction": result.query_plan.directions[index],
                        "Subject": pattern.subject,
                        "Predicate": pattern.predicate,
                        "Object": pattern.obj,
                    }
                )
            st.dataframe(rows, hide_index=True, width="stretch")
            st.caption(
                f"mapping score {result.query_plan.mapping_score:.3f} · "
                f"path confidence {result.query_plan.path_confidence:.3f} · source {result.query_plan.source}"
            )
            if result.query_plan.alternatives:
                with st.expander("Alternative relation/path candidates"):
                    st.json(result.query_plan.to_dict()["alternatives"])
        else:
            st.warning(f"Reason for abstention: {result.query_plan.unsupported_reason or 'unknown'}")
    with evidence_tab:
        if not result.evidence:
            st.info("The KG already returned an answer, or no acceptable external evidence was found.")
        else:
            st.caption(
                "An evidence record preserves the source sentence, source, and revision. "
                "Preserving it does not establish medical correctness, currency, completeness, or clinical validation."
            )
        for index, record in enumerate(result.evidence, start=1):
            with st.expander(f"Evidence {index} · {record.candidate_surface or 'no candidate'}", expanded=index == 1):
                st.markdown(f"> {record.sentence}")
                st.markdown(f"[Open source]({record.source_uri}) · revision `{record.source_version or 'not recorded'}`")
                st.caption(f"Retrieval method: {record.retrieval_method or 'not recorded'}")
        if result.claims:
            st.markdown("#### Claim decisions")
            for claim in result.claims:
                if claim.status == "auto_confirmed":
                    icon = "⚙️"
                    status_label = "system gates passed (auto_confirmed) · not human verification"
                else:
                    icon = "⏸️"
                    status_label = claim.status
                st.markdown(
                    f"{icon} `{short_uri(claim.predicate_uri)}` → "
                    f"**{claim.answer_text or claim.object_text or 'unresolved'}** · {status_label}"
                )
                if claim.rejection_reason:
                    st.caption(f"Reason for abstention: {claim.rejection_reason}")
    with provenance_tab:
        st.json([fact.to_dict() for fact in result.graph_facts])
        with st.expander("Stage-by-stage execution trace"):
            st.json(list(result.stage_trace))
        st.download_button(
            "Download this result as JSON",
            json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
            file_name="query-result.json",
            mime="application/json",
        )


def render_query_tab() -> None:
    st.subheader("Run a natural-language or SPARQL query")
    st.write(
        "The system selects a relation or path from DBpedia ontology labels, comments, domains, and ranges "
        "instead of relying on case-specific rules. Questions and source evidence are currently English-centric."
    )
    st.selectbox(
        "Choose an example or enter your own query",
        options=["Custom input", *SHOWCASE_EXAMPLES, *list(LIVE_EXAMPLES)[1:]],
        key="live_example",
        on_change=apply_live_example,
    )
    showcase_case_id = SHOWCASE_EXAMPLES.get(st.session_state.live_example)
    if showcase_case_id:
        case = load_showcase().case(showcase_case_id)
        st.info(
            "This reproducible medical example is replayed without external services. Its result and verified RDF facts "
            "are added to the session graph explorer below."
        )
        st.markdown(f"**Example question:** {case.question}")
        if st.button("Run first-author-reviewed medical example", type="primary", width="stretch"):
            replay_showcase_case(case)
        if st.session_state.active_showcase_case_id == case.case_id:
            st.divider()
            render_showcase_case(case)
        return

    st.caption(
        "Live input runs an experimental DBpedia prototype using lightweight lexical relation planning and "
        "conservative abstention criteria to avoid injecting unsupported triples, so arbitrary custom questions "
        "frequently return empty or abstained results. To reliably inspect recovery and abstention behavior, "
        "run the reproducible medical examples (or verified presets) above first."
    )
    st.radio("Input mode", ("Natural-language question", "SPARQL query"), horizontal=True, key="query_mode")
    st.text_input(
        "English question",
        key="question_input",
        placeholder="Example: What is the DiseasesDB identifier of Alzheimer's disease?",
        help="Used for natural-language relation planning or evidence ranking for a SPARQL result.",
    )
    if st.session_state.query_mode == "Natural-language question":
        with st.expander("Optional · Exact DBpedia entity URI"):
            st.text_input(
                "DBpedia entity URI",
                key="entity_uri_input",
                placeholder="http://dbpedia.org/resource/Alzheimer%27s_disease",
                help="Leave blank to identify the central entity with Spotlight and DBpedia Lookup.",
            )
    else:
        st.text_area(
            "SPARQL",
            key="sparql_input",
            height=180,
            help="Supports PREFIX declarations, forward/reverse one-hop, connected two-hop, and simple rdf:type constraints.",
        )
    if st.button("Run query", type="primary", width="stretch"):
        run_query()
    if st.session_state.query_history:
        st.divider()
        st.markdown("### Latest result")
        result = st.session_state.query_history[-1]
        st.caption(f"Question: {result.question}")
        render_answer_set(result)
    else:
        st.info("Run a query to inspect answers, the relation/path plan, evidence, URIs, and graph facts together.")


def render_graph_tab() -> None:
    st.subheader("Explore relationships in this session")
    st.caption(
        "This view applies Murmuration's RDF path-exploration idea to general provenance-bearing facts. "
        "Unverified candidates and abstained results are not added to the graph."
    )
    st.link_button("Murmuration source and MIT license", "https://github.com/chrdebru/murmuration")
    facts: list[GraphFact] = st.session_state.session_facts
    if not facts:
        st.info("First run a query with a verified URI edge in the Query and augmentation tab.")
        return
    graph = StoryGraphService().build_fact_graph(facts)
    predicate_options = sorted({link.predicate for link in graph.links})
    node_type_options = sorted({node.kind for node in graph.nodes})
    source_options = sorted(
        {str(link.provenance.get("source_kind") or "source_kg") for link in graph.links}
    )
    col1, col2, col3 = st.columns(3)
    predicates = col1.multiselect("Predicate filter", predicate_options, default=predicate_options, format_func=short_uri)
    node_types = col2.multiselect("Node types", node_type_options, default=node_type_options)
    source_kinds = col3.multiselect(
        "Fact sources",
        source_options,
        default=source_options,
        format_func=lambda value: "Existing source KG" if value == "source_kg" else "Evidence-based augmentation",
    )
    filtered = graph.filter(predicates=predicates, node_types=node_types, source_kinds=source_kinds)
    if not filtered.links:
        st.warning("No edges match the current filters.")
        return
    labels = {node.id: node.label for node in filtered.nodes}
    selectable = sorted(filtered.nodes, key=lambda node: node.label.casefold())
    selected = st.multiselect(
        "Entities to compare (up to 20)",
        options=[node.id for node in selectable],
        default=[node.id for node in selectable[: min(6, len(selectable))]],
        format_func=lambda uri: labels.get(uri, short_uri(uri)),
        max_selections=20,
    )
    depth = st.selectbox("Maximum exploration depth", (1, 2, 3), index=2)
    paths = ()
    highlighted: list[str] = []
    if len(selected) >= 2:
        try:
            exploration = StoryGraphService(max_depth=depth).explore(filtered, selected)
            paths = exploration.paths
            if paths:
                path_index = st.selectbox(
                    "Relationship path to highlight",
                    options=list(range(len(paths))),
                    format_func=lambda index: " → ".join(
                        labels.get(node, short_uri(node)) for node in paths[index].node_ids
                    ),
                )
                highlighted = list(paths[path_index].link_claim_ids)
            else:
                st.info("No path between the selected entities was found at the current depth.")
        except StoryGraphError as error:
            st.warning(str(error))
    else:
        st.info("Select at least two entities to explore paths.")
    payload = filtered.to_component_data()
    selected_component = None
    if ENABLE_GRAPH_COMPONENT:
        try:
            selected_component = render_path_explorer(
                payload["nodes"],
                payload["links"],
                selected_ids=selected,
                highlighted_claim_ids=highlighted,
                key="generic-session-path-explorer",
            )
        except ValueError as error:
            LOGGER.warning("Graph component initialization failed: %s", error)
            st.warning("The graph component could not be loaded, so structured data is shown instead.")
            st.json(payload)
    else:
        st.json(payload)
    selection = getattr(selected_component, "selected", None)
    if selection:
        render_graph_selection(filtered, selection)
    left, right = st.columns(2)
    left.download_button(
        "Download session graph as JSON",
        json.dumps([fact.to_dict() for fact in facts], ensure_ascii=False, indent=2),
        file_name="session-graph.json",
        mime="application/json",
        width="stretch",
    )
    right.download_button(
        "Download session graph as TriG",
        session_trig(facts),
        file_name="session-graph.trig",
        mime="application/trig",
        width="stretch",
    )
    if st.button("Clear current session graph"):
        st.session_state.session_facts = []
        st.session_state.query_history = []
        st.rerun()


def render_graph_selection(graph: StoryGraph, selection: dict) -> None:
    if selection.get("kind") == "node":
        node = next((item for item in graph.nodes if item.id == selection.get("id")), None)
        if node:
            st.markdown(f"**Selected entity:** [{node.label}]({node.id}) · `{node.kind}`")
        return
    link_item = next(
        (item for item in graph.links if item.claim_id == selection.get("claim_id")),
        None,
    )
    if link_item:
        st.markdown(f"**Selected relation:** `{short_uri(link_item.predicate)}`")
        st.json(link_item.provenance)


def session_trig(facts: list[GraphFact]) -> str:
    lines = ["@prefix prov: <http://www.w3.org/ns/prov#> .", "", "<urn:lodqa:session-graph> {"]
    for fact in facts:
        lines.append(f"  <{fact.subject_uri}> <{fact.predicate_uri}> <{fact.object_uri}> .")
        lines.append(f"  <urn:lodqa:{fact.fact_id}> a prov:Entity ;")
        lines.append(f"    prov:wasDerivedFrom <{fact.source_uri or fact.subject_uri}> .")
    lines.append("}")
    return "\n".join(lines) + "\n"


def render_showcase_case(case: ShowcaseCase) -> None:
    st.markdown(f"### {case.title}")
    st.markdown(f"**Question:** {case.question}")
    status = {"baseline": "Existing KG answer", "recovered": "Evidence-based augmentation", "abstained": "Conservative abstention"}[case.kind]
    st.info(f"Recorded status: {status}")
    disease = case.disease
    st.markdown(
        " · ".join(
            link(label, disease.get(key))
            for label, key in (("DBpedia", "dbpedia_uri"), ("Wikipedia", "wikipedia_uri"), ("Wikidata", "wikidata_uri"))
        )
    )
    baseline = case.baseline
    with st.expander("1. Source KG query", expanded=True):
        st.code(str(baseline.get("query") or ""), language="sparql")
        answers = baseline.get("answers") or []
        if answers:
            for answer in answers:
                st.markdown(f"- {link(str(answer.get('label') or 'answer'), answer.get('uri'))}")
        else:
            st.warning("The recorded source-KG result is empty, so evidence recovery was invoked.")
    with st.expander("2. Evidence and URIs", expanded=True):
        if not case.evidence:
            st.info("An existing answer was available, so external evidence retrieval was not invoked.")
        for record in case.evidence:
            st.markdown(f"> {record.get('sentence', '')}")
            st.markdown(f"[Open source]({record.get('source_uri')}) · revision `{record.get('source_version') or 'not recorded'}`")
        if case.evidence:
            st.caption(
                "The preserved source sentence is an evidence record for tracing claim provenance; "
                "it does not establish medical correctness or clinical validation."
            )
        for claim in case.claims:
            claim_status = str(claim.get("status") or "unknown")
            if (
                claim_status == "auto_confirmed"
                and case.review.get("first_author_status") == "verified"
            ):
                claim_status = "first-author strict pass (system status: auto_confirmed)"
            wikidata_link = (
                link("Wikidata URI", claim.get("object_uri"))
                if claim.get("object_uri")
                else "Wikidata URI unresolved"
            )
            aligned_links = [
                link("aligned DBpedia URI", uri)
                for uri in claim.get("aligned_object_uris") or []
            ]
            uri_links = " · ".join([wikidata_link, *aligned_links])
            st.markdown(
                f"- `{claim_status}` · {claim.get('object_text') or 'unresolved'} · {uri_links}"
            )
    trig = (BUNDLE_PATH.parent / str(case.provenance["trig_path"])).read_text(encoding="utf-8")
    provenance_json = (BUNDLE_PATH.parent / str(case.provenance["json_path"])).read_text(encoding="utf-8")
    left, right = st.columns(2)
    left.download_button("Download TriG", trig, file_name=f"{case.case_id}.trig", mime="application/trig", width="stretch")
    right.download_button("Download provenance JSON", provenance_json, file_name=f"{case.case_id}.json", mime="application/json", width="stretch")
    if case.review.get("first_author_status") == "pending":
        st.warning("First-author evidence/URI review is not complete for this case. Do not interpret it as a performance or accuracy claim.")
    elif case.review.get("first_author_status") == "verified":
        st.success(
            "The displayed recovery claims passed the automatic system gates and the first-author review of "
            "evidence support and Wikidata/DBpedia URI identity. This is single-author development quality control, "
            "not a performance sample."
        )
    for limitation in case.limitations:
        st.caption(f"• {limitation}")


def render_scope_tab() -> None:
    st.subheader("Research scope and interpretation boundaries")
    st.markdown(
        """
- The core system is an ontology-driven prototype, not a rule set fixed to a particular disease or `birthPlace`.
- It interprets a natural-language question or supported SPARQL as a relation/path and queries the source KG first.
- External evidence recovery runs only when the source-KG result is completely empty.
- `auto_confirmed` is a system status assigned after the configured evidence and grounding gates pass; it is not human fact verification.
- Frozen medical runs use a relation-semantic guard, evidence score ≥ 0.40, grounding score ≥ 0.82, and candidate margin ≥ 0.12.
- `first-author strict pass` is a separate post-run review approving evidence support and both Wikidata and DBpedia URI identity.
- Current human review is single-first-author development quality control, not an independent two-annotator evaluation.
- An evidence record preserves a sentence, source, and revision; it does not establish medical correctness, currency, completeness, or clinical validation.
- The supported scope is forward/reverse one-hop and restricted two-hop queries with exactly one missing edge.
- Open-domain generalization of relation/path planning is not yet established, and abstention is part of system behavior.
- The medical showcase is a SWAT4HCLS application case, not medical advice, diagnosis, treatment recommendation, or clinical truth validation.
"""
    )
    st.markdown("#### Two execution modes in the query interface")
    st.dataframe(
        [
            {"Mode": "Live query", "Purpose": "Run the general pipeline", "External dependencies": "DBpedia, Wikipedia (optional MedlinePlus adapter disabled in demo)", "Result": "Experimental result at the time of execution"},
            {"Mode": "Reviewed medical example", "Purpose": "Reproducible poster demonstration for query and graph exploration", "External dependencies": "None", "Result": "Frozen artifact replay and session RDF accumulation"},
        ],
        hide_index=True,
        width="stretch",
    )
    st.markdown("#### Public reproducibility artifact")
    st.write(
        "Download the showcase bundle, SHA-256 manifest, first-author decisions, and per-case PROV-O TriG and "
        "provenance JSON summaries in one archive."
    )
    st.download_button(
        "Download the SWAT4HCLS public artifact",
        PUBLIC_ARTIFACT_PATH.read_bytes(),
        file_name=PUBLIC_ARTIFACT_PATH.name,
        mime="application/zip",
        width="stretch",
    )


def short_uri(uri: str) -> str:
    return unquote(uri.rstrip("/").rsplit("/", 1)[-1].rsplit("#", 1)[-1]).replace("_", " ")


def link(label: str, uri: str | None) -> str:
    return f"[{label}]({uri})" if uri else f"{label}: unresolved"


def main() -> None:
    init_state()
    restore_browser_state()
    st.markdown(
        """
        <style>
        .block-container {padding-top: 3.25rem; max-width: 1220px;}
        [data-testid="stSidebar"] {background:#f5f8fb;}
        .hero {font-size:clamp(1.8rem, 3vw, 2.35rem);font-weight:760;line-height:1.35;margin:0 0 .35rem;padding-top:.15rem;overflow:visible;}
        .hero-accepted {font-size:0.98rem;color:#1f3a5f;font-weight:600;margin:0 0 .55rem;}
        .hero-copy {font-size:1.04rem;color:#475569;max-width:920px;margin-bottom:1rem;}
        </style>
        <div class="hero">Query-Time Knowledge Graph Augmentation</div>
        <div class="hero-accepted"><em>Accepted as a poster at SWAT4HCLS 2027</em></div>
        <div class="hero-copy">Query a source KG with natural language or SPARQL; when the result is empty, verify external evidence and URIs, add RDF claims, and explore relationships within the current session.</div>
        """,
        unsafe_allow_html=True,
    )
    st.warning("Research demonstration only. It does not provide medical advice, diagnosis, treatment recommendations, or clinical validation.")
    with st.sidebar:
        st.markdown("### System components")
        st.markdown("- General ontology relation/path planning\n- DBpedia source query\n- Wikipedia evidence (optional MedlinePlus adapter, extraction disabled in demo)\n- URI grounding and conservative abstention\n- Session RDF, PROV-O, and relationship exploration")
        st.markdown("[Source code (GitHub)](https://github.com/kubun0428/query-time-session-kg-augmentation)")
        st.caption("English questions recommended · English interface")
    query_tab, graph_tab, scope_tab = st.tabs(
        ("Query and augmentation", "Relationship explorer", "Research scope and limitations")
    )
    with query_tab:
        render_query_tab()
    with graph_tab:
        render_graph_tab()
    with scope_tab:
        render_scope_tab()
    if ENABLE_BROWSER_STORAGE and st.session_state.browser_state_loaded:
        save_browser_state(BROWSER_STORAGE_KEY, browser_state_payload())
    st.divider()
    st.caption("General ontology-driven prototype · HCLS application · evidence-preserving RDF · Murmuration-inspired path exploration")


if __name__ == "__main__":
    main()
