from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Any
from uuid import uuid4

from rdflib import Dataset, Graph, Literal, Namespace, RDF, URIRef, XSD

from .models import EvidenceRecord, GroundedClaim


PROV = Namespace("http://www.w3.org/ns/prov#")
LODQA = Namespace("urn:lodqa:")


@dataclass
class ProvenanceStore:
    session_id: str = field(default_factory=lambda: uuid4().hex)
    dataset: Dataset = field(default_factory=Dataset)

    @property
    def graph_uri(self) -> URIRef:
        return URIRef(f"urn:lodqa:session:{self.session_id}")

    @property
    def graph(self) -> Graph:
        return self.dataset.graph(self.graph_uri)

    def add_claim(
        self,
        claim: GroundedClaim,
        evidence_records: tuple[EvidenceRecord, ...],
    ) -> URIRef:
        if claim.status != "auto_confirmed" or not claim.object_uri:
            raise ValueError("Only auto-confirmed URI claims may be committed")
        graph = self.graph
        now = datetime.now(timezone.utc)
        claim_uri = URIRef(f"urn:lodqa:claim:{_claim_hash(claim)}")
        activity_uri = URIRef(f"urn:lodqa:activity:{uuid4().hex}")

        graph.add((URIRef(claim.subject_uri), URIRef(claim.predicate_uri), URIRef(claim.object_uri)))
        graph.add((claim_uri, RDF.type, PROV.Entity))
        graph.add((claim_uri, RDF.subject, URIRef(claim.subject_uri)))
        graph.add((claim_uri, RDF.predicate, URIRef(claim.predicate_uri)))
        graph.add((claim_uri, RDF.object, URIRef(claim.object_uri)))
        for aligned_uri in claim.aligned_object_uris:
            graph.add((claim_uri, LODQA.alignedObject, URIRef(aligned_uri)))
        graph.add((claim_uri, PROV.wasGeneratedBy, activity_uri))
        graph.add((claim_uri, PROV.generatedAtTime, Literal(now, datatype=XSD.dateTime)))
        graph.add((activity_uri, RDF.type, PROV.Activity))
        graph.add((activity_uri, PROV.endedAtTime, Literal(now, datatype=XSD.dateTime)))

        evidence_by_id = {record.evidence_id: record for record in evidence_records}
        for evidence_id in claim.evidence_ids:
            record = evidence_by_id[evidence_id]
            evidence_uri = URIRef(f"urn:lodqa:evidence:{evidence_id}")
            graph.add((evidence_uri, RDF.type, PROV.Entity))
            graph.add((evidence_uri, PROV.wasDerivedFrom, URIRef(record.source_uri)))
            graph.add((evidence_uri, LODQA.sourceVersion, Literal(record.source_version)))
            graph.add((evidence_uri, LODQA.sentence, Literal(record.sentence)))
            graph.add((claim_uri, PROV.wasDerivedFrom, evidence_uri))
            graph.add((activity_uri, PROV.used, evidence_uri))
        return claim_uri

    def serialize_trig(self) -> str:
        return self.dataset.serialize(format="trig")

    def serialize_turtle(self) -> str:
        return self.graph.serialize(format="turtle")

    def to_provenance_json(self) -> dict[str, Any]:
        claims = []
        for claim_uri in self.graph.subjects(RDF.type, PROV.Entity):
            subject = self.graph.value(claim_uri, RDF.subject)
            predicate = self.graph.value(claim_uri, RDF.predicate)
            obj = self.graph.value(claim_uri, RDF.object)
            if not all((subject, predicate, obj)):
                continue
            evidence = [str(value) for value in self.graph.objects(claim_uri, PROV.wasDerivedFrom)]
            generated = self.graph.value(claim_uri, PROV.generatedAtTime)
            claims.append(
                {
                    "claim_id": str(claim_uri),
                    "subject_uri": str(subject),
                    "predicate_uri": str(predicate),
                    "object_uri": str(obj),
                    "aligned_object_uris": sorted(
                        str(value)
                        for value in self.graph.objects(claim_uri, LODQA.alignedObject)
                    ),
                    "evidence_entities": evidence,
                    "generated_at": str(generated) if generated else None,
                }
            )
        return {
            "schema_version": "provenance-json-v1",
            "named_graph": str(self.graph_uri),
            "prov_o_terms": [
                "prov:Entity",
                "prov:Activity",
                "prov:wasDerivedFrom",
                "prov:wasGeneratedBy",
                "prov:generatedAtTime",
                "prov:endedAtTime",
            ],
            "lodqa_terms": ["lodqa:alignedObject"],
            "claims": sorted(claims, key=lambda item: item["claim_id"]),
        }

    def serialize_json(self) -> str:
        return json.dumps(self.to_provenance_json(), ensure_ascii=False, indent=2)


def verify_staged_query(
    sparql: str,
    source_triples: tuple[tuple[str, str, str], ...],
    staged_claim: GroundedClaim,
    answer_variable: str,
) -> tuple[str, ...]:
    """Re-run the complete query against a minimal source slice plus one staged edge."""

    if staged_claim.status != "auto_confirmed" or not staged_claim.object_uri:
        return ()
    graph = Graph()
    for subject, predicate, obj in source_triples:
        graph.add((URIRef(subject), URIRef(predicate), URIRef(obj)))
    graph.add(
        (
            URIRef(staged_claim.subject_uri),
            URIRef(staged_claim.predicate_uri),
            URIRef(staged_claim.object_uri),
        )
    )
    rows = graph.query(sparql)
    values = []
    for row in rows:
        binding = row.asdict().get(answer_variable)
        if binding is not None:
            values.append(str(binding))
    return tuple(dict.fromkeys(values))


def _claim_hash(claim: GroundedClaim) -> str:
    payload = "\0".join(
        (claim.subject_uri, claim.predicate_uri, claim.object_uri or "", *claim.evidence_ids)
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]
