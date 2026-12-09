from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import unquote

from rdflib import Graph, OWL, RDF, RDFS, URIRef

from .models import RelationProfile


ONTOLOGY_INDEX_SCHEMA = "ontology-index-v1"
_PROPERTY_TYPES = {
    RDF.Property,
    OWL.ObjectProperty,
    OWL.DatatypeProperty,
    OWL.AnnotationProperty,
}

_TYPE_TOKEN_ALIASES = {
    "movie": "film",
    "movies": "film",
    "tv": "television",
}
_ANSWER_CUE_STOPS = {
    "are",
    "at",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "from",
    "had",
    "has",
    "have",
    "in",
    "is",
    "of",
    "on",
    "should",
    "was",
    "were",
    "will",
    "with",
    "would",
}


def _singular_tokens(value: str) -> tuple[str, ...]:
    tokens = []
    for token in re.findall(r"[a-z0-9]+", value.casefold()):
        if token in _TYPE_TOKEN_ALIASES:
            tokens.append(_TYPE_TOKEN_ALIASES[token])
            continue
        if len(token) > 4 and token.endswith("ies"):
            token = f"{token[:-3]}y"
        elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tuple(tokens)


def _answer_cue_tokens(question: str) -> tuple[str, ...]:
    raw_tokens = tuple(re.findall(r"[a-z0-9]+", question.casefold()))
    starts = [
        index + 1
        for index, token in enumerate(raw_tokens)
        if token in {"what", "which", "all"}
    ]
    if not starts:
        return _singular_tokens(question)
    cue = []
    for token in raw_tokens[starts[0] :]:
        if token in _ANSWER_CUE_STOPS:
            break
        cue.extend(_singular_tokens(token))
    return tuple(cue or _singular_tokens(question))


@dataclass(frozen=True)
class OntologyIndex:
    snapshot_id: str
    source_id: str
    source_uri: str
    source_sha256: str
    profiles: tuple[RelationProfile, ...]
    class_parents: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": ONTOLOGY_INDEX_SCHEMA,
            "snapshot_id": self.snapshot_id,
            "source_id": self.source_id,
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "profiles": [profile.to_dict() for profile in self.profiles],
            "class_parents": {
                key: list(values) for key, values in sorted(self.class_parents.items())
            },
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "OntologyIndex":
        if value.get("schema_version") != ONTOLOGY_INDEX_SCHEMA:
            raise ValueError("Unsupported ontology index schema")
        return cls(
            snapshot_id=str(value["snapshot_id"]),
            source_id=str(value["source_id"]),
            source_uri=str(value["source_uri"]),
            source_sha256=str(value["source_sha256"]),
            profiles=tuple(
                RelationProfile.from_dict(item) for item in value.get("profiles", [])
            ),
            class_parents={
                str(key): tuple(values)
                for key, values in (value.get("class_parents", {}) or {}).items()
            },
        )

    @classmethod
    def load(cls, path: Path) -> "OntologyIndex":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def is_type_compatible(self, entity_types: tuple[str, ...], target: str | None) -> bool:
        if not target or not entity_types:
            return True
        return any(self.is_subclass(entity_type, target) for entity_type in entity_types)

    def profile(
        self,
        predicate_uri: str,
        *,
        allow_uri_fallback: bool = False,
    ) -> RelationProfile | None:
        profile = next(
            (
                item
                for item in self.profiles
                if item.predicate_uri == predicate_uri
            ),
            None,
        )
        if profile is not None or not allow_uri_fallback:
            return profile
        if not predicate_uri.startswith(
            (
                "http://dbpedia.org/ontology/",
                "http://dbpedia.org/property/",
            )
        ):
            return None
        local_name = unquote(predicate_uri.rsplit("/", 1)[-1])
        label = " ".join(
            re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", local_name)
            .replace("_", " ")
            .replace("-", " ")
            .split()
        )
        if not label:
            return None
        return RelationProfile(
            predicate_uri=predicate_uri,
            labels=(("en", label),),
            comments=(),
            domain_uri=None,
            range_uri=None,
            ontology_snapshot_id=self.snapshot_id,
            ontology_id=f"{self.source_id}:uri-local-name-fallback",
            source_adapter_id="dbpedia",
        )

    def is_subclass(self, child: str, parent: str) -> bool:
        if child == parent:
            return True
        seen: set[str] = set()
        pending = [child]
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            direct = self.class_parents.get(current, ())
            if parent in direct:
                return True
            pending.extend(direct)
        return False

    def infer_answer_type(
        self,
        question: str,
        *,
        excluded_entity_label: str | None = None,
    ) -> str | None:
        """Infer a DBpedia class from generic wh/type wording.

        Class candidates come only from the versioned ontology index. The two
        wh-word fallbacks are query-shape semantics, not predicate-specific rules.
        """

        type_context = question
        if excluded_entity_label:
            type_context = re.sub(
                re.escape(excluded_entity_label),
                " ",
                type_context,
                flags=re.IGNORECASE,
            )
        question_tokens = _singular_tokens(type_context)
        if "who" in question_tokens or "whom" in question_tokens:
            person = "http://dbpedia.org/ontology/Person"
            return person if person in self.class_parents else None
        if "where" in question_tokens:
            place = "http://dbpedia.org/ontology/Place"
            return place if place in self.class_parents else None

        cue_tokens = _answer_cue_tokens(type_context)
        cue_set = set(cue_tokens)
        candidates = []
        for class_uri in self.class_parents:
            local_name = unquote(class_uri.rsplit("/", 1)[-1])
            class_tokens = _singular_tokens(
                re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", local_name)
            )
            if not class_tokens or class_tokens[-1] not in cue_set:
                continue
            matched = len(set(class_tokens) & cue_set)
            exact = int(set(class_tokens).issubset(cue_set))
            candidates.append(
                (
                    exact,
                    matched / len(set(class_tokens)),
                    matched,
                    len(class_tokens),
                    len(local_name),
                    class_uri,
                )
            )
        if not candidates:
            return None
        return max(candidates)[-1]


def build_ontology_index(
    source_path: Path,
    *,
    source_id: str,
    source_uri: str,
) -> OntologyIndex:
    source_bytes = source_path.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    snapshot_id = f"{source_id}-{source_sha256[:12]}"

    graph = Graph()
    graph.parse(data=source_bytes, format=_guess_format(source_path))

    properties = {
        subject
        for property_type in _PROPERTY_TYPES
        for subject in graph.subjects(RDF.type, property_type)
        if isinstance(subject, URIRef)
    }
    properties.update(
        subject
        for predicate in (RDFS.domain, RDFS.range, OWL.equivalentProperty)
        for subject in graph.subjects(predicate=predicate)
        if isinstance(subject, URIRef)
    )

    profiles = []
    for subject in sorted(properties, key=str):
        labels = _language_literals(graph, subject, RDFS.label)
        comments = _language_literals(graph, subject, RDFS.comment)
        domains = sorted(str(value) for value in graph.objects(subject, RDFS.domain) if isinstance(value, URIRef))
        ranges = sorted(str(value) for value in graph.objects(subject, RDFS.range) if isinstance(value, URIRef))
        equivalent = sorted(
            str(value)
            for value in graph.objects(subject, OWL.equivalentProperty)
            if isinstance(value, URIRef)
        )
        profiles.append(
            RelationProfile(
                predicate_uri=str(subject),
                labels=labels,
                comments=comments,
                domain_uri=domains[0] if domains else None,
                range_uri=ranges[0] if ranges else None,
                equivalent_properties=tuple(equivalent),
                ontology_snapshot_id=snapshot_id,
                ontology_id=source_id,
                source_adapter_id="dbpedia",
            )
        )

    class_parents: dict[str, tuple[str, ...]] = {}
    for child in set(graph.subjects(predicate=RDFS.subClassOf)):
        if not isinstance(child, URIRef):
            continue
        parents = sorted(
            str(parent)
            for parent in graph.objects(child, RDFS.subClassOf)
            if isinstance(parent, URIRef)
        )
        if parents:
            class_parents[str(child)] = tuple(parents)

    return OntologyIndex(
        snapshot_id=snapshot_id,
        source_id=source_id,
        source_uri=source_uri,
        source_sha256=source_sha256,
        profiles=tuple(profiles),
        class_parents=class_parents,
    )


def write_ontology_artifacts(
    index: OntologyIndex,
    index_path: Path,
    manifest_path: Path,
) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = index.to_dict()
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    index_path.write_bytes(encoded)
    manifest = {
        "schema_version": "ontology-manifest-v1",
        "snapshot_id": index.snapshot_id,
        "source_id": index.source_id,
        "source_uri": index.source_uri,
        "source_sha256": index.source_sha256,
        "index_path": str(index_path),
        "index_sha256": hashlib.sha256(encoded).hexdigest(),
        "profile_count": len(index.profiles),
        "class_count": len(index.class_parents),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _language_literals(graph: Graph, subject: URIRef, predicate: URIRef) -> tuple[tuple[str, str], ...]:
    values = {
        (str(value.language or ""), str(value))
        for value in graph.objects(subject, predicate)
    }
    return tuple(sorted(values, key=lambda item: (item[0] != "en", item[0], item[1])))


def _guess_format(path: Path) -> str:
    suffix = path.suffix.casefold()
    if suffix in {".ttl", ".turtle"}:
        return "turtle"
    if suffix in {".nt"}:
        return "nt"
    return "xml"
