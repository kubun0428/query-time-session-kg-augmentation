from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .models import Triple, TriplePattern


@dataclass
class LocalGraph:
    triples: list[Triple] = field(default_factory=list)

    def add(self, triple: Triple) -> None:
        self.triples.append(triple)

    def query(self, patterns: tuple[TriplePattern, ...]) -> list[dict]:
        if len(patterns) == 1:
            return self._query_single(patterns[0])
        if len(patterns) == 2:
            return self._query_two_hop(patterns[0], patterns[1])
        return []

    def _query_single(self, pattern: TriplePattern) -> list[dict]:
        results = []
        for triple in self.triples:
            if triple.subject != pattern.subject:
                continue
            if triple.predicate != pattern.predicate:
                continue
            if pattern.is_variable(pattern.obj):
                results.append({pattern.obj.lstrip("?"): triple.obj})
            elif triple.obj == pattern.obj:
                results.append({})
        return results

    def _query_two_hop(self, first: TriplePattern, second: TriplePattern) -> list[dict]:
        if not first.is_variable(first.obj):
            return []
        mid_var = first.obj
        bindings: list[dict] = []
        for triple in self.triples:
            if triple.subject == first.subject and triple.predicate == first.predicate:
                bindings.append({mid_var.lstrip("?"): triple.obj})

        results = []
        for binding in bindings:
            mid = binding[mid_var.lstrip("?")]
            for triple in self.triples:
                if triple.subject != mid:
                    continue
                if triple.predicate != second.predicate:
                    continue
                if second.is_variable(second.obj):
                    results.append({second.obj.lstrip("?"): triple.obj})
                elif triple.obj == second.obj:
                    results.append({})
        return results
