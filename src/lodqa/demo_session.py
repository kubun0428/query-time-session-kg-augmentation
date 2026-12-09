from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def browser_state_matches_artifact(
    payload: object,
    *,
    schema_version: int,
    showcase_bundle_sha256: str,
) -> bool:
    """Return whether browser-persisted facts belong to the current showcase."""

    if not isinstance(payload, Mapping):
        return False
    return (
        payload.get("version") == schema_version
        and payload.get("showcase_bundle_sha256") == showcase_bundle_sha256
    )


def versioned_browser_payload(
    *,
    schema_version: int,
    showcase_bundle_sha256: str,
    inputs: Mapping[str, Any],
    graph_facts: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the JSON-safe browser state tied to one reviewed artifact."""

    return {
        "version": schema_version,
        "showcase_bundle_sha256": showcase_bundle_sha256,
        "inputs": dict(inputs),
        "graph_facts": graph_facts,
    }
