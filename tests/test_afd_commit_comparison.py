# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The paired gate must reject drift even when both executions finish."""

from __future__ import annotations

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_SPEC = importlib.util.spec_from_file_location(
    "compare_afd_commits", Path(__file__).resolve().parents[1] / "scripts/compare_afd_commits.py"
)
_HARNESS = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_HARNESS)


@pytest.fixture
def pair():
    query = {
        "mode": "aggregated",
        "pd_role": None,
        "pipeline_layout": "four_stage",
        "backend_version": "current",
    }
    case = {
        "id": "four-stage-default",
        "overrides": {},
        "metrics": {"mean_ttft_ms": 120.0, "mean_tpot_ms": 10.0},
        "path": {
            "deployment_mode": "agg",
            "completed_requests": 6,
            "total_input_tokens": 24576,
            "total_output_tokens": 48,
            "total_gpus": 16,
            "role_types": {"aggregated": "afd"},
        },
    }
    manifest = {"query": query, "cases": [case]}
    row = {
        "id": "four-stage-default",
        "query": query,
        "metrics": {"mean_ttft_ms": 120.0, "mean_tpot_ms": 10.0},
        "path": case["path"],
        "qualification_status": "qualified_for_replay_contract",
        "qualification_schema_version": 2,
        "backend_version": "0.5.23",
    }
    snapshot = {"input_sha256": {"input": "hash"}, "cases": [row]}
    return deepcopy(snapshot), deepcopy(snapshot), deepcopy(manifest)


def test_identical_pair_passes(pair):
    result = _HARNESS.compare(*pair, 0)
    assert result["passed"]
    assert all(row["delta_ms"] == 0 for row in result["deltas"])
    assert {row["metric"] for row in result["deltas"]} == {"mean_ttft_ms", "mean_tpot_ms"}


@pytest.mark.parametrize(
    "mutation",
    [
        "slower",
        "faster",
        "missing",
        "duplicate",
        "empty-metrics",
        "missing-metric",
        "nan",
        "path",
        "inputs",
        "query",
        "error",
    ],
)
def test_gate_rejects_corruption(pair, mutation):
    before, after, manifest = pair
    row = after["cases"][0]
    if mutation in ("slower", "faster", "nan"):
        row["metrics"]["mean_tpot_ms"] = {"slower": 11.0, "faster": 9.0, "nan": float("nan")}[mutation]
    elif mutation == "missing":
        after["cases"] = []
    elif mutation == "duplicate":
        after["cases"].append(deepcopy(row))
    elif mutation == "empty-metrics":
        row["metrics"] = {}
    elif mutation == "missing-metric":
        del row["metrics"]["mean_ttft_ms"]
    elif mutation == "path":
        row["path"]["total_gpus"] = 24
    elif mutation == "inputs":
        after["input_sha256"]["input"] = "changed"
    elif mutation == "query":
        # Matching but incorrect queries on BOTH sides must also fail.
        before["cases"][0]["query"]["extra"] = True
        row["query"]["extra"] = True
    elif mutation == "error":
        row["error"] = {"type": "RuntimeError", "message": "unexpected"}
    assert not _HARNESS.compare(before, after, manifest, 0)["passed"]


def test_input_drift_requires_explicit_mode(pair):
    before, after, manifest = pair
    after["input_sha256"] = {"input": "changed"}
    result = _HARNESS.compare(before, after, manifest, 0, allow_input_drift=True)
    assert result["passed"]
    assert result["comparison_kind"] == "code-and-data"


def test_expected_errors_are_checked_on_both_sides(pair):
    before, after, manifest = pair
    manifest["cases"][0] = {
        "id": "invalid-routing-location-f",
        "overrides": {"routing_location": "f"},
        "error": {"type": "NotImplementedError", "match": "routing_location='f'"},
    }
    query = {**manifest["query"], "routing_location": "f"}
    error = {"type": "NotImplementedError", "message": "routing_location='f' is not implemented"}
    for snapshot in (before, after):
        snapshot["cases"][0] = {"id": "invalid-routing-location-f", "query": deepcopy(query), "error": deepcopy(error)}
    assert _HARNESS.compare(before, after, manifest, 0)["passed"]
    for snapshot in (before, after):
        snapshot["cases"][0]["error"]["type"] = "ValueError"
    assert not _HARNESS.compare(before, after, manifest, 0)["passed"]


def test_empty_manifest_is_not_a_pass(pair):
    before, after, manifest = pair
    manifest["cases"] = []
    before["cases"] = after["cases"] = []
    with pytest.raises(ValueError, match="nonempty"):
        _HARNESS.compare(before, after, manifest, 0)


def test_pd_combination_requires_matching_role_types(pair):
    before, after, manifest = pair
    manifest["cases"][0]["path"]["deployment_mode"] = "disagg"
    manifest["cases"][0]["path"]["role_types"] = {"prefill": "monolithic", "decode": "afd"}
    assert not _HARNESS.compare(before, after, manifest, 0)["passed"]
