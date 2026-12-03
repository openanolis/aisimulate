# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native AISim predict -> frozen target assertions for analytical AFD."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

import aisim_core
from aisim.afd_artifacts import build_afd_qualification
from aisim.compiler import prediction_to_replay_spec
from aisim.config import CorePredictionConfig
from aisim.legacy_cli.api import cli_estimate
from aisim.runner import EngineReplayRunnerFactory

pytestmark = [pytest.mark.integration, pytest.mark.gpu_0, pytest.mark.pre_merge]

_COMPARE_SPEC = importlib.util.spec_from_file_location(
    "compare_afd_commits", Path(__file__).resolve().parents[2] / "scripts/compare_afd_commits.py"
)
_COMPARE = importlib.util.module_from_spec(_COMPARE_SPEC)
_COMPARE_SPEC.loader.exec_module(_COMPARE)

_BASELINE_PATH = Path(__file__).with_name("afd_estimate_baseline.json")
_BASELINE = json.loads(_BASELINE_PATH.read_text(encoding="utf-8"))

_EXPECTED_CASE_IDS = {
    "four-stage-default",
    "two-stage",
    "uneven-microbatch",
    "microbatch-one",
    "microbatch-two",
    "microbatch-four",
    "attention-tp-two",
    "attention-tp-four",
    "attention-two-nodes",
    "ffn-two-nodes",
    "short-context",
    "long-context",
    "chunked-prefill",
    "communication-half",
    "communication-one",
    "decode-with-pd",
    "prefill-with-pd",
    "hetero-f-pool",
    "invalid-pipeline-layout",
    "invalid-routing-location-f",
    "invalid-ffn-ep-not-pure",
    "invalid-missing-attention-nodes",
    "invalid-missing-ffn-nodes",
    "invalid-zero-microbatches",
    "invalid-zero-attention-tp",
    "invalid-removed-boundary-option",
}
_REQUIRED_PATH_KEYS = {
    "deployment_mode",
    "completed_requests",
    "total_input_tokens",
    "total_output_tokens",
    "total_gpus",
    "role_types",
}


def test_baseline_manifest_is_complete():
    cases = _BASELINE["cases"]
    assert len(cases) == len(_EXPECTED_CASE_IDS)
    assert {case["id"] for case in cases} == _EXPECTED_CASE_IDS
    for case in cases:
        if case["id"].startswith("invalid-"):
            assert set(case["error"]) == {"type", "match"}
            assert all(case["error"].values())
            assert "metrics" not in case
        else:
            assert "error" not in case
            assert set(case["metrics"]) == {"mean_ttft_ms", "mean_tpot_ms"}
            assert all(math.isfinite(value) and value > 0 for value in case["metrics"].values())
            assert set(case["path"]) == _REQUIRED_PATH_KEYS


@pytest.fixture(scope="module")
def frozen_inputs():
    """Fail closed if tracked model, hardware, version slots, or data pin changed."""
    root = Path(aisim_core.__file__).parent
    for relative, expected in _BASELINE["input_sha256"].items():
        path = root / relative
        assert path.is_file(), f"Missing baseline input: {path}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"Baseline input changed: {relative}; review and recapture explicitly"


@pytest.mark.parametrize("case", _BASELINE["cases"], ids=lambda case: case["id"])
def test_afd_estimate_matches_frozen_target(case, frozen_inputs, tmp_path, caplog):
    query = {**_BASELINE["query"], **case["overrides"]}
    payload = _COMPARE.build_prediction_payload(_BASELINE["query"], case["overrides"])
    evidence = {
        "id": case["id"],
        "query": query,
        "baseline_commit": case.get("target_commit", _BASELINE["commit"]),
        "op_latency_revision": _BASELINE["op_latency_revision"],
    }
    try:
        if "error" in case:
            expected = case["error"]
            with pytest.raises(Exception) as caught:
                config = CorePredictionConfig.model_validate(payload)
                spec = prediction_to_replay_spec(config)
                EngineReplayRunnerFactory().create(0).run(spec)
            evidence["error"] = {
                "type": type(caught.value).__name__,
                "message": str(caught.value),
            }
            assert type(caught.value).__name__ == expected["type"], evidence["error"]
            assert re.search(expected["match"], str(caught.value)), evidence["error"]
            return

        config = CorePredictionConfig.model_validate(payload)
        spec = prediction_to_replay_spec(config)
        qualification = build_afd_qualification(spec)
        report = EngineReplayRunnerFactory().create(0).run(spec)

        assert qualification["schema_version"] == 2
        assert qualification["qualification"]["status"] == "qualified_for_replay_contract"

        rtol = _BASELINE["tolerance"]["rtol"]
        atol = _BASELINE["tolerance"]["atol_ms"]
        evidence["metrics"] = {}
        for metric, target in case["metrics"].items():
            actual = float(report.metrics[metric])
            assert math.isfinite(actual) and actual > 0, (case["id"], metric, actual)
            evidence["metrics"][metric] = {
                "target": target,
                "actual": actual,
                "delta": actual - target,
                "relative_delta": (actual - target) / target if target else None,
            }
            assert actual == pytest.approx(target, rel=rtol, abs=atol), (
                case["id"],
                metric,
                evidence["metrics"][metric],
            )

        evidence["path"] = _COMPARE.extract_case_path(qualification, report.metrics)
        assert evidence["path"] == case["path"]
    except Exception as exc:
        evidence["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        evidence["logs"] = caplog.text
        (tmp_path / f"{case['id']}.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


def test_legacy_cli_afd_is_rejected():
    with pytest.raises(ValueError, match="no longer served by the legacy compatibility CLI"):
        cli_estimate(
            model_path="Qwen/Qwen3-235B-A22B-FP8",
            system_name="h200_sxm",
            backend_name="sglang",
            mode="afd",
        )
