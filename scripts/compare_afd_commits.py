# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run the same native AFD queries in two prepared checkouts and fail on drift.

Each checkout needs its own ``uv sync --project python/aisim --extra dev``.
This harness never checks out revisions, installs dependencies or rewrites targets.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import re
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any

REQUIRED_METRICS = ("mean_ttft_ms", "mean_tpot_ms")
_AFD_FIELDS = (
    "n_a_nodes",
    "n_f_nodes",
    "tp_a",
    "a_batch_size",
    "f_moe_ep_size",
    "num_microbatches",
    "pipeline_layout",
    "comm_overhead_factor",
    "routing_location",
    "chunked_prefill_size",
    "a_system",
    "f_system",
)


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def build_prediction_payload(base_query: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Construct a CorePredictionConfig dict from baseline defaults and per-case overrides."""
    query = {**base_query, **overrides}
    afd: dict[str, Any] = {field: query[field] for field in _AFD_FIELDS if query.get(field) is not None}
    extra_afd = query.get("extra_afd") or {}
    if extra_afd:
        afd.update(extra_afd)

    mode = query["mode"]
    if mode == "aggregated":
        workers: dict[str, Any] = {"aggregated": {"type": "afd", "afd": afd}}
    elif mode == "disaggregated":
        companion = {
            "parallelism": dict(query["pd_companion_parallelism"]),
            "scheduler": dict(query["pd_companion_scheduler"]),
        }
        pd_role = query.get("pd_role")
        if pd_role == "decode":
            workers = {"prefill": companion, "decode": {"type": "afd", "afd": afd}}
        elif pd_role == "prefill":
            workers = {"prefill": {"type": "afd", "afd": afd}, "decode": companion}
        elif pd_role == "both":
            workers = {"prefill": {"type": "afd", "afd": afd}, "decode": {"type": "afd", "afd": afd}}
        else:
            raise ValueError(f"unsupported pd_role for disaggregated AFD: {pd_role!r}")
    else:
        raise ValueError(f"unsupported engine mode: {mode!r}")

    engine: dict[str, Any] = {
        "mode": mode,
        "model": query["model"],
        "hardware": query["hardware"],
        "backend": query["backend"],
        "backend_version": query["backend_version"],
        "context_length": query["context_length"],
        "workers": workers,
    }
    if mode == "disaggregated":
        engine["kv_transfer"] = {"bytes_per_token": "auto", "bandwidth_gb_per_second": 50}

    return {
        "traffic": {
            "source": {
                "type": "synthetic",
                "input_tokens": query["input_tokens"],
                "output_tokens": query["output_tokens"],
            },
            "load": {
                "type": "concurrency",
                "concurrency": query["concurrency"],
            },
            "stop": {
                "requests": query["requests"],
            },
        },
        "engine": engine,
    }


def extract_case_path(qualification: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    """Extract deterministic topology and workload accounting fields from a native run."""
    roles = qualification["deployment_plan"]["roles"]
    return {
        "deployment_mode": qualification["identity"]["deployment_mode"],
        "completed_requests": int(metrics["completed_requests"]),
        "total_input_tokens": int(metrics["total_input_tokens"]),
        "total_output_tokens": int(metrics["total_output_tokens"]),
        "total_gpus": int(qualification["deployment_plan"]["gpu_accounting"]["total_gpus"]),
        "role_types": {role: plan["type"] for role, plan in roles.items()},
    }


def _collect_inputs(core_root: Path, manifest: dict[str, Any], systems_path: Path | None) -> dict[str, str]:
    inputs: dict[str, str] = {}
    for relative in manifest["input_sha256"]:
        if systems_path is not None and relative.startswith("systems/"):
            continue
        target = core_root / relative
        if not target.is_file():
            raise FileNotFoundError(f"Missing baseline input: {target}")
        inputs[relative] = digest(target)

    if systems_path is not None:
        for name in ("h200_sxm.yaml", "b200_sxm.yaml", "query_versions.yaml"):
            candidate = systems_path / name
            if candidate.is_file():
                inputs[f"systems/{name}"] = digest(candidate)
        for system_dir in ("h200_sxm", "b200_sxm"):
            data_dir = systems_path / "data" / system_dir
            if data_dir.is_dir():
                for path in sorted(data_dir.rglob("*")):
                    if path.is_file():
                        inputs[f"systems/{path.relative_to(systems_path).as_posix()}"] = digest(path)
    return inputs


def capture(repo: Path, manifest: dict[str, Any], systems_path: Path | None) -> dict[str, Any]:
    """Execute the manifest in a prepared checkout using the native AISim engine."""
    if systems_path is not None:
        os.environ["AICONFIGURATOR_SYSTEMS_PATH"] = str(systems_path)

    source = repo / "python/aisim/src"
    if not (source / "aisim/compiler.py").is_file():
        raise RuntimeError(f"Expected native aisim sources under {source}")

    core = importlib.import_module("aisim_core")
    artifacts = importlib.import_module("aisim.afd_artifacts")
    compiler = importlib.import_module("aisim.compiler")
    config_mod = importlib.import_module("aisim.config")
    runner_mod = importlib.import_module("aisim.runner")

    for module in (core, artifacts, compiler, config_mod, runner_mod):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError(f"Wrong checkout imported: {module.__file__}")

    dirty = git(
        repo,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        "python/aisim",
        "crates",
        "Cargo.toml",
        "Cargo.lock",
    )
    if dirty:
        raise RuntimeError(f"Runtime checkout must be clean: {dirty}")

    core_root = Path(core.__file__).parent
    inputs = _collect_inputs(core_root, manifest, systems_path)
    factory = runner_mod.EngineReplayRunnerFactory()

    rows = []
    for case in manifest["cases"]:
        query = {**manifest["query"], **case["overrides"]}
        row: dict[str, Any] = {"id": case["id"], "query": query}
        try:
            payload = build_prediction_payload(manifest["query"], case["overrides"])
            cfg = config_mod.CorePredictionConfig.model_validate(payload)
            spec = compiler.prediction_to_replay_spec(cfg)
            qual = artifacts.build_afd_qualification(spec)
            report = factory.create(0).run(spec)
            row.update(
                metrics={key: float(report.metrics[key]) for key in REQUIRED_METRICS},
                path=extract_case_path(qual, report.metrics),
                qualification_status=qual["qualification"]["status"],
                qualification_schema_version=qual["schema_version"],
                backend_version=spec.backend_deployment.backend_version,
            )
        except Exception as exc:
            row["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "origin": traceback.extract_tb(exc.__traceback__)[-1].name if exc.__traceback__ else "",
            }
        rows.append(row)

    return {
        "commit": git(repo, "rev-parse", "HEAD"),
        "repo": str(repo),
        "python": sys.version,
        "executable": sys.executable,
        "compiler": compiler.__file__,
        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()},
        "input_sha256": inputs,
        "cases": rows,
    }


def compare(
    before: dict[str, Any],
    after: dict[str, Any],
    manifest: dict[str, Any],
    tolerance: float,
    allow_input_drift: bool = False,
) -> dict[str, Any]:
    """Compare two captured snapshots against the manifest contract and drift bound."""
    failures: list[str] = []
    deltas: list[dict[str, Any]] = []
    expected_ids = [case["id"] for case in manifest["cases"]]
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Case manifest must be nonempty with unique IDs")
    inputs_equal = before["input_sha256"] == after["input_sha256"]
    if not inputs_equal and not allow_input_drift:
        failures.append("Input fingerprints differ: use common --systems-path for paired code regression")
    for label, snapshot in (("before", before), ("after", after)):
        if [row["id"] for row in snapshot["cases"]] != expected_ids:
            failures.append(f"{label}: missing, duplicate, reordered or unexpected cases")
    if failures and any("cases" in item for item in failures):
        return {
            "passed": False,
            "failures": failures,
            "deltas": [],
            "inputs_equal": inputs_equal,
            "comparison_kind": "paired-code" if inputs_equal else "code-and-data",
        }

    for case, old, new in zip(manifest["cases"], before["cases"], after["cases"], strict=True):
        name = case["id"]
        expected_query = {**manifest["query"], **case["overrides"]}
        for label, row in (("before", old), ("after", new)):
            if row["query"] != expected_query:
                failures.append(f"{name}/{label}: query differs from manifest")
        if old["query"] != new["query"]:
            failures.append(f"{name}: resolved queries differ")

        if "error" in case:
            target = case["error"]
            for label, row in (("before", old), ("after", new)):
                error = row.get("error", {})
                if error.get("type") != target["type"] or not re.search(target["match"], error.get("message", "")):
                    failures.append(f"{name}/{label}: unexpected rejection {error}")
            continue

        if "error" in old or "error" in new:
            failures.append(f"{name}: unexpected execution error")
            continue

        required = set(case.get("metrics", REQUIRED_METRICS))
        if required != set(REQUIRED_METRICS):
            failures.append(f"{name}: manifest metric set must match {REQUIRED_METRICS}")
        for label, row in (("before", old), ("after", new)):
            if set(row.get("metrics", {})) != required:
                failures.append(f"{name}/{label}: wrong metric coverage")
            if row.get("path") != case["path"]:
                failures.append(f"{name}/{label}: topology or workload path contract changed")
            if not row.get("backend_version"):
                failures.append(f"{name}/{label}: missing resolved backend version")

        for metric in sorted(required):
            left = old.get("metrics", {}).get(metric)
            right = new.get("metrics", {}).get(metric)
            if not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0
                for v in (left, right)
            ):
                failures.append(f"{name}/{metric}: missing or invalid latency")
                continue
            relative = (right - left) / left
            deltas.append(
                {
                    "id": name,
                    "metric": metric,
                    "before": left,
                    "after": right,
                    "delta_ms": right - left,
                    "relative_delta": relative,
                }
            )
            if abs(relative) > tolerance:
                failures.append(f"{name}/{metric}: relative drift {relative:.9g} exceeds {tolerance}")

    return {
        "passed": not failures,
        "inputs_equal": inputs_equal,
        "comparison_kind": "paired-code" if inputs_equal else "code-and-data",
        "failures": failures,
        "deltas": deltas,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--before-python", type=Path)
    parser.add_argument("--after-python", type=Path)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).resolve().parents[1] / "tests/e2e/afd_estimate_baseline.json"
    )
    parser.add_argument(
        "--systems-path", type=Path, help="Shared systems directory for identical-input code comparison"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--relative-tolerance", type=float, default=0.0)
    parser.add_argument(
        "--allow-input-drift", action="store_true", help="Explicit code-and-data comparison, not paired code regression"
    )
    parser.add_argument("--capture", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.relative_tolerance) or args.relative_tolerance < 0:
        parser.error("relative tolerance must be finite and nonnegative")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    systems = args.systems_path.resolve() if args.systems_path else None
    if args.capture:
        result = capture(args.capture.resolve(), manifest, systems)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0
    if not args.before or not args.after:
        parser.error("--before and --after are required")

    args.output.mkdir(parents=True, exist_ok=False)
    snapshots = []
    try:
        for label in ("before", "after"):
            repo = getattr(args, label).resolve()
            python = getattr(args, label + "_python") or repo / "python/aisim/.venv/bin/python"
            output = args.output / f"{label}.json"
            command = [
                str(python.absolute()),
                str(Path(__file__).resolve()),
                "--capture",
                str(repo),
                "--manifest",
                str(args.manifest.resolve()),
                "--output",
                str(output.resolve()),
            ]
            if systems:
                command += ["--systems-path", str(systems)]
            env = {**os.environ, "PYTHONPATH": str(repo / "python/aisim/src"), "PYTHONNOUSERSITE": "1"}
            if systems:
                env["AICONFIGURATOR_SYSTEMS_PATH"] = str(systems)
            with (args.output / f"{label}.log").open("w", encoding="utf-8") as log:
                subprocess.run(
                    command, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600
                )
            snapshots.append(json.loads(output.read_text(encoding="utf-8")))

        result = compare(*snapshots, manifest, args.relative_tolerance, args.allow_input_drift)
        result.update(
            before_commit=snapshots[0]["commit"],
            after_commit=snapshots[1]["commit"],
            manifest_sha256=digest(args.manifest),
            harness_sha256=digest(__file__),
            relative_tolerance=args.relative_tolerance,
            case_count=len(manifest["cases"]),
        )
        (args.output / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        lines = [
            f"# AFD commit comparison: {'PASS' if result['passed'] else 'FAIL'}",
            "",
            f"Before: `{result['before_commit']}`",
            f"After: `{result['after_commit']}`",
            f"Cases: {result['case_count']}; kind: {result['comparison_kind']}; "
            f"relative tolerance: {args.relative_tolerance}",
            "",
            "| Case | Metric | Before ms | After ms | Delta ms | Delta % |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for row in result["deltas"]:
            lines.append(
                f"| {row['id']} | {row['metric']} | {row['before']} | {row['after']} | "
                f"{row['delta_ms']:.6f} | {row['relative_delta'] * 100:.6f} |"
            )
        lines += ["", *[f"- {failure}" for failure in result["failures"]]]
        (args.output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {key: result[key] for key in ("passed", "case_count", "inputs_equal", "comparison_kind", "failures")}
            )
        )
        return 0 if result["passed"] else 2
    except Exception as exc:
        (args.output / "failure.json").write_text(
            json.dumps({"type": type(exc).__name__, "message": str(exc)}, indent=2) + "\n", encoding="utf-8"
        )
        raise


if __name__ == "__main__":
    sys.exit(main())
