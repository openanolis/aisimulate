# AFD native E2E regression

This CPU-only suite runs fixed analytical AFD queries through the native AISim
pipeline (`CorePredictionConfig` -> `prediction_to_replay_spec` ->
`EngineReplayRunnerFactory`) and checks public replay latencies, topology
accounting, qualification artifacts, and input validation against frozen targets.

From the repository root:

```bash
export PATH="$HOME/.cargo/bin:$PATH"
uv sync --project python/aisim --extra dev
python/aisim/.venv/bin/python scripts/ci/compose_systems_root.py
python/aisim/.venv/bin/python -m pytest -c pytest.ini \
  tests/e2e/test_afd_estimate_regression.py \
  tests/test_afd_commit_comparison.py \
  --basetemp=/tmp/afd-estimate-regression
```

`scripts/ci/compose_systems_root.py` downloads and verifies the pinned
`ai-dynamo/aisim-data` op-latency revision named in
`python/aisim/src/aisim_core/data/op_latency_pin.json` into the local cache
(`AISIM_DATA_CACHE` or `~/.cache/aisim/data`). Each executed pytest case writes a
JSON evidence record under `--basetemp` with the resolved query, baseline
commit, op-latency revision, target, actual, delta, and path outputs.

## Configuration and coverage

`tests/e2e/afd_estimate_baseline.json` pins `Qwen/Qwen3-235B-A22B-FP8` on
`h200_sxm` with `sglang` (`backend_version: "current"`). The common baseline
configuration uses one eight-GPU attention node, one eight-GPU FFN node,
`tp_a=1`, `f_moe_ep_size=8`, `a_batch_size=6`, `num_microbatches=3`,
`pipeline_layout="four_stage"`, `comm_overhead_factor=2.0`, synthetic
`input_tokens=4096`, `output_tokens=8`, `concurrency=48`, and `requests=48`.

The suite contains 26 matrix cases (18 numerical and eight rejection cases),
one manifest-integrity test, and one legacy-CLI rejection check:

- `four-stage-default` and `two-stage` pipeline layouts.
- `uneven-microbatch` (`a_batch_size=7`, `concurrency=56`, `requests=56`).
- Microbatch counts `1`, `2`, and `4`.
- Attention tensor parallelism `tp_a=2` and `tp_a=4`.
- Multi-node scaling: `attention-two-nodes` (`n_a_nodes=2`) and `ffn-two-nodes`
  (`n_f_nodes=2`, `f_moe_ep_size=16`).
- Context and prefill chunking: `short-context`, `long-context`, and
  `chunked-prefill`.
- Communication scaling: `comm_overhead_factor` `0.5` and `1.0`.
- Disaggregated combinations (`decode-with-pd` and `prefill-with-pd`) and
  heterogeneous F-pool (`hetero-f-pool` with `a_system="h200_sxm"`,
  `f_system="b200_sxm"`).
- Rejection cases: invalid `pipeline_layout`, unsupported `routing_location="f"`,
  non-pure F-pool EP (`f_moe_ep_size=4`), missing `n_a_nodes` / `n_f_nodes`,
  zero microbatches, zero `tp_a`, and removed `boundary_on_attn` knob.
- `test_legacy_cli_afd_is_rejected` verifies `cli_estimate(..., mode="afd")`
  raises `ValueError` pointing to the unified CLI.

Every numerical case checks `mean_ttft_ms` and `mean_tpot_ms` against frozen
targets with `rtol=1e-6` and `atol_ms=1e-9`, along with exact
`afd-qualification.json` schema v2 status and `path` accounting
(`deployment_mode`, `completed_requests`, `total_input_tokens`,
`total_output_tokens`, `total_gpus`, `role_types`). The `frozen_inputs` fixture
verifies SHA-256 digests for the model config, `h200_sxm.yaml`, `b200_sxm.yaml`,
`query_versions.yaml`, and `op_latency_pin.json`.

## Baseline lifecycle and scope

Numerical targets in `afd_estimate_baseline.json` are captured explicitly and
never regenerated during pytest runs. Changes to native modeling, system YAML,
query version slots, or the pinned op-latency dataset require explicit review
and recapture. Passing these tests establishes deterministic regression
behavior for the native analytical AFD contract; it does not claim measured GPU
serving accuracy.

## Commit-to-commit comparison

`scripts/compare_afd_commits.py` executes the same manifest in two
independently prepared checkouts under `python/aisim`. Runtime source and Rust
trees (`python/aisim`, `crates`, `Cargo.toml`, `Cargo.lock`) must be clean.

```bash
python3 scripts/compare_afd_commits.py \
  --before /absolute/path/to/before-checkout \
  --after /absolute/path/to/after-checkout \
  --output /absolute/path/to/new-comparison-directory
```

By default, both checkouts must match on `input_sha256` and every numerical
metric must have zero relative drift (`--relative-tolerance 0.0`). Pass
`--systems-path /absolute/path/to/systems` to force an identical systems
directory (`AICONFIGURATOR_SYSTEMS_PATH`) across both checkouts for an isolated
code comparison, or `--allow-input-drift` for an explicit code-and-data
comparison. Output directories must be new and contain `before.json`,
`after.json`, execution logs, `comparison.json`, and `report.md` (or
`failure.json` on setup errors).

The 16 comparator guard tests in `tests/test_afd_commit_comparison.py` validate
the comparison logic (corruption mutations, input drift gating, expected error
checking on both sides, empty manifest rejection, and role-type mismatch).
