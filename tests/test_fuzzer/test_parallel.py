from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

from sparse_blobpool.actors.adversaries.victim_selection import VictimSelectionStrategy
from sparse_blobpool.config import SimulationConfig
from sparse_blobpool.fuzzer.autopilot import run_fuzzer
from sparse_blobpool.fuzzer.autopilot_with_attacks import run_fuzzer_with_attacks
from sparse_blobpool.fuzzer.config import (
    AnomalyThresholds,
    FuzzerConfig,
    ParameterRanges,
)
from sparse_blobpool.fuzzer.database import RunsDatabase
from sparse_blobpool.fuzzer.parallel import (
    CompletedRun,
    RunManifest,
    build_run_manifest,
    execute_manifests,
    resolve_worker_count,
)
from sparse_blobpool.scenarios.attacks.registry import AttackRegistry, AttackScenario, AttackType


def _dummy_worker(manifest: RunManifest, label: str) -> CompletedRun:
    return CompletedRun(
        run_id=manifest.run_id,
        seed=manifest.run_seed,
        scenario=label,
        status="success",
        anomalies=[],
        metrics={"seed": manifest.run_seed},
        config=manifest.config_dict,
        wall_clock_seconds=0.0,
        simulated_seconds=manifest.simulated_seconds,
        timestamp_start="2026-03-23T00:00:00+00:00",
        timestamp_end="2026-03-23T00:00:00+00:00",
    )


def _small_ranges() -> ParameterRanges:
    return ParameterRanges(
        node_count=(8, 8),
        mesh_degree=(3, 3),
        extra_random_columns=(1, 1),
        provider_observation_timeout=(12.0, 12.0),
        request_timeout=(5.0, 5.0),
        tx_expiration=(30.0, 30.0),
        blobpool_max_bytes=(1024 * 1024, 1024 * 1024),
        mempool_saturation_target=(0.5, 0.5),
    )


def _small_fuzzer_config(output_dir: Path, workers: int) -> FuzzerConfig:
    return FuzzerConfig(
        output_dir=output_dir,
        max_runs=2,
        simulation_duration=5.0,
        parameter_ranges=_small_ranges(),
        anomaly_thresholds=AnomalyThresholds(),
        trace_on_anomaly_only=False,
        master_seed=123,
        workers=workers,
    )


def test_resolve_worker_count_auto_for_none_and_zero() -> None:
    assert resolve_worker_count(None) >= 1
    assert resolve_worker_count(0) >= 1
    assert resolve_worker_count(-3) >= 1
    assert resolve_worker_count(3) == 3


def test_build_run_manifest_is_deterministic_for_same_seed(tmp_path: Path) -> None:
    config = _small_fuzzer_config(tmp_path, workers=1)

    manifest_a = build_run_manifest(1234, Random(1234), config)
    manifest_b = build_run_manifest(1234, Random(1234), config)

    assert manifest_a is not None
    assert manifest_b is not None
    assert manifest_a.run_id == manifest_b.run_id
    assert manifest_a.config_dict == manifest_b.config_dict
    assert manifest_a.num_transactions == manifest_b.num_transactions


def test_execute_manifests_returns_same_seed_set_in_parallel() -> None:
    manifests = [
        RunManifest(
            run_id=f"run-{idx}",
            run_seed=idx,
            sim_config=SimulationConfig(node_count=8, mesh_degree=3, seed=idx),
            config_dict={"seed": idx},
            num_transactions=1,
            simulated_seconds=5.0,
        )
        for idx in range(6)
    ]

    sequential = {
        result.seed
        for result in execute_manifests(manifests, _dummy_worker, "sequential", max_workers=1)
    }
    parallel = {
        result.seed
        for result in execute_manifests(manifests, _dummy_worker, "parallel", max_workers=2)
    }

    assert sequential == parallel == set(range(6))


def test_run_fuzzer_parallel_writes_expected_rows(tmp_path: Path) -> None:
    output_dir = tmp_path / "baseline"
    config = _small_fuzzer_config(output_dir, workers=2)

    run_fuzzer(config)

    db = RunsDatabase(output_dir / "runs.db")
    runs = db.get_runs(limit=10)

    assert db.count_runs() == 2
    assert len(runs) == 2
    assert all(run["scenario"] == "BASELINE" for run in runs)


def test_run_fuzzer_with_attacks_parallel_writes_expected_rows(tmp_path: Path) -> None:
    output_dir = tmp_path / "attacks"
    config = _small_fuzzer_config(output_dir, workers=2)
    registry = AttackRegistry(
        [
            AttackScenario(
                attack_type=AttackType.NONE,
                weight=1.0,
                description="Baseline only",
                victim_strategy=VictimSelectionStrategy.RANDOM,
                victim_count_range=(0, 0),
                attacker_count_range=(0, 0),
                attack_params={},
            )
        ]
    )

    run_fuzzer_with_attacks(config, registry)

    db = RunsDatabase(output_dir / "runs.db")
    runs = db.get_runs(limit=10)

    assert db.count_runs() == 2
    assert len(runs) == 2
    assert all(run["scenario"] == "none" for run in runs)
    assert all(run["attack"]["type"] == "none" for run in runs)
