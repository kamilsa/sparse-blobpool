"""Fuzzer autopilot with integrated attack scenario support."""

from __future__ import annotations

import json
import signal
import time
from datetime import UTC, datetime
from random import Random
from typing import TYPE_CHECKING, Any, cast

from sparse_blobpool.core.simulator import Simulator
from sparse_blobpool.fuzzer.database import RunsDatabase
from sparse_blobpool.fuzzer.executor import (
    Anomaly,
    detect_anomalies,
    determine_status,
)
from sparse_blobpool.fuzzer.parallel import (
    CompletedRun,
    RunManifest,
    build_run_manifest,
    execute_manifests,
    iter_run_manifests,
    resolve_worker_count,
)
from sparse_blobpool.metrics.victim_metrics import (
    VictimMetricsCollector,
    extend_metrics_with_victims,
)
from sparse_blobpool.scenarios.attacks.registry import (
    AttackRegistry,
    AttackType,
    create_attack_executor,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sparse_blobpool.fuzzer.config import FuzzerConfig

_running = True


def _handle_sigint(signum: int, frame: object) -> None:
    del signum, frame
    global _running
    _running = False


def save_run(db: RunsDatabase, summary: dict[str, object]) -> None:
    """Save run to SQLite database."""
    db.insert_run(summary)  # type: ignore[arg-type]


def write_trace(
    output_dir: Path,
    run_id: str,
    config: dict[str, object],
    metrics: dict[str, object],
    seed: int,
    attack_info: dict[str, object] | None = None,
) -> None:
    trace_dir = output_dir / run_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    config_with_seed: dict[str, object] = {**config, "seed": seed}
    if attack_info:
        config_with_seed = {**config_with_seed, "attack": attack_info}

    (trace_dir / "config.json").write_text(json.dumps(config_with_seed, indent=2), encoding="utf-8")
    (trace_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def execute_scenario_with_attack(
    sim_config: object,
    num_transactions: int,
    run_duration: float,
    attack_registry: AttackRegistry,
    run_rng: Random,
) -> tuple[object | None, Exception | None, dict[str, object], object | None]:
    """Execute a simulation scenario with potential attacks."""
    sim = Simulator.build(sim_config)  # type: ignore[arg-type]
    attack_selection = attack_registry.select_attack(sim, run_rng)

    attack_info = {
        "type": attack_selection.attack_type.value,
        "attacker_count": attack_selection.attacker_count,
        "attackers": attack_selection.attacker_nodes,
        "victim_count": len(attack_selection.victim_profile.victims)
        if attack_selection.victim_profile
        else 0,
        "victim_strategy": attack_selection.victim_profile.strategy.value
        if attack_selection.victim_profile
        else None,
        "victims": attack_selection.victim_profile.victims if attack_selection.victim_profile else [],
        "params": attack_selection.attack_params,
        "metadata": attack_selection.metadata,
    }

    victim_metrics_collector = None
    if attack_selection.victim_profile:
        victim_metrics_collector = VictimMetricsCollector(sim.metrics)
        victim_metrics_collector.set_victim_profile(attack_selection.victim_profile)

    if attack_selection.attack_type != AttackType.NONE:
        executor = create_attack_executor(attack_selection, sim_config)  # type: ignore[arg-type]
        executor(sim)

    try:
        for _ in range(num_transactions):
            origin_idx = sim.rng.randint(0, len(sim.nodes) - 1)
            sim.broadcast_transaction(sim.nodes[origin_idx])

        sim.block_producer.start()
        sim.run(run_duration)

        results = sim.finalize_metrics()
        victim_metrics = (
            victim_metrics_collector.finalize(sim) if victim_metrics_collector else None
        )
        return results, None, attack_info, victim_metrics
    except Exception as e:  # pragma: no cover - exercised via fuzzer integration tests
        return None, e, attack_info, None


def _rng_from_manifest(manifest: RunManifest) -> Random:
    rng = Random(manifest.run_seed)
    if manifest.rng_state is not None:
        rng.setstate(cast(tuple[Any, ...], manifest.rng_state))
    return rng


def _execute_attack_manifest(
    manifest: RunManifest,
    anomaly_thresholds: object,
    attack_registry: AttackRegistry,
) -> CompletedRun:
    from sparse_blobpool.fuzzer.config import AnomalyThresholds

    thresholds = anomaly_thresholds
    if not isinstance(thresholds, AnomalyThresholds):
        raise TypeError(f"Expected AnomalyThresholds, got {type(thresholds)!r}")

    start_time = datetime.now(UTC)
    wall_start = time.monotonic()
    results, error, attack_info, victim_metrics = execute_scenario_with_attack(
        manifest.sim_config,
        manifest.num_transactions,
        manifest.simulated_seconds,
        attack_registry,
        _rng_from_manifest(manifest),
    )
    wall_end = time.monotonic()
    end_time = datetime.now(UTC)

    anomalies: list[Anomaly] = []
    metrics_dict: dict[str, object] = {}
    if results is not None:
        anomalies = detect_anomalies(results, thresholds)  # type: ignore[arg-type]
        if victim_metrics is not None:
            metrics_dict = extend_metrics_with_victims(results, victim_metrics)  # type: ignore[arg-type]
        else:
            metrics_dict = results.to_dict()  # type: ignore[union-attr]

    scenario_name = str(attack_info["type"])
    return CompletedRun(
        run_id=manifest.run_id,
        seed=manifest.run_seed,
        scenario=scenario_name,
        status=determine_status(anomalies, error),
        anomalies=[msg for _, msg in anomalies],
        metrics=metrics_dict,
        config=manifest.config_dict,
        wall_clock_seconds=round(wall_end - wall_start, 2),
        simulated_seconds=manifest.simulated_seconds,
        timestamp_start=start_time.isoformat(),
        timestamp_end=end_time.isoformat(),
        attack=attack_info,
        error=str(error) if error is not None else None,
    )


def _build_manifest_for_seed(seed: int, config: FuzzerConfig) -> RunManifest | None:
    run_rng = Random(seed)
    return build_run_manifest(seed, run_rng, config)


def run_fuzzer_with_attacks(
    config: FuzzerConfig,
    attack_registry: AttackRegistry | None = None,
) -> None:
    """Run the fuzzer with attack scenario support."""
    global _running
    _running = True

    signal.signal(signal.SIGINT, _handle_sigint)

    rng = Random(config.master_seed) if config.master_seed is not None else Random()
    attack_registry = attack_registry or AttackRegistry()
    workers = resolve_worker_count(config.workers)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    db = RunsDatabase(config.output_dir / "runs.db")

    weights_file = config.output_dir / "attack_weights.json"
    weights_file.write_text(
        json.dumps(
            {
                "weights": {str(k): v for k, v in attack_registry.get_weights_summary().items()},
                "timestamp": datetime.now(UTC).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Running attack-aware fuzzer with {workers} worker(s)...")

    manifests = iter_run_manifests(config, rng, lambda: _running)
    attack_counts = dict.fromkeys(AttackType, 0)
    completed_count = 0

    for completed in execute_manifests(
        manifests,
        _execute_attack_manifest,
        config.anomaly_thresholds,
        attack_registry,
        max_workers=workers,
    ):
        save_run(db, completed.to_summary())

        if completed.attack is not None:
            attack_counts[AttackType(completed.attack["type"])] += 1
            victims = completed.attack.get("victims", [])
            victim_count = len(victims) if isinstance(victims, list) else 0
        else:
            victim_count = 0

        status_display = "OK" if completed.status == "success" else completed.status
        print(
            f"[{completed.run_id}] {completed.scenario} seed={completed.seed} "
            f"victims={victim_count} ... {status_display} ({completed.wall_clock_seconds:.1f}s)"
        )

        should_trace = not config.trace_on_anomaly_only or completed.status != "success"
        if should_trace:
            write_trace(
                config.output_dir,
                completed.run_id,
                completed.config,
                completed.metrics,
                completed.seed,
                completed.attack,
            )

        completed_count += 1
        if completed_count % 100 == 0:
            print(f"\nAttack distribution after {completed_count} runs:")
            for attack_type, count in attack_counts.items():
                percentage = (count / completed_count) * 100 if completed_count > 0 else 0.0
                print(f"  {str(attack_type)}: {count} ({percentage:.1f}%)")
            print()

    if not _running:
        print(f"\nInterrupted after completing {completed_count} run(s).")


def replay_run_with_attack(
    seed: int,
    config: FuzzerConfig,
    attack_registry: AttackRegistry | None = None,
) -> None:
    """Replay a specific run with attack support."""
    attack_registry = attack_registry or AttackRegistry()

    manifest = _build_manifest_for_seed(seed, config)
    if manifest is None:
        print(f"seed={seed} ... INVALID (config failed validation)")
        return

    completed = _execute_attack_manifest(manifest, config.anomaly_thresholds, attack_registry)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    db = RunsDatabase(config.output_dir / "runs.db")
    summary = completed.to_summary()
    summary["replay"] = True
    save_run(db, summary)

    write_trace(
        config.output_dir,
        completed.run_id,
        completed.config,
        completed.metrics,
        completed.seed,
        completed.attack,
    )

    print(json.dumps(summary, indent=2))
