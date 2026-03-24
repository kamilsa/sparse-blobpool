from __future__ import annotations

import json
import signal
import time
from datetime import UTC, datetime
from random import Random
from typing import TYPE_CHECKING

from sparse_blobpool.fuzzer.database import RunsDatabase
from sparse_blobpool.fuzzer.executor import (
    Anomaly,
    detect_anomalies,
    determine_status,
    execute_baseline,
)
from sparse_blobpool.fuzzer.parallel import (
    CompletedRun,
    RunManifest,
    build_run_manifest,
    execute_manifests,
    iter_run_manifests,
    resolve_worker_count,
)

if TYPE_CHECKING:
    from pathlib import Path

    from sparse_blobpool.fuzzer.config import FuzzerConfig

from sparse_blobpool.fuzzer.config import (
    DEFAULT_DURATION_SLOTS,
    SLOT_DURATION_SECS,
    SLOTS_PER_EPOCH,
)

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
) -> None:
    trace_dir = output_dir / run_id
    trace_dir.mkdir(parents=True, exist_ok=True)

    config_with_seed = {**config, "seed": seed}
    (trace_dir / "config.json").write_text(json.dumps(config_with_seed, indent=2), encoding="utf-8")
    (trace_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


def _execute_baseline_manifest(
    manifest: RunManifest,
    anomaly_thresholds: object,
) -> CompletedRun:
    from sparse_blobpool.fuzzer.config import AnomalyThresholds

    thresholds = anomaly_thresholds
    if not isinstance(thresholds, AnomalyThresholds):
        raise TypeError(f"Expected AnomalyThresholds, got {type(thresholds)!r}")

    start_time = datetime.now(UTC)
    wall_start = time.monotonic()
    results, error = execute_baseline(
        manifest.sim_config,
        manifest.num_transactions,
        manifest.simulated_seconds,
    )
    wall_end = time.monotonic()
    end_time = datetime.now(UTC)

    anomalies: list[Anomaly] = []
    metrics_dict: dict[str, object] = {}
    if results is not None:
        anomalies = detect_anomalies(results, thresholds)
        metrics_dict = results.to_dict()

    return CompletedRun(
        run_id=manifest.run_id,
        seed=manifest.run_seed,
        scenario="BASELINE",
        status=determine_status(anomalies, error),
        anomalies=[msg for _, msg in anomalies],
        metrics=metrics_dict,
        config=manifest.config_dict,
        wall_clock_seconds=round(wall_end - wall_start, 2),
        simulated_seconds=manifest.simulated_seconds,
        timestamp_start=start_time.isoformat(),
        timestamp_end=end_time.isoformat(),
        error=str(error) if error is not None else None,
    )


def _build_manifest_for_seed(seed: int, config: FuzzerConfig) -> RunManifest | None:
    run_rng = Random(seed)
    return build_run_manifest(seed, run_rng, config)


def run_fuzzer(config: FuzzerConfig) -> None:
    global _running
    _running = True

    signal.signal(signal.SIGINT, _handle_sigint)

    rng = Random(config.master_seed) if config.master_seed is not None else Random()
    workers = resolve_worker_count(config.workers)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    db = RunsDatabase(config.output_dir / "runs.db")

    print(f"Running baseline fuzzer with {workers} worker(s)...")

    manifests = iter_run_manifests(config, rng, lambda: _running)
    completed_count = 0
    for completed in execute_manifests(
        manifests,
        _execute_baseline_manifest,
        config.anomaly_thresholds,
        max_workers=workers,
    ):
        save_run(db, completed.to_summary())

        status_display = "OK" if completed.status == "success" else completed.status
        print(
            f"[{completed.run_id}] BASELINE seed={completed.seed} ... "
            f"{status_display} ({completed.wall_clock_seconds:.1f}s)"
        )

        should_trace = not config.trace_on_anomaly_only or completed.status != "success"
        if should_trace:
            write_trace(
                config.output_dir,
                completed.run_id,
                completed.config,
                completed.metrics,
                completed.seed,
            )

        completed_count += 1

    if not _running:
        print(f"\nInterrupted after completing {completed_count} run(s).")


def replay_run(seed: int, config: FuzzerConfig) -> None:
    manifest = _build_manifest_for_seed(seed, config)
    if manifest is None:
        print(f"seed={seed} ... INVALID (config failed validation)")
        return

    completed = _execute_baseline_manifest(manifest, config.anomaly_thresholds)

    config.output_dir.mkdir(parents=True, exist_ok=True)
    db = RunsDatabase(config.output_dir / "runs.db")
    summary = completed.to_summary()
    summary["replay"] = True
    save_run(db, summary)

    status_display = "OK" if completed.status == "success" else completed.status
    print(
        f"[{completed.run_id}] BASELINE seed={seed} ... "
        f"{status_display} ({completed.wall_clock_seconds:.1f}s) [REPLAY]"
    )
    write_trace(
        config.output_dir,
        completed.run_id,
        completed.config,
        completed.metrics,
        completed.seed,
    )


def main() -> None:
    import argparse
    from pathlib import Path

    from sparse_blobpool.fuzzer.config import (
        AnomalyThresholds,
        FuzzerConfig,
        ParameterRanges,
    )

    parser = argparse.ArgumentParser(description="Fuzzer autopilot for sparse blobpool simulation")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to TOML configuration file",
    )
    parser.add_argument(
        "--max-runs",
        type=int,
        help="Maximum number of runs (default: unlimited)",
    )

    duration_group = parser.add_mutually_exclusive_group()
    duration_group.add_argument(
        "--duration-secs",
        type=float,
        help="Simulation duration in seconds",
    )
    duration_group.add_argument(
        "--duration-slots",
        type=int,
        help="Simulation duration in slots (1 slot = 12s)",
    )
    duration_group.add_argument(
        "--duration-epochs",
        type=int,
        help="Simulation duration in epochs (1 epoch = 32 slots = 384s)",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("fuzzer_output"),
        help="Output directory (default: fuzzer_output)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="Master seed for reproducibility",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help="Number of worker processes (default: use all CPU cores)",
    )
    parser.add_argument(
        "--trace-all",
        action="store_true",
        help="Write traces for all runs, not just anomalies",
    )
    parser.add_argument(
        "--replay",
        type=int,
        metavar="SEED",
        help="Replay a single run with the given seed",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the monitoring dashboard server",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port for the monitoring server (default: 8000)",
    )

    args = parser.parse_args()

    slot_tail_buffer = SLOT_DURATION_SECS - 0.0001

    if args.duration_secs is not None:
        duration = args.duration_secs
    elif args.duration_slots is not None:
        duration = args.duration_slots * SLOT_DURATION_SECS + slot_tail_buffer
    elif args.duration_epochs is not None:
        duration = args.duration_epochs * SLOTS_PER_EPOCH * SLOT_DURATION_SECS + slot_tail_buffer
    else:
        duration = DEFAULT_DURATION_SLOTS * SLOT_DURATION_SECS + slot_tail_buffer

    if args.config is not None:
        fuzzer_config = FuzzerConfig.from_toml(args.config)
        if args.max_runs is not None:
            fuzzer_config.max_runs = args.max_runs
        if args.seed is not None:
            fuzzer_config.master_seed = args.seed
        if args.trace_all:
            fuzzer_config.trace_on_anomaly_only = False
        if args.workers is not None:
            fuzzer_config.workers = args.workers
        fuzzer_config.simulation_duration = duration
        fuzzer_config.output_dir = args.output_dir
    else:
        fuzzer_config = FuzzerConfig(
            max_runs=args.max_runs,
            simulation_duration=duration,
            parameter_ranges=ParameterRanges(),
            anomaly_thresholds=AnomalyThresholds(),
            output_dir=args.output_dir,
            trace_on_anomaly_only=not args.trace_all,
            master_seed=args.seed,
            workers=args.workers,
        )

    if args.serve:
        from sparse_blobpool.fuzzer.server import start_server_background

        start_server_background(args.output_dir, port=args.port)

    if args.replay is not None:
        replay_run(args.replay, fuzzer_config)
    else:
        run_fuzzer(fuzzer_config)

    if args.serve and args.max_runs is not None:
        print(f"\nFuzzing complete. Server still running at http://localhost:{args.port}")
        print("Press Ctrl+C to exit.")
        signal.pause()


if __name__ == "__main__":
    main()
