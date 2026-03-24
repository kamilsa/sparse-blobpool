from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing import get_context
from os import cpu_count
from random import Random
from typing import TYPE_CHECKING, Any

from sparse_blobpool.fuzzer.generator import (
    config_to_dict,
    generate_mempool_saturation_target,
    generate_run_id,
    generate_simulation_config,
    validate_config,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from sparse_blobpool.config import SimulationConfig
    from sparse_blobpool.fuzzer.config import FuzzerConfig


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    run_seed: int
    sim_config: SimulationConfig
    config_dict: dict[str, object]
    num_transactions: int
    simulated_seconds: float
    rng_state: object | None = None


@dataclass(frozen=True)
class CompletedRun:
    run_id: str
    seed: int
    scenario: str
    status: str
    anomalies: list[str]
    metrics: dict[str, object]
    config: dict[str, object]
    wall_clock_seconds: float
    simulated_seconds: float
    timestamp_start: str
    timestamp_end: str
    attack: dict[str, object] | None = None
    error: str | None = None

    def to_summary(self) -> dict[str, object]:
        summary = {
            "run_id": self.run_id,
            "seed": self.seed,
            "scenario": self.scenario,
            "status": self.status,
            "anomalies": self.anomalies,
            "metrics": self.metrics,
            "config": self.config,
            "wall_clock_seconds": self.wall_clock_seconds,
            "simulated_seconds": self.simulated_seconds,
            "timestamp_start": self.timestamp_start,
            "timestamp_end": self.timestamp_end,
        }
        if self.attack is not None:
            summary["attack"] = self.attack
        if self.error is not None:
            summary["error"] = self.error
        return summary


def resolve_worker_count(workers: int | None) -> int:
    if workers is None or workers <= 0:
        return max(1, cpu_count() or 1)
    return workers


def build_run_manifest(run_seed: int, run_rng: Random, config: FuzzerConfig) -> RunManifest | None:
    run_id = generate_run_id(run_rng)
    saturation_target = generate_mempool_saturation_target(
        run_rng, config.parameter_ranges.mempool_saturation_target
    )

    sim_config = generate_simulation_config(
        run_rng,
        config.parameter_ranges,
        config.simulation_duration,
    )

    num_slots = int(config.simulation_duration / sim_config.slot_duration)
    num_transactions = max(1, int(saturation_target * sim_config.max_blobs_per_block * num_slots))

    is_valid, _validation_errors = validate_config(sim_config)
    if not is_valid:
        return None

    return RunManifest(
        run_id=run_id,
        run_seed=run_seed,
        sim_config=sim_config,
        config_dict=config_to_dict(sim_config),
        num_transactions=num_transactions,
        simulated_seconds=config.simulation_duration,
        rng_state=run_rng.getstate(),
    )


def iter_run_manifests(
    config: FuzzerConfig,
    rng: Random,
    should_continue: Callable[[], bool],
) -> Iterator[RunManifest]:
    generated = 0
    while should_continue() and (config.max_runs is None or generated < config.max_runs):
        run_seed = rng.randint(0, 2**31 - 1)
        run_rng = Random(run_seed)
        manifest = build_run_manifest(run_seed, run_rng, config)
        if manifest is None:
            continue
        generated += 1
        yield manifest


def execute_manifests(
    manifests: Iterable[RunManifest],
    worker_fn: Callable[..., CompletedRun],
    *worker_args: object,
    max_workers: int,
) -> Iterator[CompletedRun]:
    if max_workers <= 1:
        for manifest in manifests:
            yield worker_fn(manifest, *worker_args)
        return

    manifest_iter = iter(manifests)
    mp_context = get_context("spawn")

    with ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context) as executor:
        pending: dict[Future[CompletedRun], RunManifest] = {}

        def submit_next() -> bool:
            try:
                manifest = next(manifest_iter)
            except StopIteration:
                return False
            pending[executor.submit(worker_fn, manifest, *worker_args)] = manifest
            return True

        for _ in range(max_workers):
            if not submit_next():
                break

        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future)
                yield future.result()
                submit_next()
