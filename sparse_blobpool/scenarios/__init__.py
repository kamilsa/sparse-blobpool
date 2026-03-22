"""Simulation scenario runners."""

from __future__ import annotations

from sparse_blobpool.scenarios.attacks import (
    PoisoningScenarioConfig,
    SpamScenarioConfig,
    WithholdingScenarioConfig,
    run_poisoning_scenario,
    run_spam_scenario,
    run_withholding_scenario,
)


def run_baseline_scenario(*args: object, **kwargs: object) -> object:
    from sparse_blobpool.scenarios.baseline import run_baseline_scenario as _run_baseline_scenario

    return _run_baseline_scenario(*args, **kwargs)

__all__ = [
    "PoisoningScenarioConfig",
    "SpamScenarioConfig",
    "WithholdingScenarioConfig",
    "run_baseline_scenario",
    "run_poisoning_scenario",
    "run_spam_scenario",
    "run_withholding_scenario",
]
