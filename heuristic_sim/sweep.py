#!/usr/bin/env python3
"""Parameter sweep for blobpool heuristic tuning.

Usage:
    uv run python -m heuristic_sim.sweep
    uv run python -m heuristic_sim.sweep --param saturation_timeout --range 10,20,30,45,60
    uv run python -m heuristic_sim.sweep --scenario partial_withholders --param c_extra_max --seeds 20
    uv run python -m heuristic_sim.sweep --scenario ema_analysis --seeds 10
"""

from __future__ import annotations

import argparse
import sys

from heuristic_sim.config import (
    MAINNET_TX_ARRIVAL_RATE,
    MAINNET_TX_ARRIVAL_RATE_1X,
    HeuristicConfig,
    Scenario,
)
from heuristic_sim.runner import run_simulation

# ---------------------------------------------------------------------------
# Named scenarios
# ---------------------------------------------------------------------------

SCENARIOS: dict[str, Scenario] = {
    "default": Scenario(
        n_honest=30,
        attackers=[
            (3, "spammer", {"rate": 5.0, "below_includability": True}),
            (3, "withholder", {"random_fail_rate": 1.0}),
            (2, "spoofer", {}),
            (2, "free_rider", {}),
            (2, "non_announcer", {}),
            (3, "selective_signaler", {"n_senders": 5, "txs_per_sender": 16}),
        ],
        tx_arrival_rate=MAINNET_TX_ARRIVAL_RATE,
        t_end=1800.0,
    ),
    "partial_withholders": Scenario(
        n_honest=30,
        attackers=[
            (1, "partial_withholder_25", {"owned_fraction": 0.25}),
            (1, "partial_withholder_50", {"owned_fraction": 0.50}),
            (1, "partial_withholder_75", {"owned_fraction": 0.75}),
        ],
        tx_arrival_rate=MAINNET_TX_ARRIVAL_RATE,
        t_end=1800.0,
    ),
    "h4_full": Scenario(
        n_honest=30,
        attackers=[
            (3, "withholder", {"random_fail_rate": 1.0}),
            (2, "spoofer", {}),
            (1, "partial_withholder_25", {"owned_fraction": 0.25}),
            (1, "partial_withholder_50", {"owned_fraction": 0.50}),
            (1, "partial_withholder_75", {"owned_fraction": 0.75}),
        ],
        tx_arrival_rate=MAINNET_TX_ARRIVAL_RATE,
        t_end=1800.0,
    ),
    "low_coverage": Scenario(
        n_honest=30,
        attackers=[
            (2, "non_announcer", {}),
            (1, "low_coverage_10", {"coverage_prob": 0.10}),
            (1, "low_coverage_20", {"coverage_prob": 0.20}),
            (1, "low_coverage_30", {"coverage_prob": 0.30}),
        ],
        tx_arrival_rate=MAINNET_TX_ARRIVAL_RATE,
        t_end=1800.0,
    ),
    "partial_non_announcers": Scenario(
        n_honest=30,
        attackers=[
            (2, "non_announcer", {}),
            (1, "partial_non_announcer_10", {"announce_prob": 0.10}),
            (1, "partial_non_announcer_20", {"announce_prob": 0.20}),
            (1, "partial_non_announcer_30", {"announce_prob": 0.30}),
        ],
        tx_arrival_rate=MAINNET_TX_ARRIVAL_RATE,
        t_end=1800.0,
    ),
    "ema_analysis": Scenario(
        n_honest=30,
        attackers=[
            (2, "non_announcer", {}),
            (2, "free_rider", {}),
            (1, "low_coverage_10", {"coverage_prob": 0.10}),
            (1, "low_coverage_20", {"coverage_prob": 0.20}),
            (1, "low_coverage_30", {"coverage_prob": 0.30}),
        ],
        tx_arrival_rate=MAINNET_TX_ARRIVAL_RATE_1X,
        t_end=1800.0,
    ),
}

# ---------------------------------------------------------------------------
# Sweep ranges (param name -> list of values)
# ---------------------------------------------------------------------------

SWEEP_RANGES: dict[str, list[float]] = {
    "includability_discount": [0.5, 0.6, 0.7, 0.8, 0.9],
    "saturation_timeout": [0.5, 1.0, 2.0, 5.0, 10.0, 30.0],
    "c_extra_max": [1, 2, 4, 8, 16, 32, 64],
    "max_random_failure_rate": [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    "k_high": [1, 2, 3],
    "k_low": [2, 3, 4, 6],
    "max_request_to_announce_ratio": [2.0, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0],
    "inbound_score_discount": [0.0, 0.05, 0.10, 0.15, 0.25],
}


def run_sweep(
    param: str,
    values: list[float],
    scenario: Scenario,
    seed: int = 42,
    seeds: int = 1,
) -> list[tuple[float, object]]:
    """Run sweep over *values* of *param*.

    When *seeds* > 1, each value is run over seeds 1..*seeds* and results are
    aggregated.  When *seeds* == 1, a single run with *seed* is used.
    """
    results = []
    seed_list = list(range(1, seeds + 1)) if seeds > 1 else [seed]
    for val in values:
        overrides = {param: type(getattr(HeuristicConfig(), param))(val)}
        config = HeuristicConfig(**overrides)
        seed_results = []
        for s in seed_list:
            result = run_simulation(config, scenario, seed=s)
            seed_results.append(result)
        results.append((val, seed_results))
    return results


def _agg(seed_results: list, attr: str) -> int:
    return sum(getattr(r, attr) for r in seed_results)


def _agg_behavior(seed_results: list, attr: str, behavior: str) -> int:
    return sum(getattr(r, attr).get(behavior, 0) for r in seed_results)


def _agg_latencies(seed_results: list, behavior: str) -> list[float]:
    lats: list[float] = []
    for r in seed_results:
        lats.extend(r.detection_latencies.get(behavior, []))
    return lats


def print_sweep_table(
    param: str, results: list[tuple[float, list]], seeds: int
) -> None:
    print(f"\n{'=' * 90}")
    print(f"Sweep: {param} ({seeds} seed{'s' if seeds > 1 else ''})")

    if results:
        _, first_list = results[0]
        first = first_list[0]
        attackers = {b: n for b, n in first.peer_counts.items() if b != "honest"}
        if attackers:
            parts = [f"{n}x {b}" for b, n in sorted(attackers.items())]
            print(f"Attackers: {', '.join(parts)}")

    print(f"{'=' * 90}")
    header = (
        f"{'Value':<12} {'Accepted':<10} {'H1 Rej':<8} {'H2 Evict':<10} "
        f"{'H4':<10} {'H5':<10} {'H6':<10} {'Detected':<12} {'FP':<5}"
    )
    print(header)
    print("-" * len(header))
    for val, seed_results in results:
        first = seed_results[0]
        h4_total = (
            first.peer_counts.get("withholder", 0) + first.peer_counts.get("spoofer", 0)
        ) * len(seed_results)
        h5_total = (
            first.peer_counts.get("free_rider", 0)
            + first.peer_counts.get("non_announcer", 0)
        ) * len(seed_results)
        h4_disc = _agg(seed_results, "h4_disconnects")
        h5_disc = _agg(seed_results, "h5_disconnects")
        h4_str = f"{h4_disc}/{h4_total}" if h4_total else str(h4_disc)
        h5_str = f"{h5_disc}/{h5_total}" if h5_total else str(h5_disc)
        attacker_total = sum(
            n for b, n in first.peer_counts.items() if b != "honest"
        ) * len(seed_results)
        detected_total = sum(
            _agg_behavior(seed_results, "disconnects_by_behavior", b)
            for b in first.peer_counts
            if b != "honest"
        )
        det_str = f"{detected_total}/{attacker_total}"
        accepted = _agg(seed_results, "total_accepted") // len(seed_results)
        h1_rej = _agg(seed_results, "h1_rejections") // len(seed_results)
        h2_evict = _agg(seed_results, "h2_evictions") // len(seed_results)
        h6_disc = _agg(seed_results, "h6_disconnects")
        fp = _agg(seed_results, "false_positives")
        print(
            f"{val:<12} {accepted:<10} {h1_rej:<8} "
            f"{h2_evict:<10} {h4_str:<10} "
            f"{h5_str:<10} {h6_disc:<10} {det_str:<12} "
            f"{fp:<5}"
        )


def print_latency_table(
    param: str,
    results: list[tuple[float, list]],
    behaviors: list[str],
    seeds: int,
) -> None:
    """Print detection rate and average latency per behavior."""
    print(f"\n{'=' * 90}")
    print(f"Detection latency: {param} ({seeds} seed{'s' if seeds > 1 else ''})")
    print(f"{'=' * 90}")

    cols = ["Value"]
    for b in behaviors:
        cols.extend([f"{b} det", f"{b} lat"])
    cols.append("FP")
    header = "  ".join(f"{c:<16}" for c in cols)
    print(header)
    print("-" * len(header))

    for val, seed_results in results:
        first = seed_results[0]
        parts = [f"{val:<16}"]
        total_per_behavior = {
            b: first.peer_counts.get(b, 0) * len(seed_results) for b in behaviors
        }
        for b in behaviors:
            det = _agg_behavior(seed_results, "disconnects_by_behavior", b)
            total = total_per_behavior[b]
            lats = _agg_latencies(seed_results, b)
            lat_str = f"{sum(lats) / len(lats):.1f} s" if lats else "—"
            parts.append(f"{det}/{total:<14}")
            parts.append(f"{lat_str:<16}")
        fp = _agg(seed_results, "false_positives")
        parts.append(str(fp))
        print("  ".join(parts))


def run_ema_sweep(scenario: Scenario, seeds: int) -> None:
    """Special double-sweep for H6 EMA alpha × threshold."""
    alphas = [0.01, 0.02, 0.05, 0.10, 0.20]
    thresholds = [0.05, 0.10, 0.15]
    seed_list = list(range(1, seeds + 1))

    print(f"\n{'=' * 90}")
    print(f"EMA alpha × threshold sweep ({seeds} seeds)")
    print(f"{'=' * 90}")
    header = (
        f"{'alpha':<8} {'thresh':<8} {'Honest FP':<12} "
        f"{'lc10 det':<10} {'lc10 lat':<10} "
        f"{'lc20 det':<10} {'lc20 lat':<10} "
        f"{'lc30 det':<10} {'lc30 lat':<10}"
    )
    print(header)
    print("-" * len(header))

    for alpha in alphas:
        for threshold in thresholds:
            config = HeuristicConfig(
                h6_ema_alpha=alpha,
                h6_ema_disconnect_threshold=threshold,
            )
            fp = 0
            lc_det = {"low_coverage_10": 0, "low_coverage_20": 0, "low_coverage_30": 0}
            lc_lats: dict[str, list[float]] = {
                "low_coverage_10": [],
                "low_coverage_20": [],
                "low_coverage_30": [],
            }
            n_honest = 0
            for s in seed_list:
                r = run_simulation(config, scenario, seed=s)
                fp += r.false_positives
                n_honest += r.peer_counts.get("honest", 0)
                for b in lc_det:
                    lc_det[b] += r.disconnects_by_behavior.get(b, 0)
                    lc_lats[b].extend(r.detection_latencies.get(b, []))

            total_per = len(seed_list)
            parts = []
            for b in ["low_coverage_10", "low_coverage_20", "low_coverage_30"]:
                det = lc_det[b]
                lats = lc_lats[b]
                lat_str = f"{sum(lats) / len(lats):.0f} s" if lats else "—"
                parts.append(f"{det}/{total_per:<8}")
                parts.append(f"{lat_str:<10}")

            print(
                f"{alpha:<8} {threshold:<8} {fp}/{n_honest:<10} "
                + "  ".join(parts)
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Blobpool heuristic parameter sweep")
    parser.add_argument("--param", type=str, default=None)
    parser.add_argument("--range", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42, help="Seed for single-seed runs")
    parser.add_argument("--seeds", type=int, default=1, help="Number of seeds (1..N)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="default",
        choices=list(SCENARIOS.keys()),
        help="Named scenario to use",
    )
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]

    # Special case: EMA double-sweep
    if args.scenario == "ema_analysis" and args.param is None:
        run_ema_sweep(scenario, args.seeds if args.seeds > 1 else 10)
        return

    if args.param:
        values = (
            [float(v) for v in args.range.split(",")]
            if args.range
            else SWEEP_RANGES.get(args.param, [])
        )
        if not values:
            print(f"No range defined for {args.param}", file=sys.stderr)
            sys.exit(1)
        results = run_sweep(args.param, values, scenario, args.seed, args.seeds)
        print_sweep_table(args.param, results, args.seeds)
        # Print latency table for scenarios with partial withholders or low coverage
        latency_behaviors = [
            b
            for b in (results[0][1][0].peer_counts if results else {})
            if "partial" in b or "low_coverage" in b or b == "non_announcer"
        ]
        if latency_behaviors:
            print_latency_table(args.param, results, latency_behaviors, args.seeds)
    else:
        for param, values in SWEEP_RANGES.items():
            results = run_sweep(param, values, scenario, args.seed, args.seeds)
            print_sweep_table(param, results, args.seeds)


if __name__ == "__main__":
    main()
