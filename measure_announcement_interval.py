"""Measure inter-announcement intervals in the sparse blobpool network simulator.

Instruments the Node._handle_announcement method to record the time of each
NewPooledTransactionHashes message per (node, tx_hash) pair, then computes
the distribution of intervals between 1st and 2nd announcement.

This validates the saturation_timeout parameter: if the 2nd announcement
typically arrives within X ms, then saturation_timeout >> X is safe.
"""

from __future__ import annotations

import statistics
import time
from collections import defaultdict

from sparse_blobpool.actors.honest import Node
from sparse_blobpool.config import SimulationConfig
from sparse_blobpool.core.simulator import Simulator
from sparse_blobpool.protocol.constants import ALL_ONES
from sparse_blobpool.protocol.messages import NewPooledTransactionHashes

# Global tracker: (node_id, tx_hash) -> list of provider announcement times
announcement_times: dict[tuple, list[float]] = defaultdict(list)

# Monkey-patch Node._handle_announcement to record timing
_original_handle_announcement = Node._handle_announcement


def _instrumented_handle_announcement(self: Node, msg: NewPooledTransactionHashes) -> None:
    """Wrapper that records provider announcement arrival times before processing."""
    # Only track announcements from providers (cell_mask == ALL_ONES)
    if msg.cell_mask == ALL_ONES:
        for i, tx_hash in enumerate(msg.hashes):
            tx_type = msg.types[i] if i < len(msg.types) else 0
            if tx_type == 3:
                key = (self._id, tx_hash)
                announcement_times[key].append(self._simulator.current_time)

    _original_handle_announcement(self, msg)


Node._handle_announcement = _instrumented_handle_announcement


def run_measurement(
    node_count: int = 200,
    mesh_degree: int = 50,
    num_transactions: int = 20,
    duration: float = 120.0,
    seed: int = 42,
) -> None:
    config = SimulationConfig(
        node_count=node_count,
        mesh_degree=mesh_degree,
        duration=duration,
        seed=seed,
    )

    print(f"Building simulation: {node_count} nodes, mesh_degree={mesh_degree}")
    t0 = time.time()
    sim = Simulator.build(config)
    print(f"  Build time: {time.time() - t0:.1f}s")

    # Broadcast transactions with realistic spacing
    # Mainnet: ~3 type-3 txs per block (12s), so ~0.25 tx/s = 4s between txs
    tx_interval = 4.0  # seconds between type-3 transactions
    print(f"Broadcasting {num_transactions} transactions at ~{1/tx_interval:.2f} tx/s")

    for i in range(num_transactions):
        origin_idx = sim.rng.randint(0, len(sim.nodes) - 1)
        tx_hash = sim.broadcast_transaction(sim.nodes[origin_idx])
        # Run simulation up to the next tx broadcast time
        if i < num_transactions - 1:
            next_time = (i + 1) * tx_interval
            sim.run(next_time)

    # Run remaining simulation
    sim.block_producer.start()
    print(f"Running simulation for {duration}s...")
    t0 = time.time()
    sim.run(duration)
    print(f"  Simulation time: {time.time() - t0:.1f}s")
    print(f"  Events processed: {sim.events_processed}")

    # Analyze announcement intervals
    intervals_1_to_2 = []
    intervals_all = []
    announcement_counts = []

    for key, times in announcement_times.items():
        times.sort()
        n = len(times)
        announcement_counts.append(n)

        if n >= 2:
            interval_12 = (times[1] - times[0]) * 1000  # ms
            intervals_1_to_2.append(interval_12)

        for j in range(1, n):
            intervals_all.append((times[j] - times[j - 1]) * 1000)

    print(f"\n{'='*60}")
    print("ANNOUNCEMENT INTERVAL ANALYSIS")
    print(f"{'='*60}")
    print(f"Total (node, tx_hash) pairs tracked: {len(announcement_times)}")
    print(f"Pairs with ≥2 announcements: {len(intervals_1_to_2)}")

    if announcement_counts:
        print(f"\nAnnouncements per (node, tx_hash):")
        print(f"  min={min(announcement_counts)}, "
              f"median={statistics.median(announcement_counts):.0f}, "
              f"max={max(announcement_counts)}, "
              f"mean={statistics.mean(announcement_counts):.1f}")

    if intervals_1_to_2:
        intervals_1_to_2.sort()
        n = len(intervals_1_to_2)
        print(f"\nInterval between 1st and 2nd announcement (ms):")
        print(f"  min    = {min(intervals_1_to_2):.3f}")
        print(f"  p10    = {intervals_1_to_2[int(n*0.10)]:.3f}")
        print(f"  p25    = {intervals_1_to_2[int(n*0.25)]:.3f}")
        print(f"  median = {statistics.median(intervals_1_to_2):.3f}")
        print(f"  p75    = {intervals_1_to_2[int(n*0.75)]:.3f}")
        print(f"  p90    = {intervals_1_to_2[int(n*0.90)]:.3f}")
        print(f"  p95    = {intervals_1_to_2[int(n*0.95)]:.3f}")
        print(f"  p99    = {intervals_1_to_2[int(n*0.99)]:.3f}")
        print(f"  max    = {max(intervals_1_to_2):.3f}")
        print(f"  mean   = {statistics.mean(intervals_1_to_2):.3f}")
        print(f"  stdev  = {statistics.stdev(intervals_1_to_2):.3f}")

        # What fraction complete within various thresholds
        thresholds = [50, 100, 200, 500, 1000, 2000, 5000]
        print(f"\n  Fraction of nodes receiving 2nd announcement within:")
        for t in thresholds:
            frac = sum(1 for x in intervals_1_to_2 if x <= t) / n
            print(f"    ≤{t:>5}ms: {frac*100:.1f}%")
    else:
        print("\nNo (node, tx_hash) pairs received 2 or more announcements!")

    if intervals_all:
        print(f"\nAll consecutive inter-announcement intervals (ms):")
        intervals_all.sort()
        n = len(intervals_all)
        print(f"  min    = {min(intervals_all):.3f}")
        print(f"  median = {statistics.median(intervals_all):.3f}")
        print(f"  p95    = {intervals_all[int(n*0.95)]:.3f}")
        print(f"  p99    = {intervals_all[int(n*0.99)]:.3f}")
        print(f"  max    = {max(intervals_all):.3f}")


if __name__ == "__main__":
    run_measurement()
