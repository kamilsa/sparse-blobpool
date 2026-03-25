from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

CELLS_PER_BLOB = 128
ALL_ONES = (1 << CELLS_PER_BLOB) - 1
RECONSTRUCTION_THRESHOLD = 64
DEFAULT_MESH_DEGREE = 50
MAX_TXS_PER_SENDER = 16
ANNOUNCE_MSG_BYTES = 200
CELL_BYTES = 2048
REQUEST_MSG_OVERHEAD = 64

# Mainnet 7d sample (Mar 2026): blob tx count by blobs-per-transaction.
MAINNET_BLOBS_PER_TX_COUNTS: dict[int, int] = {
    1: 25215,
    2: 240,
    3: 4699,
    4: 345,
    5: 11500,
    6: 625,
}


def _normalize_blob_count_distribution(counts: dict[int, int]) -> tuple[tuple[int, float], ...]:
    total = sum(counts.values())
    if total <= 0:
        return ((1, 1.0),)
    return tuple((blob_count, count / total) for blob_count, count in sorted(counts.items()))


MAINNET_BLOBS_PER_TX_DISTRIBUTION = _normalize_blob_count_distribution(
    MAINNET_BLOBS_PER_TX_COUNTS
)

# Mainnet blob transaction rate: ~6000 per day (March 2026 data)
# Increased to 3x for load testing: ~18,000 per day
MAINNET_TX_ARRIVAL_RATE = (6000 * 3) / (24 * 3600)  # ≈ 0.2083 tx/s
MAINNET_TX_ARRIVAL_RATE_1X = 6000 / (24 * 3600)  # ≈ 0.0694 tx/s (actual mainnet)


def columns_to_mask(columns: list[int]) -> int:
    mask = 0
    for c in columns:
        mask |= 1 << c
    return mask


def mask_to_columns(mask: int) -> list[int]:
    return [i for i in range(CELLS_PER_BLOB) if mask & (1 << i)]


def popcount(mask: int) -> int:
    return bin(mask).count("1")


class Role(Enum):
    PROVIDER = auto()
    SAMPLER = auto()


class EvictionPolicy(Enum):
    FEE_BASED = auto()
    AGE_BASED = auto()
    HYBRID = auto()


@dataclass(frozen=True)
class HeuristicConfig:
    includability_discount: float = 0.7
    saturation_timeout: float = 30.0
    min_independent_peers: int = 2
    c_extra_max: int = 4
    max_random_failure_rate: float = 0.1
    tracking_window: int = 100
    k_high: int = 2
    k_low: int = 4
    score_threshold: float = 0.5
    conservative_inclusion: bool = True
    provider_probability: float = 0.15
    custody_columns: int = 8
    tx_ttl: float = 300.0
    pool_capacity: int = 15000
    blob_base_fee: float = 1.0
    max_request_to_announce_ratio: float = 5.0
    inbound_score_discount: float = 0.15
    provider_rate_tolerance: float = 0.3
    eviction_policy: EvictionPolicy = EvictionPolicy.FEE_BASED
    age_weight: float = 0.5
    max_announcements_per_second: float = 100.0
    burst_allowance: int = 50
    coverage_prob: float = 0.90
    honest_blobs_per_tx_distribution: tuple[tuple[int, float], ...] = field(
        default_factory=lambda: MAINNET_BLOBS_PER_TX_DISTRIBUTION
    )
    # H6: EMA-based contribution tracking
    h6_ema_alpha: float = 0.05  # EMA smoothing factor
    h6_ema_disconnect_threshold: float = 0.05  # Disconnect when EMA score falls below this
    h6_warmup_blocks: int = 50  # Minimum blocks before evaluating H6 (~600s at 12s blocks)
    block_inclusion_rate: float = 0.99  # 99% of available txs from global stream included


PRESETS: dict[str, HeuristicConfig] = {
    "default": HeuristicConfig(),
    "aggressive_eviction": HeuristicConfig(
        pool_capacity=5000,
        eviction_policy=EvictionPolicy.HYBRID,
    ),
    "strict_rate_limit": HeuristicConfig(
        max_announcements_per_second=10.0,
        burst_allowance=20,
    ),
    "short_ttl": HeuristicConfig(tx_ttl=30.0),
    "high_provider": HeuristicConfig(provider_probability=0.5),
}


@dataclass
class Scenario:
    n_honest: int = 40
    attackers: list[tuple[int, str, dict[str, Any]]] = field(default_factory=list)
    tx_arrival_rate: float = 2.0
    t_end: float = 300.0
    blob_base_fee: float = 1.0
    block_interval: float = 12.0
    inbound_ratio: float = 0.68
