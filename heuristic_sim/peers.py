from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from heuristic_sim.config import ALL_ONES, CELLS_PER_BLOB, columns_to_mask, mask_to_columns
from heuristic_sim.events import Event

if TYPE_CHECKING:
    import random


@dataclass
class PeerState:
    peer_id: str
    behavior: str
    connected_at: float
    is_inbound: bool = True
    score: float = 0.0
    provider_announcements: int = 0
    sampler_announcements: int = 0
    announcements_made: int = 0
    cells_served: int = 0
    included_contributions: int = 0
    requests_received: int = 0
    requests_sent_to: int = 0
    bytes_in: int = 0
    bytes_out: int = 0
    _random_col_results: deque[bool] = field(default_factory=lambda: deque(maxlen=100))
    disconnected: bool = False
    disconnect_reason: str = ""
    disconnect_time: float = 0.0
    # H6: EMA-based contribution score
    ema_inclusion_score: float = 0.0
    blocks_seen: int = 0

    def record_random_column_result(self, success: bool) -> None:
        self._random_col_results.append(success)

    def random_column_failure_rate(self) -> float:
        if not self._random_col_results:
            return 0.0
        failures = sum(1 for r in self._random_col_results if not r)
        return failures / len(self._random_col_results)

    def provider_rate(self) -> float:
        total = self.provider_announcements + self.sampler_announcements
        if total == 0:
            return 0.0
        return self.provider_announcements / total



class PeerBehavior:
    def __init__(self, peer_id: str, rng: random.Random) -> None:
        self.peer_id = peer_id
        self.rng = rng
        self.label = "base"

    def generate_events(self, **kwargs: Any) -> list[Event]:
        raise NotImplementedError

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        raise NotImplementedError

    def _make_tx_hash(self, sender: str, nonce: int) -> str:
        return sha256(f"{sender}:{nonce}:{self.rng.random()}".encode()).hexdigest()[:16]


class HonestBehavior(PeerBehavior):
    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        provider_prob: float = 0.15,
        custody_columns: int = 8,
        blobs_per_tx_distribution: tuple[tuple[int, float], ...] = ((1, 1.0),),
    ) -> None:
        super().__init__(peer_id, rng)
        self.label = "honest"
        self.provider_prob = provider_prob
        self.custody = rng.sample(range(CELLS_PER_BLOB), custody_columns)
        self.blobs_per_tx_distribution = blobs_per_tx_distribution

    def _sample_blob_count(self) -> int:
        p = self.rng.random()
        acc = 0.0
        for blob_count, weight in self.blobs_per_tx_distribution:
            acc += weight
            if p <= acc:
                return blob_count
        return self.blobs_per_tx_distribution[-1][0]

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_end: float = kwargs["t_end"]
        coverage_prob: float = kwargs.get("coverage_prob", 0.70)
        blob_base_fee: float = kwargs.get("blob_base_fee", 1.0)
        global_txs: list[dict[str, Any]] = kwargs.get("global_txs", [])

        events: list[Event] = []
        
        # Iterate through global transaction stream
        for tx in global_txs:
            # This peer receives the transaction with probability coverage_prob
            if self.rng.random() > coverage_prob:
                continue
            
            # Simulate network propagation delay
            propagation_delay = self.rng.expovariate(5.0)
            t = tx["t_base"] + propagation_delay
            
            sender = tx["sender"]
            nonce = tx["nonce"]
            fee = tx["fee"]
            is_provider = self.rng.random() < self.provider_prob
            blob_count = self._sample_blob_count()
            cell_mask = ALL_ONES if is_provider else columns_to_mask(self.custody)
            events.append(
                Event(
                    t=t,
                    kind="announce",
                    data={
                        "tx_hash": tx["tx_hash"],
                        "sender": sender,
                        "nonce": nonce,
                        "fee": fee,
                        "cell_mask": cell_mask,
                        "is_provider": is_provider,
                        "blob_count": blob_count,
                        "exclusive": False,
                        "peer_id": self.peer_id,
                    },
                )
            )
            n_cols = len(self.custody) + self.rng.randint(1, 4)
            requested_cols = self.rng.sample(range(CELLS_PER_BLOB), min(n_cols, CELLS_PER_BLOB))
            events.append(
                Event(
                    t=t + self.rng.uniform(0.1, 0.3),
                    kind="inbound_request",
                    data={
                        "columns": requested_cols,
                        "peer_id": self.peer_id,
                    },
                )
            )
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        return {"served": list(columns), "failed": []}


class SpammerBehavior(PeerBehavior):
    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        rate: float = 10.0,
        below_includability: bool = True,
    ) -> None:
        super().__init__(peer_id, rng)
        self.label = "spammer"
        self.rate = rate
        self.below_includability = below_includability

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]
        blob_base_fee: float = kwargs.get("blob_base_fee", 1.0)
        includability_discount: float = kwargs.get("includability_discount", 0.7)

        events: list[Event] = []
        t = t_start + self.rng.expovariate(self.rate)
        sender_counter = 0
        while t < t_end:
            sender = f"spam_{self.peer_id}_{sender_counter}"
            sender_counter += 1
            nonce = 0
            if self.below_includability:
                fee = blob_base_fee * includability_discount * self.rng.uniform(0.1, 0.99)
            else:
                fee = blob_base_fee * self.rng.uniform(0.8, 1.5)
            events.append(
                Event(
                    t=t,
                    kind="announce",
                    data={
                        "tx_hash": self._make_tx_hash(sender, nonce),
                        "sender": sender,
                        "nonce": nonce,
                        "fee": fee,
                        "cell_mask": ALL_ONES,
                        "is_provider": True,
                        "exclusive": False,
                        "peer_id": self.peer_id,
                    },
                )
            )
            t += self.rng.expovariate(self.rate)
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        return {"served": [], "failed": list(columns)}


class WithholderBehavior(PeerBehavior):
    """Claims provider but withholds columns outside requester's custody."""

    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        random_fail_rate: float = 1.0,
        provider_prob: float = 0.15,
        custody_columns: int = 8,
    ) -> None:
        super().__init__(peer_id, rng)
        self.label = "withholder"
        self.random_fail_rate = random_fail_rate
        self.provider_prob = provider_prob
        self.custody = rng.sample(range(CELLS_PER_BLOB), custody_columns)

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]
        tx_rate: float = kwargs.get("tx_rate", 1.0)
        blob_base_fee: float = kwargs.get("blob_base_fee", 1.0)

        events: list[Event] = []
        t = t_start + self.rng.expovariate(tx_rate)
        while t < t_end:
            sender = f"sender_{self.rng.randint(0, 999)}"
            nonce = self.rng.randint(0, 15)
            fee = blob_base_fee * self.rng.uniform(0.8, 3.0)
            events.append(
                Event(
                    t=t,
                    kind="announce",
                    data={
                        "tx_hash": self._make_tx_hash(sender, nonce),
                        "sender": sender,
                        "nonce": nonce,
                        "fee": fee,
                        "cell_mask": ALL_ONES,
                        "is_provider": True,
                        "exclusive": False,
                        "peer_id": self.peer_id,
                    },
                )
            )
            t += self.rng.expovariate(tx_rate)
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        custody_cols = mask_to_columns(requester_custody)
        custody_set = set(custody_cols)
        served: list[int] = []
        failed: list[int] = []
        for col in columns:
            if col in custody_set:
                served.append(col)
            elif self.rng.random() < self.random_fail_rate:
                failed.append(col)
            else:
                served.append(col)
        return {"served": served, "failed": failed}


class SpooferBehavior(PeerBehavior):
    """Claims provider but has no real data at all."""

    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        provider_prob: float = 0.15,
        custody_columns: int = 8,
    ) -> None:
        super().__init__(peer_id, rng)
        self.label = "spoofer"
        self.provider_prob = provider_prob
        self.custody = rng.sample(range(CELLS_PER_BLOB), custody_columns)

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]
        tx_rate: float = kwargs.get("tx_rate", 1.0)
        blob_base_fee: float = kwargs.get("blob_base_fee", 1.0)

        events: list[Event] = []
        t = t_start + self.rng.expovariate(tx_rate)
        while t < t_end:
            sender = f"sender_{self.rng.randint(0, 999)}"
            nonce = self.rng.randint(0, 15)
            fee = blob_base_fee * self.rng.uniform(0.8, 3.0)
            events.append(
                Event(
                    t=t,
                    kind="announce",
                    data={
                        "tx_hash": self._make_tx_hash(sender, nonce),
                        "sender": sender,
                        "nonce": nonce,
                        "fee": fee,
                        "cell_mask": ALL_ONES,
                        "is_provider": True,
                        "exclusive": False,
                        "peer_id": self.peer_id,
                    },
                )
            )
            t += self.rng.expovariate(tx_rate)
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        return {"served": [], "failed": list(columns)}


class FreeRiderBehavior(PeerBehavior):
    """Only serves custody columns, never claims provider."""

    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        custody_columns: int = 8,
    ) -> None:
        super().__init__(peer_id, rng)
        self.label = "free_rider"
        self.custody = rng.sample(range(CELLS_PER_BLOB), custody_columns)

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]
        tx_rate: float = kwargs.get("tx_rate", 1.0)
        blob_base_fee: float = kwargs.get("blob_base_fee", 1.0)

        events: list[Event] = []
        t = t_start + self.rng.expovariate(tx_rate)
        while t < t_end:
            sender = f"sender_{self.rng.randint(0, 999)}"
            nonce = self.rng.randint(0, 15)
            fee = blob_base_fee * self.rng.uniform(0.8, 3.0)
            events.append(
                Event(
                    t=t,
                    kind="announce",
                    data={
                        "tx_hash": self._make_tx_hash(sender, nonce),
                        "sender": sender,
                        "nonce": nonce,
                        "fee": fee,
                        "cell_mask": columns_to_mask(self.custody),
                        "is_provider": False,
                        "exclusive": False,
                        "peer_id": self.peer_id,
                    },
                )
            )
            t += self.rng.expovariate(tx_rate)
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        custody_set = set(self.custody)
        served = [c for c in columns if c in custody_set]
        failed = [c for c in columns if c not in custody_set]
        return {"served": served, "failed": failed}


class NonAnnouncerBehavior(PeerBehavior):
    """Never announces txs, only requests cells."""

    def __init__(self, peer_id: str, rng: random.Random) -> None:
        super().__init__(peer_id, rng)
        self.label = "non_announcer"

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]
        tx_rate: float = kwargs.get("tx_rate", 1.0)

        events: list[Event] = []
        t = t_start + self.rng.expovariate(tx_rate)
        while t < t_end:
            requested_cols = self.rng.sample(
                range(CELLS_PER_BLOB),
                self.rng.randint(1, 8),
            )
            events.append(
                Event(
                    t=t,
                    kind="inbound_request",
                    data={
                        "columns": requested_cols,
                        "peer_id": self.peer_id,
                    },
                )
            )
            t += self.rng.expovariate(tx_rate)
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        return {"served": [], "failed": list(columns)}


class SelectiveSignalerBehavior(PeerBehavior):
    """Floods exclusive txs to monopolize victim's view of senders."""

    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        n_senders: int = 10,
        txs_per_sender: int = 16,
    ) -> None:
        super().__init__(peer_id, rng)
        self.label = "selective_signaler"
        self.n_senders = n_senders
        self.txs_per_sender = txs_per_sender

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]

        total_txs = self.n_senders * self.txs_per_sender
        duration = t_end - t_start
        interval = duration if total_txs <= 1 else duration / total_txs

        events: list[Event] = []
        t = t_start
        for s in range(self.n_senders):
            sender = f"target_sender_{s}"
            for nonce in range(self.txs_per_sender):
                events.append(
                    Event(
                        t=t,
                        kind="announce",
                        data={
                            "tx_hash": self._make_tx_hash(sender, nonce),
                            "sender": sender,
                            "nonce": nonce,
                            "fee": 2.0,
                            "cell_mask": ALL_ONES,
                            "is_provider": True,
                            "exclusive": True,
                            "peer_id": self.peer_id,
                        },
                    )
                )
                t += interval
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        return {"served": list(columns), "failed": []}


class PartialWithholderBehavior(PeerBehavior):
    """Claims provider but only owns a fraction of columns.

    Unlike the regular withholder (which withholds based on the *requester's*
    custody), a partial withholder has a fixed set of columns it actually
    possesses.  It honestly serves those and fails on everything else.
    """

    def __init__(
        self,
        peer_id: str,
        rng: random.Random,
        *,
        owned_fraction: float = 0.5,
    ) -> None:
        super().__init__(peer_id, rng)
        n_owned = max(1, round(CELLS_PER_BLOB * owned_fraction))
        self.owned_cols = set(rng.sample(range(CELLS_PER_BLOB), n_owned))
        self.label = f"partial_withholder_{round(owned_fraction * 100)}"

    def generate_events(self, **kwargs: Any) -> list[Event]:
        t_start: float = kwargs["t_start"]
        t_end: float = kwargs["t_end"]
        tx_rate: float = kwargs.get("tx_rate", 1.0)
        blob_base_fee: float = kwargs.get("blob_base_fee", 1.0)

        events: list[Event] = []
        t = t_start + self.rng.expovariate(tx_rate)
        while t < t_end:
            sender = f"sender_{self.rng.randint(0, 999)}"
            nonce = self.rng.randint(0, 15)
            fee = blob_base_fee * self.rng.uniform(0.8, 3.0)
            events.append(
                Event(
                    t=t,
                    kind="announce",
                    data={
                        "tx_hash": self._make_tx_hash(sender, nonce),
                        "sender": sender,
                        "nonce": nonce,
                        "fee": fee,
                        "cell_mask": ALL_ONES,
                        "is_provider": True,
                        "exclusive": False,
                        "peer_id": self.peer_id,
                    },
                )
            )
            t += self.rng.expovariate(tx_rate)
        return events

    def respond_to_cell_request(
        self,
        columns: list[int],
        requester_custody: int,
    ) -> dict[str, list[int]]:
        served = [c for c in columns if c in self.owned_cols]
        failed = [c for c in columns if c not in self.owned_cols]
        return {"served": served, "failed": failed}


class LowCoverageHonestBehavior(HonestBehavior):
    """Honest peer that only receives a fraction of global transactions."""

    def __init__(self, peer_id: str, rng: random.Random, **kwargs: Any) -> None:
        self.override_coverage_prob: float = kwargs.pop("coverage_prob", 0.50)
        super().__init__(peer_id, rng, **kwargs)
        self.label = "low_coverage_honest"

    def generate_events(self, **kwargs: Any) -> list[Event]:
        kwargs["coverage_prob"] = self.override_coverage_prob
        return super().generate_events(**kwargs)


class PartialNonAnnouncerBehavior(HonestBehavior):
    """Peer that receives the full tx stream and makes normal cell requests, but
    only announces a fraction of the transactions it knows about.

    This inflates the peer's request/announce ratio to ~1/announce_prob, which
    is the signal H5 is designed to detect.
    """

    def __init__(self, peer_id: str, rng: random.Random, **kwargs: Any) -> None:
        self.announce_prob: float = kwargs.pop("announce_prob", 0.50)
        super().__init__(peer_id, rng, **kwargs)
        self.label = "partial_non_announcer"

    def generate_events(self, **kwargs: Any) -> list[Event]:
        all_events = super().generate_events(**kwargs)
        filtered: list[Event] = []
        for ev in all_events:
            if ev.kind == "announce":
                if self.rng.random() < self.announce_prob:
                    filtered.append(ev)
                # Always keep the paired inbound_request regardless of announcement
            else:
                filtered.append(ev)
        return filtered


BEHAVIOR_CLASSES: dict[str, type[PeerBehavior]] = {
    "spammer": SpammerBehavior,
    "withholder": WithholderBehavior,
    "spoofer": SpooferBehavior,
    "free_rider": FreeRiderBehavior,
    "non_announcer": NonAnnouncerBehavior,
    "selective_signaler": SelectiveSignalerBehavior,
    "partial_withholder_25": PartialWithholderBehavior,
    "partial_withholder_50": PartialWithholderBehavior,
    "partial_withholder_75": PartialWithholderBehavior,
    "low_coverage_10": LowCoverageHonestBehavior,
    "low_coverage_20": LowCoverageHonestBehavior,
    "low_coverage_30": LowCoverageHonestBehavior,
    "partial_non_announcer_10": PartialNonAnnouncerBehavior,
    "partial_non_announcer_20": PartialNonAnnouncerBehavior,
    "partial_non_announcer_30": PartialNonAnnouncerBehavior,
    "partial_non_announcer_50": PartialNonAnnouncerBehavior,
}
