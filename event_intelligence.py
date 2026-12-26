"""Auditable event records and transparent screening scores.

This module deliberately does not turn a headline into a trading signal. It
keeps what was known, when it became public, who/what it may affect, and the
annotator/model confidence separate so later event studies can measure actual
market reactions without look-ahead leakage.
"""

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Optional


class EventCategory(str, Enum):
    POLITICAL_LEGAL = "political_legal"
    ELECTION = "election"
    REGULATION = "regulation"
    FISCAL_DEBT = "fiscal_debt"
    SANCTIONS_TRADE = "sanctions_trade"
    ENERGY_SUPPLY = "energy_supply"
    CENTRAL_BANK = "central_bank"
    POLITICIAN_TRANSACTION = "politician_transaction"
    OTHER = "other"


class TransactionSide(str, Enum):
    BUY = "buy"
    SELL = "sell"
    EXCHANGE = "exchange"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class EventRecord:
    """One source-backed event with separate event and public timestamps.

    `priority_score` is a review/triage score, not a return forecast. Actual
    market impact belongs in a later event-study result, calculated against a
    benchmark over a declared trading-session window.
    """

    title: str
    category: EventCategory
    event_type: str  # Open vocabulary; `category` remains a broad parent group.
    country: str
    source_name: str
    source_url: str
    public_at: datetime
    event_at: Optional[datetime] = None
    affected_tickers: tuple[str, ...] = ()
    affected_sectors: tuple[str, ...] = ()
    named_entities: tuple[str, ...] = ()  # e.g., official, agency, company, or fund
    # Direction is from the perspective of the affected asset/sector.
    direction: Optional[int] = None  # -1 negative, 0 mixed/unclear, +1 positive
    severity: int = 3  # Human-readable event magnitude, 1 (low) to 5 (high).
    source_reliability: float = 0.5  # 0..1, based on a maintained source rubric.
    novelty: float = 0.5  # 0..1, relative to already-public information.
    relevance: float = 0.5  # 0..1, exposure of the named asset/sector/country.
    classification_confidence: float = 0.5  # 0..1, NLP/human label confidence.
    transaction_at: Optional[datetime] = None  # For politician disclosure records.
    reported_asset: Optional[str] = None
    transaction_side: Optional[TransactionSide] = None

    def __post_init__(self):
        if not self.title.strip() or not self.event_type.strip():
            raise ValueError("title ve event_type boş olamaz")
        if not self.country.strip() or not self.source_name.strip():
            raise ValueError("country ve source_name boş olamaz")
        if not self.source_url.strip():
            raise ValueError("Kaynak URL'si zorunludur")
        if self.public_at.tzinfo is None or self.public_at.utcoffset() is None:
            raise ValueError("public_at saat dilimi bilgisi içermelidir")
        for field_name in ("event_at", "transaction_at"):
            value = getattr(self, field_name)
            if value is not None and (value.tzinfo is None or value.utcoffset() is None):
                raise ValueError(f"{field_name} saat dilimi bilgisi içermelidir")
        if self.direction not in (None, -1, 0, 1):
            raise ValueError("direction yalnızca -1, 0, 1 veya None olabilir")
        if self.transaction_side is not None and not isinstance(
            self.transaction_side, TransactionSide
        ):
            raise ValueError("transaction_side TransactionSide türünde olmalıdır")
        if not 1 <= self.severity <= 5:
            raise ValueError("severity 1 ile 5 arasında olmalıdır")
        for field_name in (
            "source_reliability",
            "novelty",
            "relevance",
            "classification_confidence",
        ):
            value = getattr(self, field_name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} 0 ile 1 arasında olmalıdır")

    @property
    def priority_score(self) -> float:
        """Transparent 0..100 review priority; not expected price impact.

        Multiplying the normalized dimensions makes weak source quality,
        low relevance, low novelty, or low classification confidence reduce
        review priority. These values must not be presented as calibrated
        return probabilities.
        """
        return round(
            100
            * (self.severity / 5)
            * self.source_reliability
            * self.novelty
            * self.relevance
            * self.classification_confidence,
            2,
        )

    def as_dict(self) -> dict:
        """Return a CSV/JSON-friendly record, including the triage score."""
        record = asdict(self)
        record["category"] = self.category.value
        if self.transaction_side is not None:
            record["transaction_side"] = self.transaction_side.value
        record["public_at"] = self.public_at.isoformat()
        if self.event_at is not None:
            record["event_at"] = self.event_at.isoformat()
        if self.transaction_at is not None:
            record["transaction_at"] = self.transaction_at.isoformat()
        record["priority_score"] = self.priority_score
        return record


@dataclass(frozen=True)
class EventStudyResult:
    """Observed reaction, kept distinct from the event's estimated priority."""

    event_id: str
    ticker: str
    benchmark_ticker: str
    window_sessions: int
    event_return_pct: float
    benchmark_return_pct: float
    abnormal_return_pct: float
    volatility_change_pct: Optional[float] = None

