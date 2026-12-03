"""Strategy framework.

The contract is deliberately narrow so look-ahead bias is structurally hard to
introduce:

* ``generate_signals`` sees the whole frame but must only use causal indicators.
  It returns, per bar, a *desired position* (+1 long, -1 short, 0 flat) and the
  ATR-based risk levels for that bar.
* The engine never fills a signal on the bar that produced it. A signal at bar t
  is filled at bar t+1's **open**. So even a buggy strategy that peeks at the
  current close cannot trade on it.
* Exits are evaluated only on bars strictly after the entry bar, using that
  bar's high/low, so a stop and target that are both touched intrabar are
  resolved by an explicit, documented rule rather than by luck.

Long and short are always both implemented; there is no long-only shortcut.
"""

from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

LONG = 1
SHORT = -1
FLAT = 0


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """A single numeric tunable and the grid of values to search."""

    name: str
    values: tuple[float | int, ...]

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError(f"parameter {self.name!r} has an empty value grid")


@dataclass(slots=True)
class RiskParams:
    """Exit and sizing rules shared by every strategy.

    Stops and targets are expressed in ATR multiples, which keeps them scale
    free across symbols with very different price levels.
    """

    atr_n: int = 14
    stop_atr: float = 2.0
    take_profit_atr: float = 4.0
    max_holding_bars: int = 48
    # 'stop_first' is the conservative assumption when a bar's range covers both
    # levels: assume the loss was taken before the target.
    intrabar_priority: str = "stop_first"

    def __post_init__(self) -> None:
        if self.stop_atr <= 0 or self.take_profit_atr <= 0:
            raise ValueError("stop and take-profit multiples must be positive")
        if self.max_holding_bars < 1:
            raise ValueError("max_holding_bars must be >= 1")
        if self.intrabar_priority not in {"stop_first", "target_first"}:
            raise ValueError("intrabar_priority must be 'stop_first' or 'target_first'")

    @property
    def reward_risk(self) -> float:
        return self.take_profit_atr / self.stop_atr


@dataclass(slots=True)
class Signals:
    """Per-bar desired position plus risk levels, aligned to the input index."""

    position: pd.Series
    stop_atr: pd.Series | None = None
    take_profit_atr: pd.Series | None = None

    def __post_init__(self) -> None:
        valid = self.position.dropna().unique()
        for value in valid:
            if int(value) not in (LONG, SHORT, FLAT):
                raise ValueError(f"position must be -1/0/1, got {value!r}")

    @property
    def long_entries(self) -> pd.Series:
        return (self.position == LONG) & (self.position.shift(1) != LONG)

    @property
    def short_entries(self) -> pd.Series:
        return (self.position == SHORT) & (self.position.shift(1) != SHORT)


class Strategy(ABC):
    """Base class for a long/short strategy with a tunable parameter grid."""

    name: str = "base"
    asset_classes: tuple[str, ...] = ("crypto", "tokenised_stock", "etf", "commodity", "other")

    def __init__(self, **params: Any) -> None:
        spec = {p.name: p for p in self.param_specs()}
        merged: dict[str, Any] = {}
        for name, pspec in spec.items():
            merged[name] = params.get(name, pspec.values[len(pspec.values) // 2])
        unknown = set(params) - set(spec)
        if unknown:
            raise TypeError(f"{self.name}: unknown parameters {sorted(unknown)}")
        self.params = merged

    def __repr__(self) -> str:
        rendered = ", ".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        return f"{self.name}({rendered})"

    @classmethod
    @abstractmethod
    def param_specs(cls) -> Sequence[ParamSpec]:
        """The searchable parameter grid for this strategy."""

    @classmethod
    def grid(cls) -> list[dict[str, Any]]:
        """Cartesian product of the parameter grid."""
        specs = cls.param_specs()
        names = [p.name for p in specs]
        return [
            dict(zip(names, combo, strict=True))
            for combo in itertools.product(*(p.values for p in specs))
        ]

    @classmethod
    def grid_size(cls) -> int:
        return len(cls.grid())

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame, *, risk: RiskParams | None = None) -> Signals:
        """Return desired positions and optional per-bar ATR risk overrides."""

    def describe(self) -> Mapping[str, Any]:
        return {"name": self.name, "params": dict(self.params)}

    def validate_frame(self, df: pd.DataFrame) -> None:
        missing = [c for c in ("open", "high", "low", "close") if c not in df.columns]
        if missing:
            raise ValueError(f"{self.name}: frame missing columns {missing}")
        if not df.index.equals(pd.RangeIndex(len(df))):
            raise ValueError(f"{self.name}: expected a RangeIndex frame")


@dataclass(slots=True)
class Candidate:
    """A concrete strategy instance with its resolved risk parameters."""

    strategy: Strategy
    risk: RiskParams = field(default_factory=RiskParams)

    @property
    def key(self) -> str:
        params = ",".join(f"{k}={v}" for k, v in sorted(self.strategy.params.items()))
        return f"{self.strategy.name}[{params}]|{self.risk.stop_atr}/{self.risk.take_profit_atr}"


def build_candidates(
    classes: Iterable[type[Strategy]], risk_grid: Iterable[RiskParams] | None = None
) -> list[Candidate]:
    """Expand every strategy's parameter grid, optionally crossed with risk sets."""
    risks = list(risk_grid) if risk_grid is not None else [RiskParams()]
    out: list[Candidate] = []
    for cls in classes:
        for params in cls.grid():
            for risk in risks:
                out.append(Candidate(cls(**params), risk))
    return out
