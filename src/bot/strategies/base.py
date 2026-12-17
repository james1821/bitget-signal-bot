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
import math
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
    # 0 disables the fixed target entirely (used by strategies whose exit is
    # signal-driven). Positive values keep the historic fixed-target behaviour.
    take_profit_atr: float = 4.0
    max_holding_bars: int = 48
    # 'stop_first' is the conservative assumption when a bar's range covers both
    # levels: assume the loss was taken before the target.
    intrabar_priority: str = "stop_first"
    # Trailing (Chandelier) stop distance in ATR multiples; 0 disables it. The
    # level applied on bar j is derived from the favourable extreme through bar
    # j-1 only, and it can only ever move in the position's favour.
    trail_atr: float = 0.0
    # Move the stop to the entry price once the favourable excursion reaches
    # this many ATRs (measured with the entry bar's ATR). 0 disables it.
    breakeven_atr: float = 0.0
    # Minimum bars between an exit bar and the next entry bar. 1 forbids
    # re-entering on the exit bar itself; 0 keeps the historic behaviour where
    # a reversal closes and reopens on the same bar.
    cooldown_bars: int = 0
    # Refuse entries whose stop distance is worth less than this multiple of
    # the round-trip cost. An entry risking less than its own costs cannot win.
    min_risk_cost_multiple: float = 0.0
    # Stop opening new positions once realised R on the current UTC day reaches
    # -max_daily_loss_r. 0 disables the breaker (the historic behaviour).
    max_daily_loss_r: float = 0.0
    # Spot markets cannot be shorted. False keeps the historic long/short
    # behaviour; True refuses every short entry.
    long_only: bool = False
    # Skip an entry when estimated round-trip cost (fees + slippage) divided
    # by the stop distance exceeds this many R. 0 disables the gate.
    max_cost_r: float = 0.0
    # Minimum stop distance floors; entries with tighter stops are skipped.
    # min_stop_pct is a fraction of entry price, min_stop_atr is in ATR units.
    min_stop_pct: float = 0.0
    min_stop_atr: float = 0.0
    # Widen the stop distance to at least this many ATRs instead of skipping.
    # Applied after any per-bar stop override. 0 disables the floor.
    stop_floor_atr: float = 0.0
    # Minimum bars a position must be held before a signal exit may close it.
    # Stops, targets and timeouts remain active at all times.
    min_hold_bars: int = 0
    # False disables the strategy's opposing-signal exit entirely, so an ATR
    # trailing stop (trail_atr) or the emergency stop is the exit.
    signal_exit_enabled: bool = True
    # Limit-order entry: fill only if price trades through Signals.limit_price
    # within limit_timeout_bars, paying the maker fee instead of the taker fee.
    limit_entry: bool = False
    limit_timeout_bars: int = 8
    # Higher-timeframe trend filter expressed on the current timeframe:
    # EMA(close, htf_ema_bars) must be rising (longs) / falling (shorts) over
    # htf_slope_bars. 0 disables the filter.
    htf_ema_bars: int = 0
    htf_slope_bars: int = 16
    # Minimum volatility filter: ATR/close must be at least this fraction.
    # 0 disables the filter.
    min_vol_pct: float = 0.0
    # Chop filter: ADX(adx_n) must be at least min_adx. 0 disables the filter.
    min_adx: float = 0.0
    adx_n: int = 14
    # Partial exit: once favourable excursion reaches partial_exit_r R, close
    # partial_exit_fraction of the position and move the stop to breakeven.
    # 0 disables the partial exit.
    partial_exit_r: float = 0.0
    partial_exit_fraction: float = 0.5
    # Cap on entries per UTC day; 0 disables the cap.
    max_trades_per_day: int = 0
    # Minimum setup score required on the signal bar; 0 disables the filter.
    min_setup_score: float = 0.0
    # UTC hours during which entries are allowed; empty allows every hour.
    session_hours: tuple[int, ...] = ()
    # When True, higher-timeframe bias comes from precomputed causal columns
    # ``htf_long_ok`` / ``htf_short_ok`` (and optionally ``htf_adx``) attached
    # to the execution frame instead of an EMA on the execution timeframe.
    htf_use_columns: bool = False
    min_htf_adx: float = 0.0
    htf_prefix: str = "htf"
    # Limit orders fill only when price trades strictly through the limit
    # (low < limit for buys, high > limit for sells) rather than merely touching.
    limit_require_through: bool = False
    # Cancel a resting limit order when the strategy's desired position turns
    # flat. False lets the order live until its timeout (used by pulse signals).
    limit_cancel_on_signal_gone: bool = True
    # Slippage multiplier applied to stop/trail exits; 1.0 keeps old behaviour.
    stop_slippage_mult: float = 1.0
    # Liquidation diagnostics. leverage <= 0 disables the check. Position sizing
    # is fixed-fractional at risk_per_trade of equity per 1R; maint_margin_pct is
    # the exchange maintenance margin rate for the tier.
    leverage: float = 0.0
    risk_per_trade: float = 0.01
    maint_margin_pct: float = 0.004
    # Dynamic S/R exits: when a strategy supplies per-bar dynamic stop/target
    # series, the stop ratchets to the dynamic stop once the favourable
    # excursion reaches this many R of the initial risk. 0 disables the ratchet.
    dynamic_trail_after_r: float = 0.0
    # Target exits pay the maker fee and no slippage (resting take-profit order).
    target_maker_exit: bool = False
    # Once the dynamic trail activates, optionally floor the stop at
    # entry + dynamic_trail_lock_r * initial risk (0.0 = breakeven).
    dynamic_trail_breakeven: bool = False
    dynamic_trail_lock_r: float = 0.0

    def __post_init__(self) -> None:
        if self.stop_atr <= 0 or self.take_profit_atr < 0:
            raise ValueError("stop must be positive and take-profit non-negative")
        for name, value in (
            ("stop_atr", self.stop_atr),
            ("take_profit_atr", self.take_profit_atr),
            ("trail_atr", self.trail_atr),
            ("breakeven_atr", self.breakeven_atr),
            ("min_risk_cost_multiple", self.min_risk_cost_multiple),
            ("max_daily_loss_r", self.max_daily_loss_r),
            ("max_cost_r", self.max_cost_r),
            ("min_stop_pct", self.min_stop_pct),
            ("min_stop_atr", self.min_stop_atr),
            ("stop_floor_atr", self.stop_floor_atr),
            ("min_vol_pct", self.min_vol_pct),
            ("min_adx", self.min_adx),
            ("partial_exit_r", self.partial_exit_r),
            ("partial_exit_fraction", self.partial_exit_fraction),
            ("min_setup_score", self.min_setup_score),
            ("min_htf_adx", self.min_htf_adx),
            ("stop_slippage_mult", self.stop_slippage_mult),
            ("leverage", self.leverage),
            ("risk_per_trade", self.risk_per_trade),
            ("maint_margin_pct", self.maint_margin_pct),
            ("dynamic_trail_after_r", self.dynamic_trail_after_r),
            ("dynamic_trail_lock_r", self.dynamic_trail_lock_r),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        for name, value in (
            ("trail_atr", self.trail_atr),
            ("breakeven_atr", self.breakeven_atr),
            ("min_risk_cost_multiple", self.min_risk_cost_multiple),
            ("max_daily_loss_r", self.max_daily_loss_r),
            ("max_cost_r", self.max_cost_r),
            ("min_stop_pct", self.min_stop_pct),
            ("min_stop_atr", self.min_stop_atr),
            ("stop_floor_atr", self.stop_floor_atr),
            ("min_vol_pct", self.min_vol_pct),
            ("min_adx", self.min_adx),
            ("partial_exit_r", self.partial_exit_r),
            ("partial_exit_fraction", self.partial_exit_fraction),
            ("min_setup_score", self.min_setup_score),
            ("min_htf_adx", self.min_htf_adx),
            ("stop_slippage_mult", self.stop_slippage_mult),
            ("leverage", self.leverage),
            ("risk_per_trade", self.risk_per_trade),
            ("maint_margin_pct", self.maint_margin_pct),
            ("dynamic_trail_after_r", self.dynamic_trail_after_r),
            ("dynamic_trail_lock_r", self.dynamic_trail_lock_r),
        ):
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.risk_per_trade <= 0:
            raise ValueError("risk_per_trade must be positive")
        if self.maint_margin_pct >= 1.0:
            raise ValueError("maint_margin_pct must be < 1")
        if self.stop_slippage_mult < 1.0:
            raise ValueError("stop_slippage_mult must be >= 1")
        if self.max_holding_bars < 1:
            raise ValueError("max_holding_bars must be >= 1")
        if self.cooldown_bars < 0:
            raise ValueError("cooldown_bars must be non-negative")
        if self.min_hold_bars < 0:
            raise ValueError("min_hold_bars must be non-negative")
        if self.limit_timeout_bars < 1:
            raise ValueError("limit_timeout_bars must be >= 1")
        if self.htf_ema_bars < 0:
            raise ValueError("htf_ema_bars must be non-negative")
        if self.htf_slope_bars < 1:
            raise ValueError("htf_slope_bars must be >= 1")
        if self.adx_n < 1:
            raise ValueError("adx_n must be >= 1")
        if not 0.0 <= self.partial_exit_fraction < 1.0:
            raise ValueError("partial_exit_fraction must be in [0, 1)")
        if self.max_trades_per_day < 0:
            raise ValueError("max_trades_per_day must be non-negative")
        for hour in self.session_hours:
            if not isinstance(hour, int) or not 0 <= hour <= 23:
                raise ValueError("session_hours entries must be integers in [0, 23]")
        if not self.htf_prefix:
            raise ValueError("htf_prefix must be non-empty")
        if self.intrabar_priority not in {"stop_first", "target_first"}:
            raise ValueError("intrabar_priority must be 'stop_first' or 'target_first'")

    @property
    def reward_risk(self) -> float:
        if self.take_profit_atr <= 0:
            # No fixed target: the reward side is unbounded, not a tiny target.
            return float("inf")
        return self.take_profit_atr / self.stop_atr

    @property
    def trailing_enabled(self) -> bool:
        return self.trail_atr > 0 or self.breakeven_atr > 0

    @classmethod
    def fixed(
        cls, stop_atr: float = 2.0, take_profit_atr: float = 4.0, **kwargs: Any
    ) -> RiskParams:
        """Classic fixed stop + fixed target: the historic default behaviour."""
        return cls(stop_atr=stop_atr, take_profit_atr=take_profit_atr, **kwargs)

    @classmethod
    def trailing(
        cls,
        stop_atr: float = 2.0,
        trail_atr: float = 3.0,
        take_profit_atr: float = 25.0,
        **kwargs: Any,
    ) -> RiskParams:
        """Chandelier trailing stop. The fixed target sits far away purely as a
        catastrophe cap; the trailing stop is the real exit, so trend systems
        are not capped at an arbitrary 2R."""
        return cls(
            stop_atr=stop_atr,
            take_profit_atr=take_profit_atr,
            trail_atr=trail_atr,
            **kwargs,
        )

    @classmethod
    def breakeven_trailing(
        cls,
        stop_atr: float = 2.0,
        trail_atr: float = 3.0,
        breakeven_atr: float = 1.0,
        take_profit_atr: float = 25.0,
        **kwargs: Any,
    ) -> RiskParams:
        """Breakeven move first, then a trailing stop: protect the entry price
        once the trade has moved ~1R in favour, then let the trail run it."""
        return cls(
            stop_atr=stop_atr,
            take_profit_atr=take_profit_atr,
            trail_atr=trail_atr,
            breakeven_atr=breakeven_atr,
            **kwargs,
        )


@dataclass(slots=True)
class Signals:
    """Per-bar desired position plus risk levels, aligned to the input index."""

    position: pd.Series
    stop_atr: pd.Series | None = None
    take_profit_atr: pd.Series | None = None
    # Optional per-bar limit price for limit-order entries, indexed at the
    # signal bar. NaN means no limit price is available for that bar.
    limit_price: pd.Series | None = None
    # Optional per-bar setup score, indexed at the signal bar.
    score: pd.Series | None = None
    # Optional absolute stop/target price levels, indexed at the signal bar.
    # When given, the engine uses these instead of entry +/- atr multiple.
    stop_price: pd.Series | None = None
    target_price: pd.Series | None = None
    # Optional per-bar support/resistance metadata, recorded on the trade.
    level_price: pd.Series | None = None
    level_strength: pd.Series | None = None
    level_type: pd.Series | None = None
    setup_type: pd.Series | None = None
    # Per-bar dynamic exit levels computed at each bar's close and applied from
    # the following bar. NaN means "no candidate" (for targets: no target).
    dynamic_stop_long: pd.Series | None = None
    dynamic_stop_short: pd.Series | None = None
    dynamic_target_long: pd.Series | None = None
    dynamic_target_short: pd.Series | None = None
    # Optional per-bar regime label, used when the frame has no "regime" column.
    regime: pd.Series | None = None

    def __post_init__(self) -> None:
        valid = self.position.dropna().unique()
        for value in valid:
            if int(value) not in (LONG, SHORT, FLAT):
                raise ValueError(f"position must be -1/0/1, got {value!r}")
        # Per-bar ATR-multiple overrides, when supplied, are indexed at the
        # SIGNAL bar: the engine applies bar j-1's override to the fill at bar
        # j's open, so an override can never react to the fill bar itself.
        # NaN means "use the RiskParams value for this bar".
        n = len(self.position)
        for label, series in (
            ("stop_atr", self.stop_atr),
            ("take_profit_atr", self.take_profit_atr),
            ("limit_price", self.limit_price),
            ("score", self.score),
            ("stop_price", self.stop_price),
            ("target_price", self.target_price),
            ("level_price", self.level_price),
            ("level_strength", self.level_strength),
            ("dynamic_stop_long", self.dynamic_stop_long),
            ("dynamic_stop_short", self.dynamic_stop_short),
            ("dynamic_target_long", self.dynamic_target_long),
            ("dynamic_target_short", self.dynamic_target_short),
        ):
            if series is None:
                continue
            if len(series) != n:
                raise ValueError(f"{label} override length {len(series)} != position length {n}")
            present = series.dropna()
            if bool((present <= 0).any()):
                raise ValueError(f"{label} overrides must be positive where given")
        if self.regime is not None and len(self.regime) != n:
            raise ValueError(f"regime length {len(self.regime)} != position length {n}")

    @property
    def long_entries(self) -> pd.Series:
        return (self.position == LONG) & (self.position.shift(1) != LONG)

    @property
    def short_entries(self) -> pd.Series:
        return (self.position == SHORT) & (self.position.shift(1) != SHORT)


class Strategy(ABC):
    """Base class for a long/short strategy with a tunable parameter grid."""

    name: str = "base"
    display_name: str | None = None
    description: str = ""
    indicator_label: str = ""
    # Research-only default risk fraction for this strategy, when it differs
    # from the project-wide gate default. Never used to bypass the gate.
    default_risk_pct: float | None = None
    asset_classes: tuple[str, ...] = ("crypto", "tokenised_stock", "etf", "commodity", "other")

    @classmethod
    def default_risk(cls) -> RiskParams | None:
        """Strategy-specific default risk params, or None for RiskParams()."""
        return None

    @classmethod
    def catalog_entry(cls) -> dict[str, Any]:
        risk = cls.default_risk()
        return {
            "name": cls.name,
            "display_name": cls.display_name or cls.name,
            "description": cls.description,
            "indicator_label": cls.indicator_label,
            "default_risk_pct": cls.default_risk_pct,
            "default_risk": (
                {
                    "atr_n": risk.atr_n,
                    "stop_atr": risk.stop_atr,
                    "take_profit_atr": risk.take_profit_atr,
                    "max_holding_bars": risk.max_holding_bars,
                    "max_daily_loss_r": risk.max_daily_loss_r,
                }
                if risk is not None
                else None
            ),
            "grid_size": cls.grid_size(),
            "asset_classes": list(cls.asset_classes),
            "intraday_only": bool(getattr(cls, "intraday_only", False)),
            "prefers_intraday": bool(getattr(cls, "prefers_intraday", False)),
        }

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
        base = f"{self.strategy.name}[{params}]|{self.risk.stop_atr}/{self.risk.take_profit_atr}"
        # Trailing/breakeven variants share stop/tp with each other, so without
        # this they would collide with the fixed exit rule in fold records.
        if self.risk.trail_atr > 0:
            base += f"|trail={self.risk.trail_atr:g}"
        if self.risk.breakeven_atr > 0:
            base += f"|be={self.risk.breakeven_atr:g}"
        if self.risk.max_daily_loss_r > 0:
            base += f"|dl={self.risk.max_daily_loss_r:g}"
        if self.risk.long_only:
            base += "|long_only"
        if self.risk.max_cost_r > 0:
            base += f"|max_cost_r={self.risk.max_cost_r:g}"
        if self.risk.min_stop_pct > 0:
            base += f"|min_stop_pct={self.risk.min_stop_pct:g}"
        if self.risk.min_stop_atr > 0:
            base += f"|min_stop_atr={self.risk.min_stop_atr:g}"
        if self.risk.stop_floor_atr > 0:
            base += f"|stop_floor_atr={self.risk.stop_floor_atr:g}"
        if self.risk.min_hold_bars > 0:
            base += f"|min_hold={self.risk.min_hold_bars}"
        if not self.risk.signal_exit_enabled:
            base += "|no_signal_exit"
        if self.risk.limit_entry:
            base += f"|limit={self.risk.limit_timeout_bars}"
        if self.risk.htf_ema_bars > 0:
            base += f"|htf={self.risk.htf_ema_bars}/{self.risk.htf_slope_bars}"
        if self.risk.min_vol_pct > 0:
            base += f"|min_vol={self.risk.min_vol_pct:g}"
        if self.risk.min_adx > 0:
            base += f"|min_adx={self.risk.min_adx:g}"
        if self.risk.partial_exit_r > 0:
            base += f"|partial={self.risk.partial_exit_r:g}/{self.risk.partial_exit_fraction:g}"
        if self.risk.max_trades_per_day > 0:
            base += f"|max_trades_day={self.risk.max_trades_per_day}"
        if self.risk.min_setup_score > 0:
            base += f"|min_score={self.risk.min_setup_score:g}"
        if self.risk.session_hours:
            base += "|hours=" + ",".join(str(h) for h in self.risk.session_hours)
        if self.risk.htf_use_columns:
            base += f"|htf_cols={self.risk.htf_prefix}"
        if self.risk.min_htf_adx > 0:
            base += f"|htf_adx={self.risk.min_htf_adx:g}"
        if self.risk.limit_require_through:
            base += "|through"
        if not self.risk.limit_cancel_on_signal_gone:
            base += "|limit_keep"
        if self.risk.stop_slippage_mult != 1.0:
            base += f"|stopslip={self.risk.stop_slippage_mult:g}"
        if self.risk.leverage > 0:
            base += f"|lev={self.risk.leverage:g}"
        if self.risk.dynamic_trail_after_r > 0:
            base += f"|dyntrail={self.risk.dynamic_trail_after_r:g}"
        if self.risk.dynamic_trail_breakeven:
            base += f"|dyntrail_be={self.risk.dynamic_trail_lock_r:g}"
        if self.risk.target_maker_exit:
            base += "|tgtmaker"
        return base


def build_candidates(
    classes: Iterable[type[Strategy]], risk_grid: Iterable[RiskParams] | None = None
) -> list[Candidate]:
    """Expand every strategy's parameter grid, optionally crossed with risk sets."""
    explicit = list(risk_grid) if risk_grid is not None else None
    out: list[Candidate] = []
    for cls in classes:
        if explicit is not None:
            risks = explicit
        else:
            default = cls.default_risk()
            risks = [default if default is not None else RiskParams()]
        for params in cls.grid():
            for risk in risks:
                out.append(Candidate(cls(**params), risk))
    return out


def risk_sets() -> dict[str, RiskParams]:
    """Named exit-rule sets for the broad search.

    Kept in one place so every search path compares exactly the same exit
    rules. The sets differ ONLY in exit logic, which is the variable being
    measured; entry signals, costs and windows are held constant.
    """
    return {
        "fixed_2_4": RiskParams.fixed(stop_atr=2.0, take_profit_atr=4.0),
        "trail_3": RiskParams.trailing(stop_atr=2.0, trail_atr=3.0),
        "be_trail": RiskParams.breakeven_trailing(stop_atr=2.0, trail_atr=3.0, breakeven_atr=1.0),
    }
