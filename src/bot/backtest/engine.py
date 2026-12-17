"""Deterministic single-position backtest engine.

Why a hand-written engine rather than vectorbt or backtesting.py
---------------------------------------------------------------
* Neither library accrues **funding** per settlement period, which perpetual
  backtests require.
* Intrabar stop/target precedence is the difference between a plausible and a
  fantasy equity curve. Here it is an explicit, tested rule.
* The no-look-ahead guarantee is structural: signals are indexed at the bar that
  produced them and are only ever filled on the *next* bar's open.

Execution model
---------------
1. A signal computed from bar ``j-1``'s close is executed at bar ``j``'s open.
2. While a position is open, its stop and target are checked against bar ``j``'s
   high/low. If both are inside the bar's range, ``intrabar_priority`` decides,
   defaulting to the pessimistic assumption that the stop filled first.
   With a trailing stop and/or breakeven move configured, the stop level used
   on bar ``j`` is derived only from bars strictly before ``j`` (the favourable
   extreme is folded in at each bar's end, and the ATR used is bar ``j-1``'s),
   so the trail can never react to the bar currently being tested. An exit at
   a tightened level is recorded with reason ``"trail"``, not ``"stop"``.
3. A gap through the stop fills at the open, not at the stop price.
4. After an exit, ``cooldown_bars`` bars must pass before a new entry may fill.
   Entries whose stop distance is worth less than ``min_risk_cost_multiple``
   times the round-trip cost are refused outright rather than entered.
5. Positions still open after ``max_holding_bars`` are closed at that bar's close.
6. Costs (fee + slippage) are charged on entry and exit; funding accrues per bar
   held on perpetual markets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from bot.backtest.costs import Costs, apply_slippage, funding_series
from bot.backtest.metrics import Metrics, compute_metrics
from bot.features.indicators import atr
from bot.strategies.base import FLAT, LONG, SHORT, RiskParams, Signals

EPS = 1e-12


@dataclass(slots=True)
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    metrics: Metrics
    exposure_bars: int
    bars: int
    notes: list[str] = field(default_factory=list)
    cost_gate_skips: int = 0
    min_stop_skips: int = 0
    limit_orders_placed: int = 0
    limit_orders_filled: int = 0
    limit_orders_expired: int = 0

    @property
    def is_empty(self) -> bool:
        return self.trades.empty

    def trade_returns(self) -> np.ndarray:
        if self.trades.empty:
            return np.zeros(0, dtype="float64")
        return self.trades["r_multiple"].to_numpy(dtype="float64")


TRADE_COLUMNS = [
    "entry_ts",
    "exit_ts",
    "side",
    "entry_price",
    "exit_price",
    "stop_price",
    "target_price",
    "risk_per_unit",
    "bars_held",
    "exit_reason",
    "gross_r",
    "r_multiple",
    "return_pct",
    "fees_paid",
    "funding_paid",
    "fees_r",
    "funding_r",
    "slippage_r",
    "exit_gap",
    "both_levels_touched",
    "stop_path",
    "target_path",
    "setup_score",
    "level_price",
    "level_type",
    "level_strength",
    "setup_type",
    "regime",
    "stop_distance_pct",
    "effective_leverage",
    "liquidation_flag",
]


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in TRADE_COLUMNS})


def run_backtest(
    df: pd.DataFrame,
    signals: Signals,
    *,
    risk: RiskParams,
    costs: Costs,
    interval_ms: int,
    now_ms: int | None = None,
    perp: bool = False,
) -> BacktestResult:
    """Run one strategy configuration over one price frame."""
    if len(signals.position) != len(df):
        raise ValueError("signal length must match frame length")
    if df.empty:
        return BacktestResult(_empty_trades(), pd.Series(dtype="float64"), Metrics(), 0, 0)

    frame = df.reset_index(drop=True)
    position_series = signals.position.reset_index(drop=True).fillna(FLAT).astype("int16")

    ts = frame["ts"].to_numpy(dtype="int64")
    opens = frame["open"].to_numpy(dtype="float64")
    highs = frame["high"].to_numpy(dtype="float64")
    lows = frame["low"].to_numpy(dtype="float64")
    closes = frame["close"].to_numpy(dtype="float64")
    atr_values = atr(frame["high"], frame["low"], frame["close"], risk.atr_n).to_numpy("float64")
    if perp:
        if "funding_rate" in frame.columns:
            funding = funding_series(frame).to_numpy("float64")
        elif costs.funding_rate_8h_bps != 0.0:
            per_bar_rate = (
                costs.funding_rate_8h_bps
                / 10_000.0
                * (float(interval_ms) / (8.0 * 3_600_000.0))
            )
            funding = np.full(len(frame), per_bar_rate, dtype="float64")
        else:
            funding = np.zeros(len(frame), dtype="float64")
    else:
        funding = np.zeros(len(frame), dtype="float64")

    n = len(frame)
    desired = position_series.to_numpy(dtype="int16")
    stop_overrides = (
        signals.stop_atr.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.stop_atr is not None
        else None
    )
    tp_overrides = (
        signals.take_profit_atr.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.take_profit_atr is not None
        else None
    )
    limit_prices = (
        signals.limit_price.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.limit_price is not None
        else None
    )
    score_values = (
        signals.score.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.score is not None
        else None
    )
    stop_levels = (
        signals.stop_price.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.stop_price is not None
        else None
    )
    target_levels = (
        signals.target_price.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.target_price is not None
        else None
    )
    level_price_values = (
        signals.level_price.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.level_price is not None
        else None
    )
    level_strength_values = (
        signals.level_strength.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.level_strength is not None
        else None
    )
    level_type_values = (
        signals.level_type.reset_index(drop=True).to_numpy(dtype=object)
        if signals.level_type is not None
        else None
    )
    setup_type_values = (
        signals.setup_type.reset_index(drop=True).to_numpy(dtype=object)
        if signals.setup_type is not None
        else None
    )
    dyn_stop_long = (
        signals.dynamic_stop_long.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.dynamic_stop_long is not None
        else None
    )
    dyn_stop_short = (
        signals.dynamic_stop_short.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.dynamic_stop_short is not None
        else None
    )
    dyn_target_long = (
        signals.dynamic_target_long.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.dynamic_target_long is not None
        else None
    )
    dyn_target_short = (
        signals.dynamic_target_short.reset_index(drop=True).to_numpy(dtype="float64")
        if signals.dynamic_target_short is not None
        else None
    )
    regime_signals = (
        signals.regime.reset_index(drop=True).to_numpy(dtype=object)
        if signals.regime is not None
        else None
    )
    regime_column = (
        frame["regime"].astype(object).to_numpy()
        if "regime" in frame.columns
        else regime_signals
    )

    def _num(arr, idx: int) -> float:
        if arr is None or idx < 0 or idx >= len(arr):
            return float("nan")
        try:
            value = float(arr[idx])
        except (TypeError, ValueError):
            return float("nan")
        return value

    def _text(arr, idx: int, default: str = "") -> str:
        if arr is None or idx < 0 or idx >= len(arr):
            return default
        value = arr[idx]
        if value is None:
            return default
        if isinstance(value, float) and not np.isfinite(value):
            return default
        text = str(value)
        return default if text in {"nan", "None", ""} else text

    trades: list[dict[str, float | int | bool | str]] = []
    equity_curve = np.full(n, np.nan, dtype="float64")
    equity_curve[0] = 1.0

    equity = 1.0
    pos = FLAT
    entry_price = stop_price = target_price = 0.0
    initial_target_price = float("nan")
    dynamic_stop_level = 0.0
    entry_index = 0
    entry_capital = 1.0
    funding_weighted_per_unit = 0.0
    remaining_fraction = 1.0
    partial_taken = False
    acc_gross_per_unit = 0.0
    acc_fees_per_unit = 0.0
    acc_slippage_per_unit = 0.0
    score_used = float("nan")
    entry_slippage_per_unit = 0.0
    stop_path: list[list[float | int | str]] = []
    target_path: list[list[float | int]] = []
    last_exit_index: int | None = None
    best_extreme = 0.0
    atr_at_entry = 0.0
    exposure_bars = 0
    fee_paid_total = 0.0
    funding_paid_total = 0.0
    day_realized_r = 0.0
    current_day: int | None = None
    entries_today = 0
    cost_gate_skips = 0
    min_stop_skips = 0
    limit_orders_placed = 0
    limit_orders_filled = 0
    limit_orders_expired = 0
    entry_fee_rate_used = costs.fee_rate
    exit_fee_rate_used = costs.fee_rate
    pending_side = FLAT
    pending_limit = 0.0
    pending_expire = 0
    pending_stop_mult = 0.0
    pending_tp_mult = 0.0
    pending_atr = 0.0
    pending_score = float("nan")
    pending_stop_price = float("nan")
    pending_target_price = float("nan")
    pending_level_price = float("nan")
    pending_level_strength = float("nan")
    pending_level_type = ""
    pending_setup_type = ""
    pending_regime = ""
    level_price_used = float("nan")
    level_strength_used = float("nan")
    level_type_used = ""
    setup_type_used = ""
    regime_used = ""
    limit_blocked_side = FLAT
    partial_enabled = risk.partial_exit_r > 0 and risk.partial_exit_fraction > 0
    session_hours = set(risk.session_hours) if risk.session_hours else None

    entry_cost = costs.entry_cost_rate()
    exit_cost = costs.exit_cost_rate()
    # Conservative mark-to-market haircut: assumes both legs' costs are owed from
    # the moment the position is opened.
    mtm_cost = entry_cost + exit_cost

    def bar_slippage_rate(j: int, price: float) -> float:
        if costs.slippage_model == "fixed":
            return costs.slippage_rate
        prev = j - 1 if j > 0 else j
        atr_prev = float(atr_values[prev]) if np.isfinite(atr_values[prev]) else None
        return costs.slippage_rate_at(
            price=price,
            atr=atr_prev,
            high=float(highs[prev]),
            low=float(lows[prev]),
        )

    def entry_gate_ok(
        j: int,
        ref_price: float,
        stop_distance: float,
        atr_prev: float,
        maker_entry: bool,
    ) -> bool:
        nonlocal cost_gate_skips, min_stop_skips
        if not np.isfinite(stop_distance) or stop_distance <= 0:
            return False
        prev = j - 1 if j > 0 else j
        atr_ref = float(atr_values[prev]) if np.isfinite(atr_values[prev]) else None
        rt_rate = costs.round_trip_cost_rate_at(
            price=ref_price,
            atr=atr_ref,
            high=float(highs[prev]),
            low=float(lows[prev]),
            maker_entry=maker_entry,
        )
        edge_ok = True
        if risk.min_risk_cost_multiple > 0:
            edge_ok = stop_distance >= risk.min_risk_cost_multiple * ref_price * rt_rate
        if edge_ok and risk.max_cost_r > 0:
            if ref_price * rt_rate / stop_distance > risk.max_cost_r:
                cost_gate_skips += 1
                return False
        if edge_ok and risk.min_stop_pct > 0:
            if stop_distance < risk.min_stop_pct * ref_price:
                min_stop_skips += 1
                return False
        if edge_ok and risk.min_stop_atr > 0:
            if stop_distance < risk.min_stop_atr * atr_prev:
                min_stop_skips += 1
                return False
        return edge_ok

    def session_ok(j: int) -> bool:
        if session_hours is None:
            return True
        hour = (int(ts[j]) // 3_600_000) % 24
        return hour in session_hours

    def close_position(
        j: int,
        price: float,
        reason: str,
        *,
        raw_price: float | None = None,
        exit_gap: bool = False,
        both_levels: bool = False,
    ) -> None:
        nonlocal equity, pos, funding_weighted_per_unit, fee_paid_total, funding_paid_total
        nonlocal last_exit_index, day_realized_r, current_day
        nonlocal remaining_fraction, partial_taken
        nonlocal acc_gross_per_unit, acc_fees_per_unit, acc_slippage_per_unit
        side = pos
        rem = remaining_fraction
        gross_final = side * (price - entry_price)
        exit_rate = (
            costs.fee_rate_for(maker=True)
            if (risk.target_maker_exit and reason == "target")
            else exit_fee_rate_used
        )
        fees_final = entry_price * entry_fee_rate_used + price * exit_rate
        exit_slippage_final = (
            side * (raw_price - price) if raw_price is not None else 0.0
        )
        slippage_final = entry_slippage_per_unit + exit_slippage_final
        gross_total = acc_gross_per_unit + rem * gross_final
        fees_total = acc_fees_per_unit + rem * fees_final
        slippage_total = acc_slippage_per_unit + rem * slippage_final
        net_per_unit = gross_total - fees_total + funding_weighted_per_unit
        risk_per_unit = abs(entry_price - stop_price)
        if risk_per_unit < EPS:
            risk_per_unit = EPS

        trades.append(
            {
                "entry_ts": float(ts[entry_index]),
                "exit_ts": float(ts[j]),
                "side": float(side),
                "entry_price": float(entry_price),
                "exit_price": float(price),
                "stop_price": float(stop_price),
                "target_price": float(
                    initial_target_price
                    if np.isfinite(initial_target_price)
                    else target_price
                ),
                "risk_per_unit": float(risk_per_unit),
                "bars_held": float(j - entry_index),
                "exit_reason": reason,
                "gross_r": float(gross_total / risk_per_unit),
                "r_multiple": float(net_per_unit / risk_per_unit),
                "return_pct": float(net_per_unit / entry_price * 100.0),
                "fees_paid": float(fees_total * entry_capital / entry_price),
                "funding_paid": float(
                    -funding_weighted_per_unit * entry_capital / entry_price
                ),
                "fees_r": float(fees_total / risk_per_unit),
                "funding_r": float(-funding_weighted_per_unit / risk_per_unit),
                "slippage_r": float(slippage_total / risk_per_unit),
                "exit_gap": bool(exit_gap),
                "both_levels_touched": bool(both_levels),
                "stop_path": json.dumps(stop_path, separators=(",", ":")),
                "target_path": json.dumps(target_path, separators=(",", ":")),
                "setup_score": float(score_used),
                "level_price": float(level_price_used),
                "level_type": level_type_used,
                "level_strength": float(level_strength_used),
                "setup_type": setup_type_used,
                "regime": regime_used,
                "stop_distance_pct": float(
                    abs(entry_price - stop_price) / entry_price if entry_price > 0 else 0.0
                ),
                "effective_leverage": float(
                    risk.risk_per_trade / (abs(entry_price - stop_price) / entry_price)
                    if entry_price > 0 and abs(entry_price - stop_price) > EPS
                    else 0.0
                ),
                "liquidation_flag": bool(
                    risk.leverage > 0
                    and entry_price > 0
                    and (
                        abs(entry_price - stop_price) / entry_price
                        >= 0.8 * (1.0 / risk.leverage - risk.maint_margin_pct)
                        or (
                            abs(entry_price - stop_price) > EPS
                            and risk.risk_per_trade
                            / (abs(entry_price - stop_price) / entry_price)
                            > risk.leverage
                        )
                    )
                ),
            }
        )

        # Compound realised equity in return space.
        equity = entry_capital * (1.0 + net_per_unit / entry_price)
        exit_day = int(ts[j]) // 86_400_000
        if current_day is None or exit_day != current_day:
            current_day = exit_day
            day_realized_r = 0.0
        day_realized_r += net_per_unit / risk_per_unit
        fee_paid_total += fees_total * entry_capital / entry_price
        funding_paid_total += -funding_weighted_per_unit * entry_capital / entry_price
        pos = FLAT
        last_exit_index = j
        funding_weighted_per_unit = 0.0
        remaining_fraction = 1.0
        partial_taken = False
        acc_gross_per_unit = 0.0
        acc_fees_per_unit = 0.0
        acc_slippage_per_unit = 0.0
        stop_path.clear()
        target_path.clear()

    def take_partial(j: int, raw_price: float, fraction: float) -> None:
        nonlocal remaining_fraction, partial_taken
        nonlocal acc_gross_per_unit, acc_fees_per_unit, acc_slippage_per_unit
        side = pos
        price = apply_slippage(
            raw_price,
            side,
            opening=False,
            slippage_rate=bar_slippage_rate(j, raw_price),
        )
        f = min(max(fraction, 0.0), remaining_fraction)
        gross = side * (price - entry_price) * f
        fees = (entry_price * entry_fee_rate_used + price * exit_fee_rate_used) * f
        exit_slip = side * (raw_price - price)
        slip = (entry_slippage_per_unit + exit_slip) * f
        acc_gross_per_unit += gross
        acc_fees_per_unit += fees
        acc_slippage_per_unit += slip
        remaining_fraction -= f
        partial_taken = True

    for j in range(1, n):
        bar_day = int(ts[j]) // 86_400_000
        if current_day is None:
            current_day = bar_day
        elif bar_day != current_day:
            current_day = bar_day
            day_realized_r = 0.0
            entries_today = 0
        wanted = int(desired[j - 1])

        # (1) Signal change executes at this bar's open. A minimum holding
        #     period delays the signal exit; protective stops stay active.
        if (
            pos != FLAT
            and wanted != pos
            and risk.signal_exit_enabled
            and (j - entry_index) >= risk.min_hold_bars
        ):
            raw_open = float(opens[j])
            price = apply_slippage(
                raw_open,
                pos,
                opening=False,
                slippage_rate=bar_slippage_rate(j, raw_open),
            )
            close_position(j, price, "signal", raw_price=raw_open)

        if pos != FLAT:
            pending_side = FLAT
        else:
            # Cancel a pending limit order if the signal that placed it is gone.
            if pending_side != FLAT and (
                (
                    risk.limit_cancel_on_signal_gone
                    and (wanted == FLAT or (wanted > 0) != (pending_side > 0))
                )
                or (wanted != FLAT and (wanted > 0) != (pending_side > 0))
            ):
                pending_side = FLAT
            if limit_blocked_side != FLAT and (
                wanted == FLAT or (wanted > 0) != (limit_blocked_side > 0)
            ):
                limit_blocked_side = FLAT
            # Expire stale pending orders before testing this bar.
            if pending_side != FLAT and j >= pending_expire:
                limit_blocked_side = pending_side
                pending_side = FLAT
                limit_orders_expired += 1

            if (
                pending_side == FLAT
                and limit_blocked_side == FLAT
                and wanted != FLAT
                and not (risk.long_only and wanted < 0)
            ):
                atr_prev = atr_values[j - 1]
                cooldown_ok = (
                    last_exit_index is None or (j - last_exit_index) >= risk.cooldown_bars
                )
                # Degenerate-market guard: a (near-)zero ATR cannot produce an
                # honest stop distance, so no position is opened. This refuses
                # flat/zero-range bars whose ATR has decayed below float noise
                # (observed on early BTC 4H bars), where dividing by a ~1e-4
                # risk_per_unit would manufacture absurd R-multiples.
                sane_atr = np.isfinite(atr_prev) and atr_prev > opens[j] * 1e-4
                daily_ok = (
                    risk.max_daily_loss_r <= 0 or day_realized_r > -risk.max_daily_loss_r
                )
                day_cap_ok = (
                    risk.max_trades_per_day <= 0 or entries_today < risk.max_trades_per_day
                )
                setup_score_value = float("nan")
                if score_values is not None and j - 1 < len(score_values):
                    setup_score_value = float(score_values[j - 1])
                score_ok = (
                    risk.min_setup_score <= 0
                    or (
                        np.isfinite(setup_score_value)
                        and setup_score_value >= risk.min_setup_score
                    )
                )
                if (
                    sane_atr
                    and cooldown_ok
                    and daily_ok
                    and day_cap_ok
                    and session_ok(j)
                    and score_ok
                ):
                    # Per-bar overrides are indexed at the signal bar (j-1), so
                    # the levels for this fill depend only on data known before it.
                    stop_mult = risk.stop_atr
                    tp_mult = risk.take_profit_atr
                    if (
                        stop_overrides is not None
                        and np.isfinite(stop_overrides[j - 1])
                        and stop_overrides[j - 1] > 0
                    ):
                        stop_mult = float(stop_overrides[j - 1])
                    if (
                        tp_overrides is not None
                        and np.isfinite(tp_overrides[j - 1])
                        and tp_overrides[j - 1] > 0
                    ):
                        tp_mult = float(tp_overrides[j - 1])
                    if risk.stop_floor_atr > 0:
                        stop_mult = max(stop_mult, float(risk.stop_floor_atr))
                    side = LONG if wanted > 0 else SHORT
                    stop_level = _num(stop_levels, j - 1)
                    target_level = _num(target_levels, j - 1)
                    has_stop_level = bool(np.isfinite(stop_level) and stop_level > 0)
                    has_target_level = bool(np.isfinite(target_level) and target_level > 0)
                    sig_level_price = _num(level_price_values, j - 1)
                    sig_level_strength = _num(level_strength_values, j - 1)
                    sig_level_type = _text(level_type_values, j - 1)
                    sig_setup_type = _text(setup_type_values, j - 1)
                    sig_regime = _text(regime_column, j - 1)
                    use_limit = (
                        risk.limit_entry
                        and limit_prices is not None
                        and j - 1 < len(limit_prices)
                        and np.isfinite(limit_prices[j - 1])
                        and limit_prices[j - 1] > 0
                    )
                    ref_price = (
                        float(limit_prices[j - 1]) if use_limit else float(opens[j])
                    )
                    if has_stop_level:
                        candidate_stop = float(stop_level)
                        stop_distance = abs(ref_price - candidate_stop)
                        if risk.stop_floor_atr > 0:
                            stop_distance = max(
                                stop_distance, risk.stop_floor_atr * atr_prev
                            )
                            candidate_stop = ref_price - side * stop_distance
                    else:
                        stop_distance = stop_mult * atr_prev
                        candidate_stop = ref_price - side * stop_distance
                    if (side == LONG and candidate_stop >= ref_price) or (
                        side == SHORT and candidate_stop <= ref_price
                    ):
                        pos = FLAT
                    elif use_limit:
                        if entry_gate_ok(
                            j, ref_price, stop_distance, float(atr_prev), True
                        ):
                            pending_side = side
                            pending_limit = ref_price
                            pending_expire = j + risk.limit_timeout_bars
                            pending_stop_mult = stop_mult
                            pending_tp_mult = tp_mult
                            pending_atr = float(atr_prev)
                            pending_score = setup_score_value
                            pending_stop_price = candidate_stop
                            if has_target_level:
                                pending_target_price = float(target_level)
                            elif tp_mult > 0:
                                pending_target_price = (
                                    ref_price + side * tp_mult * atr_prev
                                )
                            else:
                                pending_target_price = float("nan")
                            pending_level_price = sig_level_price
                            pending_level_strength = sig_level_strength
                            pending_level_type = sig_level_type
                            pending_setup_type = sig_setup_type
                            pending_regime = sig_regime
                            limit_orders_placed += 1
                        else:
                            pos = FLAT
                    elif entry_gate_ok(
                        j, float(opens[j]), stop_distance, float(atr_prev), False
                    ):
                        pos = side
                        raw_open = float(opens[j])
                        entry_price = apply_slippage(
                            raw_open,
                            pos,
                            opening=True,
                            slippage_rate=bar_slippage_rate(j, raw_open),
                        )
                        entry_slippage_per_unit = pos * (entry_price - raw_open)
                        entry_fee_rate_used = costs.entry_fee_rate(maker=False)
                        exit_fee_rate_used = costs.exit_fee_rate()
                        if has_stop_level:
                            stop_price = float(stop_level)
                            if risk.stop_floor_atr > 0:
                                min_dist = risk.stop_floor_atr * atr_prev
                                if abs(entry_price - stop_price) < min_dist:
                                    stop_price = entry_price - pos * min_dist
                        else:
                            stop_price = entry_price - pos * stop_mult * atr_prev
                        if (pos == LONG and stop_price >= entry_price) or (
                            pos == SHORT and stop_price <= entry_price
                        ):
                            pos = FLAT
                            entry_price = 0.0
                        else:
                            if has_target_level:
                                target_price = float(target_level)
                            elif tp_mult > 0:
                                target_price = entry_price + pos * tp_mult * atr_prev
                            else:
                                target_price = float("nan")
                            if np.isfinite(target_price) and (
                                (pos == LONG and target_price <= entry_price)
                                or (pos == SHORT and target_price >= entry_price)
                            ):
                                target_price = float("nan")
                            initial_target_price = float(target_price)
                            dynamic_stop_level = float(stop_price)
                            entry_index = j
                            entry_capital = equity
                            funding_weighted_per_unit = 0.0
                            remaining_fraction = 1.0
                            partial_taken = False
                            acc_gross_per_unit = 0.0
                            acc_fees_per_unit = 0.0
                            acc_slippage_per_unit = 0.0
                            score_used = setup_score_value
                            level_price_used = sig_level_price
                            level_strength_used = sig_level_strength
                            level_type_used = sig_level_type
                            setup_type_used = sig_setup_type
                            regime_used = sig_regime
                            atr_at_entry = float(atr_prev)
                            best_extreme = float(entry_price)
                            entries_today += 1
                            stop_path.clear()
                            stop_path.append([int(ts[j]), float(stop_price), "initial"])
                            target_path.clear()
                            if np.isfinite(target_price):
                                target_path.append([int(ts[j]), float(target_price)])
                    else:
                        pos = FLAT
                else:
                    pos = FLAT

            # Try to fill an active limit order on this bar's range.
            if pos == FLAT and pending_side != FLAT:
                if risk.limit_require_through:
                    touched = (
                        lows[j] < pending_limit
                        if pending_side == LONG
                        else highs[j] > pending_limit
                    )
                else:
                    touched = (
                        lows[j] <= pending_limit
                        if pending_side == LONG
                        else highs[j] >= pending_limit
                    )
                fill_day_cap_ok = (
                    risk.max_trades_per_day <= 0 or entries_today < risk.max_trades_per_day
                )
                if touched and session_ok(j) and fill_day_cap_ok:
                    pos = pending_side
                    # Conservative fill: a resting limit fills at its limit price
                    # (no price improvement from a gap), with zero entry slippage
                    # because the order was resting rather than taking liquidity.
                    raw_fill = pending_limit
                    entry_price = raw_fill
                    entry_slippage_per_unit = 0.0
                    entry_fee_rate_used = costs.entry_fee_rate(maker=True)
                    exit_fee_rate_used = costs.exit_fee_rate()
                    if np.isfinite(pending_stop_price) and pending_stop_price > 0:
                        stop_price = pending_stop_price
                    else:
                        stop_price = entry_price - pos * pending_stop_mult * pending_atr
                    if risk.stop_floor_atr > 0:
                        min_dist = risk.stop_floor_atr * pending_atr
                        if abs(entry_price - stop_price) < min_dist:
                            stop_price = entry_price - pos * min_dist
                    if np.isfinite(pending_target_price) and pending_target_price > 0:
                        target_price = pending_target_price
                    elif pending_tp_mult > 0:
                        target_price = entry_price + pos * pending_tp_mult * pending_atr
                    else:
                        target_price = float("nan")
                    if np.isfinite(target_price) and (
                        (pos == LONG and target_price <= entry_price)
                        or (pos == SHORT and target_price >= entry_price)
                    ):
                        target_price = float("nan")
                    initial_target_price = float(target_price)
                    dynamic_stop_level = float(stop_price)
                    entry_index = j
                    entry_capital = equity
                    funding_weighted_per_unit = 0.0
                    remaining_fraction = 1.0
                    partial_taken = False
                    acc_gross_per_unit = 0.0
                    acc_fees_per_unit = 0.0
                    acc_slippage_per_unit = 0.0
                    score_used = pending_score
                    level_price_used = pending_level_price
                    level_strength_used = pending_level_strength
                    level_type_used = pending_level_type
                    setup_type_used = pending_setup_type
                    regime_used = pending_regime
                    atr_at_entry = pending_atr
                    best_extreme = float(entry_price)
                    entries_today += 1
                    stop_path.clear()
                    stop_path.append([int(ts[j]), float(stop_price), "initial"])
                    target_path.clear()
                    if np.isfinite(target_price):
                        target_path.append([int(ts[j]), float(target_price)])
                    limit_orders_filled += 1
                    pending_side = FLAT
                    pending_stop_price = float("nan")
                    pending_target_price = float("nan")

        # (2) Intrabar stop/target management. Never on the signal bar itself,
        #     but the entry bar's own range may legitimately hit a level.
        if pos != FLAT:
            exit_price: float | None = None
            reason = ""
            # Effective stop for THIS bar. best_extreme contains only bars < j
            # (folded at step 6) and the ATR used is bar j-1's, so neither the
            # trail nor the breakeven move can react to the bar under test.
            eff_stop = stop_price
            stop_reason = "stop"
            atr_prev_bar = atr_values[j - 1]
            if risk.trail_atr > 0 and np.isfinite(atr_prev_bar) and atr_prev_bar > 0:
                candidate = best_extreme - pos * risk.trail_atr * atr_prev_bar
                if (pos == LONG and candidate > eff_stop) or (
                    pos == SHORT and candidate < eff_stop
                ):
                    eff_stop = float(candidate)
                    stop_reason = "trail"
            if risk.breakeven_atr > 0 and atr_at_entry > 0:
                excursion = pos * (best_extreme - entry_price)
                be_active = excursion >= risk.breakeven_atr * atr_at_entry
                be_better = (pos == LONG and entry_price > eff_stop) or (
                    pos == SHORT and entry_price < eff_stop
                )
                if be_active and be_better:
                    eff_stop = float(entry_price)
                    stop_reason = "trail"
            if partial_taken:
                be_better = (pos == LONG and entry_price > eff_stop) or (
                    pos == SHORT and entry_price < eff_stop
                )
                if be_better:
                    eff_stop = float(entry_price)
                    stop_reason = "trail"
            # Dynamic S/R target re-targeting: levels computed at the previous
            # bar's close (index j-1) and applied from this bar onwards. The
            # entry bar keeps the target from the signal plan.
            if j > entry_index:
                dyn_t = dyn_target_long if pos == LONG else dyn_target_short
                if dyn_t is not None:
                    cand_target = _num(dyn_t, j - 1)
                    target_price = (
                        float(cand_target)
                        if np.isfinite(cand_target) and cand_target > 0
                        else float("nan")
                    )
            # Dynamic S/R ratchet trailing: once the favourable excursion
            # through bar j-1 reaches dynamic_trail_after_r * initial risk,
            # tighten the stop to the per-bar zone-based candidate. The stop
            # only ever moves in the position's favour.
            if risk.dynamic_trail_after_r > 0 and j > entry_index:
                dyn_s = dyn_stop_long if pos == LONG else dyn_stop_short
                initial_risk = abs(entry_price - stop_price)
                excursion = (
                    best_extreme - entry_price
                    if pos == LONG
                    else entry_price - best_extreme
                )
                if (
                    initial_risk > EPS
                    and excursion >= risk.dynamic_trail_after_r * initial_risk
                ):
                    if dyn_s is not None:
                        cand_stop = _num(dyn_s, j - 1)
                        prev_close = float(closes[j - 1])
                        if np.isfinite(cand_stop) and cand_stop > 0:
                            if (
                                pos == LONG
                                and cand_stop > dynamic_stop_level
                                and cand_stop < prev_close
                            ):
                                dynamic_stop_level = float(cand_stop)
                            elif (
                                pos == SHORT
                                and cand_stop < dynamic_stop_level
                                and cand_stop > prev_close
                            ):
                                dynamic_stop_level = float(cand_stop)
                    if risk.dynamic_trail_breakeven:
                        lock_stop = (
                            entry_price
                            + pos * risk.dynamic_trail_lock_r * initial_risk
                        )
                        if pos == LONG and lock_stop > dynamic_stop_level:
                            dynamic_stop_level = float(lock_stop)
                        elif pos == SHORT and lock_stop < dynamic_stop_level:
                            dynamic_stop_level = float(lock_stop)
                if pos == LONG and dynamic_stop_level > eff_stop:
                    eff_stop = float(dynamic_stop_level)
                    stop_reason = "trail"
                elif pos == SHORT and dynamic_stop_level < eff_stop:
                    eff_stop = float(dynamic_stop_level)
                    stop_reason = "trail"
            # Persist the exact levels used on this bar. The initial stop/target
            # remain stop_price/initial_target_price; these paths are
            # diagnostics for the trade viewer and never feed back into
            # execution.
            if not stop_path or abs(float(stop_path[-1][1]) - eff_stop) > EPS:
                stop_path.append([int(ts[j]), float(eff_stop), stop_reason])
            has_target = bool(np.isfinite(target_price))
            if has_target and (
                not target_path or abs(float(target_path[-1][1]) - target_price) > EPS
            ):
                target_path.append([int(ts[j]), float(target_price)])
            both_levels = False
            gap_exit = False
            initial_risk = abs(entry_price - stop_price)
            partial_level = entry_price + pos * risk.partial_exit_r * initial_risk
            if pos == LONG:
                gap_stop = opens[j] <= eff_stop
                hit_stop = lows[j] <= eff_stop
                gap_target = has_target and opens[j] >= target_price
                hit_target = has_target and highs[j] >= target_price
                both_levels = (gap_stop or hit_stop) and (gap_target or hit_target)
                if risk.intrabar_priority == "target_first" and (hit_target or gap_target):
                    if gap_target:
                        exit_price, reason, gap_exit = opens[j], "target", True
                    elif hit_target:
                        exit_price, reason = target_price, "target"
                if exit_price is None and (gap_stop or hit_stop):
                    exit_price = opens[j] if gap_stop else eff_stop
                    gap_exit = bool(gap_stop)
                    reason = stop_reason
                if (
                    exit_price is None
                    and partial_enabled
                    and not partial_taken
                    and highs[j] >= partial_level
                ):
                    raw_fill = opens[j] if opens[j] >= partial_level else partial_level
                    take_partial(j, float(raw_fill), risk.partial_exit_fraction)
                    if lows[j] <= entry_price:
                        exit_price, reason = float(entry_price), "partial_be"
                    elif has_target and (gap_target or hit_target):
                        exit_price = opens[j] if gap_target else target_price
                        gap_exit = bool(gap_target)
                        reason = "target"
                if exit_price is None and (gap_target or hit_target):
                    exit_price = opens[j] if gap_target else target_price
                    gap_exit = bool(gap_target)
                    reason = "target"
            else:
                gap_stop = opens[j] >= eff_stop
                hit_stop = highs[j] >= eff_stop
                gap_target = has_target and opens[j] <= target_price
                hit_target = has_target and lows[j] <= target_price
                both_levels = (gap_stop or hit_stop) and (gap_target or hit_target)
                if risk.intrabar_priority == "target_first" and (hit_target or gap_target):
                    if gap_target:
                        exit_price, reason, gap_exit = opens[j], "target", True
                    elif hit_target:
                        exit_price, reason = target_price, "target"
                if exit_price is None and (gap_stop or hit_stop):
                    exit_price = opens[j] if gap_stop else eff_stop
                    gap_exit = bool(gap_stop)
                    reason = stop_reason
                if (
                    exit_price is None
                    and partial_enabled
                    and not partial_taken
                    and lows[j] <= partial_level
                ):
                    raw_fill = opens[j] if opens[j] <= partial_level else partial_level
                    take_partial(j, float(raw_fill), risk.partial_exit_fraction)
                    if highs[j] >= entry_price:
                        exit_price, reason = float(entry_price), "partial_be"
                    elif has_target and (gap_target or hit_target):
                        exit_price = opens[j] if gap_target else target_price
                        gap_exit = bool(gap_target)
                        reason = "target"
                if exit_price is None and (gap_target or hit_target):
                    exit_price = opens[j] if gap_target else target_price
                    gap_exit = bool(gap_target)
                    reason = "target"

            if exit_price is not None:
                # A gap can only be worse than the level, never better.
                slip_rate = bar_slippage_rate(j, exit_price)
                if reason in {"stop", "trail", "partial_be"}:
                    slip_rate = slip_rate * risk.stop_slippage_mult
                if reason == "target" and risk.target_maker_exit:
                    slip_rate = 0.0
                price = apply_slippage(
                    exit_price,
                    pos,
                    opening=False,
                    slippage_rate=slip_rate,
                )
                close_position(
                    j,
                    price,
                    reason,
                    raw_price=exit_price,
                    exit_gap=gap_exit,
                    both_levels=both_levels,
                )

        # (3) Funding accrues for every bar held, including the entry bar,
        #     weighted by the fraction of the position still open.
        if pos != FLAT:
            funding_weighted_per_unit += (
                -pos * entry_price * funding[j] * remaining_fraction
            )

        # (4) Time stop at this bar's close.
        if pos != FLAT and (j - entry_index) >= risk.max_holding_bars:
            raw_close = float(closes[j])
            price = apply_slippage(
                raw_close,
                pos,
                opening=False,
                slippage_rate=bar_slippage_rate(j, raw_close),
            )
            close_position(j, price, "timeout", raw_price=raw_close)

        # (5) Mark-to-market equity curve.
        if pos != FLAT:
            unrealised = pos * (closes[j] - entry_price) / entry_price
            equity_curve[j] = entry_capital * (1.0 + unrealised - mtm_cost)
            exposure_bars += 1
        else:
            equity_curve[j] = equity

        # (6) Fold this bar's extreme into the favourable-extreme tracker.
        # Doing it here, after every intrabar decision for bar j, is what
        # keeps the trailing stop causal: bar j's high can only affect the
        # stop level used from bar j+1 onwards.
        if pos != FLAT:
            if pos == LONG:
                best_extreme = max(best_extreme, float(highs[j]))
            else:
                best_extreme = min(best_extreme, float(lows[j]))

    # A position still open at the very end is closed at the last close so it is
    # counted rather than silently dropped.
    if pos != FLAT:
        raw_close = float(closes[-1])
        price = apply_slippage(
            raw_close,
            pos,
            opening=False,
            slippage_rate=bar_slippage_rate(n - 1, raw_close),
        )
        close_position(n - 1, price, "end_of_data", raw_price=raw_close)
        equity_curve[-1] = equity

    equity_curve = pd.Series(equity_curve).ffill().fillna(1.0)
    bar_returns = equity_curve.pct_change().fillna(0.0)

    trades_df = pd.DataFrame(trades, columns=TRADE_COLUMNS) if trades else _empty_trades()
    metrics = compute_metrics(
        trades_df,
        equity_curve,
        bar_returns=bar_returns,
        interval_ms=interval_ms,
        exposure_bars=exposure_bars,
        total_bars=max(n - 1, 1),
        reward_risk=risk.reward_risk,
        fees_paid=fee_paid_total,
        funding_paid=funding_paid_total,
    )

    if now_ms is not None and not trades_df.empty:
        # Nothing may be recorded as exiting in the future.
        latest_exit = float(trades_df["exit_ts"].max())
        if latest_exit > now_ms:
            raise AssertionError("backtest produced a trade that exits in the future")

    return BacktestResult(
        trades=trades_df,
        equity=equity_curve,
        metrics=metrics,
        exposure_bars=exposure_bars,
        bars=n,
        cost_gate_skips=cost_gate_skips,
        min_stop_skips=min_stop_skips,
        limit_orders_placed=limit_orders_placed,
        limit_orders_filled=limit_orders_filled,
        limit_orders_expired=limit_orders_expired,
    )
