"""Typer CLI. Notify-only: no command here can place, amend or cancel an order."""

from __future__ import annotations

import contextlib
import logging
import sys
import time
import webbrowser
from datetime import timedelta
from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from bot import __version__
from bot.backtest.costs import Costs
from bot.backtest.data import DataNotFoundError, is_perp, load_frame
from bot.backtest.runner import results_table, run_many
from bot.config import Secrets, load_config
from bot.data import storage
from bot.data.client import BitgetClient
from bot.data.intervals import interval_ms
from bot.data.quality import (
    COVERAGE_COLUMNS,
    MIN_BARS_FOR_VALIDATION,
    check_frame,
    coverage_table,
    coverage_view,
)
from bot.data.storage import read_frame
from bot.data.symbols import (
    AssetClass,
    Market,
    discover,
    filter_instruments,
)
from bot.data.sync import sync_symbol
from bot.execution.executor import build_executor
from bot.execution.safety import (
    CredentialError,
    ExecutionLimits,
    TradingMode,
    TradingSecrets,
    resolve_mode,
)
from bot.gate.gate import GateThresholds, evaluate_gate
from bot.gate.registry import Registry
from bot.notify.commands import poll_once
from bot.notify.telegram import TelegramClient
from bot.signals.dispatch import dispatch
from bot.signals.paper import auto_disable_drifted, update_outcomes, weekly_report
from bot.signals.scanner import evaluate_strategy, replay, scan_once
from bot.signals.scheduler import build_scheduler
from bot.strategies import all_candidates
from bot.validation.pipeline import validate as run_validation
from bot.validation.report import write_report
from bot.validation.walkforward import WalkForwardConfig
from bot.web.server import default_state_factory
from bot.web.server import serve as serve_dashboard

REGISTRY_PATH = Path("data/registry.sqlite")

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
data_app = typer.Typer(no_args_is_help=True, help="Download and inspect OHLCV data.")
symbols_app = typer.Typer(no_args_is_help=True, help="Discover tradable instruments.")
app.add_typer(data_app, name="data")
app.add_typer(symbols_app, name="symbols")

# Rich falls back to 80 columns when stdout is piped, which truncates wide
# tables into unreadable fragments. Widen it for non-interactive output.
console = Console(width=None if sys.stdout.isatty() else 180)


logger = logging.getLogger(__name__)


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx logs every request at INFO, which PowerShell renders as a red error
    # block and buries the actual output. Only show it when explicitly verbose.
    logging.getLogger("httpx").setLevel(logging.DEBUG if verbose else logging.WARNING)


def _parse_markets(values: list[str]) -> list[Market]:
    markets: list[Market] = []
    for value in values:
        try:
            markets.append(Market(value))
        except ValueError:
            valid = ", ".join(m.value for m in Market)
            raise typer.BadParameter(f"unknown market {value!r}; choose from {valid}") from None
    return markets


def _parse_asset_classes(values: list[str] | None) -> set[AssetClass] | None:
    if not values:
        return None
    out: set[AssetClass] = set()
    for value in values:
        try:
            out.add(AssetClass(value))
        except ValueError:
            valid = ", ".join(a.value for a in AssetClass)
            raise typer.BadParameter(
                f"unknown asset class {value!r}; choose from {valid}"
            ) from None
    return out


@app.command()
def version() -> None:
    """Print the package version."""
    console.print(f"bitget-signal-bot {__version__}")


@symbols_app.command("discover")
def symbols_discover(
    category: Annotated[
        list[str] | None,
        typer.Option("--category", "-c", help="SPOT, USDT-FUTURES, COIN-FUTURES, USDC-FUTURES"),
    ] = None,
    asset_class: Annotated[
        list[str] | None,
        typer.Option("--asset-class", "-a", help="crypto, tokenised_stock, etf, commodity, other"),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    limit: Annotated[int, typer.Option("--limit", help="Max rows to print.")] = 25,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """List tradable symbols, tagging asset class and (for ctokens) market region."""
    _setup_logging(verbose)
    cfg = load_config(config_path)
    markets = _parse_markets(category) if category else cfg.data.markets

    with BitgetClient(max_per_second=cfg.data.max_per_second) as client:
        instruments = discover(client, markets)

    classes = _parse_asset_classes(asset_class)
    selected = filter_instruments(instruments, asset_classes=classes)

    counts: dict[str, int] = {}
    for inst in selected:
        key = f"{inst.market.value}/{inst.asset_class.value}"
        counts[key] = counts.get(key, 0) + 1

    console.print(
        f"[bold]Discovered {len(instruments)} instruments, {len(selected)} tradable.[/bold]"
    )
    for key in sorted(counts):
        console.print(f"  {key}: {counts[key]}")

    table = Table(title=f"First {limit} instruments", show_lines=False)
    for col in ("symbol", "market", "asset_class", "region", "launch"):
        table.add_column(col)
    for inst in selected[:limit]:
        table.add_row(
            inst.symbol,
            inst.market.value,
            inst.asset_class.value,
            inst.market_region or "-",
            "" if inst.launch_ms is None else str(inst.launch_ms),
        )
    console.print(table)


@data_app.command("sync")
def data_sync(
    symbol: Annotated[
        list[str] | None,
        typer.Option("--symbol", "-s", help="Symbol(s). Default: those in config / first N."),
    ] = None,
    timeframe: Annotated[
        list[str] | None, typer.Option("--timeframe", "-t", help="e.g. 1d,4h")
    ] = None,
    category: Annotated[list[str] | None, typer.Option("--category", "-c")] = None,
    asset_class: Annotated[list[str] | None, typer.Option("--asset-class", "-a")] = None,
    limit_symbols: Annotated[
        int | None, typer.Option("--limit-symbols", help="Only sync the first N matched.")
    ] = None,
    backfill_days: Annotated[
        int | None,
        typer.Option(
            "--backfill-days", help="Override history depth. Default: as deep as the API allows."
        ),
    ] = None,
    max_pages: Annotated[
        int | None,
        typer.Option(
            "--max-pages",
            help="Backfill page budget. history-candles returns 100 rows/page, so finer "
            "timeframes need a larger budget or history is silently truncated.",
        ),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Download or incrementally update OHLCV into Parquet."""
    _setup_logging(verbose)
    cfg = load_config(config_path)
    markets = _parse_markets(category) if category else cfg.data.markets
    timeframes = timeframe or cfg.data.timeframes
    classes = _parse_asset_classes(asset_class)
    if classes is None:
        classes = set(cfg.data.asset_classes)

    with BitgetClient(max_per_second=cfg.data.max_per_second) as client:
        now_ms = client.server_time()
        instruments = discover(client, markets)

        wanted = {s.upper() for s in symbol} if symbol else None
        selected = [
            inst
            for inst in filter_instruments(
                instruments, asset_classes=classes, quotes=set(cfg.data.quotes)
            )
            if wanted is None or inst.symbol.upper() in wanted
        ]
        if limit_symbols is not None:
            selected = selected[:limit_symbols]

        if not selected:
            console.print("[yellow]No instruments matched the filters.[/yellow]")
            raise typer.Exit(code=1)

        # Persist metadata so `data report` can tell session-based instruments
        # apart from 24/7 crypto without re-calling the API.
        manifest_path = storage.write_manifest(cfg.data.root.parent, instruments)
        logger.info("wrote instrument manifest to %s", manifest_path)

        for inst in selected:
            for interval in timeframes:
                try:
                    result = sync_symbol(
                        client,
                        inst,
                        interval,
                        root=cfg.data.root,
                        now_ms=now_ms,
                        backfill_days=backfill_days
                        if backfill_days is not None
                        else cfg.data.backfill_days,
                        max_pages=max_pages or cfg.data.max_pages,
                    )
                except Exception as exc:
                    console.print(f"[red]FAILED[/red] {inst.symbol} {interval}: {exc}")
                    continue

                if not result.ok:
                    console.print(
                        f"[dim]skip[/dim] {inst.symbol} {interval}: {result.skipped_reason}"
                    )
                elif result.truncated:
                    console.print(
                        f"[yellow]partial[/yellow] {inst.market.value}/{inst.symbol} {interval}: "
                        f"+{result.rows_added} bars ({result.rows_after} total) — stopped at the "
                        f"max_pages budget after {result.pages} pages, so history is INCOMPLETE. "
                        f"Raise data.max_pages and re-run."
                    )
                else:
                    console.print(
                        f"[green]ok[/green] {inst.market.value}/{inst.symbol} {interval}: "
                        f"+{result.rows_added} bars ({result.rows_after} total, "
                        f"{result.pages} pages)"
                    )


@data_app.command("report")
def data_report(
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the coverage table to CSV.")
    ] = None,
    show_problems: Annotated[
        bool, typer.Option("--show-problems", help="Print per-symbol quality notes.")
    ] = False,
) -> None:
    """Report stored history depth, gaps and quality per symbol/timeframe."""
    cfg = load_config(config_path)
    root: Path = cfg.data.root

    if not root.exists():
        console.print(f"[yellow]No data yet at {root}. Run `bot data sync` first.[/yellow]")
        raise typer.Exit(code=1)

    instruments = _instruments_from_disk(root)
    if not instruments:
        console.print(f"[yellow]No Parquet files found under {root}.[/yellow]")
        raise typer.Exit(code=1)

    reports = []
    manifest = storage.read_manifest(root.parent)
    for market, symbol in instruments:
        meta = manifest.get((market, symbol), {})
        session_gapped = bool(meta.get("is_reality")) or meta.get("asset_class") in {
            "tokenised_stock",
            "etf",
        }
        for interval in _intervals_on_disk(root, market, symbol):
            frame = read_frame(root / market / symbol / f"{interval}.parquet")
            reports.append(
                check_frame(
                    frame,
                    symbol=symbol,
                    market=market,
                    interval=interval,
                    session_gapped=session_gapped,
                )
            )

    table = coverage_table(reports)
    if table.empty:
        console.print("[yellow]Nothing to report.[/yellow]")
        return

    view = Table(title="Data coverage", header_style="bold")
    for _source, header in COVERAGE_COLUMNS:
        view.add_column(header, justify="right" if header != "symbol" else "left")
    for row in coverage_view(reports):
        view.add_row(*row)
    console.print(view)

    thin = [r for r in reports if r.row_count < MIN_BARS_FOR_VALIDATION]
    if thin:
        console.print(
            f"[yellow]{len(thin)} series have <{MIN_BARS_FOR_VALIDATION} bars and are too "
            f"thin to validate.[/yellow]"
        )
        for rep in thin:
            console.print(
                f"  {rep.market}/{rep.symbol} {rep.interval}: {rep.row_count} bars, "
                f"{rep.span_days:.0f} days"
            )

    if show_problems:
        for rep in reports:
            if rep.problems:
                console.print(
                    f"  {rep.market}/{rep.symbol} {rep.interval}: {', '.join(rep.problems)}"
                )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output, index=False)
        console.print(f"Wrote {output}")


@app.command()
def backtest(
    symbol: Annotated[str, typer.Option("--symbol", "-s", help="e.g. BTCUSDT")],
    market: Annotated[str, typer.Option("--market", "-m", help="SPOT or USDT-FUTURES")] = "SPOT",
    timeframe: Annotated[str, typer.Option("--timeframe", "-t")] = "1D",
    strategy: Annotated[
        list[str] | None,
        typer.Option("--strategy", help="Limit to these strategies. Default: all."),
    ] = None,
    top: Annotated[int, typer.Option("--top", help="Rows to show, ranked by expectancy.")] = 20,
    min_trades: Annotated[
        int, typer.Option("--min-trades", help="Hide configurations with fewer trades.")
    ] = 0,
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the full table to CSV.")
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run every strategy configuration on one symbol and print a metrics table.

    This is an in-sample sweep: it is for exploration only. Phase 3
    (`bot validate`) is what produces the out-of-sample record the gate uses.
    """
    _setup_logging(verbose)
    cfg = load_config(config_path)

    try:
        frame = load_frame(cfg.data.root, market, symbol, timeframe)
    except DataNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    candidates = all_candidates(strategy)
    costs = Costs(
        taker_fee_bps=cfg.costs.taker_fee_bps,
        maker_fee_bps=cfg.costs.maker_fee_bps,
        use_maker_fee=cfg.costs.use_maker_fee,
        slippage_bps=cfg.costs.slippage_bps,
        funding_enabled=cfg.costs.funding_enabled,
    )

    console.print(
        f"[bold]{market}/{symbol} {timeframe}[/bold]: {len(frame)} bars, "
        f"{len(candidates)} configurations, costs "
        f"{costs.fee_rate * 10_000:.1f}bp fee + {costs.slippage_bps:.1f}bp slippage"
        f"{' + funding' if costs.funding_enabled and is_perp(market) else ''}"
    )

    results = run_many(frame, candidates, interval=timeframe, costs=costs, perp=is_perp(market))
    if not results:
        console.print("[yellow]No configuration produced a backtestable series.[/yellow]")
        raise typer.Exit(code=1)

    table_df = results_table(results)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        table_df.to_csv(output, index=False)
        console.print(f"Wrote full table ({len(table_df)} rows) to {output}")

    shown = table_df[table_df["trades"] >= min_trades]
    shown = shown.sort_values("expectancy_r", ascending=False).head(top)

    view = Table(title=f"In-sample results: {market}/{symbol} {timeframe}", header_style="bold")
    columns = (
        ("strategy", "strategy", "left"),
        ("p_fast", "fast", "right"),
        ("p_slow", "slow", "right"),
        ("p_channel", "chan", "right"),
        ("p_n", "n", "right"),
        ("stop_atr", "SL", "right"),
        ("tp_atr", "TP", "right"),
        ("trades", "trades", "right"),
        ("win_rate", "win%", "right"),
        ("profit_factor", "PF", "right"),
        ("expectancy_r", "exp_R", "right"),
        ("max_dd_pct", "maxDD%", "right"),
        ("sharpe", "sharpe", "right"),
        ("long", "L", "right"),
        ("short", "S", "right"),
    )
    for _source, header, justify in columns:
        view.add_column(header, justify=justify)

    def cell(row, column: str) -> str:
        if column not in row or pd.isna(row[column]):
            return "-"
        value = row[column]
        if column == "win_rate":
            return f"{float(value) * 100:.1f}"
        if column in {"profit_factor", "expectancy_r", "max_dd_pct", "sharpe"}:
            return f"{float(value):.2f}"
        if column in {"p_fast", "p_slow", "p_channel", "p_n", "stop_atr", "tp_atr"}:
            return f"{float(value):g}"
        return str(value)

    for _, row in shown.iterrows():
        view.add_row(*[cell(row, source) for source, _header, _justify in columns])
    console.print(view)
    console.print(
        "[dim]In-sample only: these numbers are not evidence of an edge. "
        "Run `bot validate` for the out-of-sample record.[/dim]"
    )


@app.command()
def validate(
    symbol: Annotated[str, typer.Option("--symbol", "-s", help="e.g. BTCUSDT")],
    market: Annotated[str, typer.Option("--market", "-m", help="SPOT or USDT-FUTURES")] = "SPOT",
    timeframe: Annotated[str, typer.Option("--timeframe", "-t")] = "1D",
    strategy: Annotated[
        list[str] | None,
        typer.Option("--strategy", help="Limit to these strategies. Default: all."),
    ] = None,
    train_bars: Annotated[int | None, typer.Option("--train-bars")] = None,
    test_bars: Annotated[int | None, typer.Option("--test-bars")] = None,
    step_bars: Annotated[int | None, typer.Option("--step-bars")] = None,
    mc_runs: Annotated[int | None, typer.Option("--mc-runs")] = None,
    no_robustness: Annotated[
        bool, typer.Option("--no-robustness", help="Skip the neighbour sweep (faster).")
    ] = False,
    reports_dir: Annotated[Path, typer.Option("--reports-dir")] = Path("reports"),
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Walk-forward validate a symbol and write the full OOS report (HTML + CSV).

    This is the only command whose output the signal gate trusts: it optimises on
    train windows and reports exclusively on the next, unseen window.
    """
    _setup_logging(verbose)
    cfg = load_config(config_path)

    try:
        frame = load_frame(cfg.data.root, market, symbol, timeframe)
    except DataNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    wf = WalkForwardConfig(
        train_bars=train_bars or cfg.validation.train_bars,
        test_bars=test_bars or cfg.validation.test_bars,
        step_bars=step_bars or cfg.validation.step_bars,
        min_train_trades=cfg.validation.min_train_trades,
    )
    if len(frame) < wf.train_bars + wf.test_bars:
        console.print(
            f"[red]Not enough history[/red]: {len(frame)} bars, but walk-forward needs at "
            f"least {wf.train_bars + wf.test_bars}. Sync more history or lower the windows."
        )
        raise typer.Exit(code=1)

    costs = Costs(
        taker_fee_bps=cfg.costs.taker_fee_bps,
        maker_fee_bps=cfg.costs.maker_fee_bps,
        use_maker_fee=cfg.costs.use_maker_fee,
        slippage_bps=cfg.costs.slippage_bps,
        funding_enabled=cfg.costs.funding_enabled,
    )

    console.print(
        f"[bold]Validating[/bold] {market}/{symbol} {timeframe}: {len(frame)} bars, "
        f"train {wf.train_bars} / test {wf.test_bars} / step {wf.step_bars}"
    )

    report = run_validation(
        frame,
        market=market,
        symbol=symbol,
        interval=timeframe,
        strategy_names=strategy,
        costs=costs,
        wf=wf,
        monte_carlo_runs=mc_runs or cfg.validation.monte_carlo_runs,
        seed=cfg.validation.random_seed,
        max_drawdown_pct=cfg.gate.max_drawdown_pct,
        risk_per_trade=cfg.gate.risk_per_trade,
        check_robustness=not no_robustness,
    )

    view = Table(title=f"Out-of-sample: {market}/{symbol} {timeframe}", header_style="bold")
    view.add_column("metric", style="cyan")
    view.add_column("value", justify="right")
    for label, value in report.summary_rows():
        if label:
            view.add_row(label, value)
    console.print(view)

    for note in report.notes:
        console.print(f"[yellow]note:[/yellow] {note}")

    paths = write_report(report, reports_dir)
    for kind, path in paths.items():
        console.print(f"  wrote {kind}: [green]{path}[/green]")

    console.print(
        f"\n[bold]Historical out-of-sample estimate - not a guarantee.[/bold] "
        f"{report.oos.trials} configurations were tried; the Deflated Sharpe ratio "
        f"({report.dsr:.3f}) already accounts for that."
    )


@app.command()
def gate(
    symbol: Annotated[str, typer.Option("--symbol", "-s", help="e.g. BTCUSDT")],
    market: Annotated[str, typer.Option("--market", "-m", help="SPOT or USDT-FUTURES")] = "SPOT",
    timeframe: Annotated[str, typer.Option("--timeframe", "-t")] = "1D",
    strategy: Annotated[
        list[str] | None, typer.Option("--strategy", help="Limit to these strategies.")
    ] = None,
    register: Annotated[
        bool, typer.Option("--register", help="Persist the decision to the SQLite registry.")
    ] = False,
    validity_days: Annotated[
        int | None, typer.Option("--validity-days", help="How long an approval stays live.")
    ] = None,
    train_bars: Annotated[int | None, typer.Option("--train-bars")] = None,
    test_bars: Annotated[int | None, typer.Option("--test-bars")] = None,
    step_bars: Annotated[int | None, typer.Option("--step-bars")] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Validate, then apply the strict statistical gate. Every criterion must pass.

    Expect this to refuse. A gate that approves often is not strict, it is
    decorative. Every refusal lists exactly which criteria failed and by how much.
    """
    _setup_logging(verbose)
    cfg = load_config(config_path)

    try:
        frame = load_frame(cfg.data.root, market, symbol, timeframe)
    except DataNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    wf = WalkForwardConfig(
        train_bars=train_bars or cfg.validation.train_bars,
        test_bars=test_bars or cfg.validation.test_bars,
        step_bars=step_bars or cfg.validation.step_bars,
        min_train_trades=cfg.validation.min_train_trades,
    )
    if len(frame) < wf.train_bars + wf.test_bars:
        console.print(
            f"[red]Not enough history[/red]: {len(frame)} bars needs at least "
            f"{wf.train_bars + wf.test_bars}. Sync more or lower the windows."
        )
        raise typer.Exit(code=1)

    costs = Costs(
        taker_fee_bps=cfg.costs.taker_fee_bps,
        maker_fee_bps=cfg.costs.maker_fee_bps,
        use_maker_fee=cfg.costs.use_maker_fee,
        slippage_bps=cfg.costs.slippage_bps,
        funding_enabled=cfg.costs.funding_enabled,
    )
    thresholds = GateThresholds(
        min_os_trades=cfg.gate.min_os_trades,
        min_wilson_lower=cfg.gate.min_wilson_lower,
        win_rate_mode=cfg.gate.win_rate_mode,
        win_rate_margin=cfg.gate.win_rate_margin,
        min_wilson_absolute_floor=cfg.gate.min_wilson_absolute_floor,
        min_profit_factor=cfg.gate.min_profit_factor,
        min_expectancy_r=cfg.gate.min_expectancy_r,
        max_drawdown_pct=cfg.gate.max_drawdown_pct,
        min_regimes_positive=cfg.gate.min_regimes_positive,
        min_history_days=cfg.gate.min_history_days,
        require_parameter_robustness=cfg.gate.require_parameter_robustness,
        min_reward_risk=cfg.gate.min_reward_risk,
        min_deflated_sharpe=cfg.gate.min_deflated_sharpe,
        low_confidence_history_days=cfg.gate.min_history_days,
    )

    console.print(f"[bold]Gating[/bold] {market}/{symbol} {timeframe}: {len(frame)} bars")
    report = run_validation(
        frame,
        market=market,
        symbol=symbol,
        interval=timeframe,
        strategy_names=strategy,
        costs=costs,
        wf=wf,
        monte_carlo_runs=cfg.validation.monte_carlo_runs,
        seed=cfg.validation.random_seed,
        max_drawdown_pct=cfg.gate.max_drawdown_pct,
        risk_per_trade=cfg.gate.risk_per_trade,
    )

    span_ms = int(frame["ts"].max()) - int(frame["ts"].min())
    history_days = span_ms / 86_400_000
    decision = evaluate_gate(report, thresholds, history_days=history_days)

    view = Table(title=f"Gate decision: {decision.verdict.value.upper()}", header_style="bold")
    view.add_column("criterion", style="cyan")
    view.add_column("result", justify="center")
    view.add_column("observed", justify="right")
    view.add_column("required", justify="right")
    view.add_column("note", style="dim")
    for criterion in decision.criteria:
        mark = "[green]PASS[/green]" if criterion.passed else "[red]FAIL[/red]"
        observed = criterion.observed
        if isinstance(observed, float):
            observed = f"{observed:.4g}"
        view.add_row(criterion.name, mark, str(observed), str(criterion.required), criterion.detail)
    console.print(view)

    for note in decision.notes:
        console.print(f"[yellow]note:[/yellow] {note}")

    if decision.approved:
        console.print(
            "[bold green]APPROVED[/bold green] — every criterion passed. This is a "
            "historical out-of-sample estimate, not a guarantee."
        )
    else:
        console.print(f"[bold red]REFUSED[/bold red] — {decision.reason_summary()}")

    if register:
        if not strategy or len(strategy) != 1:
            console.print(
                "[red]--register requires exactly one --strategy so the registry row is "
                "unambiguous.[/red]"
            )
            raise typer.Exit(code=1)
        chosen = next(
            (f.chosen_candidate for f in reversed(report.oos.folds) if f.chosen_candidate), None
        )
        if chosen is None:
            console.print("[red]No configuration was chosen; nothing to register.[/red]")
            raise typer.Exit(code=1)
        registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
        validity = (
            timedelta(days=validity_days) if validity_days is not None else timedelta(days=14)
        )
        row = registry.register(
            report,
            decision,
            strategy=chosen.strategy.name,
            params=dict(chosen.strategy.params),
            stop_atr=chosen.risk.stop_atr,
            take_profit_atr=chosen.risk.take_profit_atr,
            max_holding_bars=chosen.risk.max_holding_bars,
            atr_n=chosen.risk.atr_n,
            history_days=history_days,
            validity=validity,
        )
        console.print(
            f"Registry: {row.fingerprint} -> {row.status} (valid until {row.valid_until:%Y-%m-%d})"
        )


@app.command("registry")
def registry_cmd(
    expire: Annotated[
        bool, typer.Option("--expire", help="Mark lapsed approvals expired.")
    ] = False,
    limit: Annotated[int, typer.Option("--limit")] = 25,
) -> None:
    """Show the validated-strategy registry, and optionally expire stale rows."""
    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    if expire:
        changed = registry.expire_stale()
        console.print(f"Expired {changed} stale row(s).")

    rows = registry.all_strategies(limit=limit)
    if not rows:
        console.print(
            "[yellow]Registry is empty.[/yellow] Approvals only appear after a gate run "
            "passes every criterion."
        )
        return

    view = Table(title="Validated strategies", header_style="bold")
    for header, justify in (
        ("market", "left"),
        ("symbol", "left"),
        ("tf", "left"),
        ("strategy", "left"),
        ("status", "left"),
        ("live", "center"),
        ("trades", "right"),
        ("win%", "right"),
        ("exp_R", "right"),
        ("PF", "right"),
        ("DSR", "right"),
        ("valid until", "left"),
    ):
        view.add_column(header, justify=justify)

    for row in rows:
        view.add_row(
            row.market,
            row.symbol,
            row.timeframe,
            row.strategy,
            row.status,
            "yes" if row.is_live else "no",
            str(row.os_trades),
            f"{row.win_rate * 100:.1f}",
            f"{row.expectancy_r:+.3f}",
            f"{row.profit_factor:.2f}",
            f"{row.deflated_sharpe:.3f}",
            row.valid_until.strftime("%Y-%m-%d"),
        )
    console.print(view)


@app.command()
def scan(
    replay_mode: Annotated[
        bool,
        typer.Option(
            "--replay", help="Replay stored history through the scanner instead of scanning now."
        ),
    ] = False,
    last_bars: Annotated[
        int, typer.Option("--last-bars", help="Bars of history to replay through.")
    ] = 500,
    dry_run: Annotated[
        bool | None,
        typer.Option("--dry-run/--live", help="Override the configured dry_run setting."),
    ] = None,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Scan for setups using only registry-approved strategies.

    `--replay` runs the identical decision function over stored history, which is
    how the dry-run guarantee is demonstrated: a replay cannot disagree with a
    live run because there is only one implementation.
    """
    _setup_logging(verbose)
    cfg = load_config(config_path)
    secrets = Secrets()

    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    expired = registry.expire_stale()
    if expired:
        console.print(f"[yellow]Expired {expired} stale approval(s) before scanning.[/yellow]")

    live = registry.live_strategies()
    if not live:
        console.print(
            "[yellow]No live strategies in the registry.[/yellow]\n"
            "The gate has not approved anything yet, which is expected behaviour. "
            "Run `bot gate --symbol X --strategy Y --register` and expect it to refuse "
            "unless a strategy genuinely clears every criterion."
        )
        raise typer.Exit(code=0)

    configured_dry_run = cfg.notification.dry_run if dry_run is None else dry_run
    telegram_client = TelegramClient(
        token=secrets.telegram_bot_token, chat_id=secrets.telegram_chat_id
    )
    cooldown = timedelta(minutes=cfg.notification.cooldown_minutes)

    console.print(
        f"[bold]{'Replaying' if replay_mode else 'Scanning'}[/bold] "
        f"{len(live)} live strateg{'y' if len(live) == 1 else 'ies'}"
        f"{' [DRY RUN]' if configured_dry_run else ''}"
    )

    total_sent = total_suppressed = total_failed = 0

    for strategy in live:
        try:
            frame = load_frame(cfg.data.root, strategy.market, strategy.symbol, strategy.timeframe)
        except DataNotFoundError as exc:
            console.print(f"[dim]skip[/dim] {strategy.fingerprint}: {exc}")
            continue

        bar_ms = interval_ms(strategy.timeframe)

        if replay_mode:
            window = frame.iloc[-last_bars:] if len(frame) > last_bars else frame
            setups = replay(
                window.reset_index(drop=True),
                strategy,
                interval_ms=bar_ms,
                cooldown=cooldown,
            )
        else:
            now_ms = int(frame["ts"].max()) + bar_ms
            outcome = scan_once(
                frame,
                registry,
                now_ms=now_ms,
                interval_ms=bar_ms,
                cooldown=cooldown,
                live_only=True,
            )
            setups = outcome.setups

        result = dispatch(
            registry,
            setups,
            telegram=telegram_client,
            dry_run=configured_dry_run,
            cooldown=cooldown,
        )
        total_sent += result.sent_count
        total_suppressed += len(result.suppressed)
        total_failed += len(result.failed)

        for setup in result.sent:
            console.print(
                f"[green]alert[/green] {setup.side_label.upper()} {setup.strategy.symbol} "
                f"{setup.strategy.timeframe} {setup.strategy.strategy} "
                f"entry {setup.reference_price:,.8g} "
                f"SL {setup.stop_price:,.8g} TP {setup.target_price:,.8g}"
            )
        for reason, detail in result.failed:
            console.print(f"[red]failed[/red] {detail}: {reason}")

    console.print(
        f"\n{total_sent} signal(s), {total_suppressed} suppressed (dedupe/cooldown), "
        f"{total_failed} failed. Historical estimates, not guarantees."
    )


@app.command("signals")
def signals_cmd(
    limit: Annotated[int, typer.Option("--limit")] = 20,
) -> None:
    """Show the signal log."""
    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    rows = registry.recent_signals(limit=limit)
    if not rows:
        console.print("No signals logged yet.")
        return

    view = Table(title="Signal log", header_style="bold")
    for header in ("sent", "symbol", "tf", "side", "entry", "stop", "target", "dry", "outcome"):
        view.add_column(header)
    for row in rows:
        view.add_row(
            row.sent_at.strftime("%Y-%m-%d %H:%M"),
            row.symbol,
            row.timeframe,
            row.side,
            f"{row.entry_price:,.8g}",
            f"{row.stop_price:,.8g}",
            f"{row.target_price:,.8g}",
            "yes" if row.dry_run else "no",
            row.outcome,
        )
    console.print(view)


@app.command("telegram-listen")
def telegram_listen(
    once: Annotated[bool, typer.Option("--once", help="Process one batch then exit.")] = False,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Poll Telegram for /status and /signals commands."""
    _setup_logging(verbose)
    cfg = load_config(config_path)
    secrets = Secrets()
    client = TelegramClient(token=secrets.telegram_bot_token, chat_id=secrets.telegram_chat_id)
    if not client.enabled:
        console.print(
            "[red]Telegram is not configured.[/red] Set TELEGRAM_BOT_TOKEN and "
            "TELEGRAM_CHAT_ID in .env."
        )
        raise typer.Exit(code=1)

    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    console.print(f"Listening on {client.mask()} (Ctrl+C to stop)")

    offset: int | None = None
    try:
        while True:
            offset = poll_once(registry, client, offset=offset, dry_run=cfg.notification.dry_run)
            if once:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        console.print("stopped")


@app.command("track")
def track(
    limit: Annotated[int, typer.Option("--limit", help="Open signals to resolve.")] = 500,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Resolve open paper trades using later candles (target / stop / timed out)."""
    _setup_logging(verbose)
    cfg = load_config(config_path)
    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    counts = update_outcomes(
        registry,
        data_root=cfg.data.root,
        max_holding_bars=cfg.gate.max_holding_bars,
        limit=limit,
    )
    if not counts:
        console.print("No open signals could be resolved yet.")
        return
    for outcome, count in sorted(counts.items()):
        console.print(f"  {outcome}: {count}")


@app.command("report-live")
def report_live(
    min_closed: Annotated[
        int, typer.Option("--min-closed", help="Closed trades before drift can be judged.")
    ] = 20,
    auto_disable: Annotated[
        bool, typer.Option("--auto-disable", help="Disable strategies whose live edge broke.")
    ] = False,
) -> None:
    """Weekly live-vs-backtest comparison, with optional auto-disable on drift."""
    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    rows = weekly_report(registry, min_closed_trades=min_closed)
    if not rows:
        console.print("No closed paper trades yet, so there is nothing to compare.")
        return

    view = Table(title="Live vs backtest", header_style="bold")
    for header in (
        "symbol",
        "tf",
        "closed",
        "live win%",
        "bt win%",
        "bt lower%",
        "live exp_R",
        "verdict",
    ):
        view.add_column(header, justify="right" if header != "verdict" else "left")
    for row in rows:
        data = row.as_row()
        view.add_row(
            str(data["symbol"]),
            str(data["tf"]),
            str(data["closed"]),
            str(data["live win%"]),
            str(data["backtest_win%"]),
            str(data["backtest_lo%"]),
            str(data["live_exp_R"]),
            str(data["verdict"]),
        )
    console.print(view)
    console.print(
        "[dim]'insufficient' means the sample is too small to act on. Only 'drift' "
        "is eligible for auto-disable.[/dim]"
    )

    if auto_disable:
        disabled = auto_disable_drifted(registry, rows)
        for fingerprint in disabled:
            console.print(f"[yellow]disabled[/yellow] {fingerprint}")
        if not disabled:
            console.print("Nothing to disable.")


@app.command()
def serve(
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Run the scheduler: scan at each candle close, plus periodic maintenance."""
    _setup_logging(verbose)
    cfg = load_config(config_path)
    secrets = Secrets()
    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    telegram_client = TelegramClient(
        token=secrets.telegram_bot_token, chat_id=secrets.telegram_chat_id
    )
    cooldown = timedelta(minutes=cfg.notification.cooldown_minutes)

    def scan_job(timeframe: str) -> None:
        for strategy in [s for s in registry.live_strategies() if s.timeframe == timeframe]:
            try:
                frame = load_frame(cfg.data.root, strategy.market, strategy.symbol, timeframe)
            except DataNotFoundError:
                continue
            bar_ms = interval_ms(timeframe)
            now_ms = int(frame["ts"].max()) + bar_ms
            outcome = scan_once(
                frame, registry, now_ms=now_ms, interval_ms=bar_ms, cooldown=cooldown
            )
            result = dispatch(
                registry,
                outcome.setups,
                telegram=telegram_client,
                dry_run=cfg.notification.dry_run,
                cooldown=cooldown,
            )
            console.print(
                f"{timeframe}: {result.sent_count} alert(s), {len(result.suppressed)} suppressed"
            )

    def maintenance_job() -> None:
        expired = registry.expire_stale()
        update_outcomes(
            registry, data_root=cfg.data.root, max_holding_bars=cfg.gate.max_holding_bars
        )
        disabled = auto_disable_drifted(registry, weekly_report(registry))
        console.print(f"maintenance: expired={expired} disabled={len(disabled)}")

    scheduler = build_scheduler(
        timeframes=cfg.data.timeframes, scan_job=scan_job, maintenance_job=maintenance_job
    )
    for job in scheduler.get_jobs():
        console.print(f"  scheduled: {job.name}")
    console.print("Running. Ctrl+C to stop.")
    try:
        scheduler.start()
    except KeyboardInterrupt:
        console.print("stopped")


@app.command()
def dashboard(
    port: Annotated[int, typer.Option("--port", help="Local port to serve on.")] = 8765,
    host: Annotated[
        str,
        typer.Option("--host", help="Bind address. Default is localhost only."),
    ] = "127.0.0.1",
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the page in a browser.")
    ] = True,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Serve a read-only local dashboard for the registry, data and reports.

    GET only: it cannot scan, approve or trade. Safe to leave open in a tab.
    """
    _setup_logging(verbose)
    cfg = load_config(config_path)

    server = serve_dashboard(
        state_factory=default_state_factory(
            registry_url=f"sqlite:///{REGISTRY_PATH}",
            data_root=cfg.data.root,
            reports_dir=Path("reports"),
        ),
        reports_dir=Path("reports"),
        host=host,
        port=port,
    )
    url = f"http://{host}:{port}/"
    console.print(f"Dashboard on [bold]{url}[/bold]  (GET only, read-only)")
    console.print("[dim]Ctrl+C to stop.[/dim]")

    if open_browser:
        # A headless machine has no browser; that must not kill the server.
        with contextlib.suppress(Exception):
            webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\nstopped")
    finally:
        server.server_close()


@app.command()
def trade(
    live: Annotated[
        bool,
        typer.Option("--live", help="Allow LIVE mode. Required on top of mode: live in config."),
    ] = False,
    market: Annotated[str, typer.Option("--market", "-m")] = "SPOT",
    timeframe: Annotated[str, typer.Option("--timeframe", "-t")] = "1D",
    equity: Annotated[
        float, typer.Option("--equity", help="Account equity in USDT used for sizing.")
    ] = 1000.0,
    risk_pct: Annotated[
        float, typer.Option("--risk-pct", help="Fraction of equity risked per 1R.")
    ] = 0.01,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Force paper mode regardless of config.")
    ] = False,
    config_path: Annotated[Path, typer.Option("--config")] = Path("config/config.yaml"),
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Execute approved signals. OFF by default; LIVE needs --live as well as config.

    Every order passes: kill switch, mode, credentials, staleness, sizing, risk
    limits, then the broker. A breach is reported, never silently clamped.
    """
    _setup_logging(verbose)
    cfg = load_config(config_path)
    secrets = TradingSecrets()

    requested = "paper" if dry_run else cfg.execution.mode
    try:
        mode = resolve_mode(requested, allow_live=live)
    except CredentialError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    limits = ExecutionLimits(
        max_notional_usdt=cfg.execution.max_notional_usdt,
        max_open_positions=cfg.execution.max_open_positions,
        max_daily_loss_usdt=cfg.execution.max_daily_loss_usdt,
        max_daily_orders=cfg.execution.max_daily_orders,
        max_slippage_bps=cfg.execution.max_slippage_bps,
        max_signal_age_minutes=cfg.execution.max_signal_age_minutes,
    )

    try:
        executor = build_executor(
            mode=mode,
            limits=limits,
            secrets=secrets,
            kill_switch_path=REGISTRY_PATH.parent / "KILL_SWITCH",
            starting_cash=equity,
        )
    except CredentialError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    registry = Registry(url=f"sqlite:///{REGISTRY_PATH}")
    live_rows = [s for s in registry.live_strategies() if s.timeframe == timeframe]

    colour = {"off": "dim", "paper": "cyan", "demo": "yellow", "live": "red"}[mode.value]
    console.print(f"[bold]Execution mode:[/bold] [{colour}]{mode.value.upper()}[/{colour}]")

    if mode is TradingMode.OFF:
        console.print(
            "[dim]Execution is off. This is the default: the project is research-only "
            "until trading is explicitly enabled in config.[/dim]"
        )

    if not live_rows:
        console.print(
            "[yellow]No gate-approved strategies are live, so there is nothing to execute.[/yellow]\n"
            "That is the expected state: the gate refuses rather than manufacturing an edge."
        )
        raise typer.Exit(code=0)

    console.print(f"{len(live_rows)} live strategy row(s) for {timeframe}")

    executed = refused = 0
    for row in live_rows:
        frame_ts = 0
        try:
            frame = load_frame(cfg.data.root, row.market, row.symbol, timeframe)
            frame_ts = int(frame["ts"].iloc[-1])
        except DataNotFoundError:
            console.print(f"[dim]skip[/dim] {row.symbol}: no local data")
            continue

        setup = evaluate_strategy(row, frame, now_ms=frame_ts, interval_ms=interval_ms(timeframe))
        if setup is None:
            console.print(f"[dim]no setup[/dim] {row.market}/{row.symbol} {timeframe}")
            continue

        decision = executor.execute(
            symbol=row.symbol,
            side=setup.side,
            reference_price=setup.reference_price,
            stop_price=setup.stop_price,
            candle_ts=setup.candle_ts,
            equity_usdt=equity,
            risk_pct=risk_pct,
            client_oid=f"{row.symbol}-{setup.candle_ts}",
        )
        if decision.executed:
            executed += 1
            console.print(
                f"[green]filled[/green] {setup.side_label.upper()} {row.symbol} "
                f"size {decision.size:.8f} notional {decision.notional:.2f} USDT"
            )
        else:
            refused += 1
            console.print(f"[red]refused[/red] {row.symbol}: {decision.reason}")

    console.print(f"\n{executed} executed, {refused} refused.")
    if mode.is_real_money:
        console.print("[bold red]LIVE MODE: these were real orders.[/bold red]")


@app.command()
def kill(
    reason: Annotated[str, typer.Option("--reason", "-r")] = "manual stop",
    release: Annotated[
        bool, typer.Option("--release", help="Clear the kill switch instead of engaging it.")
    ] = False,
) -> None:
    """Engage or release the kill switch. Blocks all order execution immediately."""
    from bot.execution.brokers import KillSwitch

    switch = KillSwitch(REGISTRY_PATH.parent / "KILL_SWITCH")
    if release:
        switch.release()
        console.print("[green]kill switch released[/green] — execution may resume")
        return
    switch.engage(reason)
    console.print(f"[bold red]KILL SWITCH ENGAGED[/bold red] ({reason})")
    console.print("All order execution is blocked until `bot kill --release`.")


@app.command()
def connect(
    demo: Annotated[
        bool,
        typer.Option("--demo/--live", help="Use the Demo API key or the live account."),
    ] = True,
    verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False,
) -> None:
    """Verify trading credentials using READ-ONLY calls. Never places an order.

    Connecting an account must not be able to change it, so this only reads
    balances. A successful read proves the key, secret and passphrase all sign
    correctly, because any one of them being wrong returns 401.
    """
    _setup_logging(verbose)
    secrets = TradingSecrets()
    shown = secrets.masked()

    console.print("[bold]Account connection check[/bold]")
    console.print(f"  API key:    {shown['bitget_api_key']}")
    console.print(f"  Secret:     {shown['bitget_api_secret']}")
    console.print(f"  Passphrase: {shown['bitget_passphrase']}")
    console.print(f"  Scopes:     {shown['scopes']}")
    console.print(f"  Target:     {'DEMO (virtual funds)' if demo else 'LIVE (real money)'}")

    if not secrets.present():
        console.print(
            "\n[red]No credentials found.[/red] Create a .env file in the project root:\n"
            "\n  BITGET_API_KEY=...\n"
            "  BITGET_API_SECRET=...\n"
            "  BITGET_PASSPHRASE=...\n"
            "  BITGET_KEY_SCOPES=read,trade\n"
            "\nCreate the key at Bitget -> API Key Management. For demo mode, switch the\n"
            "exchange to Demo first and create a Demo API key there.\n"
            "Grant READ + TRADE only. The bot refuses a withdrawal-enabled key."
        )
        raise typer.Exit(code=1)

    try:
        secrets.assert_safe()
    except CredentialError as exc:
        console.print(f"\n[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    from bot.execution.client import BitgetAuthError, BitgetTradeClient

    try:
        with BitgetTradeClient(
            api_key=secrets.bitget_api_key,
            api_secret=secrets.bitget_api_secret,
            passphrase=secrets.bitget_passphrase,
            demo=demo,
        ) as client:
            summary = client.verify_connection()
    except BitgetAuthError as exc:
        console.print(f"\n[red]Authentication failed.[/red] {exc}")
        console.print(
            "\nCommon causes: wrong key/secret/passphrase, the key belongs to the other\n"
            "environment (live key used with --demo or vice versa), or the key was revoked."
        )
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        console.print(f"\n[red]Connection failed.[/red] {exc}")
        raise typer.Exit(code=1) from exc

    console.print("\n[green]✓ Credentials accepted[/green] — signature verified by the exchange.")
    offset = summary.get("clock_offset_ms", 0)
    if abs(offset) > 5000:
        console.print(
            f"[yellow]Clock is {offset:+d}ms off server time[/yellow] (Bitget allows 30s)."
        )
    else:
        console.print(f"  Clock offset: {offset:+d}ms (fine)")

    holdings = summary.get("assets_with_balance", [])
    if holdings:
        view = Table(title="Balances with funds", header_style="bold")
        view.add_column("coin")
        view.add_column("available", justify="right")
        view.add_column("frozen", justify="right")
        for asset in holdings[:15]:
            view.add_row(
                str(asset["coin"]),
                f"{asset['available']:,.8f}".rstrip("0").rstrip("."),
                f"{asset['frozen']:,.8f}".rstrip("0").rstrip("."),
            )
        console.print(view)
    else:
        console.print(
            "  No funded balances found. That is normal on a fresh demo account:\n"
            "  fund it from the Bitget demo faucet before expecting trades."
        )

    console.print(
        "\n[dim]Read-only check complete. Nothing was placed, amended or cancelled.[/dim]"
    )


def _instruments_from_disk(root: Path) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for market_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for symbol_dir in sorted(p for p in market_dir.iterdir() if p.is_dir()):
            if any(symbol_dir.glob("*.parquet")):
                found.append((market_dir.name, symbol_dir.name))
    return found


def _intervals_on_disk(root: Path, market: str, symbol: str) -> list[str]:
    return sorted(p.stem for p in (root / market / symbol).glob("*.parquet"))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
