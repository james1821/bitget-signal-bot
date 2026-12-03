"""Typer CLI. Notify-only: no command here can place, amend or cancel an order."""

from __future__ import annotations

import logging
import sys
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
from bot.config import load_config
from bot.data import storage
from bot.data.client import BitgetClient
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
from bot.strategies import all_candidates
from bot.validation.pipeline import validate as run_validation
from bot.validation.report import write_report
from bot.validation.walkforward import WalkForwardConfig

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
                        max_pages=cfg.data.max_pages,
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
        min_train_trades=cfg.validation.min_os_trades,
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
