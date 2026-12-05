"""Interactive backtest analytics. Pure computation, no network, no credentials."""

from bot.analytics.report import BacktestReport, LeverageRow, run_report

__all__ = ["BacktestReport", "LeverageRow", "run_report"]
