"""Typed configuration loaded from YAML, with secrets kept in the environment.

All tunable thresholds live in config/config.yaml so that the statistical gate
is auditable and reproducible. Secrets never appear in YAML.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from bot.data.symbols import AssetClass, Market


class DataConfig(BaseModel):
    root: Path = Path("data/ohlcv")
    timeframes: list[str] = Field(default_factory=lambda: ["1D", "4H", "1H"])
    markets: list[Market] = Field(default_factory=lambda: [Market.SPOT, Market.USDT_FUTURES])
    asset_classes: list[AssetClass] = Field(
        default_factory=lambda: [AssetClass.CRYPTO, AssetClass.TOKENISED_STOCK]
    )
    quotes: list[str] = Field(default_factory=lambda: ["USDT"])
    backfill_days: int | None = None
    max_per_second: float = 8.0
    max_pages: int = 400
    outlier_sigma: float = 12.0


class CostsConfig(BaseModel):
    """Conservative defaults. Costs are always on; there is no "frictionless" mode."""

    taker_fee_bps: float = 6.0
    maker_fee_bps: float = 2.0
    # Conservative: fills are assumed to cross the spread rather than earn a rebate.
    use_maker_fee: bool = False
    slippage_bps: float = 5.0
    funding_enabled: bool = True
    funding_lookback_days: int = 90


class ValidationConfig(BaseModel):
    train_bars: int = 1000
    test_bars: int = 250
    step_bars: int = 250
    min_os_trades: int = 100
    # Selection needs only enough train trades to compare configurations. This is
    # deliberately distinct from min_os_trades: requiring 100 train trades inside
    # a 1000-bar window starves slower strategies and yields zero OOS trades.
    min_train_trades: int = 10
    monte_carlo_runs: int = 1000
    random_seed: int = 42


class GateConfig(BaseModel):
    min_os_trades: int = 100
    min_wilson_lower: float = 0.70
    # Win-rate test mode. "breakeven" (default) compares the Wilson lower bound
    # against the breakeven win rate implied by the strategy's own realised
    # avg win/loss -- the statistically meaningful test, and the only one a
    # 2R trend system (breakeven ~33% wins) can ever pass. "absolute" restores
    # the historic flat min_wilson_lower test. See bot/gate/gate.py.
    win_rate_mode: str = "breakeven"
    win_rate_margin: float = 0.05
    min_wilson_absolute_floor: float = 0.25
    min_profit_factor: float = 1.30
    min_expectancy_r: float = 0.0
    max_drawdown_pct: float = 25.0
    min_regimes_positive: int = 2
    min_history_days: int = 730
    require_parameter_robustness: bool = True
    # Reject configurations whose reward/risk is degenerate: a huge stop-loss
    # with a tiny take-profit inflates win rate without improving expectancy.
    min_reward_risk: float = 0.5
    # Fraction of equity risked per 1R, used to express Monte Carlo drawdowns in
    # realistic portfolio terms instead of assuming full-notional betting.
    risk_per_trade: float = 0.01
    # Multiple-testing control: probability the result beats selection noise.
    min_deflated_sharpe: float = 0.95
    # Bars after which an untriggered setup is considered timed out. Also used by
    # paper-trade tracking to decide when an alert has expired.
    max_holding_bars: int = 48


class ExecutionConfig(BaseModel):
    """Order execution. Defaults to OFF: research-only until explicitly enabled.

    ``mode`` alone cannot enable live trading; the ``bot trade --live`` flag is
    also required, so one misconfigured YAML file cannot spend real money.
    """

    mode: str = "off"  # off | paper | demo | live
    max_notional_usdt: float = 100.0
    max_open_positions: int = 1
    max_daily_loss_usdt: float = 25.0
    max_daily_orders: int = 20
    max_slippage_bps: float = 50.0
    max_signal_age_minutes: int = 2880


class NotificationConfig(BaseModel):
    cooldown_minutes: int = 240
    dry_run: bool = True


class AppConfig(BaseModel):
    data: DataConfig = Field(default_factory=DataConfig)
    costs: CostsConfig = Field(default_factory=CostsConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    notification: NotificationConfig = Field(default_factory=NotificationConfig)


class Secrets(BaseSettings):
    """Environment-only settings. Never logged, never written to YAML."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    bitget_base_url: str = "https://api.bitget.com"

    def masked(self) -> dict[str, str]:
        def hide(value: str) -> str:
            return "<unset>" if not value else "*" * 8

        return {
            "telegram_bot_token": hide(self.telegram_bot_token),
            "bitget_base_url": self.bitget_base_url,
        }


def load_config(path: Path | str = "config/config.yaml") -> AppConfig:
    path = Path(path)
    if not path.exists():
        return AppConfig()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)
