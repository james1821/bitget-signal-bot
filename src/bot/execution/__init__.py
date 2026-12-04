"""Order execution against Bitget, with hard safety limits.

This package is the ONLY part of the project that authenticates. The research
half (data, backtesting, validation, gate) never sends credentials anywhere.

Default mode is ``off``: importing or running this does nothing until trading is
explicitly enabled.
"""

from bot.execution.brokers import (
    ExchangeBroker,
    KillSwitch,
    OrderRequest,
    OrderResult,
    PaperBroker,
    RiskGuard,
)
from bot.execution.executor import ExecutionDecision, Executor, build_executor
from bot.execution.safety import (
    CredentialError,
    ExecutionLimits,
    LimitBreached,
    TradingMode,
    TradingSecrets,
    resolve_mode,
)

__all__ = [
    "CredentialError",
    "ExchangeBroker",
    "ExecutionDecision",
    "ExecutionLimits",
    "Executor",
    "KillSwitch",
    "LimitBreached",
    "OrderRequest",
    "OrderResult",
    "PaperBroker",
    "RiskGuard",
    "TradingMode",
    "TradingSecrets",
    "build_executor",
    "resolve_mode",
]
