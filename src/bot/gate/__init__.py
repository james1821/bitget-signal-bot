"""Statistical signal gate and validated-strategy registry."""

from bot.gate.gate import Criterion, GateDecision, GateThresholds, Verdict, evaluate_gate
from bot.gate.models import Base, Signal, ValidatedStrategy
from bot.gate.registry import (
    Registry,
    RegistryConfig,
    SignalSnapshot,
    StrategySnapshot,
    fingerprint,
)

__all__ = [
    "Base",
    "Criterion",
    "GateDecision",
    "GateThresholds",
    "Registry",
    "RegistryConfig",
    "Signal",
    "SignalSnapshot",
    "StrategySnapshot",
    "ValidatedStrategy",
    "Verdict",
    "evaluate_gate",
    "fingerprint",
]
