"""Execution safety: signature correctness, limits, kill switch, mode gating.

These tests are the reason the execution layer is allowed to exist. Every guard
that would stand between a bug and real money gets a test that fails if removed:
the two-key LIVE rule, the withdrawal-scope refusal, the notional cap, the daily
loss halt, and the kill switch.

Nothing here contacts the network. The signed client is exercised through
httpx.MockTransport, and the signature is verified against an independently
computed HMAC.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from bot.execution.brokers import (
    KillSwitch,
    OrderRequest,
    PaperBroker,
    RiskGuard,
)
from bot.execution.client import BitgetAuthError, BitgetTradeClient, sign
from bot.execution.executor import build_executor
from bot.execution.safety import (
    CredentialError,
    ExecutionLimits,
    LimitBreached,
    TradingMode,
    TradingSecrets,
    resolve_mode,
    stale_signal_guard,
)


def _secrets(**overrides) -> TradingSecrets:
    base = dict(
        bitget_api_key="key-1234567890",
        bitget_api_secret="secret-1234567890",
        bitget_passphrase="UNIQUE-PASSPHRASE-abc",
        bitget_key_scopes="read,trade",
    )
    base.update(overrides)
    return TradingSecrets(**base)


# --------------------------------------------------------------- signature


def test_signature_matches_an_independent_hmac() -> None:
    """Recompute the documented scheme by hand and compare."""
    ts, method, path, query, body = "1700000000000", "POST", "/api/v2/x", "", '{"a":1}'
    secret = "topsecret"

    prehash = f"{ts}{method}{path}{body}"
    expected = base64.b64encode(
        hmac.new(secret.encode(), prehash.encode(), hashlib.sha256).digest()
    ).decode()

    actual = sign(
        timestamp=ts,
        method=method,
        request_path=path,
        query_string=query,
        body=body,
        secret=secret,
    )
    assert actual == expected


def test_signature_body_omitted_for_get() -> None:
    ts, path, secret = "1700000000000", "/api/v2/x", "s"
    prehash = f"{ts}GET{path}"
    expected = base64.b64encode(
        hmac.new(secret.encode(), prehash.encode(), hashlib.sha256).digest()
    ).decode()
    assert (
        sign(timestamp=ts, method="GET", request_path=path, query_string="", body="", secret=secret)
        == expected
    )


def test_signature_includes_query_string() -> None:
    ts, path, query, secret = "1700000000000", "/api/v2/x", "a=1&b=2", "s"
    expected = base64.b64encode(
        hmac.new(secret.encode(), f"{ts}GET{path}?{query}".encode(), hashlib.sha256).digest()
    ).decode()
    assert (
        sign(
            timestamp=ts,
            method="GET",
            request_path=path,
            query_string=query,
            body="",
            secret=secret,
        )
        == expected
    )
    # Different query must produce a different signature.
    assert (
        sign(
            timestamp=ts,
            method="GET",
            request_path=path,
            query_string="a=2&b=1",
            body="",
            secret=secret,
        )
        != expected
    )


def test_method_case_does_not_change_signature() -> None:
    kwargs = dict(timestamp="1", request_path="/p", query_string="", body="", secret="s")
    assert sign(method="post", **kwargs) == sign(method="POST", **kwargs)


# ------------------------------------------------------------------ client


def _client(handler, demo: bool = True) -> BitgetTradeClient:
    return BitgetTradeClient(
        api_key="k",
        api_secret="s",
        passphrase="p",
        demo=demo,
        transport=httpx.MockTransport(handler),
    )


def test_demo_mode_sends_the_paptrading_header() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.headers))
        return httpx.Response(200, json={"code": "00000", "data": {"orderId": "1"}})

    with _client(handler, demo=True) as client:
        client.place_spot_order(symbol="BTCUSDT", side="buy", size="0.001")
    assert captured.get("paptrading") == "1"


def test_live_mode_omits_the_paptrading_header() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.headers))
        return httpx.Response(200, json={"code": "00000", "data": {}})

    with _client(handler, demo=False) as client:
        client.place_spot_order(symbol="BTCUSDT", side="buy", size="0.001")
    assert "paptrading" not in captured


def test_auth_headers_are_present_and_correct() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(dict(request.headers))
        return httpx.Response(200, json={"code": "00000", "data": {}})

    with _client(handler) as client:
        client.place_spot_order(symbol="BTCUSDT", side="buy", size="1")
    assert captured["access-key"] == "k"
    assert captured["access-passphrase"] == "p"
    assert captured["access-timestamp"].isdigit()
    assert captured["content-type"] == "application/json"


def test_401_is_not_retried_and_raises_auth_error() -> None:
    order_calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        # The client syncs the clock once on first use; that is a separate call and
        # must not be confused with an order retry.
        if request.url.path == "/api/v3/market/time":
            return httpx.Response(200, json={"code": "00000", "data": {"serverTime": "1"}})
        order_calls["n"] += 1
        return httpx.Response(401, text="invalid key")

    with _client(handler) as client, pytest.raises(BitgetAuthError):
        client.place_spot_order(symbol="BTCUSDT", side="buy", size="1")
    assert order_calls["n"] == 1, "an auth failure must not be retried"


def test_business_error_code_raises() -> None:
    from bot.execution.client import BitgetOrderError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "43012", "msg": "insufficient balance"})

    with _client(handler) as client, pytest.raises(BitgetOrderError) as exc:
        client.place_spot_order(symbol="BTCUSDT", side="buy", size="1")
    assert exc.value.code == "43012"


def test_client_requires_all_three_credentials() -> None:
    with pytest.raises(BitgetAuthError):
        BitgetTradeClient(api_key="k", api_secret="", passphrase="p")


def test_limit_order_requires_a_price() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"code": "00000", "data": {}})

    with _client(handler) as client, pytest.raises(ValueError, match="price"):
        client.place_spot_order(symbol="BTCUSDT", side="buy", size="1", order_type="limit")


# ------------------------------------------------------------ mode gating


def test_default_mode_is_off() -> None:
    assert resolve_mode(None, allow_live=False) is TradingMode.OFF


def test_live_requires_the_explicit_flag() -> None:
    """The two-key rule: config alone can never spend real money."""
    with pytest.raises(CredentialError, match="--live"):
        resolve_mode("live", allow_live=False)
    assert resolve_mode("live", allow_live=True) is TradingMode.LIVE


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(CredentialError):
        resolve_mode("yolo", allow_live=False)


def test_off_and_paper_do_not_send_orders() -> None:
    assert TradingMode.OFF.sends_orders is False
    assert TradingMode.PAPER.sends_orders is False
    assert TradingMode.DEMO.sends_orders is True
    assert TradingMode.LIVE.is_real_money is True


# ------------------------------------------------------------ credentials


def test_withdrawal_scope_is_refused() -> None:
    """A key that can withdraw must never be used by this bot."""
    secrets = _secrets(bitget_key_scopes="read,trade,withdraw")
    with pytest.raises(CredentialError, match="WITHDRAW"):
        secrets.assert_safe()


def test_read_trade_scope_is_accepted() -> None:
    _secrets(bitget_key_scopes="read,trade").assert_safe()


def test_masking_never_reveals_the_secret() -> None:
    secrets = _secrets()
    masked = secrets.masked()
    # The SECRET VALUE must never appear. The key name legitimately contains the
    # word "secret", so asserting on the name would be a false positive.
    assert secrets.bitget_api_secret not in str(masked)
    assert secrets.bitget_passphrase not in str(masked)
    assert masked["bitget_api_secret"] == "<set>"
    assert masked["bitget_passphrase"] == "<set>"
    # The API key is partially shown so an operator can identify which key it is.
    assert masked["bitget_api_key"] != secrets.bitget_api_key


# ----------------------------------------------------------- paper broker


def test_paper_broker_fills_without_network() -> None:
    broker = PaperBroker(starting_cash=1000)
    result = broker.place(OrderRequest(symbol="BTCUSDT", side="buy", size=0.01, price=50000))
    assert result.ok and result.simulated
    assert broker.cash == pytest.approx(500.0)


def test_paper_broker_refuses_overspend() -> None:
    broker = PaperBroker(starting_cash=100)
    result = broker.place(OrderRequest(symbol="BTCUSDT", side="buy", size=1, price=50000))
    assert not result.ok and "insufficient" in result.error


def test_order_request_validation() -> None:
    with pytest.raises(ValueError):
        OrderRequest(symbol="X", side="hold", size=1).validate()
    with pytest.raises(ValueError):
        OrderRequest(symbol="X", side="buy", size=0).validate()
    with pytest.raises(ValueError, match="clientOid"):
        OrderRequest(symbol="X", side="buy", size=1, client_oid="x" * 41).validate()


# ------------------------------------------------------------- risk guard


def test_notional_cap_blocks_a_large_order() -> None:
    limits = ExecutionLimits(max_notional_usdt=50)
    guard = RiskGuard(limits=limits)
    with pytest.raises(LimitBreached, match="notional"):
        guard.check(OrderRequest(symbol="X", side="buy", size=1, notional_usdt=500))


def test_daily_order_cap_blocks_further_orders() -> None:
    guard = RiskGuard(limits=ExecutionLimits(max_daily_orders=2))
    request = OrderRequest(symbol="X", side="buy", size=1, notional_usdt=1)
    guard.check(request)
    guard.record_order()
    guard.record_order()
    with pytest.raises(LimitBreached, match="daily order cap"):
        guard.check(request)


def test_daily_loss_limit_halts_trading() -> None:
    guard = RiskGuard(limits=ExecutionLimits(max_daily_loss_usdt=25))
    guard.record_realised(-30)
    assert guard.is_halted()
    with pytest.raises(LimitBreached, match="daily loss"):
        guard.check(OrderRequest(symbol="X", side="buy", size=1, notional_usdt=1))


def test_position_cap_blocks_new_entries() -> None:
    guard = RiskGuard(limits=ExecutionLimits(max_open_positions=1))
    guard.open_positions = 1
    with pytest.raises(LimitBreached, match="open position"):
        guard.check(OrderRequest(symbol="X", side="buy", size=1, notional_usdt=1))


def test_limits_reject_nonsense_values() -> None:
    with pytest.raises(ValueError):
        ExecutionLimits(max_notional_usdt=0)
    with pytest.raises(ValueError):
        ExecutionLimits(max_daily_loss_usdt=-1)


# ------------------------------------------------------------ kill switch


def test_kill_switch_engages_and_blocks(tmp_path) -> None:
    switch = KillSwitch(tmp_path / "KILL")
    assert not switch.engaged()
    switch.engage("manual stop")
    assert switch.engaged()
    assert "manual stop" in switch.reason()
    with pytest.raises(LimitBreached, match="kill switch"):
        switch.assert_clear()


def test_kill_switch_release(tmp_path) -> None:
    switch = KillSwitch(tmp_path / "KILL")
    switch.engage("x")
    switch.release()
    assert not switch.engaged()
    switch.assert_clear()


# ---------------------------------------------------------- stale signals


def test_stale_signal_is_refused() -> None:
    old = int((datetime.now(UTC) - timedelta(days=10)).timestamp() * 1000)
    with pytest.raises(LimitBreached, match="old"):
        stale_signal_guard(old, ExecutionLimits(max_signal_age_minutes=60))


def test_fresh_signal_passes() -> None:
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    stale_signal_guard(now_ms, ExecutionLimits(max_signal_age_minutes=60))


# --------------------------------------------------------------- executor


def _executor(tmp_path, **kwargs):
    return build_executor(
        mode=kwargs.pop("mode", TradingMode.PAPER),
        limits=kwargs.pop("limits", ExecutionLimits(max_notional_usdt=100)),
        kill_switch_path=tmp_path / "KILL",
        **kwargs,
    )


def _ts() -> int:
    return int(datetime.now(UTC).timestamp() * 1000)


def test_off_mode_executes_nothing(tmp_path) -> None:
    executor = _executor(tmp_path, mode=TradingMode.OFF)
    decision = executor.execute(
        symbol="BTCUSDT",
        side=1,
        reference_price=50000,
        stop_price=49000,
        candle_ts=_ts(),
        equity_usdt=1000,
    )
    assert not decision.executed
    assert "off" in decision.reason


def test_paper_mode_executes_and_logs(tmp_path) -> None:
    executor = _executor(tmp_path)
    decision = executor.execute(
        symbol="BTCUSDT",
        side=1,
        reference_price=100,
        stop_price=98,
        candle_ts=_ts(),
        equity_usdt=1000,
        risk_pct=0.01,
        client_oid="t1",
    )
    assert decision.executed, decision.reason
    assert decision.result is not None and decision.result.simulated
    # 1% of 1000 = 10 USDT risk, 2 USDT stop distance -> 5 units, capped by notional.
    assert decision.size > 0


def test_executor_refuses_when_kill_switch_engaged(tmp_path) -> None:
    executor = _executor(tmp_path)
    executor.kill_switch.engage("operator stop")
    decision = executor.execute(
        symbol="BTCUSDT",
        side=1,
        reference_price=100,
        stop_price=98,
        candle_ts=_ts(),
        equity_usdt=1000,
    )
    assert not decision.executed
    assert "kill switch" in decision.reason


def test_executor_refuses_when_daily_loss_hit(tmp_path) -> None:
    executor = _executor(tmp_path, limits=ExecutionLimits(max_daily_loss_usdt=10))
    executor.guard.record_realised(-11)
    decision = executor.execute(
        symbol="BTCUSDT",
        side=1,
        reference_price=100,
        stop_price=98,
        candle_ts=_ts(),
        equity_usdt=1000,
    )
    assert not decision.executed
    assert "daily loss" in decision.reason


def test_executor_caps_size_by_notional(tmp_path) -> None:
    """A very tight stop must not imply an enormous notional."""
    executor = _executor(tmp_path, limits=ExecutionLimits(max_notional_usdt=50))
    size = executor.size_for(
        reference_price=100, stop_price=99.99, equity_usdt=100_000, risk_pct=0.01
    )
    assert size * 100 <= 50 + 1e-9


def test_executor_refuses_stale_signal(tmp_path) -> None:
    executor = _executor(tmp_path)
    old = int((datetime.now(UTC) - timedelta(days=30)).timestamp() * 1000)
    decision = executor.execute(
        symbol="BTCUSDT",
        side=1,
        reference_price=100,
        stop_price=98,
        candle_ts=old,
        equity_usdt=1000,
    )
    assert not decision.executed
    assert "old" in decision.reason


def test_demo_mode_without_credentials_fails_closed(tmp_path) -> None:
    """Fails at construction: no executor is ever created without credentials."""
    with pytest.raises(CredentialError, match="requires"):
        _executor(tmp_path, mode=TradingMode.DEMO, secrets=None)


def test_demo_mode_refuses_withdrawal_scoped_key(tmp_path) -> None:
    secrets = _secrets(bitget_key_scopes="read,trade,withdraw")
    with pytest.raises(CredentialError, match="WITHDRAW"):
        _executor(tmp_path, mode=TradingMode.DEMO, secrets=secrets)


def test_zero_size_is_refused(tmp_path) -> None:
    executor = _executor(tmp_path)
    decision = executor.execute(
        symbol="BTCUSDT",
        side=1,
        reference_price=100,
        stop_price=100,
        candle_ts=_ts(),
        equity_usdt=1000,
    )
    assert not decision.executed
    assert "size is zero" in decision.reason


def test_short_side_maps_to_sell(tmp_path) -> None:
    executor = _executor(tmp_path)
    decision = executor.execute(
        symbol="BTCUSDT",
        side=-1,
        reference_price=100,
        stop_price=102,
        candle_ts=_ts(),
        equity_usdt=1000,
        client_oid="s1",
    )
    assert decision.executed
    assert executor.broker.fills[0].side == "sell"
