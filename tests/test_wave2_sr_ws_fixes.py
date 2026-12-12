# -*- coding: utf-8 -*-
"""Wave 2 SR / WS / CLI / Telegram 修复回归测试：
- AUD-SR-P0-04: PublicMarketWsPool 与 AccountBackendRouter 按 (exchange, sandbox) 隔离实盘/沙盒公开行情
- AUD-SR-P0-06: live.py 运行时 hedge_mode=False 同标的多策略并发校验（实盘阻断、沙盒/影子告警）
- AUD-SR-P1-02: WS 接收协程 asyncio.wait_for 超时保护 + PrivateAccountWsBridge.healthy() 心跳/事件新鲜度校验
- AUD-SR-P1-03: PublicMarketWsPool / PrivateAccountWsBridge 重连计数暴露 + supervisor ws_reconnects_delta 真实上报
- AUD-SR-P1-04: CLI multi-watch --policy 透传到 run_multi_account_daemon / runner policy
- AUD-SR-P1-05: supervisor 保证金自审计采样使用 _ctx_is_dry_run(ctx) 覆盖 live-shadow 账号
- AUD-SR-P1-06: Telegram sync_menu() 启动异常隔离 + tg_task 外层退避重启守护
"""

from __future__ import annotations

import asyncio
import logging
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest
import yaml

from exbot import (
    AccountBackendRouter,
    AccountContext,
    AccountRiskPolicy,
    DryRunBackend,
    ExecutionMode,
    ExecutionRunner,
    IntentRecord,
    IntentStatus,
    IntentStore,
    MultiAccountSupervisor,
    PrivateAccountWsBridge,
    PublicMarketWsPool,
    RunnerConfig,
    TakeProfitTarget,
    TradeDirection,
    TradeIntent,
    run_multi_account_daemon,
)
from exbot.audit_monitor import SelfAuditConfig, SelfAuditJournal, SelfAuditMonitor
from exbot.cli import EXIT_OK, main as cli_main
from exbot.live import (
    HedgeModeConfigError,
    _policy_from_profile,
    _supervise_telegram_polling,
    validate_account_hedge_mode_bindings,
)
from exbot.supervisor import StrategyBinding
from exbot.telegram import TelegramBotController, TelegramConfig
from exbot.telemetry_store import TelemetryStore
from exexec.accounts import AccountProfile, AccountRegistry, SecretProvider
from exexec.models import MarginMode, OrderResult, OrderStatus, Side, Ticker


# --------------------------------------------------------------------------- #
# AUD-SR-P0-04: (exchange, sandbox) isolation in PublicMarketWsPool & Router
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p0_04_public_ws_pool_isolates_live_and_sandbox() -> None:
    class _EnvTickerBackend:
        def __init__(self, price: Decimal) -> None:
            self.price = price

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            await asyncio.sleep(0.005)
            return Ticker(
                symbol=symbol,
                last=self.price,
                bid=self.price - Decimal("1"),
                ask=self.price + Decimal("1"),
            )

    live_backend = _EnvTickerBackend(Decimal("90000"))
    sbx_backend = _EnvTickerBackend(Decimal("12345"))

    pool = PublicMarketWsPool(stale_ms=5_000, reconnect_base_sec=0.01, reconnect_max_sec=0.05)
    pool.register_backend("binance", live_backend, sandbox=False)
    pool.register_backend("binance", sbx_backend, sandbox=True)
    pool.subscribe("binance", "BTC/USDT:USDT", sandbox=False)
    pool.subscribe("binance", "BTC/USDT:USDT", sandbox=True)

    assert await pool.start() is True
    await asyncio.sleep(0.05)

    assert pool.latest_price("binance", "BTC/USDT:USDT", sandbox=False) == Decimal("90000")
    assert pool.latest_price("binance", "BTC/USDT:USDT", sandbox=True) == Decimal("12345")
    assert pool.symbol_healthy("binance", "BTC/USDT:USDT", sandbox=False) is True
    assert pool.symbol_healthy("binance", "BTC/USDT:USDT", sandbox=True) is True

    st = pool.status()
    assert "binance:live:BTC/USDT:USDT" in st["subscriptions"]
    assert "binance:sandbox:BTC/USDT:USDT" in st["subscriptions"]

    await pool.stop()


@pytest.mark.asyncio
async def test_aud_sr_p0_04_router_public_market_client_isolates_live_and_sandbox(
    tmp_path: Path,
) -> None:
    acc_yaml = tmp_path / "accounts.yaml"
    acc_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "bn_live": {
                        "exchange": "binance",
                        "environment": "live",
                        "api_key_env": "LIVE_K",
                        "secret_env": "LIVE_S",
                    },
                    "bn_sbx": {
                        "exchange": "binance",
                        "environment": "sandbox",
                        "api_key_env": "SBX_K",
                        "secret_env": "SBX_S",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    registry = AccountRegistry.from_yaml(acc_yaml)
    sp = SecretProvider(
        environ={
            "LIVE_K": "lk",
            "LIVE_S": "ls",
            "SBX_K": "sk",
            "SBX_S": "ss",
        }
    )

    class _DummyAdapter:
        def __init__(self, profile: Any, secrets: Any, sandbox: bool) -> None:
            self.account_id = profile.account_id
            self.sandbox = sandbox

        async def close(self) -> None:
            pass

    router = AccountBackendRouter(
        registry,
        secret_provider=sp,
        adapter_factory=lambda prof, sec, sbx: _DummyAdapter(prof, sec, sbx),
    )
    b_live = router.get_backend("bn_live", expect_sandbox=False)
    b_sbx = router.get_backend("bn_sbx", expect_sandbox=True)

    assert b_live is not b_sbx
    assert router.get_public_market_client("binance", sandbox=False) is b_live
    assert router.get_public_market_client("binance", sandbox=True) is b_sbx
    await router.close_all()


# --------------------------------------------------------------------------- #
# AUD-SR-P0-06: Runtime hedge_mode guard for multi-strategy same-symbol accounts
# --------------------------------------------------------------------------- #


def _make_binding(account_id: str, strategy_id: str, symbol: str, enabled: bool = True) -> StrategyBinding:
    return StrategyBinding(
        strategy_id=strategy_id,
        account_id=account_id,
        environment="live",
        strategy_name="Regime_Breakout_OI_Trend",
        symbol=symbol,
        enabled=enabled,
    )


def test_aud_sr_p0_06_validate_hedge_mode_blocks_live_and_warns_sandbox_or_shadow(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bindings = [
        _make_binding("acc_live", "S1", "BTC/USDT:USDT", enabled=True),
        _make_binding("acc_live", "S2", "BTC/USDT:USDT", enabled=True),
    ]
    live_prof = AccountProfile(
        account_id="acc_live",
        exchange="binance",
        environment="live",
        hedge_mode=False,
    )

    # Live non-shadow with hedge_mode=False & default allow_oneway_multi_strategy=False -> blocked
    with pytest.raises(HedgeModeConfigError, match="allow_oneway_multi_strategy"):
        validate_account_hedge_mode_bindings(live_prof, bindings, shadow_mode=False)

    # Live shadow -> warn only, not blocked
    with caplog.at_level(logging.WARNING):
        warns = validate_account_hedge_mode_bindings(live_prof, bindings, shadow_mode=True)
    assert len(warns) == 1
    assert "hedge_mode=False" in warns[0]

    # Live non-shadow with hedge_mode=True -> clean pass
    hedge_prof = AccountProfile(
        account_id="acc_live",
        exchange="binance",
        environment="live",
        hedge_mode=True,
    )
    assert validate_account_hedge_mode_bindings(hedge_prof, bindings, shadow_mode=False) == []

    # Disabled second strategy -> clean pass
    one_enabled = [
        _make_binding("acc_live", "S1", "BTC/USDT:USDT", enabled=True),
        _make_binding("acc_live", "S2", "BTC/USDT:USDT", enabled=False),
    ]
    assert validate_account_hedge_mode_bindings(live_prof, one_enabled, shadow_mode=False) == []


@pytest.mark.asyncio
async def test_aud_sr_p0_06_daemon_blocks_live_account_with_hedge_mode_false(
    tmp_path: Path,
) -> None:
    acc_yaml = tmp_path / "accounts.yaml"
    acc_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "acc_live": {
                        "exchange": "binance",
                        "environment": "live",
                        "hedge_mode": False,
                        "policy": {"allow_live": True},
                        "runner": {"shadow_mode": False, "confirm_live": True},
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    strat_yaml = tmp_path / "strategies.yaml"
    strat_yaml.write_text(
        yaml.safe_dump(
            {
                "strategies": [
                    {
                        "strategy_id": "S1",
                        "account_id": "acc_live",
                        "strategy_name": "Regime_Breakout_OI_Trend",
                        "symbol": "BTC/USDT:USDT",
                        "enabled": True,
                    },
                    {
                        "strategy_id": "S2",
                        "account_id": "acc_live",
                        "strategy_name": "Bear_BounceShort_30m",
                        "symbol": "BTC/USDT:USDT",
                        "enabled": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    # Single account (all accounts fail) -> RuntimeError mentioning HedgeModeConfigError
    with pytest.raises(RuntimeError, match="HedgeModeConfigError"):
        await run_multi_account_daemon(
            accounts_source=acc_yaml,
            strategies_source=strat_yaml,
            state_db=tmp_path / "state.sqlite",
            live=True,
            confirm_live=True,
            max_iterations=1,
            install_signals=False,
            audit_state_dir=tmp_path / "audit",
        )


def test_aud_sr_p0_06_allow_oneway_multi_strategy_exemptions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """显式开关 allow_oneway_multi_strategy=True（三入口）放行实盘单向多策略并记录 WARNING。"""
    bindings = [
        _make_binding("bn_sub_trackc", "RBOT", "SOXL/USDT:USDT", enabled=True),
        _make_binding("bn_sub_trackc", "BMOM_B2", "SOXL/USDT:USDT", enabled=True),
        _make_binding("bn_sub_trackc", "BBSS_C1", "SOXL/USDT:USDT", enabled=True),
    ]

    # 1. AccountProfile.allow_oneway_multi_strategy=True (via AccountRegistry.from_dict YAML path)
    reg = AccountRegistry.from_dict(
        {
            "accounts": {
                "bn_sub_trackc": {
                    "exchange": "binance",
                    "environment": "live",
                    "hedge_mode": False,
                    "allow_oneway_multi_strategy": True,
                }
            }
        }
    )
    prof_top = reg.get("bn_sub_trackc")
    assert prof_top.allow_oneway_multi_strategy is True
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        w1 = validate_account_hedge_mode_bindings(prof_top, bindings, shadow_mode=False)
    assert len(w1) == 1
    assert "allow_oneway_multi_strategy=True" in w1[0]
    assert "bn_sub_trackc" in w1[0] and "RBOT" in w1[0]
    assert any("allow_oneway_multi_strategy=True" in r.message for r in caplog.records)

    # 2. profile.runner["allow_oneway_multi_strategy"]=True
    prof_runner = AccountProfile(
        account_id="bn_sub_trackc",
        exchange="binance",
        environment="live",
        hedge_mode=False,
        runner={"allow_oneway_multi_strategy": True},
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        w2 = validate_account_hedge_mode_bindings(prof_runner, bindings, shadow_mode=False)
    assert len(w2) == 1
    assert "allow_oneway_multi_strategy=True" in w2[0]
    assert any("allow_oneway_multi_strategy=True" in r.message for r in caplog.records)

    # 3. Explicit keyword argument allow_oneway_multi_strategy=True
    prof_default = AccountProfile(
        account_id="bn_sub_trackc",
        exchange="binance",
        environment="live",
        hedge_mode=False,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        w3 = validate_account_hedge_mode_bindings(
            prof_default,
            bindings,
            shadow_mode=False,
            allow_oneway_multi_strategy=True,
        )
    assert len(w3) == 1
    assert "allow_oneway_multi_strategy=True" in w3[0]
    assert any("allow_oneway_multi_strategy=True" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_aud_sr_p0_06_multi_account_isolates_hedge_mode_failure_from_healthy_account(
    tmp_path: Path,
) -> None:
    """多账号中 A 账号触发 HedgeModeConfigError 被隔离为 unhealthy，B 健康账号正常启动运行。"""
    acc_yaml = tmp_path / "accounts.yaml"
    acc_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "acc_bad_oneway": {
                        "exchange": "binance",
                        "environment": "live",
                        "hedge_mode": False,
                        "policy": {"allow_live": True},
                        "runner": {"shadow_mode": False, "confirm_live": True},
                    },
                    "acc_healthy": {
                        "exchange": "binance",
                        "environment": "live",
                        "hedge_mode": False,
                        "policy": {"allow_live": True},
                        "runner": {"shadow_mode": False, "confirm_live": True},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    strat_yaml = tmp_path / "strategies.yaml"
    strat_yaml.write_text(
        yaml.safe_dump(
            {
                "strategies": [
                    {
                        "strategy_id": "S1",
                        "account_id": "acc_bad_oneway",
                        "strategy_name": "Regime_Breakout_OI_Trend",
                        "symbol": "SOXL/USDT:USDT",
                        "enabled": True,
                    },
                    {
                        "strategy_id": "S2",
                        "account_id": "acc_bad_oneway",
                        "strategy_name": "Bear_BounceShort_30m",
                        "symbol": "SOXL/USDT:USDT",
                        "enabled": True,
                    },
                    {
                        "strategy_id": "MAIN_RBOT",
                        "account_id": "acc_healthy",
                        "environment": "live",
                        "strategy_name": "Regime_Breakout_OI_Trend",
                        "symbol": "SOXL/USDT:USDT",
                        "enabled": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    class _MockRouter:
        def __init__(self) -> None:
            self.backend = DryRunBackend()
            self.backend.set_price("SOXL/USDT:USDT", Decimal("40"))

        def get_backend(self, account_id: str, *, expect_sandbox: Optional[bool] = None) -> Any:
            return self.backend

        async def close_all(self) -> None:
            pass

    notifications: List[Tuple[str, str, Dict[str, Any]]] = []

    class _CapNotifier:
        async def notify(self, ev_type: str, title: str, details: Dict[str, Any]) -> None:
            notifications.append((ev_type, title, dict(details)))

    res = await run_multi_account_daemon(
        accounts_source=acc_yaml,
        strategies_source=strat_yaml,
        state_db=tmp_path / "state.sqlite",
        live=True,
        confirm_live=True,
        poll_interval_sec=0.01,
        max_iterations=1,
        router_override=_MockRouter(),  # type: ignore[arg-type]
        notifier=_CapNotifier(),
        install_signals=False,
        audit_state_dir=tmp_path / "audit",
    )

    assert "acc_healthy" in res
    assert "acc_bad_oneway" not in res
    assert len(res["acc_healthy"]) == 1
    fail_evs = [n for n in notifications if n[0] == "account_startup_failed"]
    assert len(fail_evs) == 1
    assert fail_evs[0][2]["account_id"] == "acc_bad_oneway"
    assert fail_evs[0][2]["status"] == "unhealthy"
    assert fail_evs[0][2]["error_type"] == "HedgeModeConfigError"


@pytest.mark.asyncio
async def test_aud_sr_p0_06_daemon_allows_live_oneway_with_runner_override_and_audits(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """实盘账号开启 runner.allow_oneway_multi_strategy: true 正常启动，并在 store 与 notifier 留痕。"""
    acc_yaml = tmp_path / "accounts.yaml"
    acc_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "bn_sub_trackc": {
                        "exchange": "binance",
                        "environment": "live",
                        "hedge_mode": False,
                        "policy": {"allow_live": True},
                        "runner": {
                            "shadow_mode": False,
                            "confirm_live": True,
                            "allow_oneway_multi_strategy": True,
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    strat_yaml = tmp_path / "strategies.yaml"
    strat_yaml.write_text(
        yaml.safe_dump(
            {
                "strategies": [
                    {
                        "strategy_id": "RBOT",
                        "account_id": "bn_sub_trackc",
                        "environment": "live",
                        "strategy_name": "Regime_Breakout_OI_Trend",
                        "symbol": "SOXL/USDT:USDT",
                        "enabled": True,
                    },
                    {
                        "strategy_id": "BBSS",
                        "account_id": "bn_sub_trackc",
                        "environment": "live",
                        "strategy_name": "Bear_BounceShort_30m",
                        "symbol": "SOXL/USDT:USDT",
                        "enabled": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    class _MockRouter:
        def __init__(self) -> None:
            self.backend = DryRunBackend()
            self.backend.set_price("SOXL/USDT:USDT", Decimal("40"))

        def get_backend(self, account_id: str, *, expect_sandbox: Optional[bool] = None) -> Any:
            return self.backend

        async def close_all(self) -> None:
            pass

    notifications: List[Tuple[str, str, Dict[str, Any]]] = []

    class _CapNotifier:
        async def notify(self, ev_type: str, title: str, details: Dict[str, Any]) -> None:
            notifications.append((ev_type, title, dict(details)))

    db_path = tmp_path / "state.sqlite"
    with caplog.at_level(logging.WARNING):
        res = await run_multi_account_daemon(
            accounts_source=acc_yaml,
            strategies_source=strat_yaml,
            state_db=db_path,
            live=True,
            confirm_live=True,
            poll_interval_sec=0.01,
            max_iterations=1,
            router_override=_MockRouter(),  # type: ignore[arg-type]
            notifier=_CapNotifier(),
            install_signals=False,
            audit_state_dir=tmp_path / "audit",
        )

    assert "bn_sub_trackc" in res
    assert len(res["bn_sub_trackc"]) == 1
    assert any("allow_oneway_multi_strategy=True" in r.message for r in caplog.records)

    store = IntentStore(db_path)
    try:
        events = store.list_events("__account__:bn_sub_trackc")
        assert any(e["event_type"] == "oneway_multi_strategy_override" for e in events)
        ov = [e for e in events if e["event_type"] == "oneway_multi_strategy_override"][0]
        assert ov["payload"]["allow_oneway_multi_strategy"] is True
        assert ov["payload"]["account_id"] == "bn_sub_trackc"
    finally:
        store.close()

    assert any(n[0] == "oneway_multi_strategy_override" for n in notifications)


# --------------------------------------------------------------------------- #
# AUD-SR-P1-02: WS receive timeouts + PrivateAccountWsBridge freshness check
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p1_02_ws_timeout_recovers_half_open_socket() -> None:
    class _HangingOncePublicBackend:
        def __init__(self) -> None:
            self.calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            self.calls += 1
            if self.calls == 1:
                await asyncio.sleep(10.0)  # simulate half-open socket hang
            await asyncio.sleep(0.005)
            return Ticker(symbol=symbol, last=Decimal("42.0"), bid=Decimal("41.9"), ask=Decimal("42.1"))

    backend = _HangingOncePublicBackend()
    pool = PublicMarketWsPool(
        stale_ms=5_000,
        reconnect_base_sec=0.01,
        reconnect_max_sec=0.02,
        receive_timeout_sec=0.05,
    )
    pool.register_backend("binance", backend, sandbox=False)
    pool.subscribe("binance", "BTC/USDT:USDT", sandbox=False)
    assert await pool.start() is True
    await asyncio.sleep(0.15)

    assert pool.get_reconnect_count("binance", sandbox=False, symbol="BTC/USDT:USDT") >= 1
    assert pool.latest_price("binance", "BTC/USDT:USDT", sandbox=False) == Decimal("42.0")
    await pool.stop()


@pytest.mark.asyncio
async def test_aud_sr_p1_02_private_ws_healthy_checks_freshness_and_timeout() -> None:
    now_clock = [10_000]

    disconnect_flag = [False]

    class _HangingPrivateBackend:
        def __init__(self) -> None:
            self.calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            self.calls += 1
            if self.calls == 1:
                return [
                    OrderResult(
                        id="ord-1",
                        client_id="c-1",
                        side=Side.BUY,
                        price=Decimal("100"),
                        amount=Decimal("1"),
                        filled=Decimal("1"),
                        remaining=Decimal("0"),
                        status=OrderStatus.CLOSED,
                        symbol=symbol,
                    )
                ]
            if disconnect_flag[0]:
                raise ConnectionError("network drop")
            await asyncio.sleep(10.0)  # simulate idle period without order events
            return []

    backend = _HangingPrivateBackend()
    bridge = PrivateAccountWsBridge(
        "acc_priv",
        backend,
        ["BTC/USDT:USDT"],
        stale_ms=1_000,
        reconnect_base_sec=0.01,
        reconnect_max_sec=0.02,
        receive_timeout_sec=0.06,
        now_ms_fn=lambda: now_clock[0],
    )
    assert await bridge.start() is True
    # Wait for the first event to actually land instead of sleeping a fixed 20ms:
    # under pytest-xdist / CI contention the loop may not be scheduled in time.
    for _ in range(200):
        if bridge.last_event_ts_ms is not None:
            break
        await asyncio.sleep(0.01)
    assert bridge.last_event_ts_ms is not None

    # Fresh right after first event
    assert bridge.healthy(now_ms=10_500) is True
    assert bridge.last_event_ts_ms == 10_000

    # Stale timestamp -> healthy() must return False so caller falls back to REST
    assert bridge.healthy(now_ms=12_000) is False

    # P1-06: idle TimeoutError on watch_orders must NOT increment reconnect_count or mark error
    for _ in range(300):
        if backend.calls >= 3:
            break
        await asyncio.sleep(0.01)
    assert backend.calls >= 3
    assert bridge.reconnect_count == 0
    assert bridge.get_reconnect_count("BTC/USDT:USDT") == 0
    assert bridge.healthy(now_ms=10_500) is True

    # Real disconnect exception (ConnectionError) -> reconnect_count increments & healthy() is False
    disconnect_flag[0] = True
    for _ in range(300):
        if bridge.reconnect_count >= 1:
            break
        await asyncio.sleep(0.01)
    assert bridge.reconnect_count >= 1
    assert bridge.get_reconnect_count("BTC/USDT:USDT") >= 1
    assert bridge.healthy(now_ms=10_500) is False  # error recorded on real disconnect

    await bridge.stop()


# --------------------------------------------------------------------------- #
# AUD-SR-P1-03: Reconnect counters wired into supervisor ws_reconnects_delta
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p1_03_supervisor_reports_real_ws_reconnects_delta(
    tmp_path: Path,
) -> None:
    class _FlakyPublicBackend:
        def __init__(self) -> None:
            self.calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            self.calls += 1
            if self.calls <= 2:
                raise RuntimeError("pub disconnect")
            await asyncio.sleep(0.05)
            return Ticker(symbol=symbol, last=Decimal("100"), bid=Decimal("99"), ask=Decimal("101"))

    class _FlakyPrivateBackend:
        def __init__(self) -> None:
            self.calls = 0

        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("priv disconnect")
            await asyncio.sleep(0.05)
            return []

    pub_pool = PublicMarketWsPool(stale_ms=5_000, reconnect_base_sec=0.01, reconnect_max_sec=0.02)
    pub_pool.register_backend("binance", _FlakyPublicBackend(), sandbox=True)
    pub_pool.subscribe("binance", "BTC/USDT:USDT", sandbox=True)

    priv_ws = PrivateAccountWsBridge(
        "acc_ws",
        _FlakyPrivateBackend(),
        ["BTC/USDT:USDT"],
        stale_ms=5_000,
        reconnect_base_sec=0.01,
        reconnect_max_sec=0.02,
    )

    assert await pub_pool.start() is True
    assert await priv_ws.start() is True
    await asyncio.sleep(0.10)

    pub_rc = pub_pool.get_reconnect_count("binance", sandbox=True, symbol="BTC/USDT:USDT")
    priv_rc = priv_ws.get_reconnect_count()
    assert pub_rc >= 2
    assert priv_rc >= 1

    store = IntentStore(":memory:")
    tstore = TelemetryStore(tmp_path / "telemetry.db")
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
    )
    runner = ExecutionRunner(
        policy=policy,
        store=store,
        backend=DryRunBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        account_id="acc_ws",
    )
    ctx = AccountContext(
        account_id="acc_ws",
        exchange="binance",
        environment="sandbox",
        runner=runner,
        private_ws=priv_ws,
        symbols=["BTC/USDT:USDT"],
    )
    sup = MultiAccountSupervisor(
        contexts={"acc_ws": ctx},
        store=store,
        public_ws_pool=pub_pool,
        telemetry_store=tstore,
    )

    sup._sample_system_health(ts_ms=1_000_000, loop_duration_ms=12.0)
    rows = tstore.query_health_samples(account_id="acc_ws")
    assert len(rows) == 1
    assert rows[0]["ws_reconnects_delta"] == pub_rc + priv_rc

    # Second sample with no new reconnects -> delta == 0
    sup._sample_system_health(ts_ms=1_065_000, loop_duration_ms=10.0)
    rows2 = tstore.query_health_samples(account_id="acc_ws")
    assert len(rows2) == 2
    assert rows2[-1]["ws_reconnects_delta"] == 0

    await pub_pool.stop()
    await priv_ws.stop()
    tstore.close()
    store.close()


# --------------------------------------------------------------------------- #
# AUD-SR-P1-04: CLI multi-watch --policy wired into run_multi_account_daemon
# --------------------------------------------------------------------------- #


def test_aud_sr_p1_04_policy_from_profile_inherits_default_policy() -> None:
    dp = AccountRiskPolicy(
        max_single_risk_quote=Decimal("777"),
        max_daily_loss_quote=Decimal("2222"),
        max_open_positions=6,
        max_leverage=Decimal("4"),
        allow_live=True,
        kill_switch=False,
        max_single_risk_pct=Decimal("0.15"),
    )
    # Profile with empty policy inherits all fields from default_policy
    prof_empty = AccountProfile(account_id="a1", exchange="binance", environment="sandbox", policy={})
    merged = _policy_from_profile(prof_empty, default_policy=dp)
    assert merged.max_single_risk_quote == Decimal("777")
    assert merged.max_daily_loss_quote == Decimal("2222")
    assert merged.max_open_positions == 6
    assert merged.max_leverage == Decimal("4")
    assert merged.allow_live is True
    assert merged.max_single_risk_pct == Decimal("0.15")

    # Profile with explicit overrides wins over default_policy
    prof_override = AccountProfile(
        account_id="a2",
        exchange="binance",
        environment="sandbox",
        policy={"max_leverage": "2.5", "allow_live": False},
    )
    merged2 = _policy_from_profile(prof_override, default_policy=dp)
    assert merged2.max_leverage == Decimal("2.5")
    assert merged2.allow_live is False
    assert merged2.max_single_risk_quote == Decimal("777")


def test_aud_sr_p1_04_cli_multi_watch_passes_policy_to_daemon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    acc_yaml = tmp_path / "accounts.yaml"
    acc_yaml.write_text(
        yaml.safe_dump(
            {
                "accounts": {
                    "acc_1": {
                        "exchange": "binance",
                        "environment": "sandbox",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    strat_yaml = tmp_path / "strategies.yaml"
    strat_yaml.write_text(yaml.safe_dump({"strategies": []}), encoding="utf-8")
    pol_yaml = tmp_path / "policy.yaml"
    pol_yaml.write_text(
        yaml.safe_dump(
            {
                "max_single_risk_quote": "333",
                "max_daily_loss_quote": "999",
                "max_open_positions": 4,
                "max_leverage": "2.5",
                "allow_live": False,
            }
        ),
        encoding="utf-8",
    )

    captured: Dict[str, Any] = {}

    async def _fake_daemon(**kwargs: Any) -> Dict[str, Any]:
        captured.update(kwargs)
        return {"acc_1": []}

    import exbot.cli as cli_mod

    monkeypatch.setattr(cli_mod, "_load_multi_account_entrypoints", lambda: (_fake_daemon, object))
    rc = cli_main(
        [
            "multi-watch",
            "--accounts-config",
            str(acc_yaml),
            "--strategies-config",
            str(strat_yaml),
            "--policy",
            str(pol_yaml),
            "--max-iterations",
            "1",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc == EXIT_OK
    assert isinstance(captured.get("default_policy"), AccountRiskPolicy)
    assert captured["default_policy"].max_single_risk_quote == Decimal("333")
    assert captured["default_policy"].max_daily_loss_quote == Decimal("999")
    assert captured["default_policy"].max_open_positions == 4


# --------------------------------------------------------------------------- #
# AUD-SR-P1-05: Margin self-audit sampling uses _ctx_is_dry_run(ctx)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p1_05_margin_audit_samples_live_shadow_account(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    intent = TradeIntent(
        intent_id="live-shadow-intent-1",
        exchange="binance",
        symbol="BTC/USDT:USDT",
        market_type=MarginMode.CROSS,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("100"),
        stop_loss=Decimal("95"),
        take_profits=(TakeProfitTarget(price=Decimal("110"), ratio=Decimal("1")),),
        risk_budget_quote=Decimal("20"),
        max_notional_quote=Decimal("500"),
        leverage=Decimal("2"),
        dry_run=True,  # live-shadow intents are persisted with dry_run=True
        account_id="acc_live_shadow",
    )
    store.upsert_intent(
        IntentRecord(
            intent_id=intent.intent_id,
            intent=intent,
            status=IntentStatus.ACTIVE,
            suggested_qty="1",
            effective_leverage="2",
            dry_run=True,
            account_id="acc_live_shadow",
        )
    )

    margin_called: List[str] = []

    class _MarginBackend(DryRunBackend):
        async def fetch_margin_info(self, symbol: str) -> Any:
            margin_called.append(symbol)
            return SimpleNamespace(margin_ratio=12.5)

        async def fetch_positions(self, symbols: Any = None) -> List[Any]:
            return [SimpleNamespace(contracts=1.0, mark_price=100.0, liquidation_price=60.0)]

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("100"),
        max_daily_loss_quote=Decimal("500"),
        max_open_positions=3,
        max_leverage=Decimal("3"),
    )
    runner = ExecutionRunner(
        policy=policy,
        store=store,
        backend=_MarginBackend(),
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
        account_id="acc_live_shadow",
    )
    # environment="live" => ctx.sandbox is False, but shadow_mode=True => _ctx_is_dry_run(ctx) is True!
    ctx = AccountContext(
        account_id="acc_live_shadow",
        exchange="binance",
        environment="live",
        runner=runner,
        symbols=["BTC/USDT:USDT"],
    )
    assert ctx.sandbox is False
    assert MultiAccountSupervisor._ctx_is_dry_run(ctx) is True

    journal = SelfAuditJournal(
        sqlite_path=tmp_path / "audit.db",
        jsonl_path=tmp_path / "audit.jsonl",
    )
    mon = SelfAuditMonitor(
        account_id="acc_live_shadow",
        config=SelfAuditConfig(),
        journal=journal,
    )
    sup = MultiAccountSupervisor(
        contexts={"acc_live_shadow": ctx},
        store=store,
        audit_monitors={"acc_live_shadow": mon},
        audit_journal=journal,
    )

    await sup._sample_account_margin_audit(ctx, mon, ts_ms=1_700_000_000_000)
    assert margin_called == ["BTC/USDT:USDT"]
    assert sup._last_margin_metrics["acc_live_shadow"][0] == pytest.approx(12.5)

    journal.close()
    store.close()


# --------------------------------------------------------------------------- #
# AUD-SR-P1-06: sync_menu startup resilience + tg_task restart supervisor
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p1_06_sync_menu_failure_does_not_crash_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = TelegramConfig(
        bot_token="12345:secret_token",
        chat_id="1001",
        auto_sync_menu=True,
    )
    ctrl = TelegramBotController(cfg)

    async def _boom_sync_menu(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("telegram 502 bad gateway")

    async def _noop_drain() -> None:
        return None

    polled: List[int] = []
    stop_event = asyncio.Event()

    async def _fake_poll_once(runner: Any) -> int:
        polled.append(1)
        stop_event.set()
        return 0

    monkeypatch.setattr(ctrl, "sync_menu", _boom_sync_menu)
    monkeypatch.setattr(ctrl, "drain_stale_updates", _noop_drain)
    monkeypatch.setattr(ctrl, "poll_once", _fake_poll_once)

    await ctrl.run_polling(runner=object(), stop_event=stop_event)
    assert polled == [1]
    assert ctrl.last_error is not None
    assert "502" in ctrl.last_error


@pytest.mark.asyncio
async def test_aud_sr_p1_06_supervise_telegram_polling_restarts_after_crash() -> None:
    stop_event = asyncio.Event()
    calls: List[int] = []
    alerts: List[Tuple[str, str, Dict[str, Any]]] = []

    class _CapNotifier:
        async def notify(self, ev_type: str, title: str, details: Dict[str, Any]) -> None:
            alerts.append((ev_type, title, dict(details)))

    async def _flaky_polling(supervisor: Any, ev: asyncio.Event) -> None:
        calls.append(len(calls) + 1)
        if len(calls) == 1:
            raise RuntimeError("uncaught telegram crash")
        ev.set()

    await _supervise_telegram_polling(
        _flaky_polling,
        supervisor=object(),
        stop_event=stop_event,
        notifier=_CapNotifier(),
        restart_base_sec=0.01,
        restart_max_sec=0.05,
    )
    assert calls == [1, 2]
    assert len(alerts) == 1
    assert alerts[0][0] == "error"
    assert alerts[0][2]["attempt"] == 1


@pytest.mark.asyncio
async def test_aud_sr_p1_02_private_ws_idle_account_stays_healthy_within_default_heartbeat() -> None:
    """空闲账号无成交超过 5s 时不应误报不健康，超过默认 180s 心跳窗口才报不健康。"""
    clock = [1_000_000]

    class _QuietPrivateBackend:
        def supports_ws(self) -> bool:
            return True

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(10.0)
            return []

    bridge = PrivateAccountWsBridge(
        "acc_idle",
        _QuietPrivateBackend(),
        ["BTC/USDT:USDT"],
        now_ms_fn=lambda: clock[0],
    )
    assert bridge._receive_timeout_sec == 120.0
    assert bridge._heartbeat_stale_ms == 180_000
    assert await bridge.start() is True
    await asyncio.sleep(0.01)

    # Idle for 60s (> 5s stale_ms, < 180s heartbeat_stale_ms) -> still healthy
    assert bridge.healthy(now_ms=1_060_000) is True
    # Idle for 200s (> 180s heartbeat_stale_ms) -> unhealthy
    assert bridge.healthy(now_ms=1_200_000) is False

    await bridge.stop()
