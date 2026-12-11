# -*- coding: utf-8 -*-
"""Wave 1 SR 修复回归测试：
- AUD-SR-P0-01: multi-watch 单账号循环异常隔离 + 优雅停机取消所有兄弟任务
- AUD-SR-P0-02: multi-watch 单账号启动 load_markets 失败隔离（全失败则明确报错）
- AUD-SR-P0-03: 多账号 panic_account 必须传 emergency=True 走市价强平
- AUD-SR-P0-05: Telegram /autoscan, /collect, action:toggle_scan, action:collect_now 强制 user_id 校验
"""

from __future__ import annotations

import asyncio
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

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
    RiskGuard,
    RunnerConfig,
    TakeProfitTarget,
    TradeDirection,
    TradeIntent,
    run_multi_account_daemon,
)
from exbot.health import HealthMetricsServer
from exbot.telegram import TelegramConfig, TelegramBotController
from exexec.accounts import AccountRegistry
from exexec.models import MarginMode


def _make_context(
    tmp_path: Path,
    account_id: str,
    store: IntentStore,
    *,
    exchange: str = "binance",
    environment: str = "sandbox",
) -> AccountContext:
    backend = DryRunBackend()
    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1000"),
        max_open_positions=5,
        max_leverage=Decimal("5"),
        allow_live=(environment == "live"),
    )
    runner = ExecutionRunner(
        policy=policy,
        backend=backend,
        store=store,
        config=RunnerConfig(confirm_live=(environment == "live"), shadow_mode=False),
        account_id=account_id,
    )
    return AccountContext(
        account_id=account_id,
        exchange=exchange,
        environment=environment,
        runner=runner,
        symbols=["BTC/USDT:USDT"],
    )


def _sample_active_intent(intent_id: str, account_id: str) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="BTC/USDT:USDT",
        market_type=MarginMode.ISOLATED,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("100.00"),
        stop_loss=Decimal("95.00"),
        take_profits=(TakeProfitTarget(price=Decimal("110.00"), ratio=Decimal("1")),),
        risk_budget_quote=Decimal("20"),
        max_notional_quote=Decimal("500"),
        leverage=Decimal("2"),
        dry_run=True,
        account_id=account_id,
    )


# --------------------------------------------------------------------------- #
# AUD-SR-P0-01: _account_loop 异常隔离与停机清理
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p0_01_account_loop_isolates_exception_and_notifies(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    ctx_a = _make_context(tmp_path, "acc_a", store)
    ctx_b = _make_context(tmp_path, "acc_b", store)

    alerts: List[Tuple[str, str, Dict[str, Any]]] = []

    async def fake_notify(ev_type: str, title: str, details: Dict[str, Any]) -> None:
        alerts.append((ev_type, title, dict(details)))

    class FakeHealth:
        def __init__(self) -> None:
            self.statuses: Dict[str, Tuple[str, Dict[str, Any]]] = {}

        def set_account_status(self, acc_id: str, status: str, **kwargs: Any) -> None:
            self.statuses[acc_id] = (status, kwargs)

        def set_audit_status(self, *args: Any, **kwargs: Any) -> None:
            pass

    health = FakeHealth()
    sup = MultiAccountSupervisor(
        contexts={"acc_a": ctx_a, "acc_b": ctx_b},
        store=store,
        notify_fn=fake_notify,
        health_server=health,
    )

    orig_step = sup.step_account
    acc_a_calls = 0
    acc_b_calls = 0

    async def flaky_step(acc_id: str, **kwargs: Any) -> Any:
        nonlocal acc_a_calls, acc_b_calls
        if acc_id == "acc_a":
            acc_a_calls += 1
            if acc_a_calls <= 2:
                raise RuntimeError(f"boom-{acc_a_calls}")
        else:
            acc_b_calls += 1
        return await orig_step(acc_id, **kwargs)

    sup.step_account = flaky_step  # type: ignore[method-assign]

    res = await sup.run(poll_interval_sec=0.01, max_iterations=3)

    # Account B ran all 3 iterations unaffected by Account A's uncaught exceptions
    assert acc_b_calls == 3
    assert len(res["acc_b"]) == 3
    # Account A retried and recovered on iteration 3
    assert acc_a_calls == 3
    assert len(res["acc_a"]) == 1
    # Alert was emitted for each exception on Account A
    loop_alerts = [a for a in alerts if a[0] == "account_loop_error"]
    assert len(loop_alerts) == 2
    assert loop_alerts[0][2]["account_id"] == "acc_a"
    assert loop_alerts[0][2]["consecutive_errors"] == 1
    assert loop_alerts[1][2]["consecutive_errors"] == 2
    # After recovery on iteration 3, error state is cleared
    snap = sup.get_status_snapshot()
    assert snap["accounts"]["acc_a"]["healthy"] is True
    assert "error_state" not in snap["accounts"]["acc_a"]
    store.close()


@pytest.mark.asyncio
async def test_aud_sr_p0_01_error_state_recorded_when_account_stays_failing(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    ctx_a = _make_context(tmp_path, "acc_a", store)
    ctx_b = _make_context(tmp_path, "acc_b", store)

    health_calls: List[Tuple[str, str, Dict[str, Any]]] = []

    class FakeHealth:
        def set_account_status(self, acc_id: str, status: str, **kwargs: Any) -> None:
            health_calls.append((acc_id, status, kwargs))

        def set_audit_status(self, *args: Any, **kwargs: Any) -> None:
            pass

    sup = MultiAccountSupervisor(
        contexts={"acc_a": ctx_a, "acc_b": ctx_b},
        store=store,
        health_server=FakeHealth(),
    )

    orig_step = sup.step_account

    async def always_fail_a(acc_id: str, **kwargs: Any) -> Any:
        if acc_id == "acc_a":
            raise ValueError("persistent_error")
        return await orig_step(acc_id, **kwargs)

    sup.step_account = always_fail_a  # type: ignore[method-assign]

    res = await sup.run(poll_interval_sec=0.01, max_iterations=2)
    assert len(res["acc_b"]) == 2
    assert len(res["acc_a"]) == 0

    snap = sup.get_status_snapshot()
    assert snap["accounts"]["acc_a"]["healthy"] is False
    assert snap["accounts"]["acc_a"]["error_state"]["error"] == "persistent_error"
    assert snap["accounts"]["acc_a"]["error_state"]["consecutive_errors"] == 2
    assert any(c[0] == "acc_a" and c[1] == "error" for c in health_calls)
    store.close()


@pytest.mark.asyncio
async def test_aud_sr_p0_01_graceful_shutdown_and_cancel_cleans_all_tasks(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    ctx_a = _make_context(tmp_path, "acc_a", store)
    ctx_b = _make_context(tmp_path, "acc_b", store)
    sup = MultiAccountSupervisor(contexts={"acc_a": ctx_a, "acc_b": ctx_b}, store=store)

    entered_a = asyncio.Event()
    entered_b = asyncio.Event()
    cancelled_accounts: List[str] = []

    async def blocking_step(acc_id: str, **kwargs: Any) -> Any:
        if acc_id == "acc_a":
            entered_a.set()
        else:
            entered_b.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled_accounts.append(acc_id)
            raise

    sup.step_account = blocking_step  # type: ignore[method-assign]

    run_task = asyncio.create_task(sup.run(poll_interval_sec=0.05))
    await asyncio.wait_for(asyncio.gather(entered_a.wait(), entered_b.wait()), timeout=2.0)

    # Cancel the outer supervisor.run task and verify sibling account tasks are cancelled cleanly
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task

    assert sorted(cancelled_accounts) == ["acc_a", "acc_b"]
    store.close()


# --------------------------------------------------------------------------- #
# AUD-SR-P0-02: 单账号启动 load_markets 失败隔离
# --------------------------------------------------------------------------- #


class _FlakyMarketsBackend(DryRunBackend):
    def __init__(self, *, fail_load: bool = False) -> None:
        super().__init__()
        self.fail_load = fail_load
        self.load_called = False

    async def load_markets(self) -> Dict[str, Any]:
        self.load_called = True
        if self.fail_load:
            raise RuntimeError("exchange API unreachable during load_markets")
        return {}


class _StubRouter(AccountBackendRouter):
    def __init__(self, registry: AccountRegistry, backends: Dict[str, Any]) -> None:
        super().__init__(registry)
        self._stub_backends = backends

    def get_backend(self, account_id: str, *, expect_sandbox: Optional[bool] = None) -> Any:
        return self._stub_backends[account_id]

    async def close_all(self) -> None:
        return None


def _two_account_configs() -> Tuple[AccountRegistry, Dict[str, Any]]:
    registry = AccountRegistry.from_dict(
        {
            "accounts": {
                "acc_good": {
                    "exchange": "binance",
                    "environment": "sandbox",
                    "sandbox": True,
                    "margin_mode": "isolated",
                    "leverage": 2,
                    "risk": {
                        "max_single_risk_quote": 100,
                        "max_daily_loss_quote": 500,
                        "max_open_positions": 3,
                        "max_leverage": 5,
                        "allow_live": False,
                    },
                },
                "acc_bad": {
                    "exchange": "okx",
                    "environment": "sandbox",
                    "sandbox": True,
                    "margin_mode": "isolated",
                    "leverage": 2,
                    "risk": {
                        "max_single_risk_quote": 100,
                        "max_daily_loss_quote": 500,
                        "max_open_positions": 3,
                        "max_leverage": 5,
                        "allow_live": False,
                    },
                },
            }
        }
    )
    strategies = {
        "portfolio_risk": {
            "max_total_open_positions": 10,
            "max_total_daily_loss_quote": 2000,
        },
        "strategies": [
            {
                "strategy_id": "strat_good",
                "account_id": "acc_good",
                "environment": "sandbox",
                "strategy_name": "BTC_Asym_Macro_Breakout",
                "symbol": "BTC/USDT:USDT",
                "enabled": False,
                "scan_interval_sec": 60,
            },
            {
                "strategy_id": "strat_bad",
                "account_id": "acc_bad",
                "environment": "sandbox",
                "strategy_name": "ETH_Crash_Cascade_Short",
                "symbol": "ETH/USDT:USDT",
                "enabled": False,
                "scan_interval_sec": 60,
            },
        ],
    }
    return registry, strategies


@pytest.mark.asyncio
async def test_aud_sr_p0_02_single_account_startup_failure_isolated(tmp_path: Path) -> None:
    registry, strategies = _two_account_configs()
    b_good = _FlakyMarketsBackend(fail_load=False)
    b_bad = _FlakyMarketsBackend(fail_load=True)
    router = _StubRouter(registry, {"acc_good": b_good, "acc_bad": b_bad})

    notified: List[Tuple[str, str, Dict[str, Any]]] = []

    class FakeNotifier:
        async def notify(self, ev_type: str, title: str, details: Dict[str, Any]) -> None:
            notified.append((ev_type, title, dict(details)))

    captured_sup: List[MultiAccountSupervisor] = []
    orig_init = MultiAccountSupervisor.__init__

    def _spy_init(self: MultiAccountSupervisor, *args: Any, **kwargs: Any) -> None:
        orig_init(self, *args, **kwargs)
        captured_sup.append(self)

    MultiAccountSupervisor.__init__ = _spy_init  # type: ignore[method-assign]
    try:
        res = await run_multi_account_daemon(
            accounts_source=registry,
            strategies_source=strategies,
            state_db=tmp_path / "state.sqlite",
            audit_state_dir=tmp_path / "audit",
            router_override=router,
            notifier=FakeNotifier(),
            poll_interval_sec=0.01,
            max_iterations=1,
            install_signals=False,
        )
    finally:
        MultiAccountSupervisor.__init__ = orig_init  # type: ignore[method-assign]

    assert b_good.load_called is True
    assert b_bad.load_called is True
    # Healthy account ran normally; unhealthy account was excluded from contexts
    assert list(res.keys()) == ["acc_good"]
    assert len(res["acc_good"]) == 1
    # Unhealthy account recorded on supervisor & startup_failed alert emitted
    assert captured_sup
    assert "acc_bad" in captured_sup[0].unhealthy_accounts
    assert "exchange API unreachable" in captured_sup[0].unhealthy_accounts["acc_bad"]
    startup_alerts = [n for n in notified if n[0] == "account_startup_failed"]
    assert len(startup_alerts) == 1
    assert startup_alerts[0][2]["account_id"] == "acc_bad"
    assert startup_alerts[0][2]["status"] == "unhealthy"


@pytest.mark.asyncio
async def test_aud_sr_p0_02_all_accounts_startup_failure_raises(tmp_path: Path) -> None:
    registry, strategies = _two_account_configs()
    b_good = _FlakyMarketsBackend(fail_load=True)
    b_bad = _FlakyMarketsBackend(fail_load=True)
    router = _StubRouter(registry, {"acc_good": b_good, "acc_bad": b_bad})

    with pytest.raises(RuntimeError, match="所有目标账号初始化均失败"):
        await run_multi_account_daemon(
            accounts_source=registry,
            strategies_source=strategies,
            state_db=tmp_path / "state.sqlite",
            audit_state_dir=tmp_path / "audit",
            router_override=router,
            poll_interval_sec=0.01,
            max_iterations=1,
            install_signals=False,
        )


@pytest.mark.asyncio
async def test_aud_sr_p0_02_permission_error_not_swallowed(tmp_path: Path) -> None:
    registry = AccountRegistry.from_dict(
        {
            "accounts": {
                "acc_live": {
                    "exchange": "binance",
                    "environment": "live",
                    "sandbox": False,
                    "margin_mode": "isolated",
                    "leverage": 2,
                    "runner": {"shadow_mode": False},
                    "risk": {
                        "max_single_risk_quote": 100,
                        "max_daily_loss_quote": 500,
                        "max_open_positions": 3,
                        "max_leverage": 5,
                        "allow_live": True,
                    },
                }
            }
        }
    )
    strategies = {"portfolio_risk": {}, "strategies": []}
    with pytest.raises(PermissionError):
        await run_multi_account_daemon(
            accounts_source=registry,
            strategies_source=strategies,
            state_db=tmp_path / "state.sqlite",
            audit_state_dir=tmp_path / "audit",
            live=False,
            confirm_live=False,
            install_signals=False,
        )


# --------------------------------------------------------------------------- #
# AUD-SR-P0-03: multi-account panic_account 必须传 emergency=True
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_aud_sr_p0_03_panic_account_passes_emergency_true(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    ctx_a = _make_context(tmp_path, "acc_a", store)
    sup = MultiAccountSupervisor(contexts={"acc_a": ctx_a}, store=store)

    intent = _sample_active_intent("intent-panic-1", account_id="acc_a")
    rec = IntentRecord(
        intent_id=intent.intent_id,
        dry_run=True,
        intent=intent,
        status=IntentStatus.ACTIVE,
        suggested_qty="1.5",
        effective_leverage="2",
        filled_qty="1.5",
        avg_entry_price="100.00",
        account_id="acc_a",
    )
    store.upsert_intent(rec)

    force_exit_calls: List[Dict[str, Any]] = []

    async def spy_force_exit(intent_id: str, **kwargs: Any) -> Any:
        force_exit_calls.append({"intent_id": intent_id, **kwargs})
        return rec

    ctx_a.runner.force_exit_intent = spy_force_exit  # type: ignore[method-assign]

    out = await sup.panic_account("acc_a", reason="telegram_panic", now_ms=1_700_000_000_000)

    assert out["exited"] == 1
    assert out["errors"] == []
    assert len(force_exit_calls) == 1
    assert force_exit_calls[0]["intent_id"] == "intent-panic-1"
    assert force_exit_calls[0]["reason"] == "telegram_panic"
    assert force_exit_calls[0]["emergency"] is True
    store.close()


# --------------------------------------------------------------------------- #
# AUD-SR-P0-05: Telegram 敏感命令与回调鉴权补全
# --------------------------------------------------------------------------- #


class _FakeTelegramNotifier:
    def __init__(self) -> None:
        self.sent_texts: List[Dict[str, Any]] = []
        self.callback_answers: List[Dict[str, Any]] = []
        self.edited_texts: List[Dict[str, Any]] = []

    async def send_text(self, text: str, **kwargs: Any) -> None:
        self.sent_texts.append({"text": text, **kwargs})

    async def answer_callback_query(self, callback_query_id: str, **kwargs: Any) -> None:
        self.callback_answers.append({"callback_query_id": callback_query_id, **kwargs})

    async def edit_message_text(self, chat_id: str, message_id: int, text: str, **kwargs: Any) -> None:
        self.edited_texts.append({"chat_id": chat_id, "message_id": message_id, "text": text, **kwargs})


class _StubScanner:
    def __init__(self) -> None:
        self.enabled = False
        self.config = SimpleNamespace(
            strategy_id="s1",
            strategy_name="btc_trend",
            symbol="BTC/USDT:USDT",
            account_id="acc_a",
            environment="sandbox",
        )

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def status_summary(self) -> Dict[str, Any]:
        return {
            "strategy_id": "s1",
            "strategy_name": "BTC_Asym_Macro_Breakout",
            "symbol": "BTC/USDT:USDT",
            "enabled": self.enabled,
            "scan_count": 0,
            "last_signal": None,
        }


class _StubCollector:
    def __init__(self) -> None:
        self.collect_calls = 0

    async def collect_all_async(self) -> Dict[str, Any]:
        self.collect_calls += 1
        return {"ok": True, "symbols": ["BTC/USDT:USDT"]}

    def collect_all(self) -> Dict[str, Any]:
        self.collect_calls += 1
        return {"ok": True, "symbols": ["BTC/USDT:USDT"]}

    def status_summary(self) -> Dict[str, Any]:
        return {"symbols": ["BTC/USDT:USDT"], "last_collect": "now"}


@pytest.mark.asyncio
async def test_aud_sr_p0_05_rejects_none_user_on_autoscan_collect_and_callbacks(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "state.sqlite")
    ctx_a = _make_context(tmp_path, "acc_a", store)
    scanner = _StubScanner()
    collector = _StubCollector()

    cfg = TelegramConfig(
        bot_token="123456:TESTTOKEN",
        chat_id="-100123456",
        allowed_chat_ids=("-100123456",),
        allowed_user_ids=frozenset({1001}),
    )
    notifier = _FakeTelegramNotifier()
    ctx_a.runner._strategy_scanner = scanner  # type: ignore[attr-defined]

    def _trigger_collect() -> Tuple[bool, str]:
        collector.collect_calls += 1
        return True, "ok"

    ctx_a.runner.trigger_data_collection = _trigger_collect  # type: ignore[attr-defined]
    ctrl = TelegramBotController(
        cfg,
        notifier=notifier,
    )

    # 1. user_id=None MUST be rejected for /autoscan and /collect
    assert await ctrl.handle_command(ctx_a.runner, "-100123456", "/autoscan on", user_id=None) is None
    assert scanner.enabled is False
    assert await ctrl.handle_command(ctx_a.runner, "-100123456", "/collect", user_id=None) is None
    assert collector.collect_calls == 0

    # 2. user_id=None MUST be rejected for action:toggle_scan and action:collect_now callbacks
    res_toggle = await ctrl.handle_callback(
        ctx_a.runner,
        "-100123456",
        10,
        "action:toggle_scan",
        callback_query_id="cb-1",
        user_id=None,
    )
    assert res_toggle is None
    assert scanner.enabled is False
    assert notifier.callback_answers[-1]["text"] == "未授权用户"

    res_collect = await ctrl.handle_callback(
        ctx_a.runner,
        "-100123456",
        11,
        "action:collect_now",
        callback_query_id="cb-2",
        user_id=None,
    )
    assert res_collect is None
    assert collector.collect_calls == 0
    assert notifier.callback_answers[-1]["text"] == "未授权用户"

    # 3. Unauthorized user_id MUST also be rejected
    assert await ctrl.handle_command(ctx_a.runner, "-100123456", "/autoscan on", user_id=9999) is None
    assert await ctrl.handle_command(ctx_a.runner, "-100123456", "/collect", user_id=9999) is None
    assert scanner.enabled is False
    assert collector.collect_calls == 0

    # 4. Authorized user_id=1001 MUST succeed on commands & callbacks
    res_auto_ok = await ctrl.handle_command(ctx_a.runner, "-100123456", "/autoscan on", user_id=1001)
    assert res_auto_ok is not None
    assert scanner.enabled is True

    res_toggle_ok = await ctrl.handle_callback(
        ctx_a.runner,
        "-100123456",
        12,
        "action:toggle_scan",
        callback_query_id="cb-3",
        user_id=1001,
    )
    assert res_toggle_ok is not None
    assert scanner.enabled is False

    res_collect_cmd_ok = await ctrl.handle_command(ctx_a.runner, "-100123456", "/collect", user_id=1001)
    assert res_collect_cmd_ok is not None
    assert collector.collect_calls >= 1

    prev_calls = collector.collect_calls
    res_collect_cb_ok = await ctrl.handle_callback(
        ctx_a.runner,
        "-100123456",
        13,
        "action:collect_now",
        callback_query_id="cb-4",
        user_id=1001,
    )
    assert res_collect_cb_ok is not None
    assert collector.collect_calls == prev_calls + 1

    # 5. Non-sensitive read-only /status and /paper still work for user_id=None (no regression)
    assert await ctrl.handle_command(ctx_a.runner, "-100123456", "/status", user_id=None) is not None
    assert await ctrl.handle_command(ctx_a.runner, "-100123456", "/paper", user_id=None) is not None
    store.close()
