# -*- coding: utf-8 -*-
"""Batch 1C 靶向单测：P0-08、P0-09、P0-10、P0-07 上层贯通与 P0-05 GridDuplicateOrderError 幂等回查。"""

from __future__ import annotations

import logging
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pytest

from exbot.account_context import AccountContext
from exbot.audit_monitor import SelfAuditConfig, SelfAuditJournal, SelfAuditMonitor
from exbot.cli import build_parser
from exbot.intent import ExecutionMode, TradeDirection, TradeIntent
from exbot.live import (
    StateFileLockGroup,
    build_routing_v32_components,
    ensure_shadow_isolated_path,
    resolve_default_audit_state_dir,
)
from exbot.maker_executor import MakerEntryExecutor, MakerPlaceStatus
from exbot.planner import PlannedOrder
from exbot.risk import AccountRiskPolicy
from exbot.runner import AdapterBackend, DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.supervisor import MultiAccountSupervisor
from exbot.telegram import TelegramBotController, TelegramConfig
from exexec.exchanges.base import GridDuplicateOrderError, GridExchangeError
from exexec.models import (
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Position,
    Side,
)


def _policy(*, allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("200"),
        max_daily_loss_quote=Decimal("1000"),
        max_open_positions=5,
        max_leverage=Decimal("5"),
        allow_live=allow_live,
        kill_switch=False,
    )


def _precision() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.001"),
        min_amount=Decimal("0.001"),
        min_notional=Decimal("5"),
    )


def _sample_intent(intent_id: str = "int-dup-1") -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol="BTC/USDT:USDT",
        market_type="swap",
        max_notional_quote=Decimal("2000"),
        direction=TradeDirection.LONG,
        entry_price=Decimal("60000"),
        stop_loss=Decimal("58000"),
        take_profits=(),
        leverage=Decimal("2"),
        risk_budget_quote=Decimal("100"),
        execution_mode=ExecutionMode.BRACKET,
        dry_run=True,
        strategy_id="BTC_FLOW_D",
        account_id="acc1",
    )


# --------------------------------------------------------------------------- #
# P0-08: runtime_flags 持久化 kill_switch + /panic 交易所真值全清扫
# --------------------------------------------------------------------------- #


class _OrphanExchangeBackend(DryRunBackend):
    """模拟本地 DB 无意图、但交易所存在孤儿挂单与 0.95 空仓的场景。"""

    def __init__(self) -> None:
        super().__init__()
        self.orphan_orders: List[OrderResult] = [
            OrderResult(
                id="ex-ord-1",
                symbol="BTC/USDT:USDT",
                side=Side.BUY,
                price=Decimal("55000"),
                amount=Decimal("0.5"),
                filled=Decimal("0"),
                remaining=Decimal("0.5"),
                status=OrderStatus.OPEN,
                client_id="orphan-lmt-1",
            ),
            OrderResult(
                id="ex-algo-2",
                symbol="BTC/USDT:USDT",
                side=Side.SELL,
                price=Decimal("62000"),
                amount=Decimal("0.95"),
                filled=Decimal("0"),
                remaining=Decimal("0.95"),
                status=OrderStatus.OPEN,
                client_id="orphan-sl-2",
            ),
        ]
        self.orphan_positions: List[Position] = [
            Position(
                symbol="BTC/USDT:USDT",
                side="short",
                contracts=Decimal("0.95"),
                entry_price=Decimal("61000"),
                mark_price=Decimal("60500"),
                unrealized_pnl=Decimal("475"),
                leverage=Decimal("3"),
                margin_mode=MarginMode.CROSS,
            )
        ]
        self.close_calls: List[Dict[str, Any]] = []
        self.canceled_ids: List[str] = []

    async def fetch_open_orders(self, symbol: str = "") -> List[OrderResult]:
        return [o for o in self.orphan_orders if (not symbol or o.symbol == symbol)]

    async def cancel_order(self, order_id: str, symbol: str) -> OrderResult:
        self.canceled_ids.append(order_id)
        found = next((o for o in self.orphan_orders if o.id == order_id), None)
        self.orphan_orders = [o for o in self.orphan_orders if o.id != order_id]
        return found or OrderResult(
            id=order_id,
            symbol=symbol,
            side=Side.BUY,
            price=Decimal("0"),
            amount=Decimal("0"),
            filled=Decimal("0"),
            remaining=Decimal("0"),
            status=OrderStatus.CANCELED,
        )

    async def fetch_positions(self, symbol: Optional[str] = None) -> List[Position]:
        return [p for p in self.orphan_positions if (symbol is None or p.symbol == symbol)]

    async def close_position_market(
        self,
        symbol: str,
        side: Side,
        qty: Decimal,
        *,
        client_id: Optional[str] = None,
        position_side: Optional[str] = None,
    ) -> OrderResult:
        self.close_calls.append(
            {
                "symbol": symbol,
                "side": side,
                "qty": qty,
                "client_id": client_id,
                "position_side": position_side,
            }
        )
        # 模拟平仓成功：清空对应仓位
        self.orphan_positions = [p for p in self.orphan_positions if p.symbol != symbol]
        return OrderResult(
            id="panic-close-1",
            symbol=symbol,
            side=side,
            price=Decimal("60500"),
            amount=qty,
            filled=qty,
            remaining=Decimal("0"),
            status=OrderStatus.CLOSED,
            client_id=client_id,
        )


@pytest.mark.asyncio
async def test_p0_08_runtime_flags_persistence_and_fresh_db_default(tmp_path: Path) -> None:
    db_path = tmp_path / "p0_08_flags.sqlite"
    store = IntentStore(db_path)
    try:
        # 新库默认无记录，runner 默认 paused=False
        assert store.get_runtime_flag("acc1") is None
        r1 = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=DryRunBackend(),
            account_id="acc1",
        )
        assert r1.paused is False

        # pause 落盘 runtime_flags
        r1.pause(reason="kill_switch_test", operator="ops_user")
        flag = store.get_runtime_flag("acc1")
        assert flag is not None
        assert flag["paused"] is True
        assert flag["pause_reason"] == "kill_switch_test"
        assert flag["operator"] == "ops_user"

        # 重建 ExecutionRunner 自动恢复暂停态
        r2 = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=DryRunBackend(),
            account_id="acc1",
        )
        assert r2.paused is True
        assert r2.pause_reason == "kill_switch_test"

        # resume 复位 runtime_flags，再次重建为运行态
        r2.resume(reason="verified_ok", operator="ops_user")
        flag_after = store.get_runtime_flag("acc1")
        assert flag_after is not None and flag_after["paused"] is False

        r3 = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=DryRunBackend(),
            account_id="acc1",
        )
        assert r3.paused is False
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_08_panic_exchange_truth_sweep_flattens_orphan_and_persists_pause(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "p0_08_panic.sqlite"
    store = IntentStore(db_path)
    try:
        backend = _OrphanExchangeBackend()
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=backend,
            account_id="bn_main",
            client_id_prefix="bn",
            hedge_mode=True,
        )
        ctx = AccountContext(
            account_id="bn_main",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            symbols=["BTC/USDT:USDT"],
        )
        sup = MultiAccountSupervisor(contexts={"bn_main": ctx}, store=store)

        # DB 中无任何非终态意图，但交易所有 2 笔孤儿挂单和 0.95 空仓
        assert store.list_non_terminal_intents(account_id="bn_main") == []

        sent: List[Tuple[str, str, Any]] = []
        cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001", allowed_user_ids={9001})
        ctrl = TelegramBotController(
            cfg,
            supervisor=sup,
            send_markup_fn=lambda cid, txt, mk: sent.append((cid, txt, mk)),
            edit_fn=lambda cid, mid, txt, mk: sent.append((cid, txt, mk)),
        )

        # 通过 Telegram 回调触发多账号急停
        reply = await ctrl.handle_callback(
            sup,
            "1001",
            10,
            "action:panic_exec:bn_main",
            callback_query_id="cb-p1",
            user_id=9001,
        )
        assert reply is not None
        assert "orphan_canceled=2" in reply
        assert "orphan_flattened=1" in reply
        assert backend.orphan_orders == []
        assert backend.orphan_positions == []
        assert len(backend.close_calls) == 1
        call = backend.close_calls[0]
        assert call["side"] == Side.BUY
        assert call["qty"] == Decimal("0.95")
        assert call["position_side"] == "SHORT"
        assert isinstance(call["client_id"], str) and call["client_id"].startswith("bnpnc")

        # 重建 ExecutionRunner 与 Supervisor，仍必须保持 paused=True
        rebuilt_runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=DryRunBackend(),
            account_id="bn_main",
        )
        assert rebuilt_runner.paused is True
        flag = store.get_runtime_flag("bn_main")
        assert flag is not None and flag["paused"] is True
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# P0-09: Shadow/Live 物理隔离、flock 排他锁、CLI 参数与 systemd 路径统一
# --------------------------------------------------------------------------- #


def test_p0_09_audit_state_dir_isolation_and_shadow_path_suffix(tmp_path: Path) -> None:
    live_db = tmp_path / "exbot_state.sqlite"
    shadow_db = tmp_path / "exbot_shadow.sqlite"

    live_dir = resolve_default_audit_state_dir(live_db)
    shadow_dir = resolve_default_audit_state_dir(shadow_db)
    assert live_dir == tmp_path.resolve() / "audit_exbot_state"
    assert shadow_dir == tmp_path.resolve() / "audit_exbot_shadow"
    assert live_dir != shadow_dir

    # Shadow 路径自动追加 _shadow 后缀（用 Path 比较，避免 Windows 分隔符差异）
    assert Path(ensure_shadow_isolated_path("state/vl.json", shadow_mode=True)) == Path("state/vl_shadow.json")
    assert Path(ensure_shadow_isolated_path("state/vl_shadow.json", shadow_mode=True)) == Path("state/vl_shadow.json")
    assert Path(ensure_shadow_isolated_path("state/vl.json", shadow_mode=False)) == Path("state/vl.json")

    # build_routing_v32_components 在 shadow_mode=True 下自动隔离 snapshot_path 与 virtual_ledger_path
    cfg = {
        "routing_v32": {
            "enabled": True,
            "snapshot_path": str(tmp_path / "regime_snapshot.json"),
            "virtual_ledger_path": str(tmp_path / "virtual_ledger.json"),
        }
    }
    rb, vl, _lc = build_routing_v32_components(
        cfg, account_id="acc1", symbol="BTC/USDT:USDT", shadow_mode=True
    )
    assert rb is not None and vl is not None
    assert "shadow" in Path(str(rb.snapshot_path)).name.lower()
    assert "shadow" in Path(str(vl.state_path)).name.lower()


def test_p0_09_flock_exclusive_lock_conflict_and_release(tmp_path: Path) -> None:
    db_file = tmp_path / "state.sqlite"
    locks_a = StateFileLockGroup()
    locks_b = StateFileLockGroup()
    try:
        locks_a.acquire_many([db_file, tmp_path / "telemetry.db"])
        assert len(locks_a.locked_paths) == 2

        # 第二组尝试获取同一锁必须立即 fail-fast 抛错
        with pytest.raises(RuntimeError, match="排他锁冲突"):
            locks_b.acquire_many([db_file])

        # 释放后可重新获取
        locks_a.release_all()
        locks_b.acquire_many([db_file])
        assert len(locks_b.locked_paths) == 1
    finally:
        locks_a.release_all()
        locks_b.release_all()


def test_p0_09_cli_multi_watch_audit_flags_and_systemd_paths() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "multi-watch",
            "--audit-db",
            "/opt/trading_auto/state/self_audit.db",
            "--audit-state-dir",
            "/opt/trading_auto/state",
        ]
    )
    assert args.audit_db == "/opt/trading_auto/state/self_audit.db"
    assert args.audit_state_dir == "/opt/trading_auto/state"

    repo_root = Path(__file__).resolve().parents[1]
    for svc in (
        "deploy/exbot.service",
        "deploy/exbot-review.service",
        "deploy/exbot-review-monthly.service",
    ):
        text = (repo_root / svc).read_text(encoding="utf-8")
        assert "--audit-db /opt/trading_auto/state/self_audit.db" in text, svc


# --------------------------------------------------------------------------- #
# P0-10: Telegram Fail-Closed 鉴权、禁 edited_message、60s nonce、审计与密钥隔离
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_10_empty_allowed_users_fail_closed_and_ignore_edited_message(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = IntentStore(tmp_path / "tg_sec.sqlite")
    try:
        runner = ExecutionRunner(policy=_policy(), store=store, backend=DryRunBackend())
        cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
        assert cfg.allowed_updates == ("message", "callback_query")
        assert cfg.is_user_authorized(1001) is False
        assert cfg.is_user_authorized(1001, read_only=True) is True

        sent: List[Tuple[str, str]] = []
        updates: List[List[Dict[str, Any]]] = []
        with caplog.at_level(logging.ERROR, logger="exbot.telegram"):
            ctrl = TelegramBotController(
                cfg,
                send_fn=lambda cid, txt: sent.append((cid, txt)),
                poll_fn=lambda _off, _to: updates.pop(0) if updates else [],
            )
        assert any("allowed_user_ids 为空" in rec.message for rec in caplog.records)

        # 只读 /status 放行；敏感写指令 /pause /panic /resume /audit_ack 全部 Fail-Closed 拒绝
        assert await ctrl.handle_command(runner, "1001", "/status", user_id=1001) is not None
        assert await ctrl.handle_command(runner, "1001", "/pause", user_id=1001) is None
        assert await ctrl.handle_command(runner, "1001", "/panic", user_id=1001) is None
        assert await ctrl.handle_command(runner, "1001", "/resume", user_id=1001) is None
        assert await ctrl.handle_command(runner, "1001", "/audit_ack", user_id=1001) is None
        assert runner.paused is False

        # poll_once 彻底忽略 edited_message
        cfg_auth = TelegramConfig(bot_token="123:ABC", chat_id="1001", allowed_user_ids={1001})
        ctrl_auth = TelegramBotController(
            cfg_auth,
            send_fn=lambda cid, txt: sent.append((cid, txt)),
            poll_fn=lambda _off, _to: updates.pop(0) if updates else [],
        )
        updates.append(
            [
                {
                    "update_id": 100,
                    "edited_message": {
                        "chat": {"id": 1001},
                        "from": {"id": 1001},
                        "text": "/pause",
                    },
                }
            ]
        )
        processed = await ctrl_auth.poll_once(runner)
        assert processed == 0
        assert runner.paused is False
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_10_resume_and_audit_ack_60s_nonce_and_operator_audit(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "tg_nonce.sqlite")
    journal = SelfAuditJournal(
        sqlite_path=tmp_path / "audit.db",
        jsonl_path=tmp_path / "audit.jsonl",
    )
    try:
        monitor = SelfAuditMonitor(account_id="acc1", config=SelfAuditConfig(), journal=journal)
        monitor._draining_active = True
        monitor._draining_reason = "test_l2"
        runner = ExecutionRunner(
            policy=_policy(),
            store=store,
            backend=DryRunBackend(),
            account_id="acc1",
            audit_monitor=monitor,
        )
        ctx = AccountContext(
            account_id="acc1",
            exchange="binance",
            environment="sandbox",
            runner=runner,
            audit_draining=True,
            audit_draining_reason="test_l2",
            audit_monitor=monitor,
        )
        sup = MultiAccountSupervisor(
            contexts={"acc1": ctx},
            store=store,
            audit_monitors={"acc1": monitor},
            audit_journal=journal,
        )
        sup.pause_account("acc1", reason="manual")

        sent: List[Tuple[str, str, Any]] = []
        cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001", allowed_user_ids={9001})
        ctrl = TelegramBotController(
            cfg,
            supervisor=sup,
            send_markup_fn=lambda cid, txt, mk: sent.append((cid, txt, mk)),
            edit_fn=lambda cid, mid, txt, mk: sent.append((cid, txt, mk)),
        )

        # 1. /resume 返回带 60s nonce 的确认按钮；未点击前保持暂停
        res_prompt = await ctrl.handle_command(sup, "1001", "/resume acc1", user_id=9001)
        assert res_prompt is not None and "确认恢复" in res_prompt
        assert sup.get_context("acc1").paused is True
        rc_cb = sent[-1][2]["inline_keyboard"][0][0]["callback_data"]
        assert rc_cb.startswith("rc:")

        # 模拟 nonce 过期 (>60s) -> 拒绝恢复
        nonce_key = rc_cb[3:]
        ctrl._confirm_nonces[nonce_key]["expires_at"] -= 120.0
        exp_reply = await ctrl.handle_callback(sup, "1001", 1, rc_cb, user_id=9001)
        assert exp_reply is not None and "过期" in exp_reply
        assert sup.get_context("acc1").paused is True

        # 重新发 /resume 并立即点击确认 -> 恢复运行并落库审计事件
        await ctrl.handle_command(sup, "1001", "/resume acc1", user_id=9001)
        rc_cb2 = sent[-1][2]["inline_keyboard"][0][0]["callback_data"]
        ok_reply = await ctrl.handle_callback(sup, "1001", 2, rc_cb2, user_id=9001)
        assert ok_reply is not None and "恢复" in ok_reply
        assert sup.get_context("acc1").paused is False

        # 2. /audit_ack 返回带 60s nonce 的确认按钮；未点击前保持 audit_draining=True
        ack_prompt = await ctrl.handle_command(
            sup, "1001", "/audit_ack acc1 reviewed_ok", user_id=9001
        )
        assert ack_prompt is not None and "确认解除" in ack_prompt
        assert sup.get_context("acc1").audit_draining is True
        ac_cb = sent[-1][2]["inline_keyboard"][0][0]["callback_data"]
        assert ac_cb.startswith("ac:")

        ack_done = await ctrl.handle_callback(sup, "1001", 3, ac_cb, user_id=9001)
        assert ack_done is not None
        assert sup.get_context("acc1").audit_draining is False

        # 3. 核验 telegram_operator_action 审计事件完整落库
        events = store.list_events("__operator__")
        op_events = [e for e in events if e["event_type"] == "telegram_operator_action"]
        cmds = {e["payload"]["command"] for e in op_events}
        assert "/resume" in cmds
        assert "/audit_ack" in cmds
        for ev in op_events:
            p = ev["payload"]
            assert p["user_id"] == 9001
            assert p["chat_id"] == "1001"
            assert "target" in p and "result" in p
    finally:
        journal.close()
        store.close()


def test_p0_10_systemd_secret_isolation_and_dockerfile_dirs() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for svc in (
        "deploy/exbot-collector.service",
        "deploy/exbot-review.service",
        "deploy/exbot-review-monthly.service",
    ):
        text = (repo_root / svc).read_text(encoding="utf-8")
        assert "EnvironmentFile=/opt/trading_auto/.secrets/notify_ai.env" in text, svc
        assert "EnvironmentFile=/opt/trading_auto/.env\n" not in text, svc

    df = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert "mkdir -p /app/data /app/logs /app/state /app/reports" in df
    assert "chown -R exbot:exbot /app/data /app/logs /app/state /app/reports" in df


# --------------------------------------------------------------------------- #
# Wave 1 衔接：P0-07 exbot 侧贯通 + P0-05 GridDuplicateOrderError 幂等回查
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_07_strategy_scanner_and_adapter_backend_forward_contract_flags(
    tmp_path: Path,
) -> None:
    calls: List[Tuple[str, Dict[str, Any]]] = []

    class _StrictAdapter:
        id = "binance"

        async def fetch_ohlcv_extended(
            self,
            symbol: str,
            timeframe: str = "4h",
            limit: int = 200,
            *,
            forbid_spot_fallback: bool = False,
            require_tbv: bool = False,
        ) -> List[List[Any]]:
            calls.append(
                (
                    "ext",
                    {
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "limit": limit,
                        "forbid_spot_fallback": forbid_spot_fallback,
                        "require_tbv": require_tbv,
                    },
                )
            )
            return [[1_700_000_000_000, 100, 105, 95, 102, 1000, 600]]

        async def fetch_ohlcv(
            self,
            symbol: str,
            timeframe: str = "4h",
            limit: int = 200,
            *,
            forbid_spot_fallback: bool = False,
        ) -> List[List[Any]]:
            calls.append(
                (
                    "std",
                    {
                        "symbol": symbol,
                        "forbid_spot_fallback": forbid_spot_fallback,
                    },
                )
            )
            return [[1_700_000_000_000, 100, 105, 95, 102, 1000]]

    store = IntentStore(tmp_path / "p0_07.sqlite")
    try:
        backend = AdapterBackend(_StrictAdapter())
        runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

        # BTC_FLOW_D 依赖 TBV 且为合约标的 -> 必须透传 forbid_spot_fallback=True, require_tbv=True
        sc_tbv = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="Perp_Flow_Carry_Adaptive",
                strategy_id="BTC_FLOW_D",
                symbol="BTC/USDT:USDT",
                require_tbv=True,
            )
        )
        rows = await sc_tbv._fetch_ohlcv(runner, "4h")
        assert len(rows) == 1
        assert calls[-1][0] == "ext"
        assert calls[-1][1]["forbid_spot_fallback"] is True
        assert calls[-1][1]["require_tbv"] is True

        # 不支持新参数的旧 mock 后端应通过 inspect.signature 向后兼容降级
        class _LegacyMockBackend:
            async def fetch_ohlcv(self, symbol: str, *, timeframe: str = "4h", limit: int = 60):
                return [[1_700_000_000_000, 1, 2, 1, 2, 10]]

        legacy_runner = ExecutionRunner(policy=_policy(), store=store, backend=_LegacyMockBackend())
        sc_legacy = StrategyScanner(
            StrategyScannerConfig(
                strategy_name="Regime_Breakout_OI_Trend",
                symbol="SOXL/USDT:USDT",
            )
        )
        legacy_rows = await sc_legacy._fetch_ohlcv(legacy_runner, "4h")
        assert len(legacy_rows) == 1

        # AdapterBackend.fetch_ohlcv_extended 在 forbid_spot_fallback=True 时绝不静默吞错回退
        class _FailSpotAdapter:
            id = "binance"

            async def fetch_ohlcv_extended(
                self,
                symbol: str,
                timeframe: str = "4h",
                limit: int = 200,
                *,
                forbid_spot_fallback: bool = False,
                require_tbv: bool = False,
            ) -> List[List[Any]]:
                raise GridExchangeError("binance", "fetch_ohlcv_extended", "spot_ohlcv_fallback_forbidden")

        strict_backend = AdapterBackend(_FailSpotAdapter())
        with pytest.raises(GridExchangeError, match="spot_ohlcv_fallback_forbidden"):
            await strict_backend.fetch_ohlcv_extended(
                "BTC/USDT", timeframe="4h", limit=10, forbid_spot_fallback=True, require_tbv=True
            )
    finally:
        store.close()


@pytest.mark.asyncio
async def test_p0_05_duplicate_order_idempotent_lookup_in_adapter_runner_and_maker(
    tmp_path: Path,
) -> None:
    existing_order = OrderResult(
        id="ex-existing-999",
        symbol="BTC/USDT:USDT",
        side=Side.BUY,
        price=Decimal("60000"),
        amount=Decimal("0.01"),
        filled=Decimal("0"),
        remaining=Decimal("0.01"),
        status=OrderStatus.OPEN,
        client_id="cid-dup-001",
    )

    class _DupAdapter:
        id = "binance"

        def __init__(self) -> None:
            self.lookup_calls: List[Tuple[str, str]] = []

        async def create_order(self, req: Any) -> OrderResult:
            raise GridDuplicateOrderError("binance", "create_order", "duplicate clientOrderId")

        async def fetch_order_by_client_id(
            self, client_id: str, symbol: str
        ) -> Optional[OrderResult]:
            self.lookup_calls.append((client_id, symbol))
            if client_id == "cid-dup-001":
                return existing_order
            return None

    dup_adapter = _DupAdapter()
    adapter_backend = AdapterBackend(dup_adapter)
    planned = PlannedOrder(
        role="entry",
        symbol="BTC/USDT:USDT",
        side=Side.BUY,
        order_type="limit",
        qty=Decimal("0.01"),
        price=Decimal("60000"),
        post_only=True,
        reduce_only=False,
        client_id="cid-dup-001",
    )

    # 1. AdapterBackend.place_order 捕获 GridDuplicateOrderError 并回查返回已有订单
    rec1 = await adapter_backend.place_order(planned)
    assert rec1.id == "ex-existing-999"
    assert dup_adapter.lookup_calls == [("cid-dup-001", "BTC/USDT:USDT")]

    # 2. ExecutionRunner._place_order_timed 对直接抛 GridDuplicateOrderError 的后端也能幂等回查
    class _RawDupBackend(DryRunBackend):
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            raise GridDuplicateOrderError("okx", "create_order", "51016 duplicate")

        async def fetch_order_by_client_id(
            self, client_id: str, symbol: str
        ) -> Optional[OrderResult]:
            return existing_order if client_id == "cid-dup-001" else None

    store = IntentStore(tmp_path / "p0_05_dup.sqlite")
    try:
        raw_backend = _RawDupBackend()
        runner = ExecutionRunner(policy=_policy(), store=store, backend=raw_backend)
        rec2, _lat = await runner._place_order_timed(planned)
        assert rec2.id == "ex-existing-999"

        # 3. MakerEntryExecutor.place_entry_order 捕获 GridDuplicateOrderError 并回查返回 PLACED
        maker = MakerEntryExecutor(backend=raw_backend, config=RunnerConfig())
        outcome = await maker.place_entry_order(
            planned,
            intent=_sample_intent(),
            precision=_precision(),
            attempt_seq=0,
        )
        assert outcome.status == MakerPlaceStatus.PLACED
        assert outcome.order is not None
        assert outcome.order.id == "ex-existing-999"
    finally:
        store.close()
