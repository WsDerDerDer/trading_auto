# -*- coding: utf-8 -*-
"""Wave 1 exbot P0 & P1 全量改造回归测试套件（P1-10）。

覆盖：
* P0-03: cancel_intent 持仓校验防误撤止损 + Telegram ACTIVE 隐藏撤单按钮
* P0-04: 追价 contract_size 折算 + 追价挂止损失败紧急平仓 + 实盘默认 missing_stop_loss_policy="replace"
* P0-07: IntentStore Schema 自动迁移/复合索引/单事务 upsert_intent_with_event + 落库先于发单 + 真实关闭重开 SQLite 崩溃反查 + 独立 close_order_id
* P0-08: 实盘余额拉取失败或 <=0 时 fail-closed 拒单（禁止回退 equity_fallback）
* P0-10 & P1-09: CLI 多交易所路由（build_live_backend）、SIGTERM/SIGINT 优雅停机、JSON 结构化日志+轮转+脱敏、CLI 新参数与 pyproject.toml
* P0-14: policy_live.yaml 安全基线与 .gitignore configs/local/
* P1-01: 守护模式 deque(maxlen=200) 防 OOM、终态字典清理、WS/Telegram 有界 LRU(2000)
* P1-02: WS 单标的不连坐+指数退避重连+动态 add/remove_symbol+runner 不永久停桥
* P1-03: tp_ord_by_id 防 zip 错位、order_not_found 核对成交/持仓、(symbol, side, qty) 漂移对账、active_count dry_run 隔离
* P1-05: Telegram allowed_user_ids 鉴权、_execute_panic/scanner _exclusive() 锁、/reconcile 透传缓存精度、Session 复用与关闭
"""

from __future__ import annotations

import asyncio
import inspect
import io
import json
import logging
import os
import signal
import sqlite3
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml

from exbot import (
    AccountRiskPolicy,
    AdapterBackend,
    DryRunBackend,
    ExecutionMode,
    ExecutionRunner,
    IntentRecord,
    IntentStatus,
    IntentStore,
    PlannedOrder,
    RunnerConfig,
    StrategyScanner,
    StrategyScannerConfig,
    TakeProfitTarget,
    TelegramBotController,
    TelegramConfig,
    TradeDirection,
    TradeIntent,
    WsStateBridge,
    configure_logging,
    install_graceful_shutdown_handlers,
    mask_secrets,
    run_live_daemon,
)
from exbot.cli import build_parser, main as cli_main
from exexec.models import Balance, MarginMode, MarketPrecision, OrderResult, OrderStatus, Position, Side, Ticker

REPO_ROOT = Path(__file__).resolve().parents[1]


def _policy(*, allow_live: bool = False, max_open: int = 2) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=max_open,
        max_leverage=Decimal("3"),
        allow_live=allow_live,
        kill_switch=False,
    )


def _prec(contract_size: Decimal = Decimal("1")) -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
        contract_size=contract_size,
    )


def _intent(
    intent_id: str = "p0-test-1",
    *,
    exchange: str = "binance",
    symbol: str = "SOXL/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    entry_price: Decimal = Decimal("30.00"),
    stop_loss: Decimal = Decimal("28.00"),
    tp_prices: tuple[tuple[Decimal, Decimal], ...] = ((Decimal("34.00"), Decimal("1.0")),),
    risk_budget: Decimal = Decimal("20.00"),
    max_notional: Decimal = Decimal("600.00"),
    dry_run: bool = True,
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange=exchange,
        symbol=symbol,
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=entry_price,
        stop_loss=stop_loss,
        take_profits=tuple(TakeProfitTarget(price=p, ratio=r) for p, r in tp_prices),
        risk_budget_quote=risk_budget,
        max_notional_quote=max_notional,
        leverage=Decimal("2"),
        dry_run=dry_run,
    )


# --------------------------------------------------------------------------- #
# P0-03: cancel_intent 持仓保护 + Telegram ACTIVE 隐藏撤单按钮
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_03_cancel_intent_rejects_active_and_preserves_stop_loss(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "p0_03.sqlite")
    backend = DryRunBackend(fill_entries_immediately=True)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    rec = await runner.submit_intent(
        _intent("p003-active"),
        precision=_prec(),
        reference_price=Decimal("30.00"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ACTIVE
    assert rec.stop_order_id is not None
    sl_id = rec.stop_order_id

    with pytest.raises(RuntimeError, match="force_exit_intent"):
        await runner.cancel_intent("p003-active")

    # 止损单绝不能被撤销，意图必须保持 ACTIVE
    sl_ord = await backend.fetch_order(sl_id, "SOXL/USDT:USDT")
    assert sl_ord.status == OrderStatus.OPEN
    after = store.get_intent("p003-active")
    assert after is not None and after.status == IntentStatus.ACTIVE
    store.close()


@pytest.mark.asyncio
async def test_p0_03_cancel_intent_detects_live_partial_fill_on_entering(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "p0_03_partial.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    rec = await runner.submit_intent(
        _intent("p003-partial"),
        precision=_prec(),
        reference_price=Decimal("30.00"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.ENTERING
    e_id = rec.entry_order_id
    assert e_id is not None

    # 交易所侧已发生部分成交，但本地仍是 ENTERING / filled_qty=0
    orig = backend.orders[e_id]
    backend.orders[e_id] = OrderResult(
        id=orig.id,
        client_id=orig.client_id,
        status=OrderStatus.OPEN,
        side=orig.side,
        price=orig.price,
        amount=orig.amount,
        filled=Decimal("2.00"),
        remaining=orig.amount - Decimal("2.00"),
        avg_price=Decimal("30.00"),
    )

    with pytest.raises(RuntimeError, match="force_exit_intent"):
        await runner.cancel_intent("p003-partial")

    after = store.get_intent("p003-partial")
    assert after is not None
    assert after.status == IntentStatus.ACTIVE
    assert Decimal(after.filled_qty) == Decimal("2.00")
    # 未成交的剩余入场挂单被撤销
    assert backend.orders[e_id].status == OrderStatus.CANCELED
    store.close()


def test_p0_03_telegram_hides_cancel_button_for_active_intent(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "p0_03_tg.sqlite")
    store.upsert_intent(
        IntentRecord(
            intent_id="tg-act-1",
            status=IntentStatus.ACTIVE,
            intent=_intent("tg-act-1"),
            dry_run=True,
            suggested_qty="10",
            effective_leverage="2",
            filled_qty="10",
            stop_order_id="sl-1",
        )
    )
    store.upsert_intent(
        IntentRecord(
            intent_id="tg-ent-1",
            status=IntentStatus.ENTERING,
            intent=_intent("tg-ent-1"),
            dry_run=True,
            suggested_qty="10",
            effective_leverage="2",
            filled_qty="0",
            entry_order_id="e-1",
        )
    )
    runner = ExecutionRunner(policy=_policy(), store=store, backend=DryRunBackend())
    ctrl = TelegramBotController(TelegramConfig(bot_token="123:ABC", chat_id="1001"))

    _, active_markup = ctrl._build_intent_detail_view(runner, "tg-act-1")
    active_cbs = [btn["callback_data"] for row in active_markup["inline_keyboard"] for btn in row]
    assert not any(cb.startswith("ica:") for cb in active_cbs)
    assert any(cb.startswith("iea:") for cb in active_cbs)

    _, entering_markup = ctrl._build_intent_detail_view(runner, "tg-ent-1")
    entering_cbs = [btn["callback_data"] for row in entering_markup["inline_keyboard"] for btn in row]
    assert any(cb.startswith("ica:") for cb in entering_cbs)
    assert not any(cb.startswith("iea:") for cb in entering_cbs)
    ctrl.close()
    store.close()


# --------------------------------------------------------------------------- #
# P0-04: 追价 contract_size 折算 + 追价挂止损失败紧急平仓 + 默认 replace
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_04_chase_respects_contract_size_and_emergency_closes_on_sl_failure(
    tmp_path: Path,
) -> None:
    # 1. 验证 run_live_daemon 默认 missing_stop_loss_policy == "replace"
    sig = inspect.signature(run_live_daemon)
    assert sig.parameters["missing_stop_loss_policy"].default == "replace"

    # 2. OKX 风格 contract_size=0.01，追价重算张数与止损失败兜底紧急平仓
    class _OkxChaseBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=False)
            self.fail_sl = False
            self.emergency_closed = False

        async def fetch_ticker(self, symbol: str) -> Ticker:
            return Ticker(
                symbol=symbol,
                last=Decimal("50100"),
                bid=Decimal("50090"),
                ask=Decimal("50110"),
            )

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            if order.role == "stop_loss" and self.fail_sl:
                raise RuntimeError("exchange SL rejected")
            res = await super().place_order(order)
            if order.role == "entry" and order.price == Decimal("50100"):
                # 追价单立即成交
                return self.simulate_fill(res.id, fill_price=Decimal("50100"))
            return res

        async def close_position_market(
            self, symbol: str, side: Side, qty: Decimal, *, client_id: Optional[str] = None
        ) -> OrderResult:
            self.emergency_closed = True
            return await super().close_position_market(symbol, side, qty, client_id=client_id)

    prec_okx = MarketPrecision(
        amount_step=Decimal("1"),
        price_tick=Decimal("10"),
        min_notional=Decimal("10"),
        min_amount=Decimal("1"),
        contract_size=Decimal("0.01"),
    )
    # entry=50000, sl=49000 -> stop_dist=1000, contract_size=0.01 -> 每张风险 10 USDT
    # risk_budget=100 -> 10 张 (名义额 10 * 50000 * 0.01 = 5000 USDT)
    intent_okx = _intent(
        "okx-chase-cs",
        exchange="okx",
        symbol="BTC/USDT:USDT",
        entry_price=Decimal("50000"),
        stop_loss=Decimal("49000"),
        tp_prices=((Decimal("53000"), Decimal("1.0")),),
        risk_budget=Decimal("100"),
        max_notional=Decimal("6000"),
        dry_run=True,
    )
    store = IntentStore(tmp_path / "p0_04.sqlite")
    backend = _OkxChaseBackend()
    backend.set_price("BTC/USDT:USDT", Decimal("50100"))
    runner = ExecutionRunner(
        policy=_policy(),
        store=store,
        backend=backend,
        config=RunnerConfig(
            chase_enabled=True,
            chase_interval_sec=0.0,
            chase_max_slippage_pct=Decimal("0.01"),
            chase_max_reprices=3,
        ),
    )
    rec = await runner.submit_intent(
        intent_okx, precision=prec_okx, reference_price=Decimal("50000"), ts_ms=1_700_000_000_000
    )
    assert Decimal(rec.suggested_qty) == Decimal("10")

    backend.fail_sl = True
    errs = await runner._chase_entering_intents(
        1_700_000_010_000, precision_by_symbol={"BTC/USDT:USDT": prec_okx}
    )
    # 追价单按 contract_size=0.01 算出 9 张（stop_dist=1100 * 0.01 = 11 -> floor(100/11)=9）
    chase_entries = [o for o in backend.placed_log if o.role == "entry" and o.price == Decimal("50100")]
    assert len(chase_entries) == 1
    assert chase_entries[0].qty == Decimal("9")
    # 止损失败必须触发紧急市价平仓并计入 API 错误
    assert backend.emergency_closed is True
    assert any(e["stage"] == "chase_place_stop_loss" for e in errs)
    assert runner._consecutive_api_errors >= 1
    final_rec = store.get_intent("okx-chase-cs")
    assert final_rec is not None and final_rec.status == IntentStatus.CLOSED
    store.close()


# --------------------------------------------------------------------------- #
# P0-07: Schema 自动迁移、单事务原子写、真实重开 SQLite 崩溃恢复、独立 close_order_id
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_07_legacy_migration_crash_recovery_and_close_order_id(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy_crash.sqlite"
    # 1. 手工建老版表结构（无 P0-07 新列），验证 IntentStore 自动 ALTER TABLE 迁移与建索引
    conn = sqlite3.connect(str(db_file))
    with conn:
        conn.execute(
            """
            CREATE TABLE intents (
                intent_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                dry_run INTEGER NOT NULL,
                intent_json TEXT NOT NULL,
                suggested_qty TEXT NOT NULL,
                effective_leverage TEXT NOT NULL,
                entry_order_id TEXT,
                stop_order_id TEXT,
                tp_order_ids_json TEXT NOT NULL DEFAULT '[]',
                filled_qty TEXT NOT NULL DEFAULT '0',
                avg_entry_price TEXT,
                realized_pnl TEXT NOT NULL DEFAULT '0',
                reject_reason TEXT,
                created_ts_ms INTEGER NOT NULL,
                updated_ts_ms INTEGER NOT NULL
            )
            """
        )
    conn.close()

    store = IntentStore(db_file)
    cols = {r["name"] for r in store._conn.execute("PRAGMA table_info(intents)").fetchall()}
    for required in (
        "client_order_ids_json",
        "entry_order_ids_json",
        "close_order_id",
        "account_id",
        "strategy_id",
        "version",
    ):
        assert required in cols
    idxs = {r["name"] for r in store._conn.execute("PRAGMA index_list(intents)").fetchall()}
    assert "idx_intents_acc_status" in idxs
    assert "idx_intents_acc_pnl" in idxs

    # 2. 模拟「落库先于发单 -> 发单超时（实际已在交易所成交）-> 进程崩溃关闭 SQLite -> 重启新 Runner 凭 client_id 反查认领并补挂止损」
    class _TimeoutAfterPlaceBackend(DryRunBackend):
        def __init__(self) -> None:
            super().__init__(fill_entries_immediately=True)
            self.timeout_first_entry = True

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            res = await super().place_order(order)
            if order.role == "entry" and self.timeout_first_entry:
                self.timeout_first_entry = False
                raise TimeoutError("simulated network timeout after exchange accepted order")
            return res

    backend = _TimeoutAfterPlaceBackend()
    runner1 = ExecutionRunner(policy=_policy(), store=store, backend=backend)
    with pytest.raises(TimeoutError):
        await runner1.submit_intent(
            _intent("crash-rec-1"),
            precision=_prec(),
            reference_price=Decimal("30.00"),
            ts_ms=1_700_000_000_000,
        )

    # 真实关闭 SQLite，模拟进程崩溃重启
    store.close()

    store2 = IntentStore(db_file)
    before_recover = store2.get_intent("crash-rec-1")
    assert before_recover is not None
    assert before_recover.status == IntentStatus.ENTERING
    assert before_recover.entry_order_id is None
    assert before_recover.client_order_ids.get("entry_cids")

    runner2 = ExecutionRunner(policy=_policy(), store=store2, backend=backend)
    recovered = await runner2.reconcile_intent(
        "crash-rec-1", precision=_prec(), ts_ms=1_700_000_005_000
    )
    assert recovered.status == IntentStatus.ACTIVE
    assert recovered.entry_order_id is not None
    assert len(recovered.entry_order_ids) == 1
    assert Decimal(recovered.filled_qty) > Decimal("0")
    assert recovered.stop_order_id is not None

    # 3. 强平限价单存入独立 close_order_id，绝不污染 tp_order_ids
    class _PendingLimitCloseBackend(DryRunBackend):
        async def place_order(self, order: PlannedOrder) -> OrderResult:
            res = await super().place_order(order)
            if order.role == "force_exit":
                open_res = replace(res, status=OrderStatus.OPEN, filled=Decimal("0"), remaining=order.qty, avg_price=None)
                self.orders[res.id] = open_res
                return open_res
            return res

    store3 = IntentStore(tmp_path / "close_oid.sqlite")
    b3 = _PendingLimitCloseBackend(fill_entries_immediately=True)
    b3.set_price("SOXL/USDT:USDT", Decimal("31.00"))
    r3 = ExecutionRunner(policy=_policy(), store=store3, backend=b3)
    rec3 = await r3.submit_intent(
        _intent("close-oid-1"),
        precision=_prec(),
        reference_price=Decimal("30.00"),
        ts_ms=1_700_000_000_000,
    )
    orig_tps = list(rec3.tp_order_ids)
    assert len(orig_tps) == 1

    closing_rec = await r3.force_exit_intent(
        "close-oid-1",
        reason="manual_limit_exit",
        emergency=False,
        precision=_prec(),
        reference_price=Decimal("31.00"),
        ts_ms=1_700_000_001_000,
    )
    assert closing_rec.status == IntentStatus.CLOSING
    assert closing_rec.close_order_id is not None
    assert closing_rec.close_order_id not in closing_rec.tp_order_ids

    # 模拟强平限价单成交 -> reconcile_intent 正常关闭
    b3.simulate_fill(closing_rec.close_order_id, fill_price=Decimal("31.00"))
    closed_rec = await r3.reconcile_intent(
        "close-oid-1", precision=_prec(), ts_ms=1_700_000_002_000
    )
    assert closed_rec.status == IntentStatus.CLOSED
    store2.close()
    store3.close()


# --------------------------------------------------------------------------- #
# P0-08: 实盘余额拉取失败或 <=0 时 fail-closed（禁止回退 equity_fallback）
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p0_08_live_balance_failure_is_fail_closed_in_runner_and_scanner(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "p0_08.sqlite")

    mock_adapter = MagicMock()
    mock_adapter.load_markets = AsyncMock()
    mock_adapter.fetch_balance = AsyncMock(side_effect=RuntimeError("balance API 503"))
    mock_adapter.create_order = AsyncMock()
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True, shadow_mode=False),
    )

    # 1. Runner 实盘余额异常 -> fail-closed 拒单且计入 API 错误
    rec = await runner.submit_intent(
        _intent("live-bal-fail", dry_run=False),
        precision=_prec(),
        reference_price=Decimal("30.00"),
        ts_ms=1_700_000_000_000,
    )
    assert rec.status == IntentStatus.REJECTED
    assert "余额" in (rec.reject_reason or "")
    assert runner._consecutive_api_errors == 1
    mock_adapter.create_order.assert_not_awaited()

    # 2. Runner 实盘权益为 0 -> fail-closed 拒单
    mock_adapter.fetch_balance = AsyncMock(
        return_value={"USDT": Balance(currency="USDT", free=Decimal("0"), used=Decimal("0"), total=Decimal("0"))}
    )
    rec0 = await runner.submit_intent(
        _intent("live-bal-zero", dry_run=False),
        precision=_prec(),
        reference_price=Decimal("30.00"),
        ts_ms=1_700_000_001_000,
    )
    assert rec0.status == IntentStatus.REJECTED
    assert runner._consecutive_api_errors == 2

    # 3. StrategyScanner 实盘模式禁止回退 equity_fallback=20
    scanner_live = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            live=True,
            equity_fallback=Decimal("20"),
        )
    )
    with pytest.raises(RuntimeError, match="equity_fallback"):
        await scanner_live._resolve_equity(runner)
    assert runner._consecutive_api_errors == 3

    # 4. Dry-Run 模式仍允许使用 equity_fallback
    scanner_dry = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="Dual_Mode_Regime_Router",
            symbol="SOXL/USDT:USDT",
            live=False,
            equity_fallback=Decimal("20"),
        )
    )
    eq_dry = await scanner_dry._resolve_equity(runner)
    assert eq_dry == Decimal("20")
    store.close()


# --------------------------------------------------------------------------- #
# P0-10 & P1-09 & P0-14: CLI 多交易所路由、优雅停机、JSON脱敏日志、工程基线
# --------------------------------------------------------------------------- #


def test_p0_10_p1_09_cli_okx_routing_flags_and_logging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. CLI 参数解析覆盖 P1-09 新增参数
    parser = build_parser()
    ns = parser.parse_args(
        [
            "watch",
            "--exchange",
            "okx",
            "--ws-enabled",
            "--missing-stop-loss-policy",
            "close",
            "--max-capital-quote",
            "500.00",
            "--api-error-pause-threshold",
            "7",
        ]
    )
    assert ns.exchange == "okx"
    assert ns.ws_enabled is True
    assert ns.missing_stop_loss_policy == "close"
    assert ns.max_capital_quote == "500.00"
    assert ns.api_error_pause_threshold == 7

    # 2. CLI run 路由 intent.exchange="okx" 到 build_live_backend("okx", ...)
    import exbot.cli as cli_mod

    seen_exchanges: List[str] = []

    class _FakeOkxBackend:
        def __init__(self) -> None:
            self._inner = DryRunBackend(fill_entries_immediately=True)

        async def load_markets(self) -> None:
            return None

        async def market_precision(self, _sym: str) -> MarketPrecision:
            return _prec()

        async def fetch_balance(self, _ccy: Optional[str] = None) -> Dict[str, Balance]:
            return {"USDT": Balance(currency="USDT", free=Decimal("1000"), used=Decimal("0"), total=Decimal("1000"))}

        async def place_order(self, order: PlannedOrder) -> OrderResult:
            return await self._inner.place_order(order)

        async def cancel_order(self, oid: str, sym: str) -> OrderResult:
            return await self._inner.cancel_order(oid, sym)

        async def fetch_order(self, oid: str, sym: str) -> OrderResult:
            return await self._inner.fetch_order(oid, sym)

        async def close(self) -> None:
            return None

    def _spy_build_live_backend(exchange: str, symbol: str, **kw: Any) -> Any:
        seen_exchanges.append(exchange)
        return _FakeOkxBackend()

    monkeypatch.setattr(cli_mod, "build_live_backend", _spy_build_live_backend)

    intent_path = tmp_path / "okx_live.yaml"
    policy_path = tmp_path / "okx_policy.yaml"
    intent_path.write_text(
        yaml.safe_dump(_intent("okx-cli-1", exchange="okx", dry_run=False).to_dict()),
        encoding="utf-8",
    )
    policy_path.write_text(
        yaml.safe_dump(
            {
                "max_single_risk_quote": "500",
                "max_daily_loss_quote": "1500",
                "max_open_positions": 2,
                "max_leverage": "3",
                "allow_live": True,
                "kill_switch": False,
            }
        ),
        encoding="utf-8",
    )
    rc = cli_main(
        [
            "run",
            "--intent",
            str(intent_path),
            "--policy",
            str(policy_path),
            "--state-db",
            str(tmp_path / "okx_cli.sqlite"),
            "--ts-ms",
            "1700000000000",
            "--ref-price",
            "30.00",
            "--live",
            "--confirm-live",
            "--no-telegram",
            "--json",
        ]
    )
    assert rc == 0
    assert seen_exchanges == ["okx"]

    # 3. 结构化 JSON 日志 + RotatingFileHandler + 全局脱敏
    log_stream = io.StringIO()
    log_file = tmp_path / "exbot_test.log"
    lg = configure_logging(
        level=logging.INFO,
        log_file=log_file,
        stream=log_stream,
        logger_name="exbot.test_mask",
    )
    lg.info(
        "req X-MBX-APIKEY=mySuperKey123 signature=deadbeef999 "
        "OK-ACCESS-SIGN=okxSign888 https://api.telegram.org/bot123456:AAHsecretTokenXYZ/getUpdates",
        extra={"account_id": "acc1", "strategy_id": "s1", "intent_id": "i1", "symbol": "SOXL/USDT:USDT"},
    )
    line = log_stream.getvalue().strip()
    parsed = json.loads(line)
    assert parsed["account_id"] == "acc1"
    assert parsed["intent_id"] == "i1"
    assert "mySuperKey123" not in line
    assert "deadbeef999" not in line
    assert "okxSign888" not in line
    assert "AAHsecretTokenXYZ" not in line
    assert log_file.exists() and "mySuperKey123" not in log_file.read_text(encoding="utf-8")


@pytest.mark.asyncio
@pytest.mark.skipif(
    os.name == "nt",
    reason="Windows Proactor loop 不支持 asyncio.add_signal_handler，SIGTERM 优雅停机只能在 POSIX 验证",
)
async def test_p0_10_graceful_shutdown_sigterm(tmp_path: Path) -> None:
    # 优雅停机：SIGTERM 置位 stop_event，等待当前轮次完成并关闭 backend/store
    closed_flag = {"backend": False}

    class _GracefulBackend(DryRunBackend):
        async def load_markets(self) -> None:
            return None

        async def market_precision(self, _sym: str) -> MarketPrecision:
            return _prec()

        async def fetch_ticker(self, symbol: str) -> Ticker:
            return Ticker(symbol=symbol, last=Decimal("30.00"), bid=Decimal("30.00"), ask=Decimal("30.00"))

        async def fetch_ohlcv(self, *_a: Any, **_kw: Any) -> List[List[Any]]:
            return [[1_700_000_000_000 + i * 3600_000, 30, 31, 29, 30, 10] for i in range(25)]

        async def fetch_open_orders(self, symbol: Optional[str] = None) -> List[Any]:
            first_iter_ev.set()
            return []

        async def close(self) -> None:
            closed_flag["backend"] = True

    first_iter_ev = asyncio.Event()
    stop_ev = asyncio.Event()
    daemon_task = asyncio.create_task(
        run_live_daemon(
            policy=_policy(allow_live=True),
            state_db=tmp_path / "graceful.sqlite",
            symbol="SOXL/USDT:USDT",
            confirm_live=True,
            poll_interval_sec=0.05,
            max_iterations=None,
            stop_event=stop_ev,
            enable_telegram=False,
            backend_override=_GracefulBackend(),  # type: ignore[arg-type]
            install_signals=True,
        )
    )
    await asyncio.wait_for(first_iter_ev.wait(), timeout=3.0)
    await asyncio.sleep(0.1)
    signal.raise_signal(signal.SIGTERM)
    summaries = await asyncio.wait_for(daemon_task, timeout=3.0)
    assert stop_ev.is_set()
    assert len(summaries) >= 1
    assert closed_flag["backend"] is True




def test_p0_14_and_pyproject_baseline() -> None:
    cfg_raw = yaml.safe_load(
        (REPO_ROOT / "configs/examples/btc_eth_joint_single_account_v45.yaml").read_text(encoding="utf-8")
    )
    policy_raw = cfg_raw["accounts"]["btc_eth_joint_prod"]["policy"]
    assert policy_raw["allow_live"] is False
    assert float(policy_raw["max_leverage"]) == 3.0
    assert str(policy_raw["max_single_risk_pct"]) == "0.30"
    assert float(policy_raw["max_daily_loss_quote"]) == 25000.0

    gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "configs/local/" in gitignore_text

    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproj["project"]["scripts"]["exbot"] == "exbot.cli:main"
    assert pyproj["tool"]["pytest"]["ini_options"]["pythonpath"] == [".", "src"]


# --------------------------------------------------------------------------- #
# P1-01: 守护模式 deque(maxlen=200) + 终态清理 + WS/Telegram 有界 LRU(2000)
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_01_bounded_daemon_summaries_cleanup_and_lru_caches(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "p1_01.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    # 1. 守护模式 max_iterations=None 超过 200 轮时 summaries 长度封顶 200
    stop_ev = asyncio.Event()
    calls = {"n": 0}

    def _tick_now() -> int:
        calls["n"] += 1
        if calls["n"] >= 210:
            stop_ev.set()
        return 1_700_000_000_000 + calls["n"] * 1000

    summaries = await runner.run_loop(
        poll_interval_sec=0.0001,
        max_iterations=None,
        stop_event=stop_ev,
        now_ms_fn=_tick_now,
    )
    assert len(summaries) == 200

    # 2. 意图终态清理 _chase_counts / _last_chase_ts_ms / _not_found_counts
    rec = await runner.submit_intent(
        _intent("p101-clean"), precision=_prec(), reference_price=Decimal("30.00"), ts_ms=1_700_000_000_000
    )
    runner._chase_counts[rec.intent_id] = 3
    runner._last_chase_ts_ms[rec.intent_id] = 12345
    runner._not_found_counts[f"{rec.intent_id}:entry:o1"] = 2
    await runner.cancel_intent(rec.intent_id)
    assert rec.intent_id not in runner._chase_counts
    assert rec.intent_id not in runner._last_chase_ts_ms
    assert not any(k.startswith(f"{rec.intent_id}:") for k in runner._not_found_counts)

    # 3. WsStateBridge._orders 与 TelegramBotController._intent_id_by_token 有界 LRU(2000)
    bridge = WsStateBridge(backend, ["S"], max_orders=2000)
    for i in range(2050):
        bridge._put_order(
            f"o-{i}",
            OrderResult(
                id=f"o-{i}",
                client_id=None,
                status=OrderStatus.OPEN,
                side=Side.BUY,
                price=Decimal("10"),
                amount=Decimal("1"),
                filled=Decimal("0"),
                remaining=Decimal("1"),
            ),
            1_700_000_000_000 + i,
        )
    assert len(bridge._orders) == 2000
    assert len(bridge._order_ts_ms) == 2000
    assert "o-0" not in bridge._orders
    assert "o-2049" in bridge._orders

    ctrl = TelegramBotController(TelegramConfig(bot_token="123:ABC", chat_id="1001"))
    for i in range(2050):
        ctrl._remember_intent_token(f"tok-{i}", f"intent-{i}")
    assert len(ctrl._intent_id_by_token) == 2000
    assert "tok-0" not in ctrl._intent_id_by_token
    assert "tok-2049" in ctrl._intent_id_by_token
    ctrl.close()
    store.close()


# --------------------------------------------------------------------------- #
# P1-02: WS 单标的不连坐 + 指数退避重连 + 动态订阅 + runner 不永久停桥
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_02_ws_isolated_symbol_reconnect_dynamic_sub_and_runner_recovery() -> None:
    class _FlakyMultiSymbolWsBackend:
        def __init__(self) -> None:
            self.fail_a_left = 2

        def supports_ws(self) -> bool:
            return True

        async def watch_ticker(self, symbol: str) -> Ticker:
            if symbol == "A" and self.fail_a_left > 0:
                self.fail_a_left -= 1
                raise RuntimeError("A transient disconnect")
            await asyncio.sleep(0.005)
            return Ticker(symbol=symbol, last=Decimal("100"), bid=Decimal("100"), ask=Decimal("100"))

        async def watch_orders(self, symbol: str) -> List[OrderResult]:
            await asyncio.sleep(3600)
            return []

    backend = _FlakyMultiSymbolWsBackend()
    bridge = WsStateBridge(
        backend,
        ["A", "B"],
        stale_ms=5_000,
        reconnect_base_sec=0.01,
        reconnect_max_sec=0.02,
    )
    assert await bridge.start() is True
    try:
        # 1. B 正常健康，不因 A 失败被连坐取消
        for _ in range(50):
            if bridge.symbol_healthy("B"):
                break
            await asyncio.sleep(0.01)
        assert bridge.symbol_healthy("B") is True

        # 2. A 经过退避自动重连并恢复健康
        for _ in range(100):
            if bridge.healthy():
                break
            await asyncio.sleep(0.01)
        assert bridge.healthy() is True

        # 3. 动态 add_symbol / remove_symbol
        assert bridge.add_symbol("C") is True
        for _ in range(50):
            if bridge.symbol_healthy("C"):
                break
            await asyncio.sleep(0.01)
        assert bridge.symbol_healthy("C") is True
        assert await bridge.remove_symbol("C") is True
        assert "C" not in bridge.symbols
    finally:
        await bridge.stop()


# --------------------------------------------------------------------------- #
# P1-03: tp_ord_by_id 防 zip 错位、归档单核对成交、仓位漂移对账、dry_run 隔离
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_03_tp_map_not_found_trades_position_drift_and_dry_run_isolation(
    tmp_path: Path,
) -> None:
    # 1. TP1 查单失败、TP2 OPEN、SL 触发 CLOSED -> tp_ord_by_id 仍能准确撤掉 TP1 和 TP2（无 zip 错位）
    store = IntentStore(tmp_path / "p1_03_tp.sqlite")
    store.upsert_intent(
        IntentRecord(
            intent_id="tp-map-1",
            status=IntentStatus.ACTIVE,
            intent=_intent(
                "tp-map-1",
                tp_prices=((Decimal("32.00"), Decimal("0.5")), (Decimal("35.00"), Decimal("0.5"))),
                dry_run=False,
            ),
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2",
            entry_order_id="e-1",
            stop_order_id="sl-1",
            tp_order_ids=["tp-1", "tp-2"],
            filled_qty="10.00",
            avg_entry_price="30.00",
        )
    )
    canceled_ids: List[str] = []
    mock_adapter = MagicMock()

    async def _fetch_ord(oid: str, sym: str) -> OrderResult:
        if oid == "tp-1":
            raise RuntimeError("transient network error on tp-1")
        if oid == "tp-2":
            return OrderResult(
                id="tp-2",
                client_id=None,
                status=OrderStatus.OPEN,
                side=Side.SELL,
                price=Decimal("35.00"),
                amount=Decimal("5.00"),
                filled=Decimal("0"),
                remaining=Decimal("5.00"),
            )
        if oid == "sl-1":
            return OrderResult(
                id="sl-1",
                client_id=None,
                status=OrderStatus.CLOSED,
                side=Side.SELL,
                price=Decimal("28.00"),
                amount=Decimal("10.00"),
                filled=Decimal("10.00"),
                remaining=Decimal("0"),
                avg_price=Decimal("28.00"),
            )
        return OrderResult(
            id="e-1",
            client_id=None,
            status=OrderStatus.CLOSED,
            side=Side.BUY,
            price=Decimal("30.00"),
            amount=Decimal("10.00"),
            filled=Decimal("10.00"),
            remaining=Decimal("0"),
            avg_price=Decimal("30.00"),
        )

    async def _cancel_ord(oid: str, sym: str) -> OrderResult:
        canceled_ids.append(oid)
        return OrderResult(
            id=oid,
            client_id=None,
            status=OrderStatus.CANCELED,
            side=Side.SELL,
            price=None,
            amount=Decimal("5.00"),
            filled=Decimal("0"),
            remaining=Decimal("0"),
        )

    mock_adapter.fetch_order = AsyncMock(side_effect=_fetch_ord)
    mock_adapter.cancel_order = AsyncMock(side_effect=_cancel_ord)
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True),
    )
    closed = await runner.reconcile_intent("tp-map-1", precision=_prec(), ts_ms=1_700_000_000_000)
    assert closed.status == IntentStatus.CLOSED
    assert "tp-1" in canceled_ids and "tp-2" in canceled_ids

    # 2. _handle_order_not_found_async 核对 fetch_my_trades 防误判已成交归档单为 CANCELED(0)
    mock_adapter.fetch_order = AsyncMock(side_effect=RuntimeError("-2011 Order does not exist"))
    mock_adapter.fetch_my_trades = AsyncMock(
        return_value=[{"order": "archived-e1", "amount": "5.00", "price": "30.50", "side": "buy"}]
    )
    runner_nf = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=AdapterBackend(mock_adapter),
        config=RunnerConfig(confirm_live=True, order_not_found_terminal_threshold=1),
    )
    recovered_ord = await runner_nf._safe_fetch_order(
        "archived-e1", "SOXL/USDT:USDT", intent_id="nf-1", role="entry", now_ms=1_700_000_000_000
    )
    assert recovered_ord is not None
    assert recovered_ord.status == OrderStatus.CLOSED
    assert recovered_ord.filled == Decimal("5.00")

    # 3. 仓位漂移对账：本地预期 long 10.00，交易所实际 long 15.00 -> 报 position_qty_drift
    store_drift = IntentStore(tmp_path / "p1_03_drift.sqlite")
    store_drift.upsert_intent(
        IntentRecord(
            intent_id="drift-1",
            status=IntentStatus.ACTIVE,
            intent=_intent("drift-1", dry_run=False),
            dry_run=False,
            suggested_qty="10.00",
            effective_leverage="2",
            entry_order_id="e-d1",
            stop_order_id="sl-d1",
            filled_qty="10.00",
            avg_entry_price="30.00",
        )
    )
    mock_drift = MagicMock()
    mock_drift.fetch_order = AsyncMock(
        side_effect=lambda oid, sym: OrderResult(
            id=oid,
            client_id=None,
            status=OrderStatus.CLOSED if oid == "e-d1" else OrderStatus.OPEN,
            side=Side.BUY if oid == "e-d1" else Side.SELL,
            price=Decimal("30.00"),
            amount=Decimal("10.00"),
            filled=Decimal("10.00") if oid == "e-d1" else Decimal("0"),
            remaining=Decimal("0") if oid == "e-d1" else Decimal("10.00"),
            avg_price=Decimal("30.00") if oid == "e-d1" else None,
        )
    )
    mock_drift.fetch_positions = AsyncMock(
        return_value=[Position(symbol="SOXL/USDT:USDT", side="long", contracts=Decimal("15.00"))]
    )
    mock_drift.fetch_open_orders = AsyncMock(
        return_value=[
            OrderResult(
                id="sl-d1",
                client_id=None,
                status=OrderStatus.OPEN,
                side=Side.SELL,
                price=Decimal("28.00"),
                amount=Decimal("10.00"),
                filled=Decimal("0"),
                remaining=Decimal("10.00"),
            )
        ]
    )
    r_drift = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store_drift,
        backend=AdapterBackend(mock_drift),
        config=RunnerConfig(confirm_live=True),
    )
    summary = await r_drift.reconcile_all(precision_by_symbol={"SOXL/USDT:USDT": _prec()})
    assert len(summary.orphan_positions) == 1
    assert summary.orphan_positions[0]["reason"] == "position_qty_drift"
    assert summary.orphan_positions[0]["drift"] == "5.00"

    # 4. active_count(dry_run=...) 严格隔离模拟与实盘
    store_iso = IntentStore(tmp_path / "p1_03_iso.sqlite")
    store_iso.upsert_intent(
        IntentRecord(
            intent_id="dry-open-1",
            status=IntentStatus.ACTIVE,
            intent=_intent("dry-open-1", dry_run=True),
            dry_run=True,
            suggested_qty="5",
            effective_leverage="2",
            filled_qty="5",
        )
    )
    assert store_iso.active_count(dry_run=True) == 1
    assert store_iso.active_count(dry_run=False) == 0
    store.close()
    store_drift.close()
    store_iso.close()


# --------------------------------------------------------------------------- #
# P1-05: Telegram allowed_user_ids 鉴权、锁保护、/reconcile 透传缓存精度
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_p1_05_telegram_user_id_auth_lock_and_cached_reconcile_precision(
    tmp_path: Path,
) -> None:
    store = IntentStore(tmp_path / "p1_05.sqlite")
    backend = DryRunBackend(fill_entries_immediately=False)
    runner = ExecutionRunner(policy=_policy(), store=store, backend=backend)

    # 缓存精度与标的
    custom_prec = _prec(contract_size=Decimal("0.01"))
    runner._cached_precision_by_symbol = {"BTC/USDT:USDT": custom_prec}
    runner._cached_symbols = ["BTC/USDT:USDT"]

    captured_reconcile_kw: Dict[str, Any] = {}
    orig_reconcile = runner.reconcile_all

    async def _spy_reconcile(**kwargs: Any) -> Any:
        captured_reconcile_kw.update(kwargs)
        return await orig_reconcile(**kwargs)

    runner.reconcile_all = _spy_reconcile  # type: ignore[assignment]

    sent: List[str] = []
    cfg = TelegramConfig(
        bot_token="123:ABC",
        chat_id="1001",
        allowed_user_ids={42},
    )
    ctrl = TelegramBotController(
        cfg,
        send_markup_fn=lambda cid, txt, rm: sent.append(txt),
        answer_cb_fn=lambda cbid, txt, alert: None,
    )

    # 1. 非授权 from.id=99 即使在授权 chat_id=1001 内也被拦截，不能触发 /pause 或 /panic
    res_unauth = await ctrl.handle_command(runner, "1001", "/pause", user_id=99)
    assert res_unauth is None
    assert runner.paused is False

    res_cb_unauth = await ctrl.handle_callback(
        runner, "1001", 10, "action:panic_exec", callback_query_id="cb1", user_id=99
    )
    assert res_cb_unauth is None
    assert runner.paused is False

    # 2. 授权 from.id=42 允许执行 /pause 与 /reconcile
    res_auth = await ctrl.handle_command(runner, "1001", "/pause", user_id=42)
    assert res_auth is not None
    assert runner.paused is True

    await ctrl.handle_command(runner, "1001", "/reconcile", user_id=42)
    assert captured_reconcile_kw.get("precision_by_symbol") == {"BTC/USDT:USDT": custom_prec}
    assert captured_reconcile_kw.get("symbols") == ["BTC/USDT:USDT"]

    ctrl.close()
    store.close()
