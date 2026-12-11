# -*- coding: utf-8 -*-
"""Shadow Paper Trading System M2 + M3 框架集成、安全锁与运维 CLI 测试。

覆盖：
1. intercept 模式向后兼容（默认 shadow_execution="intercept" 绝对拦截 + sl_failsafe 拦截 + 静态 shadow_equity）；
2. Fail-Closed 安全不变量：
   - shadow_execution="paper" 搭配非 PaperBackend 抛出 RuntimeError；
   - shadow_mode=False（实盘）搭配 PaperBackend 抛出 RuntimeError；
   - 非法 shadow_execution 枚举抛出 ValueError；
3. 封堵 dry_run=True 透传真实实盘 AdapterBackend 的高危陷阱（dry_run_on_live_backend_blocked）；
4. PaperBackend + ExecutionRunner + PersistentVirtualLedger 端到端闭环：
   - 限价入场成交 → 原生 SL/TP 挂单 → TP1 / SL 成交平仓 → PersistentVirtualLedger 0 漂移对账；
   - Stop-Limit 跳空未成交触发 80bp sl_failsafe → 模拟撤单 + 模拟紧急市价平仓 → 0 漂移对账；
5. StrategyScanner 动态模拟权益（反映 PaperBackend 已实现/未实现盈亏与费用，并受 max_capital_quote 封顶）；
6. HealthMetricsServer /healthz 与 Supervisor paper 指标上报；
7. CLI `exbot paper-status` 与 `exbot paper-reset`（含拒绝重置实盘与 intercept 账号）。
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from exbot.cli import EXIT_OK, EXIT_VALIDATION, main as cli_main


def _yaml_path(path: Any) -> str:
    """把路径规范成可安全嵌入 YAML 双引号标量的形式。

    Windows 下 ``C:\\Users\\...`` 的反斜杠会被 YAML 当成转义序列（``\\U`` / ``\\A`` ...），
    直接抛 ScannerError。统一转成正斜杠，Windows / Linux 均可解析。
    """
    return str(path).replace("\\", "/")
from exbot.health import HealthMetricsServer
from exbot.intent import (
    ExecutionMode,
    IntentStatus,
    TakeProfitTarget,
    TradeDirection,
    TradeIntent,
)
from exbot.live import runner_config_from_profile
from exbot.risk import AccountRiskPolicy
from exbot.runner import (
    AdapterBackend,
    DryRunBackend,
    ExecutionRunner,
    RunnerConfig,
)
from exbot.planner import PlannedOrder
from exbot.store import IntentRecord, IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.virtual_ledger import PersistentVirtualLedger
from exexec.accounts import AccountProfile
from exexec.models import (
    Balance,
    MarginMode,
    MarketPrecision,
    OrderResult,
    OrderStatus,
    Side,
    Ticker,
)


def _precision() -> MarketPrecision:
    return MarketPrecision(
        price_tick=Decimal("0.1"),
        amount_step=Decimal("0.001"),
        min_amount=Decimal("0.001"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )


def _policy(*, allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        allow_live=allow_live,
        max_leverage=Decimal("5"),
        max_single_risk_quote=Decimal("500"),
        max_open_positions=6,
        max_daily_loss_quote=Decimal("2000"),
    )


def _intent(
    intent_id: str = "paper_int_1",
    *,
    symbol: str = "BTC/USDT:USDT",
    direction: TradeDirection = TradeDirection.LONG,
    execution_mode: ExecutionMode = ExecutionMode.BRACKET,
    entry: Decimal = Decimal("50000"),
    sl: Decimal = Decimal("49000"),
    tp: Decimal = Decimal("52000"),
    dry_run: bool = False,
    strategy_id: str = "RBOT",
    account_id: str = "paper_acc",
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.CROSS,
        direction=direction,
        execution_mode=execution_mode,
        entry_price=entry,
        stop_loss=sl,
        take_profits=(TakeProfitTarget(price=tp, ratio=Decimal("1")),),
        risk_budget_quote=Decimal("100"),
        max_notional_quote=Decimal("5000"),
        leverage=Decimal("3"),
        dry_run=dry_run,
        account_id=account_id,
        strategy_id=strategy_id,
    )


class _FakeAdapter:
    """用于验证 dry_run=True 实盘陷阱的最小假适配器。"""

    def __init__(self, *, sandbox: bool) -> None:
        self.sandbox = sandbox
        self.exchange_id = "binance"
        self.place_order_calls = 0

    async def load_markets(self) -> Dict[str, Any]:
        return {}

    async def market_precision(self, symbol: str) -> MarketPrecision:
        return _precision()

    async def prepare_margin(self, symbol: str, mode: MarginMode, leverage: int) -> None:
        return None

    async def create_order(self, req: Any) -> OrderResult:
        self.place_order_calls += 1
        return OrderResult(
            id=f"live_ord_{self.place_order_calls}",
            client_id=req.client_id,
            symbol=req.symbol,
            side=req.side,
            order_type="limit",
            status=OrderStatus.OPEN,
            amount=req.qty,
            filled=Decimal("0"),
            remaining=req.qty,
            price=req.price,
            stop_price=None,
            reduce_only=req.reduce_only,
        )


class _StubMarketData:
    """可控行情源：用于驱动 PaperBackend 确定性撮合测试。"""

    def __init__(self, symbol: str = "BTC/USDT:USDT", price: Decimal = Decimal("50000")) -> None:
        self.symbol = symbol
        self.bid = price - Decimal("0.5")
        self.ask = price + Decimal("0.5")
        self.last = price
        self.mark = price
        self.ts_ms = 1_700_000_000_000
        self.precision = _precision()
        self.ohlcv_1m: List[List[Any]] = []
        self.funding_history: List[Dict[str, Any]] = []
        # 故意放一个非法私有方法，验证 ReadOnlyMarketDataProxy 拦截
        self.private_write_called = False

    def set_price(
        self,
        price: Decimal,
        *,
        bid: Optional[Decimal] = None,
        ask: Optional[Decimal] = None,
        mark: Optional[Decimal] = None,
        ts_ms: Optional[int] = None,
    ) -> None:
        self.last = price
        self.bid = bid if bid is not None else (price - Decimal("0.5"))
        self.ask = ask if ask is not None else (price + Decimal("0.5"))
        self.mark = mark if mark is not None else price
        if ts_ms is not None:
            self.ts_ms = ts_ms
        else:
            self.ts_ms += 1000

    async def load_markets(self) -> Dict[str, Any]:
        return {self.symbol: {"symbol": self.symbol}}

    async def market_precision(self, symbol: str) -> MarketPrecision:
        return self.precision

    async def fetch_ticker(self, symbol: str) -> Ticker:
        return Ticker(
            symbol=symbol,
            bid=self.bid,
            ask=self.ask,
            last=self.last,
            timestamp=self.ts_ms,
        )

    async def fetch_ohlcv(
        self, symbol: str, timeframe: str = "1m", limit: int = 10, since: Optional[int] = None
    ) -> List[List[Any]]:
        return list(self.ohlcv_1m)

    async def fetch_funding_rate_history(
        self, symbol: str, since: Optional[int] = None, limit: int = 10
    ) -> List[Dict[str, Any]]:
        return list(self.funding_history)

    async def place_order(self, *args: Any, **kwargs: Any) -> None:
        self.private_write_called = True
        raise AssertionError("Paper 模式绝不允许穿透调用底层 place_order")


class _StubPaperBackendMarker:
    """仅用于测试 Fail-Closed 不变量的轻量桩。"""

    is_paper_backend = True

    def status_summary(self) -> Dict[str, Any]:
        return {
            "equity": "10500.25",
            "open_positions_count": 1,
            "open_orders_count": 2,
        }


# --------------------------------------------------------------------------- #
# 1. Intercept 向后兼容与配置校验
# --------------------------------------------------------------------------- #


def test_intercept_mode_backward_compatibility(tmp_path: Path) -> None:
    audit_file = tmp_path / "shadow_audit.jsonl"
    cfg = RunnerConfig(shadow_mode=True, confirm_live=True, shadow_audit_path=str(audit_file))
    assert cfg.shadow_execution == "intercept"

    store = IntentStore(":memory:")
    backend = DryRunBackend()
    runner = ExecutionRunner(
        policy=_policy(allow_live=True),
        store=store,
        backend=backend,
        config=cfg,
        account_id="acc_shadow",
    )
    assert runner._is_paper_mode() is False
    assert runner._mode_tag() == "[SHADOW]"

    rec = asyncio.run(
        runner.submit_intent(
            _intent("int_intercept_1", dry_run=False),
            precision=_precision(),
            reference_price=Decimal("50000"),
            ts_ms=1_700_000_000_000,
        )
    )
    assert rec.status == IntentStatus.REJECTED
    assert "shadow_mode" in (rec.reject_reason or "")
    assert len(backend.orders) == 0

    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    assert lines[0]["event"] == "shadow_mode_intercepted"


def test_runner_config_and_profile_shadow_execution_validation() -> None:
    with pytest.raises(ValueError, match="shadow_execution"):
        RunnerConfig(shadow_mode=True, shadow_execution="invalid_mode")

    with pytest.raises(ValueError, match="shadow_execution"):
        StrategyScannerConfig(
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="BTC/USDT:USDT",
            shadow_execution="unknown",
        )

    prof = AccountProfile(
        account_id="paper_1",
        exchange="binance",
        environment="live",
        margin_mode=MarginMode.CROSS,
        leverage=3,
        runner={
            "shadow_mode": True,
            "shadow_execution": "paper",
            "shadow_audit_path": "logs/paper.jsonl",
            "paper": {"initial_equity": "10000"},
        },
    )
    rcfg = runner_config_from_profile(prof)
    assert rcfg.shadow_mode is True
    assert rcfg.shadow_execution == "paper"
    assert rcfg.paper_config == {"initial_equity": "10000"}
    # frozen dataclass 仍可安全哈希
    assert isinstance(hash(rcfg), int)


# --------------------------------------------------------------------------- #
# 2. Fail-Closed 安全锁
# --------------------------------------------------------------------------- #


def test_fail_closed_paper_mode_rejects_non_paper_backend() -> None:
    with pytest.raises(RuntimeError, match="PaperBackend"):
        ExecutionRunner(
            policy=_policy(allow_live=False),
            store=IntentStore(":memory:"),
            backend=DryRunBackend(),
            config=RunnerConfig(shadow_mode=True, shadow_execution="paper"),
        )

    live_adapter_backend = AdapterBackend(_FakeAdapter(sandbox=False))
    with pytest.raises(RuntimeError, match="PaperBackend"):
        ExecutionRunner(
            policy=_policy(allow_live=True),
            store=IntentStore(":memory:"),
            backend=live_adapter_backend,
            config=RunnerConfig(shadow_mode=True, shadow_execution="paper"),
        )


def test_fail_closed_live_mode_rejects_paper_backend() -> None:
    with pytest.raises(RuntimeError, match="PaperBackend"):
        ExecutionRunner(
            policy=_policy(allow_live=True),
            store=IntentStore(":memory:"),
            backend=_StubPaperBackendMarker(),  # type: ignore[arg-type]
            config=RunnerConfig(shadow_mode=False, confirm_live=True),
        )


# --------------------------------------------------------------------------- #
# 3. 封堵 dry_run=True 透传真实实盘 AdapterBackend 陷阱
# --------------------------------------------------------------------------- #


def test_dry_run_true_blocked_on_live_adapter_backend(tmp_path: Path) -> None:
    audit_file = tmp_path / "trap_audit.jsonl"
    fake_live = _FakeAdapter(sandbox=False)
    live_backend = AdapterBackend(fake_live)
    store = IntentStore(":memory:")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=live_backend,
        config=RunnerConfig(
            shadow_mode=True,
            shadow_execution="intercept",
            shadow_audit_path=str(audit_file),
        ),
    )

    rec = asyncio.run(
        runner.submit_intent(
            _intent("trap_int_1", dry_run=True),
            precision=_precision(),
            reference_price=Decimal("50000"),
            ts_ms=1_700_000_000_000,
        )
    )
    assert rec.status == IntentStatus.REJECTED
    assert "dry_run=True" in (rec.reject_reason or "")
    assert fake_live.place_order_calls == 0

    events = store.list_events("trap_int_1")
    assert any((ev.get("event_type") or ev.get("event")) == "dry_run_on_live_backend_blocked" for ev in events)
    lines = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(row.get("event") == "dry_run_on_live_backend_blocked" for row in lines)


def test_dry_run_true_still_allowed_on_sandbox_adapter_backend() -> None:
    fake_sb = _FakeAdapter(sandbox=True)
    sb_backend = AdapterBackend(fake_sb)
    store = IntentStore(":memory:")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=sb_backend,
        config=RunnerConfig(shadow_mode=True, shadow_execution="intercept"),
    )
    rec = asyncio.run(
        runner.submit_intent(
            _intent("sb_int_1", dry_run=True),
            precision=_precision(),
            reference_price=Decimal("50000"),
            ts_ms=1_700_000_000_000,
        )
    )
    assert rec.status != IntentStatus.REJECTED
    assert fake_sb.place_order_calls >= 1


# --------------------------------------------------------------------------- #
# 4. HealthMetricsServer & Supervisor paper 指标
# --------------------------------------------------------------------------- #


def test_health_server_exposes_optional_paper_metrics() -> None:
    hs = HealthMetricsServer(port=0)
    hs.set_account_status(
        "paper_acc",
        "ok",
        exchange="binance",
        execution_mode="paper",
        paper_equity=Decimal("10250.50"),
        paper_open_positions=2,
        paper_open_orders=4,
    )
    code, payload = asyncio.run(hs.evaluate_health())
    assert code == 200
    acc = payload["accounts"]["paper_acc"]
    assert acc["execution_mode"] == "paper"
    assert acc["paper_equity"] == "10250.50"
    assert acc["paper_open_positions"] == 2
    assert acc["paper_open_orders"] == 4


# --------------------------------------------------------------------------- #
# 5. PaperBackend + ExecutionRunner + PersistentVirtualLedger 端到端闭环
# --------------------------------------------------------------------------- #


def _build_paper_backend(
    tmp_path: Path,
    md: _StubMarketData,
    *,
    account_id: str = "paper_acc",
    initial_equity: str = "10000",
    hedge_mode: bool = False,
    audit_path: Optional[Path] = None,
) -> Any:
    from exbot.paper_backend import PaperBackend, PaperConfig, ReadOnlyMarketDataProxy

    state_path = tmp_path / f"paper_exchange_{account_id}.json"
    cfg = PaperConfig.from_mapping(
        {
            "initial_equity": initial_equity,
            "maker_fee_rate": "0.0002",
            "taker_fee_rate": "0.0005",
            "taker_slippage_bps": "3",
            "stop_slippage_bps": "5",
            "enable_intrabar_fill": False,
            "enable_funding": False,
            "state_path": str(state_path),
        },
        default_state_path=str(state_path),
        default_audit_path=str(audit_path) if audit_path else None,
        default_leverage=3,
    )
    proxy = ReadOnlyMarketDataProxy(md)
    return PaperBackend(
        proxy,
        account_id=account_id,
        exchange="binance",
        hedge_mode=hedge_mode,
        config=cfg,
        clock_ms_fn=lambda: md.ts_ms,
    )


def test_e2e_paper_lifecycle_limit_fill_tp_close_and_virtual_ledger_reconcile(
    tmp_path: Path,
) -> None:
    md = _StubMarketData(price=Decimal("50100"))
    audit_file = tmp_path / "paper_audit.jsonl"
    paper_backend = _build_paper_backend(tmp_path, md, audit_path=audit_file)
    assert not hasattr(paper_backend, "_adapter")
    assert not hasattr(paper_backend, "adapter")

    vledger = PersistentVirtualLedger(
        state_path=tmp_path / "virtual_ledger.json",
        symbol="BTC/USDT:USDT",
    )
    store = IntentStore(":memory:")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=paper_backend,
        config=RunnerConfig(
            shadow_mode=True,
            shadow_execution="paper",
            confirm_live=False,
            shadow_audit_path=str(audit_file),
            chase_enabled=False,
        ),
        account_id="paper_acc",
        virtual_ledger=vledger,
    )
    assert runner._is_paper_mode() is True
    assert runner._mode_tag() == "[PAPER]"

    prec = _precision()
    # 1. 提交限价挂单（entry=50000 < ask=50100.5 -> OPEN 挂单）
    intent = _intent(
        "paper_tp_1",
        execution_mode=ExecutionMode.BRACKET,
        entry=Decimal("50000"),
        sl=Decimal("49000"),
        tp=Decimal("52000"),
        dry_run=False,
    )
    rec = asyncio.run(
        runner.submit_intent(
            intent,
            precision=prec,
            reference_price=Decimal("50100"),
            ts_ms=md.ts_ms,
            equity_quote=Decimal("10000"),
        )
    )
    assert rec.status in (IntentStatus.ENTERING, IntentStatus.ACTIVE)
    assert md.private_write_called is False

    # 校验审计日志包含 paper_intent_accepted
    audit_rows = [
        json.loads(line)
        for line in audit_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(r.get("event") == "paper_intent_accepted" for r in audit_rows)

    # 2. 价格触及 50000 限价成交 → 对账挂出 SL & TP → PersistentVirtualLedger 0 漂移
    md.set_price(Decimal("49990"), bid=Decimal("49989"), ask=Decimal("49991"))
    asyncio.run(paper_backend.fetch_ticker("BTC/USDT:USDT"))
    rec = asyncio.run(runner.reconcile_intent(rec.intent_id, precision=prec, ts_ms=md.ts_ms))
    assert rec.status == IntentStatus.ACTIVE
    assert rec.stop_order_id is not None

    exch_positions = asyncio.run(paper_backend.fetch_positions("BTC/USDT:USDT"))
    rep_open = vledger.reconcile_with_exchange(
        exch_positions, hedge_mode=False, amount_step=prec.amount_step
    )
    assert rep_open.ok, f"开仓后虚拟账本应与 PaperBackend 0 漂移: {rep_open}"

    # 3. 价格上涨触发 TP (52000) 成交 → 意图关闭 → PersistentVirtualLedger 0 漂移，净值增长
    md.set_price(Decimal("52100"), bid=Decimal("52099"), ask=Decimal("52101"))
    asyncio.run(paper_backend.fetch_ticker("BTC/USDT:USDT"))
    rec = asyncio.run(runner.reconcile_intent(rec.intent_id, precision=prec, ts_ms=md.ts_ms))
    assert rec.status == IntentStatus.CLOSED

    exch_positions_after = asyncio.run(paper_backend.fetch_positions("BTC/USDT:USDT"))
    rep_closed = vledger.reconcile_with_exchange(
        exch_positions_after, hedge_mode=False, amount_step=prec.amount_step
    )
    assert rep_closed.ok, f"平仓后虚拟账本应与 PaperBackend 0 漂移: {rep_closed}"

    bal = asyncio.run(paper_backend.fetch_balance("USDT"))
    assert bal["USDT"].total > Decimal("10000")


def test_e2e_paper_sl_failsafe_80bp_market_close(tmp_path: Path) -> None:
    md = _StubMarketData(price=Decimal("50000"))
    audit_file = tmp_path / "paper_failsafe_audit.jsonl"
    paper_backend = _build_paper_backend(tmp_path, md, audit_path=audit_file)

    vledger = PersistentVirtualLedger(
        state_path=tmp_path / "virtual_ledger_fs.json",
        symbol="BTC/USDT:USDT",
    )
    store = IntentStore(":memory:")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=paper_backend,
        config=RunnerConfig(
            shadow_mode=True,
            shadow_execution="paper",
            confirm_live=False,
            shadow_audit_path=str(audit_file),
            stop_limit_failsafe_pct=Decimal("0.008"),
            stop_limit_slippage_pct=Decimal("0.002"),
            chase_enabled=False,
        ),
        account_id="paper_acc",
        virtual_ledger=vledger,
    )

    prec = _precision()
    # 市价入场，立即成交并挂载 Stop-Limit（stop=49000, limit≈48902）
    intent = _intent(
        "paper_fs_1",
        execution_mode=ExecutionMode.MARKET,
        entry=Decimal("50000"),
        sl=Decimal("49000"),
        tp=Decimal("52000"),
        dry_run=False,
    )
    rec = asyncio.run(
        runner.submit_intent(
            intent,
            precision=prec,
            reference_price=Decimal("50000"),
            ts_ms=md.ts_ms,
            equity_quote=Decimal("10000"),
        )
    )
    rec = asyncio.run(runner.reconcile_intent(rec.intent_id, precision=prec, ts_ms=md.ts_ms))
    assert rec.status == IntentStatus.ACTIVE
    assert rec.stop_order_id is not None

    # 价格瞬间跳空击穿 hard_sl * (1 - 0.008) = 48608，且远低于 stop_limit 限价（~48902），
    # 令 Stop-Limit 触发后保持 OPEN 未成交，从而触发 80bp sl_failsafe 紧急市价平仓
    gap_px = Decimal("48000")
    md.set_price(gap_px, bid=gap_px - Decimal("1"), ask=gap_px + Decimal("1"), mark=gap_px)
    asyncio.run(paper_backend.fetch_ticker("BTC/USDT:USDT"))

    rec = asyncio.run(
        runner.reconcile_intent(
            rec.intent_id,
            precision=prec,
            ts_ms=md.ts_ms,
        )
    )
    assert rec.status == IntentStatus.CLOSED

    events = store.list_events(rec.intent_id)
    ev_types = {(ev.get("event_type") or ev.get("event")) for ev in events}
    assert "sl_failsafe_paper_executed" in ev_types
    assert "sl_failsafe_shadow_intercepted" not in ev_types

    exch_positions_after = asyncio.run(paper_backend.fetch_positions("BTC/USDT:USDT"))
    rep_after = vledger.reconcile_with_exchange(
        exch_positions_after, hedge_mode=False, amount_step=prec.amount_step
    )
    assert rep_after.ok, f"Failsafe 平仓后虚拟账本应与 PaperBackend 0 漂移: {rep_after}"

    bal = asyncio.run(paper_backend.fetch_balance("USDT"))
    assert bal["USDT"].total < Decimal("10000")


# --------------------------------------------------------------------------- #
# 6. StrategyScanner 动态模拟权益
# --------------------------------------------------------------------------- #


def test_strategy_scanner_dynamic_paper_equity_and_cap(tmp_path: Path) -> None:
    md = _StubMarketData(price=Decimal("50000"))
    paper_backend = _build_paper_backend(tmp_path, md, initial_equity="10000")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=IntentStore(":memory:"),
        backend=paper_backend,
        config=RunnerConfig(shadow_mode=True, shadow_execution="paper"),
        account_id="paper_acc",
    )

    sc_paper = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="BTC/USDT:USDT",
            live=True,
            shadow=True,
            shadow_execution="paper",
            shadow_equity=Decimal("10000"),
            enable_funding=False,
        )
    )
    eq_initial = asyncio.run(sc_paper._resolve_equity(runner))
    assert eq_initial == Decimal("10000")

    # 开仓并让价格上涨，验证动态权益随 PaperBackend 未实现盈亏实时变化
    prec = _precision()
    rec = asyncio.run(
        runner.submit_intent(
            _intent("paper_eq_1", execution_mode=ExecutionMode.MARKET, dry_run=False),
            precision=prec,
            reference_price=Decimal("50000"),
            ts_ms=md.ts_ms,
            equity_quote=Decimal("10000"),
        )
    )
    assert rec.status == IntentStatus.ACTIVE

    md.set_price(Decimal("55000"), bid=Decimal("54999"), ask=Decimal("55001"), mark=Decimal("55000"))
    asyncio.run(paper_backend.fetch_ticker("BTC/USDT:USDT"))
    eq_after_rally = asyncio.run(sc_paper._resolve_equity(runner))
    assert eq_after_rally > Decimal("10000")

    # 受 max_capital_quote 封顶
    sc_capped = StrategyScanner(
        StrategyScannerConfig(
            strategy_name="BBSS_C1_4hEMA50_Gate",
            symbol="BTC/USDT:USDT",
            live=True,
            shadow=True,
            shadow_execution="paper",
            shadow_equity=Decimal("10000"),
            max_capital_quote=Decimal("8000"),
            enable_funding=False,
        )
    )
    assert asyncio.run(sc_capped._resolve_equity(runner)) == Decimal("8000")


# --------------------------------------------------------------------------- #
# 7. CLI `paper-status` & `paper-reset`
# --------------------------------------------------------------------------- #


def test_cli_paper_status_and_paper_reset_safety(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    paper_state_file = state_dir / "paper_exchange_paper_acc.json"

    md = _StubMarketData(price=Decimal("50000"))
    pb = _build_paper_backend(
        state_dir,
        md,
        account_id="paper_acc",
        initial_equity="10000",
    )
    pb.save_state()
    assert paper_state_file.is_file()

    accounts_yaml = tmp_path / "accounts.yaml"
    accounts_yaml.write_text(
        f"""
accounts:
  paper_acc:
    exchange: binance
    environment: live
    margin_mode: cross
    hedge_mode: true
    leverage: 3
    runner:
      shadow_mode: true
      shadow_execution: paper
      paper:
        initial_equity: "10000"
        state_path: "{_yaml_path(paper_state_file)}"
  intercept_acc:
    exchange: binance
    environment: live
    margin_mode: cross
    leverage: 2
    runner:
      shadow_mode: true
      shadow_execution: intercept
  live_acc:
    exchange: binance
    environment: live
    margin_mode: cross
    leverage: 2
    policy:
      allow_live: true
    runner:
      shadow_mode: false
      confirm_live: true
""",
        encoding="utf-8",
    )

    # 1. paper-status --json
    rc = cli_main(
        [
            "paper-status",
            "--accounts-config",
            str(accounts_yaml),
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc == EXIT_OK
    out = json.loads(capsys.readouterr().out)
    assert out["command"] == "paper-status"
    assert out["count"] == 1
    acc_row = out["accounts"][0]
    assert acc_row["account_id"] == "paper_acc"
    assert acc_row["exists"] is True
    assert Decimal(str(acc_row["initial_equity"])) == Decimal("10000")

    # 2. paper-reset 拒绝无 --confirm
    rc_no_confirm = cli_main(
        [
            "paper-reset",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "paper_acc",
            "--equity",
            "25000",
            "--state-dir",
            str(state_dir),
        ]
    )
    assert rc_no_confirm == EXIT_VALIDATION
    capsys.readouterr()

    # 3. paper-reset 拒绝实盘账号
    rc_live = cli_main(
        [
            "paper-reset",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "live_acc",
            "--equity",
            "25000",
            "--confirm",
            "--state-dir",
            str(state_dir),
        ]
    )
    assert rc_live == EXIT_VALIDATION
    capsys.readouterr()

    # 4. paper-reset 拒绝 intercept 账号
    rc_intercept = cli_main(
        [
            "paper-reset",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "intercept_acc",
            "--equity",
            "25000",
            "--confirm",
            "--state-dir",
            str(state_dir),
        ]
    )
    assert rc_intercept == EXIT_VALIDATION
    capsys.readouterr()

    # 5. paper-reset 成功重置 paper_acc 并备份旧状态文件
    rc_reset = cli_main(
        [
            "paper-reset",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "paper_acc",
            "--equity",
            "25000",
            "--confirm",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc_reset == EXIT_OK
    reset_out = json.loads(capsys.readouterr().out)
    assert reset_out["command"] == "paper-reset"
    assert Decimal(reset_out["initial_equity"]) == Decimal("25000")

    # 再次查询 paper-status 验证新本金已生效
    rc_after = cli_main(
        [
            "paper-status",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "paper_acc",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc_after == EXIT_OK
    after_out = json.loads(capsys.readouterr().out)
    assert Decimal(str(after_out["accounts"][0]["initial_equity"])) == Decimal("25000")


# --------------------------------------------------------------------------- #
# 8. 审查回归测试：MAJOR 3（优雅停机刷盘）/ MINOR 4（字符串 "false"）/ MINOR 3（reset 参数透传）
# --------------------------------------------------------------------------- #


def test_minor4_multi_account_daemon_string_false_shadow_mode_enforces_live_gate(
    tmp_path: Path,
) -> None:
    """MINOR 4: runner.shadow_mode='false' 字符串必须解析为 False，触发实盘 PermissionError 门控。"""
    from exbot.live import run_multi_account_daemon
    from exexec.accounts import AccountRegistry

    accounts_yaml = tmp_path / "accounts_str_false.yaml"
    accounts_yaml.write_text(
        """
accounts:
  live_str_false:
    exchange: binance
    environment: live
    margin_mode: cross
    leverage: 2
    policy:
      allow_live: false
    runner:
      shadow_mode: "false"
""",
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies_empty.yaml"
    strategies_yaml.write_text("strategies: []\n", encoding="utf-8")

    registry = AccountRegistry.from_yaml(accounts_yaml)

    class _DummyRouter:
        def get_backend(self, acc_id: str, *, expect_sandbox: bool = False) -> Any:
            raise AssertionError("应在 get_backend 之前被 PermissionError 拦截")

        async def close_all(self) -> None:
            return None

    with pytest.raises(PermissionError, match="live_str_false"):
        asyncio.run(
            run_multi_account_daemon(
                accounts_config=registry,
                strategies_config=strategies_yaml,
                state_db=str(tmp_path / "state.sqlite"),
                audit_state_dir=str(tmp_path / "state"),
                live=False,
                confirm_live=False,
                max_iterations=1,
                install_signals=False,
                router_override=_DummyRouter(),
            )
        )


def test_major3_multi_account_daemon_flushes_paper_state_on_shutdown(
    tmp_path: Path,
) -> None:
    """MAJOR 3: run_multi_account_daemon 优雅停机时必须在 router.close_all() 前调用 PaperBackend.save_state()。"""
    from exbot.live import run_multi_account_daemon
    from exexec.accounts import AccountRegistry

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    paper_state_file = state_dir / "paper_exchange_paper_flush.json"

    accounts_yaml = tmp_path / "accounts_paper_flush.yaml"
    accounts_yaml.write_text(
        f"""
accounts:
  paper_flush:
    exchange: binance
    environment: live
    margin_mode: cross
    leverage: 3
    runner:
      shadow_mode: true
      shadow_execution: paper
      paper:
        initial_equity: "10000"
        state_path: "{_yaml_path(paper_state_file)}"
""",
        encoding="utf-8",
    )
    strategies_yaml = tmp_path / "strategies_empty.yaml"
    strategies_yaml.write_text("strategies: []\n", encoding="utf-8")
    registry = AccountRegistry.from_yaml(accounts_yaml)

    md = _StubMarketData(price=Decimal("50000"))
    pb = _build_paper_backend(
        state_dir,
        md,
        account_id="paper_flush",
        initial_equity="10000",
    )

    call_order: List[str] = []
    orig_save_state = pb.save_state

    def _tracked_save_state() -> None:
        call_order.append("save_state")
        orig_save_state()

    pb.save_state = _tracked_save_state  # type: ignore[method-assign]

    class _PaperRouter:
        def get_backend(self, acc_id: str, *, expect_sandbox: bool = False) -> Any:
            assert acc_id == "paper_flush"
            return pb

        async def close_all(self) -> None:
            call_order.append("close_all")

    stop_ev = asyncio.Event()
    stop_ev.set()

    asyncio.run(
        run_multi_account_daemon(
            accounts_config=registry,
            strategies_config=strategies_yaml,
            state_db=str(tmp_path / "state.sqlite"),
            audit_state_dir=str(state_dir),
            live=False,
            confirm_live=False,
            max_iterations=1,
            stop_event=stop_ev,
            install_signals=False,
            router_override=_PaperRouter(),
        )
    )

    assert "save_state" in call_order
    assert "close_all" in call_order
    assert call_order.index("save_state") < call_order.index("close_all")
    assert paper_state_file.is_file()


def test_minor3_cli_paper_reset_passes_exchange_and_quote_currency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """MINOR 3: paper-reset 透传 exchange 与 quote_currency（缺省 USDT）至 reset_paper_state_file。"""
    import exbot.paper_backend as pb_mod

    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    okx_state = state_dir / "paper_exchange_okx_paper.json"
    default_state = state_dir / "paper_exchange_binance_paper.json"

    accounts_yaml = tmp_path / "accounts_reset_params.yaml"
    accounts_yaml.write_text(
        f"""
accounts:
  okx_paper:
    exchange: okx
    environment: live
    margin_mode: cross
    hedge_mode: true
    leverage: 3
    runner:
      shadow_mode: true
      shadow_execution: paper
      paper:
        initial_equity: "10000"
        quote_currency: "USDC"
        state_path: "{_yaml_path(okx_state)}"
  binance_paper:
    exchange: binance
    environment: live
    margin_mode: cross
    hedge_mode: false
    leverage: 2
    runner:
      shadow_mode: true
      shadow_execution: paper
      paper:
        initial_equity: "5000"
        state_path: "{_yaml_path(default_state)}"
""",
        encoding="utf-8",
    )

    captured: List[Dict[str, Any]] = []

    def _spy_reset(
        state_path: Any,
        *,
        initial_equity: Decimal,
        account_id: str = "default",
        exchange: str = "binance",
        quote_currency: str = "USDT",
        hedge_mode: bool = False,
        backup: bool = True,
    ) -> Dict[str, Any]:
        captured.append(
            {
                "state_path": str(state_path),
                "initial_equity": initial_equity,
                "account_id": account_id,
                "exchange": exchange,
                "quote_currency": quote_currency,
                "hedge_mode": hedge_mode,
                "backup": backup,
            }
        )
        return {"backup_path": None}

    monkeypatch.setattr(pb_mod, "reset_paper_state_file", _spy_reset)

    rc1 = cli_main(
        [
            "paper-reset",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "okx_paper",
            "--equity",
            "15000",
            "--confirm",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc1 == EXIT_OK
    capsys.readouterr()

    rc2 = cli_main(
        [
            "paper-reset",
            "--accounts-config",
            str(accounts_yaml),
            "--account",
            "binance_paper",
            "--equity",
            "8000",
            "--confirm",
            "--state-dir",
            str(state_dir),
            "--json",
        ]
    )
    assert rc2 == EXIT_OK
    capsys.readouterr()

    assert len(captured) == 2
    assert captured[0]["account_id"] == "okx_paper"
    assert captured[0]["exchange"] == "okx"
    assert captured[0]["quote_currency"] == "USDC"
    assert captured[0]["hedge_mode"] is True

    assert captured[1]["account_id"] == "binance_paper"
    assert captured[1]["exchange"] == "binance"
    assert captured[1]["quote_currency"] == "USDT"
    assert captured[1]["hedge_mode"] is False


# --------------------------------------------------------------------------- #
# 9. Production Incident Regressions: SL reject loop & Multi-symbol VL drift
# --------------------------------------------------------------------------- #


def test_incident_active_eth_intent_empty_paper_backend_breaks_sl_reject_loop(
    tmp_path: Path,
) -> None:
    """Exact incident reproduction: ACTIVE ETH intent in SQLite + empty PaperBackend.

    _heal_missing_stop_loss must NOT save the REJECTED stop_order_id, must NOT loop
    infinitely across reconcile_all ticks, must record missing_stop_loss_position_already_flat,
    and must pause the runner fail-closed.
    """
    eth_sym = "ETH/USDT:USDT"
    eth_prec = MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.001"),
        min_amount=Decimal("0.001"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )
    md = _StubMarketData(price=Decimal("2500"))
    audit_file = tmp_path / "incident_audit.jsonl"
    paper_backend = _build_paper_backend(
        tmp_path, md, audit_path=audit_file, hedge_mode=True, account_id="btc_eth_joint_shadow"
    )
    # PaperBackend has NO open ETH position (simulating empty/new paper state after restart)
    assert asyncio.run(paper_backend.fetch_positions(eth_sym)) == []

    store = IntentStore(":memory:")
    intent = _intent(
        "eth_incident_1",
        symbol=eth_sym,
        execution_mode=ExecutionMode.BRACKET,
        entry=Decimal("2500"),
        sl=Decimal("2400"),
        tp=Decimal("2700"),
        dry_run=False,
    )
    active_rec = IntentRecord(
        intent_id=intent.intent_id,
        intent=intent,
        status=IntentStatus.ACTIVE,
        dry_run=False,
        suggested_qty="0.193",
        effective_leverage="2",
        entry_order_id="paper_ord_old_1",
        stop_order_id=None,
        filled_qty="0.193",
        avg_entry_price="2500",
        created_ts_ms=md.ts_ms - 60_000,
        updated_ts_ms=md.ts_ms - 60_000,
        activated_ts_ms=md.ts_ms - 60_000,
        account_id="btc_eth_joint_shadow",
    )
    store.upsert_intent(active_rec)

    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=paper_backend,
        config=RunnerConfig(
            shadow_mode=True,
            shadow_execution="paper",
            confirm_live=False,
            shadow_audit_path=str(audit_file),
            missing_stop_loss_policy="replace",
            chase_enabled=False,
        ),
        account_id="btc_eth_joint_shadow",
        hedge_mode=True,
    )

    # First reconcile_all detects missing SL, attempts replace -> REJECTED(reduce_only_no_position)
    # -> verifies backend position is flat -> pauses runner & records already_flat event.
    summary1 = asyncio.run(
        runner.reconcile_all(
            symbols=[eth_sym],
            precision_by_symbol={eth_sym: eth_prec},
            ts_ms=md.ts_ms,
        )
    )
    assert len(summary1.missing_stop_losses) == 1
    assert runner.paused is True

    rec_after = store.get_intent(intent.intent_id)
    assert rec_after is not None
    # Crucial: rejected order ID must NEVER be stored as rec.stop_order_id!
    assert rec_after.stop_order_id is None

    events = store.list_events(intent.intent_id)
    ev_types = [ev.get("event_type") for ev in events]
    assert "missing_stop_loss_healed" not in ev_types
    assert "missing_stop_loss_heal_failed" in ev_types
    assert "missing_stop_loss_position_already_flat" in ev_types

    def _reject_count() -> int:
        if not audit_file.exists():
            return 0
        rows = [
            json.loads(line)
            for line in audit_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return sum(
            1
            for r in rows
            if r.get("event_type") == "paper_order_rejected"
            and r.get("reason") == "reduce_only_no_position"
        )

    assert _reject_count() == 1

    detected_before = sum(
        1 for ev in store.list_events(intent.intent_id) if ev.get("event_type") == "missing_stop_loss_detected"
    )
    assert detected_before == 1

    # Subsequent reconcile_all ticks (15s later) must NOT spam additional reduce_only_no_position rejects
    # OR repeated missing_stop_loss_detected audit events while paused
    asyncio.run(
        runner.reconcile_all(
            symbols=[eth_sym],
            precision_by_symbol={eth_sym: eth_prec},
            ts_ms=md.ts_ms + 15_000,
        )
    )
    asyncio.run(
        runner.reconcile_all(
            symbols=[eth_sym],
            precision_by_symbol={eth_sym: eth_prec},
            ts_ms=md.ts_ms + 30_000,
        )
    )
    assert _reject_count() == 1
    detected_after = sum(
        1 for ev in store.list_events(intent.intent_id) if ev.get("event_type") == "missing_stop_loss_detected"
    )
    assert detected_after == 1


def test_multi_symbol_virtual_ledger_reconcile_catches_eth_drift_when_primary_is_btc(
    tmp_path: Path,
) -> None:
    """AUD-RN-P0-06: ETH virtual-ledger drift (0.969 vs 0) must be caught even when
    virtual_ledger.symbol == 'BTC/USDT:USDT'.
    """
    btc_sym = "BTC/USDT:USDT"
    eth_sym = "ETH/USDT:USDT"
    btc_prec = _precision()
    eth_prec = MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.001"),
        min_amount=Decimal("0.001"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )

    md = _StubMarketData(price=Decimal("50000"))
    paper_backend = _build_paper_backend(
        tmp_path, md, hedge_mode=True, account_id="btc_eth_joint_shadow"
    )
    # PaperBackend has 0 BTC and 0 ETH positions
    vledger = PersistentVirtualLedger(
        state_path=tmp_path / "vl_multi.json",
        symbol=btc_sym,
    )
    # Record 2 ETH LONG entries totaling 0.969 ETH in virtual ledger (BTC stays 0)
    vledger.record_fill(
        "strat_eth",
        signed_qty=Decimal("0.193"),
        price=Decimal("2500"),
        symbol=eth_sym,
        ts_ms=md.ts_ms,
    )
    vledger.record_fill(
        "strat_eth",
        signed_qty=Decimal("0.776"),
        price=Decimal("2500"),
        symbol=eth_sym,
        ts_ms=md.ts_ms + 1_000,
    )

    store = IntentStore(":memory:")
    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=paper_backend,
        config=RunnerConfig(
            shadow_mode=True,
            shadow_execution="paper",
            confirm_live=False,
            chase_enabled=False,
        ),
        account_id="btc_eth_joint_shadow",
        hedge_mode=True,
        virtual_ledger=vledger,
    )

    summary = asyncio.run(
        runner.reconcile_all(
            symbols=[btc_sym, eth_sym],
            precision_by_symbol={btc_sym: btc_prec, eth_sym: eth_prec},
            ts_ms=md.ts_ms + 5_000,
        )
    )
    assert runner.paused is True
    assert vledger.last_reconcile is not None
    assert vledger.last_reconcile.ok is False
    assert vledger.last_reconcile.symbol == eth_sym
    assert vledger.last_reconcile.virtual_long_qty == Decimal("0.969")
    assert vledger.last_reconcile.exchange_long_qty == Decimal("0")

    eth_drifts = [
        item
        for item in summary.orphan_positions
        if item.get("symbol") == eth_sym
        and str(item.get("reason", "")).startswith("virtual_ledger_drift:")
    ]
    assert len(eth_drifts) == 1
    assert eth_drifts[0]["expected_contracts"] == "0.969"
    assert eth_drifts[0]["contracts"] == "0"


def test_reconcile_intent_does_not_claim_rejected_sl_by_client_order_id(
    tmp_path: Path,
) -> None:
    """reconcile_intent must NOT claim a REJECTED SL order via client_order_id."""
    eth_sym = "ETH/USDT:USDT"
    eth_prec = MarketPrecision(
        price_tick=Decimal("0.01"),
        amount_step=Decimal("0.001"),
        min_amount=Decimal("0.001"),
        min_notional=Decimal("5"),
        contract_size=Decimal("1"),
    )
    md = _StubMarketData(price=Decimal("2500"))
    paper_backend = _build_paper_backend(
        tmp_path, md, hedge_mode=True, account_id="cid_guard_acc"
    )

    # Place a reduce_only SL order with no position -> PaperBackend returns REJECTED and indexes client_id
    sl_cid = "exsl_eth_rejected_1"
    rej_sl = asyncio.run(
        paper_backend.place_order(
            PlannedOrder(
                role="stop_loss",
                symbol=eth_sym,
                side=Side.SELL,
                order_type="stop_limit",
                qty=Decimal("0.193"),
                price=Decimal("2395"),
                stop_price=Decimal("2400"),
                reduce_only=True,
                client_id=sl_cid,
                position_side="LONG",
            )
        )
    )
    assert rej_sl.status == OrderStatus.REJECTED

    store = IntentStore(":memory:")
    intent = _intent(
        "eth_cid_guard_1",
        symbol=eth_sym,
        execution_mode=ExecutionMode.BRACKET,
        entry=Decimal("2500"),
        sl=Decimal("2400"),
        tp=Decimal("2700"),
        dry_run=False,
    )
    rec = IntentRecord(
        intent_id=intent.intent_id,
        intent=intent,
        status=IntentStatus.ACTIVE,
        dry_run=False,
        suggested_qty="0.193",
        effective_leverage="2",
        entry_order_id="paper_ord_old_1",
        stop_order_id=None,
        filled_qty="0.193",
        avg_entry_price="2500",
        client_order_ids={"sl_cid": sl_cid},
        created_ts_ms=md.ts_ms - 60_000,
        updated_ts_ms=md.ts_ms - 60_000,
        activated_ts_ms=md.ts_ms - 60_000,
        account_id="cid_guard_acc",
    )
    store.upsert_intent(rec)

    runner = ExecutionRunner(
        policy=_policy(allow_live=False),
        store=store,
        backend=paper_backend,
        config=RunnerConfig(
            shadow_mode=True,
            shadow_execution="paper",
            confirm_live=False,
            chase_enabled=False,
        ),
        account_id="cid_guard_acc",
        hedge_mode=True,
    )

    updated = asyncio.run(
        runner.reconcile_intent(intent.intent_id, precision=eth_prec, ts_ms=md.ts_ms)
    )
    assert updated.stop_order_id is None
    ev_types = [ev.get("event_type") for ev in store.list_events(intent.intent_id)]
    assert "order_claimed_by_client_id" not in ev_types
