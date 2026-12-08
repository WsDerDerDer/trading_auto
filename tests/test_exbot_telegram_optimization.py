# -*- coding: utf-8 -*-
"""Telegram 通知去重与多账号/多策略交互菜单全面优化回归测试。"""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from exbot.account_context import AccountContext
from exbot.intent import ExecutionMode, IntentStatus, TakeProfitTarget, TradeDirection, TradeIntent
from exbot.risk import AccountRiskPolicy, PortfolioRiskGuard, PortfolioRiskPolicy
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentRecord, IntentStore
from exbot.supervisor import MultiAccountSupervisor
from exbot.telegram import (
    TelegramBotController,
    TelegramConfig,
    TelegramNotifier,
    format_notification_message,
)
from exexec.models import MarginMode, MarketPrecision


def _policy(allow_live: bool = False) -> AccountRiskPolicy:
    return AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1500"),
        max_open_positions=5,
        max_leverage=Decimal("3"),
        allow_live=allow_live,
        kill_switch=False,
    )


def _precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.01"),
        price_tick=Decimal("0.01"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.01"),
    )


def _make_intent(
    intent_id: str,
    *,
    symbol: str = "SOXL/USDT:USDT",
    account_id: str = "acc_a",
    dry_run: bool = True,
) -> TradeIntent:
    return TradeIntent(
        intent_id=intent_id,
        exchange="binance",
        symbol=symbol,
        market_type=MarginMode.ISOLATED,
        direction=TradeDirection.LONG,
        execution_mode=ExecutionMode.BRACKET,
        entry_price=Decimal("30.00"),
        stop_loss=Decimal("27.00"),
        take_profits=(TakeProfitTarget(price=Decimal("36.00"), ratio=Decimal("1")),),
        risk_budget_quote=Decimal("300"),
        max_notional_quote=Decimal("3000"),
        leverage=Decimal("2"),
        dry_run=dry_run,
        account_id=account_id,
    )


class _FakeScanner:
    """多策略菜单与信号交互测试替身。"""

    def __init__(
        self,
        strategy_id: str,
        account_id: str,
        symbol: str,
        *,
        strategy_name: str = "Dual_Mode_Regime_Router",
        exec_timeframe: str = "30m",
        enabled: bool = True,
        environment: str = "sandbox",
    ) -> None:
        self.config = SimpleNamespace(
            strategy_id=strategy_id,
            account_id=account_id,
            symbol=symbol,
            strategy_name=strategy_name,
            environment=environment,
        )
        self.enabled = enabled
        self.exec_timeframe = exec_timeframe
        self.refresh_count = 0
        self._snap: Dict[str, Any] = {
            "strategy_name": strategy_name,
            "symbol": symbol,
            "exec_timeframe": exec_timeframe,
            "bar_time_bj": "12-09 02:00 BJ",
            "bar_time_utc": "2026-12-08 18:00 UTC",
            "close": 31.50,
            "blocked_session": False,
            "session_label": "允许交易时段",
            "long_conditions": [
                {"label": f"条件{i}", "met": i % 2 == 0, "current": "1.2", "target": ">=1.0"}
                for i in range(1, 12)
            ],
            "short_conditions": [
                {"label": f"空头条件{i}", "met": False, "current": "0.5", "target": ">=1.0"}
                for i in range(1, 12)
            ],
            "long_score": (5, 11),
            "short_score": (0, 11),
            "summary_line": f"$31.50 | 趋势态 | 多 5/11 · 空 0/11",
            "notes": [f"{strategy_id} 详细备注信息"],
        }

    def enable(self) -> None:
        self.enabled = True

    def disable(self) -> None:
        self.enabled = False

    def status_summary(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "strategy_name": self.config.strategy_name,
            "symbol": self.config.symbol,
            "exec_timeframe": self.exec_timeframe,
            "last_status": "no_signal",
            "last_scan_iso": "2026-12-08 18:00:00 UTC",
            "signal_summary": self._snap["summary_line"],
            "signal_snapshot": self._snap,
        }

    async def refresh_signal_snapshot(self, _runner: Any) -> Dict[str, Any]:
        self.refresh_count += 1
        self._snap = dict(self._snap, close=31.50 + self.refresh_count)
        return self._snap


def _flat_callbacks(markup: Optional[Dict[str, Any]]) -> List[str]:
    if not markup or "inline_keyboard" not in markup:
        return []
    return [btn["callback_data"] for row in markup["inline_keyboard"] for btn in row]


# ---------------------------------------------------------------------------
# 1. 通知去重、全局系统告警跨账号去重、格式化无重复字段、4096 字符保护
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_notifier_dedup_suppresses_duplicates_and_merges_count() -> None:
    now = [100.0]
    sent: List[Tuple[str, str]] = []
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    notifier = TelegramNotifier(
        cfg,
        send_fn=lambda cid, txt: sent.append((cid, txt)),
        clock_fn=lambda: now[0],
    )

    # 1. 同指纹重复告警在冷却期内只发 1 次
    for _ in range(4):
        await notifier.notify(
            "error",
            "下单异常",
            {"account_id": "acc_a", "intent_id": "i-1", "symbol": "SOXL/USDT:USDT", "error": "timeout"},
        )
        now[0] += 10.0
    assert len(sent) == 1
    assert notifier.suppressed_notifications == 3

    # 2. 不同意图或不同止损价不会被误抑制
    await notifier.notify(
        "stop_loss_updated",
        "追踪止损点位已上移/下移",
        {"account_id": "acc_a", "intent_id": "i-1", "new_stop_loss": "28.50"},
    )
    await notifier.notify(
        "stop_loss_updated",
        "追踪止损点位已上移/下移",
        {"account_id": "acc_a", "intent_id": "i-1", "new_stop_loss": "29.10"},
    )
    assert len(sent) == 3

    # 3. 冷却期过后再次触发，附带已合并重复条数提示
    now[0] += 400.0
    await notifier.notify(
        "error",
        "下单异常",
        {"account_id": "acc_a", "intent_id": "i-1", "symbol": "SOXL/USDT:USDT", "error": "timeout"},
    )
    assert len(sent) == 4
    assert "此前已合并 3 条重复通知" in sent[-1][1]


@pytest.mark.asyncio
async def test_notifier_deduplicates_global_system_alerts_across_accounts() -> None:
    now = [1000.0]
    sent: List[Tuple[str, str]] = []
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    notifier = TelegramNotifier(
        cfg,
        send_fn=lambda cid, txt: sent.append((cid, txt)),
        clock_fn=lambda: now[0],
    )

    for acc in ("acc_1", "acc_2", "acc_3"):
        await notifier.notify(
            "reconcile_issues",
            "宏观事件日历刷新失败，已回退内置事件表",
            {"account_id": acc, "error": "HTTP 503"},
        )
    assert len(sent) == 1
    assert notifier.suppressed_notifications == 2


def test_format_notification_no_duplicate_fields_and_truncation() -> None:
    msg = format_notification_message(
        "entry_filled",
        "入场已成交并挂载止盈止损",
        {
            "account_id": "bn_live",
            "strategy_id": "strat_1",
            "symbol": "SOXL/USDT:USDT",
            "direction": "long",
            "dry_run": False,
            "intent_id": "i-001",
            "stop_loss": "27.00",
        },
    )
    assert "📌 [bn_live] · strat_1 · SOXL/USDT:USDT · LONG 📈 · 🔴 LIVE" in msg
    assert "- symbol:" not in msg
    assert "- direction:" not in msg
    assert "- dry_run:" not in msg
    assert "- account_id:" not in msg
    assert "- intent_id: i-001" in msg


@pytest.mark.asyncio
async def test_notifier_truncates_overlong_messages() -> None:
    sent: List[Tuple[str, str]] = []
    cfg = TelegramConfig(bot_token="123:ABC", chat_id="1001")
    notifier = TelegramNotifier(cfg, send_fn=lambda cid, txt: sent.append((cid, txt)))
    long_text = "\n".join(f"line-{i}: " + ("x" * 50) for i in range(120))
    assert len(long_text) > 4096
    await notifier.send_text(long_text)
    assert len(sent) == 1
    assert len(sent[0][1]) <= 4096
    assert "已截断" in sent[0][1]


# ---------------------------------------------------------------------------
# 2. 多账号多策略菜单交互端到端测试（修复所有崩溃与失效按钮）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_strategy_menu_full_interaction_flow(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "multi_opt.sqlite")
    try:
        prec = _precision()
        backend_a = DryRunBackend(fill_entries_immediately=True)
        backend_a.set_price("SOXL/USDT:USDT", Decimal("32.00"))
        runner_a = ExecutionRunner(
            policy=_policy(allow_live=False),
            store=store,
            backend=backend_a,
            account_id="acc_a",
            client_id_prefix="aa",
        )
        rec_active = await runner_a.submit_intent(
            _make_intent("active-a-1", symbol="SOXL/USDT:USDT", account_id="acc_a"),
            precision=prec,
            reference_price=Decimal("30.00"),
            ts_ms=10_000,
        )
        assert rec_active.status == IntentStatus.ACTIVE

        backend_b = DryRunBackend(fill_entries_immediately=False)
        backend_b.set_price("BTC/USDT:USDT", Decimal("30.00"))
        runner_b = ExecutionRunner(
            policy=_policy(allow_live=False),
            store=store,
            backend=backend_b,
            account_id="acc_b",
            client_id_prefix="bb",
        )
        rec_entering = await runner_b.submit_intent(
            _make_intent("enter-b-1", symbol="BTC/USDT:USDT", account_id="acc_b"),
            precision=prec,
            reference_price=Decimal("30.00"),
            ts_ms=10_100,
        )
        assert rec_entering.status == IntentStatus.ENTERING

        scanners = [
            _FakeScanner("strat_soxl_1", "acc_a", "SOXL/USDT:USDT", enabled=True),
            _FakeScanner("strat_soxl_2", "acc_a", "QQQ/USDT:USDT", enabled=True),
            _FakeScanner("strat_btc_1", "acc_b", "BTC/USDT:USDT", enabled=False),
            _FakeScanner("strat_eth_1", "acc_b", "ETH/USDT:USDT", enabled=True),
        ]

        sup = MultiAccountSupervisor(
            contexts={
                "acc_a": AccountContext(
                    account_id="acc_a",
                    exchange="binance",
                    environment="sandbox",
                    runner=runner_a,
                    symbols=["SOXL/USDT:USDT"],
                    precision_by_symbol={"SOXL/USDT:USDT": prec},
                ),
                "acc_b": AccountContext(
                    account_id="acc_b",
                    exchange="okx",
                    environment="sandbox",
                    runner=runner_b,
                    symbols=["BTC/USDT:USDT"],
                    precision_by_symbol={"BTC/USDT:USDT": prec},
                ),
            },
            store=store,
            portfolio_risk_guard=PortfolioRiskGuard(PortfolioRiskPolicy()),
            scanners=scanners,  # type: ignore[arg-type]
        )

        sent: List[Tuple[str, str, Any]] = []
        edited: List[Tuple[str, int, str, Any]] = []
        answered: List[Tuple[str, Optional[str], bool]] = []
        cfg = TelegramConfig(bot_token="123:SECRET", chat_id="1001", allowed_user_ids={777})
        ctrl = TelegramBotController(
            cfg,
            supervisor=sup,
            send_markup_fn=lambda cid, txt, mk: sent.append((cid, txt, mk)),
            edit_fn=lambda cid, mid, txt, mk: edited.append((cid, mid, txt, mk)),
            answer_cb_fn=lambda qid, txt, alert: answered.append((qid, txt, alert)),
        )

        # 1. /menu & menu:home 展示多账号多策略主菜单
        menu_txt = await ctrl.handle_command(sup, "1001", "/menu", user_id=777)
        assert menu_txt is not None
        assert "多账号多策略主控菜单" in menu_txt
        assert "3/4 开启" in menu_txt
        menu_cbs = _flat_callbacks(sent[-1][2])
        assert "menu:strategies" in menu_cbs
        assert "menu:signal" in menu_cbs
        assert "menu:reconcile" in menu_cbs
        assert "menu:pnl" in menu_cbs

        # 2. menu:live_positions 在多账号存在活跃意图时不再因 _intent_cb 崩溃，并产出 iv: 详情按钮
        lp_txt = await ctrl.handle_callback(
            sup, "1001", 10, "menu:live_positions", callback_query_id="q1", user_id=777
        )
        assert lp_txt is not None
        assert "acc_a [SANDBOX]" in lp_txt
        lp_cbs = _flat_callbacks(edited[-1][3])
        assert "iv:active-a-1" in lp_cbs

        # 3. menu:strategies 与单策略精准开关（不影响其它策略）
        st_txt = await ctrl.handle_callback(
            sup, "1001", 10, "menu:strategies", callback_query_id="q2", user_id=777
        )
        assert st_txt is not None
        assert "strat_soxl_1" in st_txt
        assert "strat_btc_1" in st_txt
        await ctrl.handle_callback(
            sup, "1001", 10, "st:strat_soxl_1", callback_query_id="q3", user_id=777
        )
        assert scanners[0].enabled is False
        assert scanners[1].enabled is True
        assert scanners[2].enabled is False
        assert scanners[3].enabled is True

        # /autoscan <strategy_id> on 精准开启单策略
        await ctrl.handle_command(sup, "1001", "/autoscan strat_btc_1 on", user_id=777)
        assert scanners[2].enabled is True
        assert scanners[0].enabled is False

        # 4. menu:signal 多策略总览绝不超 4096 字符，且支持单策略钻取与实时刷新
        sig_txt = await ctrl.handle_callback(
            sup, "1001", 10, "menu:signal", callback_query_id="q4", user_id=777
        )
        assert sig_txt is not None
        assert "多策略信号总览 (4 条策略)" in sig_txt
        assert len(sig_txt) < 4096
        sig_cbs = _flat_callbacks(edited[-1][3])
        assert "ss:strat_soxl_1" in sig_cbs

        one_sig = await ctrl.handle_callback(
            sup, "1001", 10, "sr:strat_soxl_1", callback_query_id="q5", user_id=777
        )
        assert one_sig is not None
        assert "目标多头条件" in one_sig
        assert scanners[0].refresh_count == 1
        assert scanners[1].refresh_count == 0

        # 5. menu:reconcile 与 menu:reconcile:<aid> 在多账号模式下正常工作
        rec_txt = await ctrl.handle_callback(
            sup, "1001", 10, "menu:reconcile", callback_query_id="q6", user_id=777
        )
        assert rec_txt is not None
        assert "多账号对账巡检完成" in rec_txt
        assert "acc_a [SANDBOX]" in rec_txt
        assert "acc_b [SANDBOX]" in rec_txt

        # 6. menu:pnl 正常汇总多账号盈亏与组合级风控
        pnl_txt = await ctrl.handle_callback(
            sup, "1001", 10, "menu:pnl", callback_query_id="q7", user_id=777
        )
        assert pnl_txt is not None
        assert "多账号盈亏与风控概览" in pnl_txt
        assert "组合级风控" in pnl_txt

        # 7. menu:positions 包含可点击 iv: 按钮，且 iv: / icd: / ied: 精准路由到所属账号执行器
        pos_txt = await ctrl.handle_callback(
            sup, "1001", 10, "menu:positions", callback_query_id="q8", user_id=777
        )
        assert pos_txt is not None
        pos_cbs = _flat_callbacks(edited[-1][3])
        assert "iv:active-a-1" in pos_cbs
        assert "iv:enter-b-1" in pos_cbs

        detail_txt = await ctrl.handle_callback(
            sup, "1001", 10, "iv:active-a-1", callback_query_id="q9", user_id=777
        )
        assert detail_txt is not None
        assert "归属账号: acc_a [SANDBOX]" in detail_txt
        assert "32.00" in detail_txt

        # 撤单 acc_b 的 ENTERING 意图（不会再报 MultiAccountSupervisor 无 cancel_intent）
        cancel_done = await ctrl.handle_callback(
            sup, "1001", 10, "icd:enter-b-1", callback_query_id="q10", user_id=777
        )
        assert cancel_done is not None
        assert "已撤单关闭意图: enter-b-1" in cancel_done

        # 平仓 acc_a 的 ACTIVE 意图（不会再报 MultiAccountSupervisor 无 force_exit_intent）
        exit_done = await ctrl.handle_callback(
            sup, "1001", 10, "ied:active-a-1", callback_query_id="q11", user_id=777
        )
        assert exit_done is not None
        assert "已限价平仓意图: active-a-1" in exit_done
    finally:
        store.close()


@pytest.mark.asyncio
async def test_poll_once_isolates_handler_errors_and_reply_or_edit_falls_back() -> None:
    sent: List[Tuple[str, str, Any]] = []
    answered: List[Tuple[str, Optional[str], bool]] = []
    cfg = TelegramConfig(bot_token="123:SECRET", chat_id="1001")

    def _failing_edit(_cid: str, _mid: int, _txt: str, _mk: Any) -> None:
        raise RuntimeError("Bad Request: message to edit not found")

    updates = [
        {
            "update_id": 100,
            "callback_query": {
                "id": "cb-boom",
                "data": "menu:status",
                "from": {"id": 1},
                "message": {"chat": {"id": 1001}, "message_id": 55},
            },
        },
        {
            "update_id": 101,
            "message": {"chat": {"id": 1001}, "from": {"id": 1}, "text": "/help"},
        },
    ]

    ctrl = TelegramBotController(
        cfg,
        send_markup_fn=lambda cid, txt, mk: sent.append((cid, txt, mk)),
        edit_fn=_failing_edit,
        answer_cb_fn=lambda qid, txt, alert: answered.append((qid, txt, alert)),
        poll_fn=lambda _off, _to: list(updates),
    )

    class _BadRunner:
        @property
        def paused(self) -> bool:
            raise RuntimeError("broken runner secret=123:SECRET")

    processed = await ctrl.poll_once(_BadRunner())
    # 第一条回调异常被隔离并降级为 send_text，第二条 /help 仍正常处理
    assert processed == 2
    assert any("菜单交互异常" in txt and "123:SECRET" not in txt for _, txt, _ in sent)
    assert any("控制指令与菜单说明" in txt for _, txt, _ in sent)
    assert any(qid == "cb-boom" for qid, _, _ in answered)
