# -*- coding: utf-8 -*-
"""P0-3: virtual_ledger_backend 默认切换 + 4h 收线对齐时钟偏移校准 + v4.5 模板校验单测。"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest
import yaml

from exbot.live import (
    _scanner_kwargs_from_extra,
    build_routing_v32_components,
    resolve_virtual_ledger_backend,
)
from exbot.risk import AccountRiskPolicy
from exbot.runner import DryRunBackend, ExecutionRunner, RunnerConfig
from exbot.store import IntentStore
from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig
from exbot.supervisor import load_strategies_config
from exexec.accounts import AccountRegistry
from exexec.models import MarketPrecision
from strategies.soxl_data import TF_MS

REPO_ROOT = Path(__file__).resolve().parents[1]
V45_YAML_PATH = REPO_ROOT / "configs" / "examples" / "btc_eth_joint_single_account_v45.yaml"


def _perp_precision() -> MarketPrecision:
    return MarketPrecision(
        amount_step=Decimal("0.001"),
        price_tick=Decimal("0.1"),
        min_notional=Decimal("5"),
        min_amount=Decimal("0.001"),
    )


# --------------------------------------------------------------------------- #
# 1. virtual_ledger_backend 默认值切换、只读 JSON 快照与显式 json 回退
# --------------------------------------------------------------------------- #


def test_p0_3_resolve_virtual_ledger_backend_priority_and_validation(tmp_path: Path) -> None:
    store = IntentStore(tmp_path / "vl_resolve.sqlite")
    try:
        # 1) default_backend="sqlite" + store is not None + 配置未指定 -> 默认 sqlite
        backend, vl_store = resolve_virtual_ledger_backend(
            {},
            {},
            {},
            store=store,
            default_backend="sqlite",
        )
        assert backend == "sqlite"
        assert vl_store is store

        # 2) 配置显式 "json" 优先于 default_backend="sqlite"，支持一键回滚
        backend_json, vl_store_json = resolve_virtual_ledger_backend(
            {},
            {"virtual_ledger_backend": "json"},
            {},
            store=store,
            default_backend="sqlite",
        )
        assert backend_json == "json"
        assert vl_store_json is None

        # 3) symbol 级配置覆盖 routing_v32 级配置
        backend_sym, vl_store_sym = resolve_virtual_ledger_backend(
            {},
            {"virtual_ledger_backend": "sqlite"},
            {"virtual_ledger_backend": "json"},
            store=store,
            default_backend="sqlite",
        )
        assert backend_sym == "json"
        assert vl_store_sym is None

        # 4) 显式函数参数 virtual_ledger_backend="sqlite" 但 store is None -> 必须抛 ValueError
        with pytest.raises(ValueError, match="SQLite store"):
            resolve_virtual_ledger_backend(
                {},
                {},
                {},
                virtual_ledger_backend="sqlite",
                store=None,
            )

        # 5) 仅配置文件声明 sqlite 但离线加载 store is None -> 优雅回退 json（不炸毁离线校验）
        backend_offline, vl_store_offline = resolve_virtual_ledger_backend(
            {},
            {"virtual_ledger_backend": "sqlite"},
            {},
            store=None,
        )
        assert backend_offline == "json"
        assert vl_store_offline is None

        # 6) 非法 backend 值 -> 抛 ValueError
        with pytest.raises(ValueError, match="不支持的 virtual_ledger_backend"):
            resolve_virtual_ledger_backend(
                {},
                {"virtual_ledger_backend": "redis"},
                {},
                store=store,
            )
    finally:
        store.close()


def test_p0_3_build_routing_v32_default_sqlite_with_json_snapshot_and_explicit_json_fallback(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "p0_3_state.sqlite"
    vl_path = tmp_path / "virtual_ledger.json"
    snap_path = tmp_path / "regime_snap.json"
    store = IntentStore(db_path)

    base_cfg: Dict[str, Any] = {
        "routing_v32": {
            "enabled": True,
            "enabled_accounts": ["acc_p0_3"],
            "snapshot_path": str(snap_path),
            "virtual_ledger_path": str(vl_path),
            "routing_policy": {"strategy_ids": ["BTC_TREND_A", "BTC_FLOW_D"]},
        }
    }

    try:
        # 模拟 live.py run_multi_watch 装配层：store is not None 时 default_virtual_ledger_backend="sqlite"
        _rb, vl_sqlite, _lc = build_routing_v32_components(
            base_cfg,
            account_id="acc_p0_3",
            symbol="BTC/USDT:USDT",
            store=store,
            default_virtual_ledger_backend="sqlite",
        )
        assert vl_sqlite is not None
        assert vl_sqlite.store is store
        assert vl_sqlite.export_json_snapshot is True

        # 写入一笔成交，验证 SQLite 主源与只读 JSON 快照同步落盘
        vl_sqlite.record_fill(
            "BTC_FLOW_D",
            signed_qty=Decimal("0.25"),
            price=Decimal("95000"),
            symbol="BTC/USDT:USDT",
            intent_id="p0-3-fill-1",
            ts_ms=1_700_000_001_000,
        )
        vl_sqlite.save()
        db_rows = store.list_virtual_positions(account_id="acc_p0_3")
        assert any(
            r["strategy_id"] == "BTC_FLOW_D" and Decimal(r["qty"]) == Decimal("0.25")
            for r in db_rows
        )
        assert vl_path.is_file()
        snap_raw = json.loads(vl_path.read_text(encoding="utf-8"))
        assert Decimal(str(snap_raw["positions"]["BTC_FLOW_D"]["qty"])) == Decimal("0.25")

        # 显式配置 virtual_ledger_backend="json" 时，即便 store is not None 且默认 sqlite，也严格回退 JSON
        json_cfg = {
            "routing_v32": {
                **base_cfg["routing_v32"],
                "virtual_ledger_backend": "json",
            }
        }
        _rb_j, vl_json, _lc_j = build_routing_v32_components(
            json_cfg,
            account_id="acc_p0_3",
            symbol="BTC/USDT:USDT",
            store=store,
            default_virtual_ledger_backend="sqlite",
        )
        assert vl_json is not None
        assert vl_json.store is None
        assert vl_json.get_position("BTC_FLOW_D", symbol="BTC/USDT:USDT").qty == Decimal("0.25")
    finally:
        store.close()


# --------------------------------------------------------------------------- #
# 2. live.py _scanner_kwargs_from_extra 4h 默认启用 bar_close_align_enabled 与显式覆盖
# --------------------------------------------------------------------------- #


def test_p0_3_scanner_kwargs_from_extra_defaults_4h_to_bar_close_align() -> None:
    # 4h 策略未显式配置 bar_close_align_enabled -> 自动默认为 True
    kw_eth_4h = _scanner_kwargs_from_extra(
        {"kline_limit": 400},
        strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
    )
    assert kw_eth_4h["bar_close_align_enabled"] is True
    assert kw_eth_4h["kline_limit"] == 400

    kw_btc_4h = _scanner_kwargs_from_extra(
        {},
        strategy_name="Perp_Flow_Carry_Adaptive",
    )
    assert kw_btc_4h["bar_close_align_enabled"] is True

    # 4h 策略显式配置 bar_close_align_enabled=False -> 严格尊重 False
    kw_eth_disabled = _scanner_kwargs_from_extra(
        {"bar_close_align_enabled": False},
        strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
    )
    assert kw_eth_disabled["bar_close_align_enabled"] is False

    kw_eth_disabled_str = _scanner_kwargs_from_extra(
        {"bar_close_align_enabled": "false"},
        strategy_name="Perp_Flow_Carry_Adaptive",
    )
    assert kw_eth_disabled_str["bar_close_align_enabled"] is False

    # 非 4h 策略（如 1h / 30m / 1d）未显式配置时不强行注入 bar_close_align_enabled
    kw_1h = _scanner_kwargs_from_extra({}, strategy_name="Regime_Breakout_OI_Trend")
    assert "bar_close_align_enabled" not in kw_1h

    kw_1d_explicit = _scanner_kwargs_from_extra(
        {
            "bar_close_align_enabled": True,
            "bar_close_delay_sec": 3.0,
            "bar_close_retry_sec": 2.5,
            "bar_close_max_retries": 4,
        },
        strategy_name="BTC_Asym_Macro_Breakout",
    )
    assert kw_1d_explicit["bar_close_align_enabled"] is True
    assert kw_1d_explicit["bar_close_delay_sec"] == 3.0
    assert kw_1d_explicit["bar_close_retry_sec"] == 2.5
    assert kw_1d_explicit["bar_close_max_retries"] == 4


# --------------------------------------------------------------------------- #
# 3. StrategyScanner 4h 收线对齐 + 交易所时钟偏移校准
# --------------------------------------------------------------------------- #


def test_p0_3_compute_bar_close_window_with_clock_offset() -> None:
    tf_4h = TF_MS["4h"]  # 14_400_000 ms
    bucket_close = 1_700_006_400_000  # divisible by 4h (1_700_006_400_000 % 14_400_000 == 0)
    assert bucket_close % tf_4h == 0

    # 无偏移：收线后 +2.5s
    aligned, cur_b, exp_closed, elapsed = StrategyScanner._compute_bar_close_window(
        bucket_close + 2_500, tf_4h, clock_offset_ms=0
    )
    assert aligned == bucket_close + 2_500
    assert cur_b == bucket_close
    assert exp_closed == bucket_close - tf_4h
    assert elapsed == 2_500

    # 本地时钟比交易所快 5s（clock_offset_ms = -5000）：
    # 本地看似已过收线 +2.5s，但交易所实际还在收线前 -2.5s -> 仍在旧桶！
    aligned_f, cur_b_f, exp_closed_f, elapsed_f = StrategyScanner._compute_bar_close_window(
        bucket_close + 2_500, tf_4h, clock_offset_ms=-5_000
    )
    assert aligned_f == bucket_close - 2_500
    assert cur_b_f == bucket_close - tf_4h
    assert exp_closed_f == bucket_close - 2 * tf_4h
    assert elapsed_f == tf_4h - 2_500

    # 本地时钟比交易所慢 5s（clock_offset_ms = +5000）：
    # 本地还在收线前 -2.5s，但交易所已过收线 +2.5s -> 切入新桶！
    aligned_s, cur_b_s, exp_closed_s, elapsed_s = StrategyScanner._compute_bar_close_window(
        bucket_close - 2_500, tf_4h, clock_offset_ms=+5_000
    )
    assert aligned_s == bucket_close + 2_500
    assert cur_b_s == bucket_close
    assert exp_closed_s == bucket_close - tf_4h
    assert elapsed_s == 2_500


@pytest.mark.asyncio
async def test_p0_3_4h_bar_close_align_clock_offset_prevents_premature_trigger_and_hits_window() -> None:
    """验证 4h 策略开启收线对齐后：
    1) 本地时钟比交易所快 5s（time_offset_ms=-5000）时，本地 close+2.5s 不提前触发且不耗 retry；
    2) 交易所真实收线后 +2.5s（本地 close+7.5s）精准唤醒，未落盘时短窗重试；
    3) 交易所真实收线后 +4.5s（本地 close+9.5s）新 bar 落盘立即评估并更新 _last_eval_bar_ts；
    4) 本根 4h 内后续轮询全部 throttled（零 REST 调用），直到下一根 4h 收线。
    """
    tf_4h = TF_MS["4h"]
    base_bucket = 1_700_006_400_000
    assert base_bucket % tf_4h == 0

    state: Dict[str, Any] = {
        "has_new_4h": False,
        "fetch_calls": [],
        "time_offset_ms": -5_000,  # 本地时钟比交易所快 5s
    }

    def _make_4h_rows(include_latest_closed: bool) -> List[List[Any]]:
        # 生成 80 根历史 4h bar，最新一根为 base_bucket - tf_4h（初始）或 base_bucket（新收线）
        end_ts = base_bucket if include_latest_closed else (base_bucket - tf_4h)
        start_ts = end_ts - 79 * tf_4h
        rows = []
        for i in range(80):
            ts = start_ts + i * tf_4h
            px = 3000.0 + i * 2.0
            rows.append([ts, px, px + 15.0, px - 15.0, px + 5.0, 1200.0, 620.0])
        return rows

    class _ClockOffsetBackend(DryRunBackend):
        @property
        def time_offset_ms(self) -> int:
            return int(state["time_offset_ms"])

        async def fetch_ohlcv(self, symbol: str, timeframe: str, limit: int = 100) -> List[List[Any]]:
            state["fetch_calls"].append((symbol, timeframe))
            return _make_4h_rows(bool(state["has_new_4h"]))

    policy = AccountRiskPolicy(
        max_single_risk_quote=Decimal("500"),
        max_daily_loss_quote=Decimal("1000"),
        max_open_positions=6,
        max_leverage=Decimal("3"),
        allow_live=False,
    )
    runner = ExecutionRunner(
        policy=policy,
        store=IntentStore(":memory:"),
        backend=_ClockOffsetBackend(),  # type: ignore[arg-type]
        config=RunnerConfig(confirm_live=False, shadow_mode=True),
    )

    sc = StrategyScanner(
        StrategyScannerConfig(
            strategy_id="ETH_A1_KELT_ASYM",
            strategy_name="ETH_4h_Asym_Keltner_EthBtcTilt_TailCap",
            symbol="ETH/USDT:USDT",
            scan_interval_sec=60.0,
            bar_close_align_enabled=True,
            bar_close_delay_sec=2.0,
            bar_close_retry_sec=2.0,
            bar_close_max_retries=5,
        )
    )

    # Step 0: 启动首次扫盘（交易所时间在 base_bucket + 10s，即本地 base_bucket + 15s）
    r0 = await sc.scan_and_submit(
        runner,
        now_ms=base_bucket + 15_000,
        default_precision=_perp_precision(),
    )
    assert r0.status in ("no_signal", "submitted", "invalid_geometry", "rejected")
    assert sc.last_eval_bar_ts == base_bucket - tf_4h

    next_close = base_bucket + tf_4h
    calls_after_init = len(state["fetch_calls"])

    # Step 1: 本地时间到 next_close + 2.5s，但因 time_offset_ms=-5000，交易所仍在 next_close - 2.5s
    # 必须 throttled（零 REST）且不消耗 retry 次数！
    r_premature = await sc.scan_and_submit(
        runner,
        now_ms=next_close + 2_500,
        default_precision=_perp_precision(),
    )
    assert r_premature.status == "throttled"
    assert len(state["fetch_calls"]) == calls_after_init
    assert sc._bar_close_retry_count == 0

    # Step 2: 交易所真实时间刚到 next_close + 1.0s（本地 next_close + 6.0s），仍 < 2.0s delay -> throttled
    r_early = await sc.scan_and_submit(
        runner,
        now_ms=next_close + 6_000,
        default_precision=_perp_precision(),
    )
    assert r_early.status == "throttled"
    assert len(state["fetch_calls"]) == calls_after_init
    assert sc._bar_close_retry_count == 0

    # Step 3: 交易所真实时间到 next_close + 2.5s（本地 next_close + 7.5s）-> 精准唤醒，
    # 模拟交易所尚未落盘新 4h bar -> already_evaluated，retry_count == 1
    r_retry1 = await sc.scan_and_submit(
        runner,
        now_ms=next_close + 7_500,
        default_precision=_perp_precision(),
    )
    assert r_retry1.status == "already_evaluated"
    assert len(state["fetch_calls"]) > calls_after_init
    assert sc._bar_close_retry_count == 1

    # Step 4: 交易所真实时间到 next_close + 4.6s（本地 next_close + 9.6s），新 4h bar 落盘 -> 成功评估！
    state["has_new_4h"] = True
    r_hit = await sc.scan_and_submit(
        runner,
        now_ms=next_close + 9_600,
        default_precision=_perp_precision(),
    )
    assert r_hit.status in ("no_signal", "submitted", "invalid_geometry", "rejected")
    assert sc.last_eval_bar_ts == base_bucket

    # Step 5: 本根 4h 内后续轮询（+30s、+1h、+3h59m）全部 throttled，零多余 REST 调用
    calls_after_hit = len(state["fetch_calls"])
    for delta_ms in (30_000, 3_600_000, tf_4h - 60_000):
        r_idle = await sc.scan_and_submit(
            runner,
            now_ms=next_close + 5_000 + delta_ms,
            default_precision=_perp_precision(),
        )
        assert r_idle.status == "throttled"
    assert len(state["fetch_calls"]) == calls_after_hit


# --------------------------------------------------------------------------- #
# 4. configs/examples/btc_eth_joint_single_account_v45.yaml 显式配置与红线核验
# --------------------------------------------------------------------------- #


def test_p0_3_v45_yaml_explicit_sqlite_and_bar_close_align_and_redlines(tmp_path: Path) -> None:
    assert V45_YAML_PATH.is_file()
    raw_text = V45_YAML_PATH.read_text(encoding="utf-8")
    raw = yaml.safe_load(raw_text)

    # 1) 显式配置 virtual_ledger_backend: sqlite
    assert raw["routing_v32"]["virtual_ledger_backend"] == "sqlite"

    # 2) 全部 6 个策略均显式配置 bar_close_align_enabled: true 且透传至 StrategyScannerConfig
    _, bindings = load_strategies_config(V45_YAML_PATH)
    assert len(bindings) == 6
    for b in bindings:
        assert b.extra.get("bar_close_align_enabled") is True
        kw = _scanner_kwargs_from_extra(b.extra, strategy_name=b.strategy_name)
        assert kw["bar_close_align_enabled"] is True
        sc_cfg = StrategyScannerConfig(
            strategy_id=b.strategy_id,
            account_id=b.account_id,
            environment=b.environment,
            strategy_name=b.strategy_name,
            symbol=b.symbol,
            live=False,
            **kw,
        )
        assert sc_cfg.bar_close_align_enabled is True

    # 3) 传入真实 IntentStore 构造组件，确认直接启用 SQLite 主源 + JSON 只读快照
    store = IntentStore(tmp_path / "v45_verify.sqlite")
    try:
        # 使用 tmp_path 重定向 state 路径避免污染仓库目录
        raw_copy = yaml.safe_load(raw_text)
        raw_copy["routing_v32"]["snapshot_path"] = str(tmp_path / "regime_snapshot.json")
        raw_copy["routing_v32"]["virtual_ledger_path"] = str(tmp_path / "virtual_ledger.json")
        _rb, vl, _lc = build_routing_v32_components(
            raw_copy,
            account_id="btc_eth_joint_prod",
            symbol="BTC/USDT:USDT",
            multi_symbol_scoped=True,
            store=store,
        )
        assert vl is not None
        assert vl.store is store
        assert vl.export_json_snapshot is True
    finally:
        store.close()

    # 4) 硬红线未受触碰且无密钥泄漏
    acc_reg = AccountRegistry.from_yaml(V45_YAML_PATH)
    prof = acc_reg.get("btc_eth_joint_prod")
    assert prof.hedge_mode is True
    assert prof.allow_virtual_subledger_concurrency is True
    assert prof.runner.get("chase_fallback_to_taker") is False
    assert str(prof.runner.get("chase_max_slippage_pct")) == "0.0020"
    assert raw["portfolio_allocator"]["forbid_spot_ohlcv_fallback"] is True
    assert prof.policy.get("max_account_gross_leverage") is None
    assert prof.policy.get("max_symbol_gross_leverage") is None
    assert prof.policy.get("correlated_group_max_leverage") is None
    assert str(prof.policy.get("max_single_risk_pct")) == "0.30"
    assert "api_key:" not in raw_text.lower()
    assert "api_secret:" not in raw_text.lower()
