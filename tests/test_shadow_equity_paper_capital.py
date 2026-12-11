# -*- coding: utf-8 -*-
"""shadow/纸面本金（shadow_equity）回归测试。

覆盖：
1. shadow=True 时以配置本金为准，不读交易所余额；
2. live=False（sandbox/dry-run）时同样生效；
3. 受 max_capital_quote 封顶；
4. 实盘（live=True 且 shadow=False）下忽略 shadow_equity，仍用真实余额；
5. 非法本金直接报错。
"""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest

from exbot.strategy_scanner import StrategyScanner, StrategyScannerConfig


def _cfg(**kwargs) -> StrategyScannerConfig:
    base = {
        "strategy_name": "BBSS_C1_4hEMA50_Gate",
        "symbol": "SOXL/USDT:USDT",
        "enable_funding": False,
    }
    base.update(kwargs)
    return StrategyScannerConfig(**base)


def test_shadow_equity_wins_over_balance_in_shadow_mode() -> None:
    sc = StrategyScanner(
        _cfg(shadow=True, shadow_equity="10000", live=False),
        balance_fn=lambda _ccy: Decimal("95"),
    )
    assert asyncio.run(sc._resolve_equity(None)) == Decimal("10000")


def test_shadow_equity_applies_in_non_live_without_shadow_flag() -> None:
    sc = StrategyScanner(
        _cfg(shadow=False, shadow_equity="10000", live=False),
        balance_fn=lambda _ccy: Decimal("95"),
    )
    assert asyncio.run(sc._resolve_equity(None)) == Decimal("10000")


def test_shadow_equity_is_capped_by_max_capital_quote() -> None:
    sc = StrategyScanner(
        _cfg(shadow=True, shadow_equity="10000", max_capital_quote="4000", live=False),
        balance_fn=lambda _ccy: Decimal("95"),
    )
    assert asyncio.run(sc._resolve_equity(None)) == Decimal("4000")


def test_shadow_equity_ignored_for_strict_live() -> None:
    sc = StrategyScanner(
        _cfg(shadow=False, shadow_equity="10000", live=True),
        balance_fn=lambda _ccy: Decimal("95"),
    )
    assert asyncio.run(sc._resolve_equity(None)) == Decimal("95")


def test_invalid_shadow_equity_rejected() -> None:
    with pytest.raises(ValueError):
        _cfg(shadow=True, shadow_equity="0")
