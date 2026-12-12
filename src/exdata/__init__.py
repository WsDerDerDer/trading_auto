# -*- coding: utf-8 -*-
"""Binance / OKX 公开行情数据工具集（MCP 服务）。

只读，不碰账户与下单。所有对外入口在 `api`，MCP 暴露在 `server`。
"""
__version__ = "1.0.0"

from .exchanges import DEFAULT_EXCHANGE_ARBITER, ExchangeHealthArbiter

__all__ = ["__version__", "ExchangeHealthArbiter", "DEFAULT_EXCHANGE_ARBITER"]
