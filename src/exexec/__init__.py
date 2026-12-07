# -*- coding: utf-8 -*-
"""exexec —— 基于 ccxt 的 OKX / Binance 统一交易所执行底座（现货 / 杠杆 / 永续及交割合约）。

模块入口
--------

* :mod:`exexec.models`    —— 跨模块数据契约（Decimal、枚举、订单/持仓/资金费模型）
* :mod:`exexec.config`    —— 交易所与市场配置校验
* :mod:`exexec.exchanges` —— 统一交易所适配层（``ExchangeAdapter``、``OkxAdapter``、``BinanceAdapter``）
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
