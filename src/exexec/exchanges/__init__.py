# -*- coding: utf-8 -*-
"""交易所适配器包。

对外只暴露两件事：具体适配器类，以及**不联网**的工厂
:func:`build_adapter`。工厂只做构造，不调用 ``load_markets``——这样
``exexec check`` 可以在完全离线的环境里验证"两个适配器都能构建"。

``common`` 里的纯函数（Decimal 量化、client id、密钥掩码）一并从本包
重导出，调用方不必记住 ``exexec.exchanges.common`` 这个更长的路径。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import common
from .base import (
    ExchangeAdapter,
    GridAuthError,
    GridExchangeError,
    GridNotSupported,
    GridOrderRejected,
    Secrets,
)
from .binance import BinanceAdapter
from .common import (
    CLIENT_ID_MAX_LEN,
    ceil_to_step,
    check_min_amount,
    check_min_notional,
    floor_to_step,
    make_client_id,
    quantize_to_step,
    resolve_exchange_name,
    scrub_secrets,
    translate_error,
)
from .okx import OkxAdapter

if TYPE_CHECKING:
    from ..config import ExchangeConfig

__all__ = [
    "ExchangeAdapter",
    "Secrets",
    "GridExchangeError",
    "GridAuthError",
    "GridNotSupported",
    "GridOrderRejected",
    "OkxAdapter",
    "BinanceAdapter",
    "ADAPTERS",
    "build_adapter",
    "common",
    # common.py 的纯函数（重导出，便于离线测试与策略层复用）
    "CLIENT_ID_MAX_LEN",
    "quantize_to_step",
    "floor_to_step",
    "ceil_to_step",
    "check_min_notional",
    "check_min_amount",
    "make_client_id",
    "scrub_secrets",
    "translate_error",
]

#: 交易所名 -> 适配器类。键是小写，与 ``exchange.name`` 一致。
ADAPTERS = {
    "okx": OkxAdapter,
    "binance": BinanceAdapter,
}


def build_adapter(exchange_cfg: "ExchangeConfig", secrets: Secrets,
                  sandbox: bool = False) -> ExchangeAdapter:
    """按 ``exchange_cfg.name`` 构造适配器。

    * **纯构造**：不联网、不加载市场、不校验密钥是否有效；
    * 未知交易所名抛 ``ValueError``（列出支持的名字）；
    * ``sandbox`` 形参优先于配置里的 ``sandbox``；
    * ``exchange_cfg`` 既可以是 :class:`exexec.config.ExchangeConfig`，也可以是
      完整的 :class:`exexec.config.BotConfig`——后者才有 ``market.margin_mode``
      与 ``market.leverage``。``ExchangeConfig`` 按契约只有 ``name``/``sandbox``，
      把整个 ``BotConfig`` 传进来是让保证金模式/杠杆真正到达适配器的唯一途径
      （适配器内部用 ``common.resolve_margin_mode`` 等兼容两者）。

    离线验收用的就是这个函数：``build_adapter`` 对 okx 与 binance 各成功
    返回一个实例即可证明"两个适配器能构建"。
    """
    name = resolve_exchange_name(exchange_cfg, "")
    adapter_cls = ADAPTERS.get(name)
    if adapter_cls is None:
        raise ValueError(
            f"不支持的交易所 {name!r}，可选: {', '.join(sorted(ADAPTERS))}"
        )
    return adapter_cls(exchange_cfg, secrets, sandbox)
