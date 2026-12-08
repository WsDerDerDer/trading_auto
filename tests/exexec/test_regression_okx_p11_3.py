# -*- coding: utf-8 -*-
"""回归：ccxt 的 DEBUG 请求日志不得出现密钥明文。

审计缺陷（P11-3）：``exexec run --log-level DEBUG`` 时，ccxt 在
``fetch()`` 里用 ``self.logger.debug("%s %s, Request: %s %s", method, url,
headers, body)`` 把**请求头原样**打进日志（ccxt/base/exchange.py），其中含
``OK-ACCESS-KEY`` / ``OK-ACCESS-PASSPHRASE`` / ``OK-ACCESS-SIGN`` 明文。
适配器层的 ``scrub_secrets`` 只清洗异常文本，覆盖不到 ccxt 自己的 logger；
cli 的 ``logging.basicConfig`` 更不感知密钥。需求 9"日志不许出现密钥明文"
被破坏。

实测复现（修复前，本测试的"红"基线）：

    DEBUG | POST https://www.okx.com/api/v5/account/quick-margin-borrow-repay, \
Request: {'OK-ACCESS-KEY': 'AKID-...', 'OK-ACCESS-PASSPHRASE': 'PASS-...', ...}

修复后：适配器构造 client 时在 ``client.logger``（即全部 ccxt 实例共享的
``logging.getLogger('ccxt.base.exchange')``）上挂掩码过滤器
（:class:`exexec.exchanges.okx._CcxtSecretLogScrubber`）——密钥字面量与
``OK-ACCESS-KEY/SIGN/PASSPHRASE`` 的值统一替换成 ``***``；URL 等非敏感
内容保留（掩码不是静音）。

测试**完全离线**：session/open 打桩让请求在日志行之后、真实网络之前失败；
日志通过捕获 handler 收集，结束后恢复 logging 状态。
"""

from __future__ import annotations

import asyncio
import logging
import re
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from exexec.config import ExchangeConfig
from exexec.exchanges import GridExchangeError, OkxAdapter, Secrets
from exexec.exchanges.okx import _CcxtSecretLogScrubber
from exexec.models import MarginMode

pytestmark = pytest.mark.offline

#: 与适配器其它假密钥不同：这里必须"看起来真实"，才能测出"是否原样进日志"。
FAKE_API_KEY = "AKID-must-not-leak-1234567890"
FAKE_SECRET = "SK-must-not-leak-abcdefg0123456789"
FAKE_PASSPHRASE = "PASS-must-not-leak-zz"
FAKE_SECRETS = Secrets(FAKE_API_KEY, FAKE_SECRET, FAKE_PASSPHRASE)

OKX_MARKET: Dict[str, Any] = {
    "id": "BTC-USDT",
    "symbol": "BTC/USDT",
    "base": "BTC",
    "quote": "USDT",
    "type": "spot",
    "spot": True,
    "margin": True,
    "precision": {"amount": 1e-08, "price": 0.1},
    "limits": {"amount": {"min": 0.00001}, "price": {}, "cost": {"min": None}},
}

#: ccxt 请求日志里 OK-ACCESS-SIGN 的值是 base64 签名（不是配置字面量，
#: 只能按字段名掩码）；修复后不应再出现"长 base64 未掩码"的形态。
_UNMASKED_SIGN = re.compile(r"OK-ACCESS-SIGN['\"]?\s*[:=]\s*['\"][A-Za-z0-9+/=]{20,}")


class _BoomSession:
    """日志行在 transport 之前发出（ccxt fetch() 先 debug 后发请求）；
    这个替身让请求在真实网络之前失败，测试保持完全离线。"""

    headers: Dict[str, str] = {}

    def post(self, *args, **kwargs):
        raise RuntimeError("offline-stub")

    def get(self, *args, **kwargs):
        raise RuntimeError("offline-stub")

    async def close(self):
        return None


def _adapter() -> OkxAdapter:
    cfg = ExchangeConfig(name="okx")
    cfg.margin_mode = MarginMode.ISOLATED
    adapter = OkxAdapter(cfg, FAKE_SECRETS)
    adapter._ex.markets = {OKX_MARKET["symbol"]: OKX_MARKET}
    adapter._ex.markets_by_id = {OKX_MARKET["id"]: [OKX_MARKET]}
    adapter._ex.currencies = {"USDT": {"id": "USDT", "code": "USDT"}}
    adapter._markets_loaded = True
    # 跳过 aiohttp 会话创建；日志行在 open 之后、session 调用之前发出。
    adapter._ex.open = lambda *a, **k: None
    adapter._ex.session = _BoomSession()
    return adapter


def _capture_ccxt_logs():
    """挂 DEBUG 捕获 handler，返回 (记录列表, 清理函数)。"""
    ccxt_logger = logging.getLogger("ccxt.base.exchange")
    records: List[str] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    original_level = ccxt_logger.level
    handler = _Capture(level=logging.DEBUG)
    ccxt_logger.addHandler(handler)
    ccxt_logger.setLevel(logging.DEBUG)

    def cleanup():
        ccxt_logger.removeHandler(handler)
        ccxt_logger.setLevel(original_level)

    return records, cleanup


def _borrow_offline(adapter) -> None:
    async def scenario():
        try:
            await adapter.margin_borrow("USDT", Decimal("10"), "BTC/USDT")
        except GridExchangeError:
            pass  # offline-stub 的预期失败；我们要的是它之前的那行日志

    asyncio.run(scenario())


def test_okx_ccxt_debug_log_never_contains_secrets():
    """DEBUG 请求日志里不得出现 key/secret/passphrase 明文或未掩码的签名。"""
    adapter = _adapter()
    records, cleanup = _capture_ccxt_logs()
    try:
        _borrow_offline(adapter)
    finally:
        cleanup()
        asyncio.run(adapter.close())

    request_records = [t for t in records if "Request:" in t]
    assert request_records, (
        "测试前提：ccxt 应发出至少一条 DEBUG 请求日志（否则测的是空集）"
    )

    for text in records:
        assert FAKE_API_KEY not in text, f"API key 明文泄漏进日志: {text[:200]}"
        assert FAKE_SECRET not in text, f"secret 明文泄漏进日志: {text[:200]}"
        assert FAKE_PASSPHRASE not in text, f"passphrase 明文泄漏进日志: {text[:200]}"
        assert _UNMASKED_SIGN.search(text) is None, (
            f"OK-ACCESS-SIGN 签名值未掩码: {text[:200]}"
        )


def test_okx_ccxt_debug_log_is_masked_not_silenced():
    """掩码不能变成静音：URL、请求体与非敏感头仍在日志里，敏感值是 ***。"""
    adapter = _adapter()
    records, cleanup = _capture_ccxt_logs()
    try:
        _borrow_offline(adapter)
    finally:
        cleanup()
        asyncio.run(adapter.close())

    request_text = next((t for t in records if "Request:" in t), "")
    assert "quick-margin-borrow-repay" in request_text, (
        "URL 应保留（掩码≠静音）"
    )
    assert '***' in request_text, "敏感头值应替换成 ***"
    assert "OK-ACCESS-KEY" in request_text, "字段名保留，只掩码值"
    assert "OK-ACCESS-TIMESTAMP" in request_text, "非敏感头不应被掩码"
    # 请求体（下单参数，不含密钥）也保留
    assert "borrow" in request_text


def test_okx_secret_guard_attached_once_and_merged():
    """多个适配器实例共享同一 logger：过滤器只挂一份，字面量合并掩码。"""
    import logging as _logging

    first = _adapter()
    ccxt_logger = logging.getLogger("ccxt.base.exchange")
    scrubber = getattr(ccxt_logger, "_gridbot_secret_scrubber", None)
    assert scrubber is not None, "构造适配器后必须已挂密钥掩码过滤器"
    filters_count = sum(1 for f in ccxt_logger.filters
                        if isinstance(f, _CcxtSecretLogScrubber))
    assert filters_count == 1, "过滤器必须幂等：不因构造多个适配器而重复挂载"

    second = _adapter()
    scrubber2 = getattr(ccxt_logger, "_gridbot_secret_scrubber", None)
    assert scrubber2 is scrubber, "第二个适配器应复用同一过滤器并合并字面量"
    # 两个适配器的假密钥都被注册进掩码表
    merged = " ".join(scrubber._literals)
    assert FAKE_API_KEY in merged and first._secrets.api_key in merged
    asyncio.run(first.close())
    asyncio.run(second.close())
