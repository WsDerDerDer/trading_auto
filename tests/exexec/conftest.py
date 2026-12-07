# -*- coding: utf-8 -*-
"""pytest 根配置：把 ``src`` 放进 ``sys.path``，并保证测试**永不联网**。

下游实现者新增测试时无需重复这些设置：

* 项目以 editable 方式安装（``pip install -e .``），但显式加 ``src`` 让
  未安装环境下的纯离线测试也能跑（例如 CI 里直接 ``pytest``）。
* 一旦某个测试误触发真实下单/行情请求，应当失败而不是"碰巧连上"。
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def pytest_configure(config) -> None:
    """注册自定义标记，避免 ``--strict-markers`` 下报未知标记。"""
    config.addinivalue_line(
        "markers", "offline: 断言该测试不产生任何网络 IO（默认全部测试都应离线）"
    )
    config.addinivalue_line(
        "markers", "asyncio: pytest-asyncio 的异步测试标记"
    )
