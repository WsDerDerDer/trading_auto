# -*- coding: utf-8 -*-
"""允许 ``python -m exbot`` 直接运行 CLI。"""

from __future__ import annotations

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
