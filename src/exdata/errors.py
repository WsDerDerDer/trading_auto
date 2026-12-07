# -*- coding: utf-8 -*-
"""错误契约。

工具**不向上抛异常**：参数错误、上游报错、限频都用 {"ok": false, "error": {...}} 返回，
让 agent 能读到原因并自我纠正。只有编程错误（bug）才会冒泡到 MCP 层。
"""


class ExDataError(Exception):
    """可预期的失败：参数非法、上游拒绝、数据缺失。"""

    def __init__(self, code, message, hint=None, **detail):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.detail = detail

    def to_dict(self):
        err = {"code": self.code, "message": self.message}
        if self.hint:
            err["hint"] = self.hint
        if self.detail:
            err["detail"] = self.detail
        return {"ok": False, "error": err}


def bad_argument(message, hint=None, **detail):
    return ExDataError("bad_argument", message, hint, **detail)


def unsupported(message, hint=None, **detail):
    return ExDataError("unsupported", message, hint, **detail)


def upstream(exchange, message, status=None, hint=None, **detail):
    d = dict(detail)
    if status is not None:
        d["http_status"] = status
    d["exchange"] = exchange
    return ExDataError("upstream_error", message, hint, **d)


def not_found(message, hint=None, **detail):
    return ExDataError("not_found", message, hint, **detail)


def rate_limited(exchange, message="上游限频，已重试仍失败", hint=None, **detail):
    return ExDataError(
        "rate_limited",
        message,
        hint or "稍等几秒再调用；或减少 symbols 数量、降低 limit。",
        exchange=exchange,
        **detail,
    )
