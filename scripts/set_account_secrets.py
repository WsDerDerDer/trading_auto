# -*- coding: utf-8 -*-
"""通用多账号 API 密钥安全输入器（P2-03 / P2-07）。

支持 Binance 与 OKX（含 passphrase）、多账号独立密钥文件（默认 ``.secrets/<account_id>.env``），
强制 ``0600`` 权限、变量名正则校验、防换行注入、64KB 请求体上限与原子替换。
"""

from __future__ import annotations

import argparse
from getpass import getpass
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import re
import secrets
import tempfile
from typing import Dict, Optional, Tuple
from urllib.parse import parse_qs

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
MAX_BODY_BYTES = 64 * 1024
SUPPORTED_EXCHANGES = ("binance", "okx")


def validate_env_var_name(name: str) -> str:
    cleaned = str(name or "").strip()
    if not VAR_NAME_RE.match(cleaned):
        raise ValueError(
            f"非法环境变量名 {name!r}：必须匹配 {VAR_NAME_RE.pattern}"
        )
    return cleaned


def validate_env_value(value: str, var_name: str = "") -> str:
    if not isinstance(value, str):
        raise ValueError(f"变量 {var_name or '<unknown>'} 的值必须是字符串")
    if "\n" in value or "\r" in value or "\x00" in value:
        raise ValueError(
            f"变量 {var_name or '<unknown>'} 的值包含非法换行或控制字符，已拒绝写入"
        )
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"变量 {var_name or '<unknown>'} 的值不能为空")
    return cleaned


def derive_default_var_names(
    exchange: str,
    account_id: str,
) -> Tuple[str, str, Optional[str]]:
    """根据 ``exchange`` 与 ``account_id`` 派生默认环境变量名。"""
    ex = str(exchange or "").strip().lower()
    if ex not in SUPPORTED_EXCHANGES:
        raise ValueError(f"不支持的交易所 {exchange!r}，可选: {', '.join(SUPPORTED_EXCHANGES)}")
    slug = re.sub(r"[^A-Za-z0-9]+", "_", str(account_id or ex).strip()).strip("_").upper()
    if not slug or not slug[0].isalpha():
        slug = f"{ex.upper()}_{slug}" if slug else ex.upper()
    key_var = validate_env_var_name(f"{slug}_API_KEY")
    sec_var = validate_env_var_name(f"{slug}_API_SECRET")
    pass_var = validate_env_var_name(f"{slug}_PASSPHRASE") if ex == "okx" else None
    return key_var, sec_var, pass_var


def upsert_dotenv(env_path: Path, updates: Dict[str, str]) -> None:
    """原子更新指定 ``.env`` 文件，强制 ``0600`` 权限并防换行注入。"""
    validated: Dict[str, str] = {}
    for k, val in updates.items():
        vk = validate_env_var_name(k)
        vv = validate_env_value(val, vk)
        validated[vk] = vv

    env_path = Path(env_path)
    env_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix" and env_path.parent.name == ".secrets":
        try:
            os.chmod(env_path.parent, 0o700)
        except OSError:
            pass

    existing_lines = (
        env_path.read_text(encoding="utf-8").splitlines()
        if env_path.exists()
        else []
    )
    remaining = dict(validated)
    new_lines = []
    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        k = line.split("=", 1)[0].strip()
        if k in remaining:
            val = remaining.pop(k)
            new_lines.append(f"{k}={val}")
        else:
            new_lines.append(line)
    for k, val in remaining.items():
        new_lines.append(f"{k}={val}")
    content = "\n".join(new_lines) + "\n"

    tmp_name = ""
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(env_path.parent),
            prefix=".env.tmp.",
            delete=False,
        ) as tmp_file:
            tmp_name = tmp_file.name
            if os.name == "posix":
                os.chmod(tmp_name, 0o600)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, env_path)
        if os.name == "posix":
            os.chmod(env_path, 0o600)
    except Exception:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
        raise


def run_cli(
    env_path: Path,
    exchange: str,
    account_id: str,
    key_var: str,
    sec_var: str,
    pass_var: Optional[str],
) -> int:
    """终端掩码输入模式（不回显）。"""
    kv = input(f"[{account_id}] Key 变量名 [{key_var}]: ").strip() or key_var
    sv = input(f"[{account_id}] Secret 变量名 [{sec_var}]: ").strip() or sec_var
    ak = getpass("API Key (输入不回显): ")
    sc = getpass("API Secret (输入不回显): ")
    updates: Dict[str, str] = {kv: ak, sv: sc}

    pv: Optional[str] = None
    pp = ""
    if exchange == "okx" or pass_var:
        default_pv = pass_var or f"{account_id.upper()}_PASSPHRASE"
        pv = input(f"[{account_id}] Passphrase 变量名 [{default_pv}]: ").strip() or default_pv
        pp = getpass("API Passphrase (输入不回显): ")
        updates[pv] = pp

    try:
        upsert_dotenv(env_path, updates)
    except ValueError as exc:
        print(f"REJECTED: {exc}")
        return 1
    summary = f"{kv}(len={len(ak.strip())}), {sv}(len={len(sc.strip())})"
    if pv:
        summary += f", {pv}(len={len(pp.strip())})"
    print(f"SAVED[{account_id}]: {summary} -> {env_path}")
    return 0


def run_web(
    env_path: Path,
    exchange: str,
    account_id: str,
    key_var: str,
    sec_var: str,
    pass_var: Optional[str],
    port: int,
) -> int:
    """启动仅监听 127.0.0.1 的本地一次性多账号密码输入网页。"""
    csrf_token = secrets.token_urlsafe(24)
    state = {"done": False, "rc": 1}
    need_pass = exchange == "okx" or bool(pass_var)
    pass_html = ""
    if need_pass:
        pv_val = pass_var or f"{account_id.upper()}_PASSPHRASE"
        pass_html = f"""
      <label>API Passphrase 变量名</label>
      <input type="text" name="pass_var" value="{pv_val}" required>
      <label>API Passphrase（掩码）</label>
      <input type="password" id="pp" name="api_passphrase" required autocomplete="off">"""

    form_html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>{exchange.upper()} 账号 {account_id} API 安全输入器</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 28px; width: 420px; box-shadow: 0 20px 50px rgba(0,0,0,.45); }}
    h2 {{ margin: 0 0 8px; font-size: 18px; color: #f8fafc; }}
    p {{ margin: 0 0 18px; font-size: 13px; color: #94a3b8; line-height: 1.5; }}
    label {{ display: block; font-size: 12px; color: #cbd5e1; margin-bottom: 6px; }}
    input[type=text], input[type=password] {{ width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; margin-bottom: 14px; }}
    button {{ width: 100%; padding: 11px; border: 0; border-radius: 8px; background: #2563eb; color: #fff; font-size: 14px; font-weight: 600; cursor: pointer; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>{exchange.upper()} 账号 {account_id} API 安全输入器</h2>
    <p>仅监听 <code>127.0.0.1</code>，写入 <code>{env_path.name}</code>（0600 权限），提交后立即关闭。</p>
    <form method="POST" action="/save" autocomplete="off">
      <input type="hidden" name="token" value="{csrf_token}">
      <label>API Key 变量名</label>
      <input type="text" name="key_var" value="{key_var}" required>
      <label>API Key（掩码）</label>
      <input type="password" id="ak" name="api_key" required autocomplete="off">
      <label>API Secret 变量名</label>
      <input type="text" name="sec_var" value="{sec_var}" required>
      <label>API Secret（掩码）</label>
      <input type="password" id="sc" name="api_secret" required autocomplete="off">{pass_html}
      <button type="submit">安全保存</button>
    </form>
  </div>
</body>
</html>"""

    done_html = """<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>已保存</title></head>
<body><h2>已安全写入密钥文件（0600）</h2></body>
</html>"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path != "/":
                self.send_response(404)
                self.end_headers()
                return
            body = form_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/save":
                self.send_response(404)
                self.end_headers()
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_response(400)
                self.end_headers()
                return
            if length < 0 or length > MAX_BODY_BYTES:
                self.send_response(413)
                self.end_headers()
                return
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            fields = parse_qs(raw, keep_blank_values=False)
            token = (fields.get("token") or [""])[0]
            if not secrets.compare_digest(token, csrf_token):
                self.send_response(403)
                self.end_headers()
                return
            kv = (fields.get("key_var") or [key_var])[0].strip()
            sv = (fields.get("sec_var") or [sec_var])[0].strip()
            ak = (fields.get("api_key") or [""])[0]
            sc = (fields.get("api_secret") or [""])[0]
            updates: Dict[str, str] = {kv: ak, sv: sc}
            if need_pass:
                pv = (fields.get("pass_var") or [pass_var or ""])[0].strip()
                pp = (fields.get("api_passphrase") or [""])[0]
                updates[pv] = pp
            try:
                upsert_dotenv(env_path, updates)
            except ValueError:
                self.send_response(400)
                self.end_headers()
                return
            print(f"SAVED[{account_id}]: {', '.join(updates.keys())} -> {env_path}", flush=True)
            body = done_html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            state["done"] = True
            state["rc"] = 0

    server = HTTPServer(("127.0.0.1", port), Handler)
    print(f"LISTENING: http://127.0.0.1:{port}/", flush=True)
    while not state["done"]:
        server.handle_request()
    server.server_close()
    return state["rc"]


def main() -> int:
    parser = argparse.ArgumentParser(description="通用多账号 API 密钥安全输入器（支持 Binance/OKX）")
    parser.add_argument("--exchange", choices=SUPPORTED_EXCHANGES, required=True, help="交易所")
    parser.add_argument("--account-id", required=True, help="账号唯一标识（与 accounts.yaml 对应）")
    parser.add_argument("--env-file", default=None, help="密钥文件输出路径（默认 .secrets/<account_id>.env）")
    parser.add_argument("--key-var", default=None, help="API Key 环境变量名")
    parser.add_argument("--secret-var", default=None, help="API Secret 环境变量名")
    parser.add_argument("--passphrase-var", default=None, help="OKX API Passphrase 环境变量名")
    parser.add_argument("--mode", choices=("web", "cli"), default="cli", help="输入模式")
    parser.add_argument("--port", type=int, default=8768, help="web 模式本地端口")
    args = parser.parse_args()

    default_kv, default_sv, default_pv = derive_default_var_names(args.exchange, args.account_id)
    kv = args.key_var or default_kv
    sv = args.secret_var or default_sv
    pv = args.passphrase_var or default_pv
    env_path = (
        Path(args.env_file)
        if args.env_file
        else PROJECT_ROOT / ".secrets" / f"{args.account_id}.env"
    )
    if args.mode == "cli":
        return run_cli(env_path, args.exchange, args.account_id, kv, sv, pv)
    return run_web(env_path, args.exchange, args.account_id, kv, sv, pv, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
