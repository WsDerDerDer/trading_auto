# -*- coding: utf-8 -*-
"""安全密码输入器：支持本地浏览器密码表单（--web）与终端掩码输入（--cli）。

写入工作区 .env，强制 0600 权限、变量名正则校验、防换行注入、64KB 请求体上限与原子替换，
绝不在 stdout/stderr/日志中输出任何密钥明文（P0-11）。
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
from typing import Dict
from urllib.parse import parse_qs


DEFAULT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

#: 合法环境变量名正则（防止注入 `=`、空格或非法控制字符）
VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")

#: Web 表单 POST 请求体上限（64KB）
MAX_BODY_BYTES = 64 * 1024


def validate_env_var_name(name: str) -> str:
    """校验环境变量名是否符合 ``^[A-Z][A-Z0-9_]{1,63}$``。"""
    cleaned = str(name or "").strip()
    if not VAR_NAME_RE.match(cleaned):
        raise ValueError(
            f"非法环境变量名 {name!r}：必须匹配 {VAR_NAME_RE.pattern}"
        )
    return cleaned


def validate_env_value(value: str, var_name: str = "") -> str:
    """校验密钥值：禁止空串以及换行/回车/NUL 字符注入。"""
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


def _upsert_dotenv(env_path: Path, updates: Dict[str, str]) -> None:
    """原子更新 .env 中的指定环境变量，强制 0600 权限并防注入（P0-11）。"""
    validated: Dict[str, str] = {}
    for k, val in updates.items():
        vk = validate_env_var_name(k)
        vv = validate_env_value(val, vk)
        validated[vk] = vv

    env_path = Path(env_path)
    env_path.parent.mkdir(parents=True, exist_ok=True)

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


def run_cli(env_path: Path, default_key_var: str, default_sec_var: str) -> int:
    """终端掩码输入模式（不回显）。"""
    kv = input(f"Key 变量名 [{default_key_var}]: ").strip() or default_key_var
    sv = input(f"Secret 变量名 [{default_sec_var}]: ").strip() or default_sec_var
    ak = getpass("API Key (输入不回显): ").strip()
    sc = getpass("API Secret (输入不回显): ").strip()
    if not ak or not sc:
        print("CANCELLED: empty key or secret")
        return 1
    try:
        _upsert_dotenv(env_path, {kv: ak, sv: sc})
    except ValueError as exc:
        print(f"REJECTED: {exc}")
        return 1
    print(f"SAVED: {kv}(len={len(ak)}), {sv}(len={len(sc)}) -> {env_path}")
    return 0


def run_web(env_path: Path, default_key_var: str, default_sec_var: str, port: int) -> int:
    """启动仅监听 127.0.0.1 的本地一次性密码输入网页。"""
    csrf_token = secrets.token_urlsafe(24)
    state = {"done": False, "rc": 1}

    form_html = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>Binance 子账户 API 安全输入器</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; display: flex; justify-content: center; align-items: center; min-height: 100vh; margin: 0; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 28px; width: 420px; box-shadow: 0 20px 50px rgba(0,0,0,.45); }}
    h2 {{ margin: 0 0 8px; font-size: 18px; color: #f8fafc; }}
    p {{ margin: 0 0 18px; font-size: 13px; color: #94a3b8; line-height: 1.5; }}
    label {{ display: block; font-size: 12px; color: #cbd5e1; margin-bottom: 6px; }}
    input[type=text], input[type=password] {{ width: 100%; box-sizing: border-box; padding: 10px 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; margin-bottom: 14px; }}
    .row {{ display: flex; align-items: center; gap: 8px; margin-bottom: 16px; font-size: 13px; color: #94a3b8; }}
    button {{ width: 100%; padding: 11px; border: 0; border-radius: 8px; background: #2563eb; color: #fff; font-size: 14px; font-weight: 600; cursor: pointer; }}
    button:hover {{ background: #1d4ed8; }}
  </style>
</head>
<body>
  <div class="card">
    <h2>Binance 子账户 API 安全输入器</h2>
    <p>仅本地回环 <code>127.0.0.1</code> 接收，直接写入工作区 <code>.env</code>（0600 权限），提交后服务自动关闭，不会在对话或日志中保留任何明文。</p>
    <form method="POST" action="/save" autocomplete="off">
      <input type="hidden" name="token" value="{csrf_token}">
      <label>API Key 变量名</label>
      <input type="text" name="key_var" value="{default_key_var}" required>
      <label>API Key（掩码）</label>
      <input type="password" id="ak" name="api_key" required autocomplete="off">
      <label>API Secret 变量名</label>
      <input type="text" name="sec_var" value="{default_sec_var}" required>
      <label>API Secret（掩码）</label>
      <input type="password" id="sc" name="api_secret" required autocomplete="off">
      <div class="row">
        <input type="checkbox" id="toggle" onclick="const t=this.checked?'text':'password';ak.type=t;sc.type=t;">
        <label for="toggle" style="margin:0;cursor:pointer;">临时显示字符（核对用）</label>
      </div>
      <button type="submit">安全保存到 .env</button>
    </form>
  </div>
</body>
</html>"""

    done_html = """<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>已保存</title>
<style>body{font-family:sans-serif;background:#0f172a;color:#e2e8f0;display:flex;justify-content:center;align-items:center;height:100vh;margin:0}.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:28px;text-align:center}</style>
</head>
<body><div class="card"><h2>已安全写入 .env</h2><p>本地输入服务已自动关闭，可以关闭此标签页并返回对话。</p></div></body>
</html>"""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return  # 禁止任何请求日志输出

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
            kv = (fields.get("key_var") or [default_key_var])[0].strip()
            sv = (fields.get("sec_var") or [default_sec_var])[0].strip()
            ak = (fields.get("api_key") or [""])[0]
            sc = (fields.get("api_secret") or [""])[0]
            try:
                _upsert_dotenv(env_path, {kv: ak, sv: sc})
            except ValueError:
                self.send_response(400)
                self.end_headers()
                return
            print(f"SAVED: {kv}(len={len(ak.strip())}), {sv}(len={len(sc.strip())}) -> {env_path}", flush=True)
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
    parser = argparse.ArgumentParser(description="安全输入 Binance API 密钥并保存到 .env")
    parser.add_argument("--env-file", default=str(DEFAULT_ENV_PATH), help=".env 输出路径")
    parser.add_argument("--key-var", default="BINANCE_API_KEY", help="API Key 环境变量名")
    parser.add_argument("--secret-var", default="BINANCE_API_SECRET", help="API Secret 环境变量名")
    parser.add_argument("--mode", choices=("web", "cli"), default="web", help="输入模式")
    parser.add_argument("--port", type=int, default=8767, help="web 模式本地端口")
    args = parser.parse_args()
    if args.mode == "cli":
        return run_cli(Path(args.env_file), args.key_var, args.secret_var)
    return run_web(Path(args.env_file), args.key_var, args.secret_var, args.port)


if __name__ == "__main__":
    raise SystemExit(main())
