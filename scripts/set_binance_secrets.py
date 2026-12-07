# -*- coding: utf-8 -*-
"""安全密码输入器：支持本地浏览器密码表单（--web）、终端掩码输入（--cli）与桌面弹窗（--gui）。

写入工作区 .env，绝不在 stdout/stderr/日志中输出任何密钥明文。
"""

from __future__ import annotations

import argparse
from getpass import getpass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import secrets
from typing import Dict
from urllib.parse import parse_qs


DEFAULT_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def _upsert_dotenv(env_path: Path, updates: Dict[str, str]) -> None:
    """原子更新 .env 中的指定环境变量，保留其余行。"""
    existing_lines = (
        env_path.read_text(encoding="utf-8").splitlines()
        if env_path.exists()
        else []
    )
    remaining = dict(updates)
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
    tmp_path = env_path.with_suffix(".env.tmp")
    tmp_path.write_text(content, encoding="utf-8")
    tmp_path.replace(env_path)


def run_cli(env_path: Path, default_key_var: str, default_sec_var: str) -> int:
    """终端掩码输入模式（不回显）。"""
    kv = input(f"Key 变量名 [{default_key_var}]: ").strip() or default_key_var
    sv = input(f"Secret 变量名 [{default_sec_var}]: ").strip() or default_sec_var
    ak = getpass("API Key (输入不回显): ").strip()
    sc = getpass("API Secret (输入不回显): ").strip()
    if not ak or not sc:
        print("CANCELLED: empty key or secret")
        return 1
    _upsert_dotenv(env_path, {kv: ak, sv: sc})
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
    <p>仅本地回环 <code>127.0.0.1</code> 接收，直接写入工作区 <code>.env</code>，提交后服务自动关闭，不会在对话或日志中保留任何明文。</p>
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
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            fields = parse_qs(raw, keep_blank_values=False)
            token = (fields.get("token") or [""])[0]
            if not secrets.compare_digest(token, csrf_token):
                self.send_response(403)
                self.end_headers()
                return
            kv = (fields.get("key_var") or [default_key_var])[0].strip()
            sv = (fields.get("sec_var") or [default_sec_var])[0].strip()
            ak = (fields.get("api_key") or [""])[0].strip()
            sc = (fields.get("api_secret") or [""])[0].strip()
            if not kv or not sv or not ak or not sc:
                self.send_response(400)
                self.end_headers()
                return
            _upsert_dotenv(env_path, {kv: ak, sv: sc})
            print(f"SAVED: {kv}(len={len(ak)}), {sv}(len={len(sc)}) -> {env_path}", flush=True)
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
