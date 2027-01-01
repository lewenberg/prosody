#!/usr/bin/env python3
"""Minimal zero-dependency local web chat UI + CORS-free proxy for local vLLM (:8001)."""

from __future__ import annotations

import http.server
import json
import socketserver
import urllib.request

VLLM_URL = "http://127.0.0.1:8001/v1/completions"
MODEL_ID = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated"
PORT = 8090

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Local vLLM Chat</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Inter", sans-serif; background: #0f1115; color: #e6e8ee; height: 100vh; display: flex; flex-direction: column; }
  header { padding: 10px 16px; border-bottom: 1px solid #222631; display: flex; align-items: center; gap: 12px; flex-wrap: wrap; background: #14171f; }
  header h1 { font-size: 14px; font-weight: 600; margin: 0; color: #fff; }
  .pill { font-size: 12px; color: #9aa3b2; background: #1d2230; padding: 3px 8px; border-radius: 6px; font-family: ui-monospace, monospace; }
  .controls { margin-left: auto; display: flex; align-items: center; gap: 8px; font-size: 12px; color: #9aa3b2; }
  input[type=number] { width: 64px; background: #0f1115; border: 1px solid #2a3040; color: #e6e8ee; border-radius: 6px; padding: 4px 6px; font-size: 12px; }
  button { background: #262d3d; color: #e6e8ee; border: 1px solid #353e54; border-radius: 6px; padding: 6px 12px; font-size: 12px; cursor: pointer; }
  button:hover { background: #313a4f; }
  button.primary { background: #3b82f6; border-color: #3b82f6; color: #fff; font-weight: 600; }
  button.primary:hover { background: #2563eb; }
  .sysbar { padding: 8px 16px; border-bottom: 1px solid #1e222d; background: #12151c; display: flex; gap: 8px; align-items: flex-start; }
  .sysbar label { font-size: 11px; color: #8b94a6; padding-top: 6px; white-space: nowrap; }
  .sysbar textarea { flex: 1; background: #0f1115; border: 1px solid #262c3a; color: #e6e8ee; border-radius: 6px; padding: 6px 8px; font-size: 12px; font-family: inherit; resize: vertical; min-height: 32px; max-height: 160px; }
  #chat { flex: 1; overflow-y: auto; padding: 18px 16px; display: flex; flex-direction: column; gap: 12px; max-width: 900px; width: 100%; margin: 0 auto; }
  .msg { padding: 10px 14px; border-radius: 10px; line-height: 1.5; white-space: pre-wrap; word-break: break-word; font-size: 14px; max-width: 85%; }
  .msg.user { align-self: flex-end; background: #1f3354; border: 1px solid #2b4775; }
  .msg.assistant { align-self: flex-start; background: #171b24; border: 1px solid #252b38; }
  .composer { border-top: 1px solid #222631; padding: 12px 16px; background: #14171f; }
  .composer-inner { max-width: 900px; margin: 0 auto; display: flex; gap: 8px; }
  #input { flex: 1; background: #0f1115; border: 1px solid #2a3040; color: #e6e8ee; border-radius: 8px; padding: 10px 12px; font-size: 14px; font-family: inherit; resize: none; min-height: 44px; max-height: 180px; }
  #input:focus, textarea:focus { outline: none; border-color: #3b82f6; }
</style>
</head>
<body>
<header>
  <h1>Local vLLM Chat</h1>
  <span class="pill" id="modelPill">huihui-ai/Huihui-Qwen4-35B-A3B-abliterated</span>
  <div class="controls">
    <label>Temp <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7" /></label>
    <label>Max <input id="maxTok" type="number" step="64" min="32" max="3072" value="512" /></label>
    <button id="clearBtn">Clear</button>
  </div>
</header>
<div class="sysbar">
  <label for="sys">System</label>
  <textarea id="sys" rows="1">You are a helpful assistant.</textarea>
</div>
<main id="chat"></main>
<div class="composer">
  <div class="composer-inner">
    <textarea id="input" rows="1" placeholder="Message... (Enter to send, Shift+Enter for newline)"></textarea>
    <button class="primary" id="sendBtn">Send</button>
  </div>
</div>
<script>
const chatEl = document.getElementById("chat");
const inputEl = document.getElementById("input");
const sysEl = document.getElementById("sys");
const tempEl = document.getElementById("temp");
const maxTokEl = document.getElementById("maxTok");
const sendBtn = document.getElementById("sendBtn");
const clearBtn = document.getElementById("clearBtn");

let history = [];
let busy = false;

function addBubble(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
  return div;
}

function formatChatML(sys, msgs) {
  let out = `<|im_start|>system\n${sys}<|im_end|>\n`;
  for (const m of msgs) out += `<|im_start|>${m.role}\n${m.content}<|im_end|>\n`;
  out += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  return out;
}

async function send() {
  const text = inputEl.value.trim();
  if (!text || busy) return;
  busy = true;
  sendBtn.disabled = true;
  inputEl.value = "";
  history.push({ role: "user", content: text });
  addBubble("user", text);
  const botEl = addBubble("assistant", "");

  try {
    const resp = await fetch("/api/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        prompt: formatChatML(sysEl.value.trim(), history),
        temperature: parseFloat(tempEl.value) || 0.7,
        max_tokens: parseInt(maxTokEl.value, 10) || 512,
      }),
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "", full = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop() || "";
      for (const line of lines) {
        const s = line.trim();
        if (!s.startsWith("data: ")) continue;
        const body = s.slice(6).trim();
        if (body === "[DONE]") continue;
        try {
          const obj = JSON.parse(body);
          const tok = obj.choices?.[0]?.text || "";
          if (tok) {
            full += tok;
            botEl.textContent = full;
            chatEl.scrollTop = chatEl.scrollHeight;
          }
        } catch {}
      }
    }
    history.push({ role: "assistant", content: full.trim() });
  } catch (err) {
    botEl.textContent = `[error] ${err}`;
    history.pop();
  } finally {
    busy = false;
    sendBtn.disabled = false;
    inputEl.focus();
  }
}

sendBtn.onclick = send;
clearBtn.onclick = () => { history = []; chatEl.innerHTML = ""; inputEl.focus(); };
inputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
});
inputEl.focus();
</script>
</body>
</html>
"""


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/api/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        req_data = json.loads(self.rfile.read(length).decode("utf-8"))
        payload = {
            "model": MODEL_ID,
            "prompt": req_data["prompt"],
            "temperature": req_data.get("temperature", 0.7),
            "max_tokens": req_data.get("max_tokens", 512),
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "stream": True,
        }
        up_req = urllib.request.Request(
            VLLM_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with urllib.request.urlopen(up_req, timeout=180) as resp:
            for raw in resp:
                self.wfile.write(raw)
                self.wfile.flush()


class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True


if __name__ == "__main__":
    print(f"Web UI ready at http://127.0.0.1:{PORT}", flush=True)
    with ReusableTCPServer(("127.0.0.1", PORT), Handler) as httpd:
        httpd.serve_forever()
