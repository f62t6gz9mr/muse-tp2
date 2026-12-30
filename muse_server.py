#!/usr/bin/env python3
"""OpenAI-compatible HTTP server wrapping muse_tp2_df --stdio-server.

Listens on 127.0.0.1:8000 (upstream for model-alias-proxy.py :8001 / :11434).
Fast startup (pure tokenizers + jinja2, no torch/transformers import).
Supports:
  - /v1/chat/completions (streaming SSE & non-streaming, reasoning_content, tool_calls)
  - /v1/completions (streaming SSE & non-streaming)
  - /v1/models, /tokenize, /detokenize, /health, /metrics
  - Multi-turn prefix KV reuse (handled automatically by muse_tp2_df)
  - Temperature, top_p, top_k, seed, custom stop strings
  - Client disconnect abort (SIGINT to engine subprocess during generation)
"""
import argparse
import datetime
import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jinja2
from tokenizers import Tokenizer

EOS_ID = 200001
EOM_ID = 200007
EOT_ID = 200008
START_ID = 200022
MSG_ID = 200023
BOS_ID = 200000

MODEL_NAME = os.environ.get("MUSE_MODEL_NAME", "muse-glimmer-1.5-30b")
DEFAULT_DK = int(os.environ.get("MUSE_DRAFT_K", "7"))
DEFAULT_MAX_SEQ = int(os.environ.get("MUSE_MAX_SEQ", "262144"))
DEFAULT_MAX_TOKENS = int(os.environ.get("MUSE_DEFAULT_MAX_TOKENS", "4096"))

ATEM_CALL_RE = re.compile(
    r"<atem:invoke\s+name=\"([^\"]+)\">\s*(.*?)\s*</atem:invoke>", re.S
)
ATEM_PARAM_RE = re.compile(
    r"<atem:parameter\s+name=\"([^\"]+)\">(.*?)</atem:parameter>", re.S
)


def unescape_xml_attr(s: str) -> str:
    return (
        s.replace("&quot;", '"')
        .replace("&#39;", "'")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
    )


def parse_atem_tool_calls(text: str):
    calls = []
    for m in ATEM_CALL_RE.finditer(text):
        fname = unescape_xml_attr(m.group(1))
        body = m.group(2)
        args = {}
        for pm in ATEM_PARAM_RE.finditer(body):
            pname = unescape_xml_attr(pm.group(1))
            pval_raw = pm.group(2)
            # Try JSON decode for lists/objects/numbers/bools/null; fallback to string.
            try:
                stripped = pval_raw.strip()
                if stripped in ("true", "false", "null") or (
                    len(stripped) >= 2 and stripped[0] in "[{\"" and stripped[-1] in "]}\""
                ):
                    args[pname] = json.loads(stripped)
                else:
                    args[pname] = pval_raw
            except Exception:
                args[pname] = pval_raw
        calls.append(
            {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {
                    "name": fname,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    return calls


class MuseTemplateRenderer:
    def __init__(self, model_dir: str):
        tok_path = os.path.join(model_dir, "tokenizer.json")
        tpl_path = os.path.join(model_dir, "chat_template.jinja")
        self.tok = Tokenizer.from_file(tok_path)
        with open(tpl_path, "r", encoding="utf-8") as f:
            raw_tpl = f.read()
        # Strip HuggingFace-only {% generation %} / {% endgeneration %} tags.
        raw_tpl = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", raw_tpl)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            autoescape=False,
            extensions=["jinja2.ext.do", "jinja2.ext.loopcontrols"],
        )
        env.globals["strftime_now"] = lambda fmt: datetime.datetime.now().strftime(fmt)
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        self.tpl = env.from_string(raw_tpl)

    def _normalize_messages(self, messages):
        out = []
        for m in messages:
            mc = dict(m)
            tcs = mc.get("tool_calls")
            if tcs:
                new_tcs = []
                for tc in tcs:
                    tcc = dict(tc)
                    fn = dict(tcc.get("function") or {})
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            fn["arguments"] = json.loads(args) if args.strip() else {}
                        except Exception:
                            fn["arguments"] = {"_raw": args}
                    elif args is None:
                        fn["arguments"] = {}
                    tcc["function"] = fn
                    new_tcs.append(tcc)
                mc["tool_calls"] = new_tcs
            out.append(mc)
        return out

    def render_chat(self, req: dict) -> str:
        msgs = self._normalize_messages(req.get("messages") or [])
        tools = req.get("tools") or None
        kwargs = dict(req.get("chat_template_kwargs") or {})
        effort = req.get("reasoning_effort") or kwargs.pop("reasoning_effort", None) or "high"
        if str(effort).lower() not in ("low", "medium", "high", "xhigh", "max"):
            effort = "high"
        render_ctx = {
            "messages": msgs,
            "tools": tools,
            "add_generation_prompt": True,
            "reasoning_effort": str(effort).lower(),
            "response_format": req.get("response_format"),
        }
        render_ctx.update(kwargs)
        return self.tpl.render(**render_ctx)

    def encode(self, text: str, add_bos: bool = True):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if add_bos and (not ids or ids[0] != BOS_ID):
            ids = [BOS_ID] + ids
        return ids

    def decode(self, ids, skip_special: bool = False) -> str:
        return self.tok.decode(ids, skip_special_tokens=skip_special)


class EngineClient:
    def __init__(self, binary: str, model_gguf: str, draft_gguf: str, max_seq: int, draft_k: int):
        self.binary = binary
        self.model_gguf = model_gguf
        self.draft_gguf = draft_gguf
        self.max_seq = max_seq
        self.draft_k = draft_k
        self.lock = threading.Lock()
        self.proc = None
        self.ready = False
        self._rx_buf = bytearray()
        self.last_stats = {
            "last_decode_tok_s": 0.0,
            "last_pp_tok_s": 0.0,
            "last_accept_len": 0.0,
            "last_prompt_tokens": 0,
            "last_reused_tokens": 0,
            "total_requests": 0,
            "total_gen_tokens": 0,
            "total_rounds": 0,
            "total_accepted": 0,
        }
        self._start()

    def _start(self):
        cmd = [
            self.binary,
            self.model_gguf,
            self.draft_gguf,
            "--stdio-server",
            str(self.max_seq),
            str(self.draft_k),
        ]
        sys.stderr.write(f"[muse-srv] starting engine: {" ".join(cmd)}\n")
        sys.stderr.flush()
        self._rx_buf.clear()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            bufsize=0,
        )
        raw_line = self._readline()
        line = raw_line.strip() if raw_line else ""
        if not line.startswith("READY"):
            raise RuntimeError(f"Engine failed to start: got {line!r}")
        self.ready = True
        sys.stderr.write(f"[muse-srv] engine {line}\n")
        sys.stderr.flush()

    def _ensure_alive(self):
        if self.proc is None or self.proc.poll() is not None:
            self.ready = False
            self._start()

    def _kill_engine_locked(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self._rx_buf.clear()
        self.ready = False

    def _write_all_locked(self, data: bytes):
        assert self.proc is not None and self.proc.stdin is not None
        fd = self.proc.stdin.fileno()
        mv = memoryview(data)
        total = 0
        while total < len(mv):
            n = os.write(fd, mv[total:])
            if n <= 0:
                raise BrokenPipeError("short write to engine stdin")
            total += n

    def _readline(self, timeout=None):
        """Read one UTF-8 line from unbuffered proc.stdout.
        Returns str (with newline if present),  on EOF, or None on timeout.
        """
        if self.proc is None or self.proc.stdout is None:
            return ""
        fd = self.proc.stdout.fileno()
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while True:
            nl = self._rx_buf.find(b"\n")
            if nl >= 0:
                out = bytes(self._rx_buf[: nl + 1])
                del self._rx_buf[: nl + 1]
                return out.decode("utf-8", errors="replace")
            wait = None
            if deadline is not None:
                wait = deadline - time.monotonic()
                if wait <= 0:
                    return None
            rlist, _, _ = select.select([fd], [], [], wait)
            if not rlist:
                return None
            chunk = os.read(fd, 65536)
            if not chunk:
                if self._rx_buf:
                    out = bytes(self._rx_buf)
                    self._rx_buf.clear()
                    return out.decode("utf-8", errors="replace")
                return ""
            self._rx_buf.extend(chunk)

    def _send_sigint_locked(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.send_signal(signal.SIGINT)
            except Exception:
                pass

    def _resync_stale_locked(self):
        """Defensive guard: ensure engine stdout has zero leftover lines before sending GEN."""
        if self.proc is None or self.proc.stdout is None:
            return
        fd = self.proc.stdout.fileno()
        stale = len(self._rx_buf)
        while True:
            rlist, _, _ = select.select([fd], [], [], 0.0)
            if not rlist:
                break
            chunk = os.read(fd, 65536)
            if not chunk:
                self.ready = False
                raise RuntimeError("Engine exited unexpectedly during resync")
            self._rx_buf.extend(chunk)
            stale += len(chunk)
        if stale > 0:
            self._rx_buf.clear()
            sys.stderr.write(f"[muse-srv] WARN: discarded {stale} stale stdout bytes before GEN; verifying with PING\n")
            sys.stderr.flush()
            self._write_all_locked(b"PING\n")
            t0 = time.monotonic()
            while True:
                line = self._readline(timeout=2.0)
                if line is None:
                    if time.monotonic() - t0 > 10.0:
                        sys.stderr.write("[muse-srv] ERROR: PING resync timed out; killing engine\n")
                        sys.stderr.flush()
                        self._kill_engine_locked()
                        raise RuntimeError("Engine resync timeout")
                    continue
                if not line:
                    self._kill_engine_locked()
                    raise RuntimeError("Engine exited during PING resync")
                if line.strip() == "PONG":
                    return

    def _abort_and_drain_locked(self, reason="aborted stream"):
        """Send SIGINT and drain stdout until DONE/ERR/EOF while still holding self.lock.
        Guarantees zero cross-request pipe desync even on mid-stream disconnects or exceptions.
        """
        t0 = time.monotonic()
        drained = 0
        self._send_sigint_locked()
        last_sig = t0
        while True:
            line = self._readline(timeout=0.5)
            now = time.monotonic()
            if line is None:
                if now - t0 > 30.0:
                    sys.stderr.write(f"[muse-srv] ERROR: {reason} drain timeout after {now - t0:.1f}s ({drained} lines); killing engine\n")
                    sys.stderr.flush()
                    self._kill_engine_locked()
                    return
                if now - last_sig >= 0.5:
                    # Resend SIGINT in case first SIGINT hit prefill before g_abort_req=0 reset.
                    self._send_sigint_locked()
                    last_sig = now
                continue
            if not line:
                sys.stderr.write(f"[muse-srv] WARN: {reason}: engine EOF during drain after {drained} lines\n")
                sys.stderr.flush()
                self.ready = False
                return
            s = line.strip()
            drained += 1
            if s.startswith("DONE ") or s.startswith("ERR "):
                ms = (now - t0) * 1000.0
                sys.stderr.write(f"[muse-srv] {reason}: aborted & drained {drained} lines in {ms:.1f}ms ({s[:80]})\n")
                sys.stderr.flush()
                return

    def abort_current(self):
        # Kept for compatibility; abort+drain is now strictly lock-scoped inside generate_stream finally.
        pass

    def generate_stream(
        self,
        prompt_ids,
        max_tokens: int,
        temp: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        stop_ids=None,
        draft_k: int = None,
    ):
        """Yields (tok, token_id) and finally (done, stats_dict)."""
        if stop_ids is None:
            stop_ids = [EOS_ID, EOT_ID]
        dk = draft_k if draft_k is not None else self.draft_k
        ids_csv = ",".join(str(x) for x in prompt_ids)
        stop_csv = ",".join(str(x) for x in stop_ids)
        cmd = (
            f"GEN max_tokens={max_tokens} dk={dk} temp={temp:.4f} top_p={top_p:.4f} "
            f"top_k={top_k} seed={seed} stop={stop_csv} ids={ids_csv}\n"
        )
        with self.lock:
            self._ensure_alive()
            self._resync_stale_locked()
            assert self.proc is not None and self.proc.stdin and self.proc.stdout
            sent_cmd = False
            done_received = False
            try:
                self._write_all_locked(cmd.encode("utf-8"))
                sent_cmd = True
            except Exception:
                self._kill_engine_locked()
                raise
            try:
                while True:
                    line = self._readline()
                    if not line:
                        done_received = True
                        self.ready = False
                        raise RuntimeError("Engine exited unexpectedly")
                    line = line.strip()
                    if line.startswith("TOK "):
                        yield ("tok", int(line[4:]))
                    elif line.startswith("DONE "):
                        done_received = True
                        stats = {}
                        for part in line[5:].split():
                            if "=" in part:
                                k, v = part.split("=", 1)
                                try:
                                    stats[k] = float(v) if "." in v else int(v)
                                except ValueError:
                                    stats[k] = v
                        gen_n = int(stats.get("gen", 0))
                        dec_s = float(stats.get("dec_s", 0.0))
                        pp_s = float(stats.get("pp_s", 0.0))
                        p_n = int(stats.get("prompt", 0))
                        reused = int(stats.get("reused", 0))
                        rnd = int(stats.get("rounds", 0))
                        acc = int(stats.get("acc", 0))
                        self.last_stats["total_requests"] += 1
                        self.last_stats["total_gen_tokens"] += gen_n
                        self.last_stats["total_rounds"] += rnd
                        self.last_stats["total_accepted"] += acc
                        self.last_stats["last_prompt_tokens"] = p_n
                        self.last_stats["last_reused_tokens"] = reused
                        if dec_s > 0.01 and gen_n > 1:
                            self.last_stats["last_decode_tok_s"] = (gen_n - 1) / dec_s
                        if pp_s > 0.001 and p_n > reused:
                            self.last_stats["last_pp_tok_s"] = (p_n - reused) / pp_s
                        if rnd > 0:
                            self.last_stats["last_accept_len"] = acc / rnd
                        yield ("done", stats)
                        return
                    elif line.startswith("ERR "):
                        done_received = True
                        raise RuntimeError(f"Engine error: {line}")
            finally:
                if sent_cmd and not done_received:
                    self._abort_and_drain_locked("client disconnect/abort")


class IncrementalSegmentDecoder:
    """UTF-8 safe streaming decoder for a single Muse assistant segment."""

    def __init__(self, renderer: MuseTemplateRenderer):
        self.renderer = renderer
        self.ids = []
        self.emitted_len = 0

    def push(self, tid: int) -> str:
        self.ids.append(tid)
        txt = self.renderer.decode(self.ids, skip_special=False)
        # Hold back incomplete trailing UTF-8 replacement character
        if txt.endswith("\ufffd"):
            return ""
        new = txt[self.emitted_len :]
        self.emitted_len = len(txt)
        return new

    def flush(self) -> str:
        txt = self.renderer.decode(self.ids, skip_special=False)
        new = txt[self.emitted_len :]
        self.emitted_len = len(txt)
        return new


class MuseSegmentParser:
    """Parses raw token stream after '<|start|>assistant' into OpenAI deltas.

    Emits tuples:
      ('reasoning', text)
      ('content', text)
      ('tool_call', call_dict)
    """

    def __init__(self, renderer: MuseTemplateRenderer):
        self.renderer = renderer
        self.state = "header"  # header -> body
        self.header_ids = []
        self.recipient = "user"
        self.seg_dec = IncrementalSegmentDecoder(renderer)
        self.tool_buf = []
        self.had_tool_calls = False

    def _finish_header(self):
        hdr = self.renderer.decode(self.header_ids, skip_special=False).strip()
        # Expected: "to=self", "to=user", "to=commentary", "to=<tool_name>"
        if "to=" in hdr:
            self.recipient = hdr.split("to=", 1)[1].strip().split()[0]
        else:
            self.recipient = "user"
        self.header_ids = []
        self.seg_dec = IncrementalSegmentDecoder(self.renderer)
        self.tool_buf = []
        self.state = "body"

    def feed(self, tid: int):
        out = []
        if tid == START_ID:
            # Flush previous body segment if any
            if self.state == "body":
                out.extend(self._close_body())
            self.state = "header"
            self.header_ids = []
            return out
        if tid == EOM_ID:
            if self.state == "body":
                out.extend(self._close_body())
            self.state = "header"
            self.header_ids = []
            return out
        if tid in (EOS_ID, EOT_ID):
            if self.state == "body":
                out.extend(self._close_body())
            return out
        if self.state == "header":
            if tid == MSG_ID:
                self._finish_header()
            else:
                self.header_ids.append(tid)
            return out

        # body state
        if self.recipient == "self":
            ch = self.seg_dec.push(tid)
            if ch:
                out.append(("reasoning", ch))
        elif self.recipient in ("user", "commentary"):
            ch = self.seg_dec.push(tid)
            if ch:
                out.append(("content", ch))
        else:
            self.tool_buf.append(tid)
        return out

    def _close_body(self):
        out = []
        if self.recipient == "self":
            ch = self.seg_dec.flush()
            if ch:
                out.append(("reasoning", ch))
        elif self.recipient in ("user", "commentary"):
            ch = self.seg_dec.flush()
            if ch:
                out.append(("content", ch))
        else:
            raw = self.renderer.decode(self.tool_buf, skip_special=False)
            calls = parse_atem_tool_calls(raw)
            if calls:
                self.had_tool_calls = True
                for c in calls:
                    out.append(("tool_call", c))
            elif raw:
                out.append(("content", raw))
        self.tool_buf = []
        return out

    def finish(self):
        if self.state == "body":
            return self._close_body()
        return []


RENDERER: MuseTemplateRenderer = None
ENGINE: EngineClient = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_sse(self, obj):
        payload = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")
        self.wfile.write(b"%x\r\n" % len(payload) + payload + b"\r\n")
        self.wfile.flush()

    def _read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n))

    def log_message(self, fmt, *args):
        sys.stderr.write("[muse-http] %s %s\n" % (self.address_string(), fmt % args))

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/health":
            return self._send_json(
                {"status": "ok" if ENGINE.ready else "degraded", "backend": "muse_tp2_df", "max_seq": ENGINE.max_seq}
            )
        if path == "/v1/models":
            return self._send_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_NAME,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "local-muse-tp2-df",
                            "max_model_len": ENGINE.max_seq,
                        }
                    ],
                }
            )
        if path == "/metrics":
            st = ENGINE.last_stats
            kv_perc = min(1.0, st["last_prompt_tokens"] / max(1, ENGINE.max_seq))
            lines = [
                "# HELP vllm:kv_cache_usage_perc KV cache usage ratio",
                "# TYPE vllm:kv_cache_usage_perc gauge",
                f'vllm:kv_cache_usage_perc{{model_name="{MODEL_NAME}"}} {kv_perc:.4f}',
                "# HELP muse_tp2_last_decode_tok_s Last decode throughput (tok/s)",
                "# TYPE muse_tp2_last_decode_tok_s gauge",
                f"muse_tp2_last_decode_tok_s {st['last_decode_tok_s']:.2f}",
                "# HELP muse_tp2_last_pp_tok_s Last prefill throughput (tok/s)",
                "# TYPE muse_tp2_last_pp_tok_s gauge",
                f"muse_tp2_last_pp_tok_s {st['last_pp_tok_s']:.2f}",
                "# HELP muse_tp2_last_accept_len Last mean accepted draft tokens/round",
                "# TYPE muse_tp2_last_accept_len gauge",
                f"muse_tp2_last_accept_len {st['last_accept_len']:.3f}",
                "# HELP muse_tp2_total_requests Total completed requests",
                "# TYPE muse_tp2_total_requests counter",
                f"muse_tp2_total_requests {st['total_requests']}",
                "# HELP muse_tp2_total_gen_tokens Total generated tokens",
                "# TYPE muse_tp2_total_gen_tokens counter",
                f"muse_tp2_total_gen_tokens {st['total_gen_tokens']}",
                "",
            ]
            data = "\n".join(lines).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self._send_json({"error": {"message": f"not found: {path}"}}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            req = self._read_json()
        except Exception as e:
            return self._send_json({"error": {"message": f"invalid json: {e}"}}, 400)

        if path == "/tokenize":
            if "messages" in req:
                txt = RENDERER.render_chat(req)
            else:
                txt = str(req.get("prompt", ""))
            ids = RENDERER.encode(txt, add_bos=True)
            return self._send_json({"count": len(ids), "max_model_len": ENGINE.max_seq, "tokens": ids})

        if path == "/detokenize":
            ids = req.get("tokens") or []
            return self._send_json({"prompt": RENDERER.decode(ids, skip_special=False)})

        if path == "/v1/chat/completions":
            return self._handle_chat(req)

        if path == "/v1/completions":
            return self._handle_completions(req)

        self._send_json({"error": {"message": f"not found: {path}"}}, 404)

    def _sampling_args(self, req: dict):
        max_tokens = req.get("max_tokens") or req.get("max_completion_tokens") or DEFAULT_MAX_TOKENS
        max_tokens = max(1, min(int(max_tokens), ENGINE.max_seq - 32))
        temp = float(req.get("temperature") or 0.0)
        top_p = float(req.get("top_p") if req.get("top_p") is not None else 1.0)
        top_k = int(req.get("top_k") or 0)
        seed = int(req.get("seed") or 0)
        if seed < 0:
            seed = 0
        return max_tokens, temp, top_p, top_k, seed

    def _handle_chat(self, req: dict):
        try:
            prompt_text = RENDERER.render_chat(req)
        except Exception as e:
            return self._send_json({"error": {"message": f"template error: {e}"}}, 400)
        prompt_ids = RENDERER.encode(prompt_text, add_bos=True)
        if len(prompt_ids) >= ENGINE.max_seq - 16:
            return self._send_json(
                {"error": {"message": f"prompt too long: {len(prompt_ids)} >= {ENGINE.max_seq - 16}"}}, 400
            )
        max_tokens, temp, top_p, top_k, seed = self._sampling_args(req)
        want_stream = bool(req.get("stream", False))
        include_usage = bool((req.get("stream_options") or {}).get("include_usage", False))
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        model_out = req.get("model") or MODEL_NAME

        parser = MuseSegmentParser(RENDERER)
        if want_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self._send_sse(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_out,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )
            tc_idx = 0
            stats = {}
            try:
                for kind, payload in ENGINE.generate_stream(
                    prompt_ids, max_tokens=max_tokens, temp=temp, top_p=top_p, top_k=top_k, seed=seed
                ):
                    if kind == "tok":
                        for dk, dv in parser.feed(payload):
                            if dk == "reasoning":
                                delta = {"reasoning_content": dv}
                            elif dk == "content":
                                delta = {"content": dv}
                            else:
                                dv["index"] = tc_idx
                                tc_idx += 1
                                delta = {"tool_calls": [dv]}
                            self._send_sse(
                                {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": model_out,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                                }
                            )
                    else:
                        stats = payload
                for dk, dv in parser.finish():
                    if dk == "reasoning":
                        delta = {"reasoning_content": dv}
                    elif dk == "content":
                        delta = {"content": dv}
                    else:
                        dv["index"] = tc_idx
                        tc_idx += 1
                        delta = {"tool_calls": [dv]}
                    self._send_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_out,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                        }
                    )
                fr = "tool_calls" if parser.had_tool_calls else str(stats.get("reason", "stop"))
                self._send_sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_out,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                    }
                )
                if include_usage:
                    p_n = int(stats.get("prompt", len(prompt_ids)))
                    g_n = int(stats.get("gen", 0))
                    self._send_sse(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_out,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": p_n,
                                "completion_tokens": g_n,
                                "total_tokens": p_n + g_n,
                            },
                        }
                    )
                done_b = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n" % len(done_b) + done_b + b"\r\n0\r\n\r\n")
                self.wfile.flush()
                self._log_stats("chat-stream", stats)
            except (BrokenPipeError, ConnectionResetError):
                sys.stderr.write("[muse-http] client disconnected mid-stream\n")
                sys.stderr.flush()
            except Exception as e:
                sys.stderr.write(f"[muse-http] stream error: {e}\n")
                try:
                    self._send_sse({"error": {"message": str(e)}})
                    done_b = b"data: [DONE]\n\n"
                    self.wfile.write(b"%x\r\n" % len(done_b) + done_b + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                except Exception:
                    pass
            return

        # Non-streaming chat
        reasoning_parts = []
        content_parts = []
        tool_calls = []
        stats = {}
        try:
            for kind, payload in ENGINE.generate_stream(
                prompt_ids, max_tokens=max_tokens, temp=temp, top_p=top_p, top_k=top_k, seed=seed
            ):
                if kind == "tok":
                    for dk, dv in parser.feed(payload):
                        if dk == "reasoning":
                            reasoning_parts.append(dv)
                        elif dk == "content":
                            content_parts.append(dv)
                        else:
                            tool_calls.append(dv)
                else:
                    stats = payload
            for dk, dv in parser.finish():
                if dk == "reasoning":
                    reasoning_parts.append(dv)
                elif dk == "content":
                    content_parts.append(dv)
                else:
                    tool_calls.append(dv)
        except Exception as e:
            return self._send_json({"error": {"message": str(e)}}, 500)

        msg = {"role": "assistant", "content": "".join(content_parts)}
        reasoning = "".join(reasoning_parts)
        if reasoning:
            msg["reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = tool_calls
        fr = "tool_calls" if tool_calls else str(stats.get("reason", "stop"))
        p_n = int(stats.get("prompt", len(prompt_ids)))
        g_n = int(stats.get("gen", 0))
        self._log_stats("chat", stats)
        return self._send_json(
            {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_out,
                "choices": [{"index": 0, "message": msg, "finish_reason": fr}],
                "usage": {"prompt_tokens": p_n, "completion_tokens": g_n, "total_tokens": p_n + g_n},
            }
        )

    def _handle_completions(self, req: dict):
        prompt = req.get("prompt", "")
        if isinstance(prompt, list):
            prompt = prompt[0] if prompt else ""
        prompt_ids = RENDERER.encode(str(prompt), add_bos=True)
        max_tokens, temp, top_p, top_k, seed = self._sampling_args(req)
        want_stream = bool(req.get("stream", False))
        cid = "cmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        model_out = req.get("model") or MODEL_NAME
        dec = IncrementalSegmentDecoder(RENDERER)

        if want_stream:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            stats = {}
            try:
                for kind, payload in ENGINE.generate_stream(
                    prompt_ids, max_tokens=max_tokens, temp=temp, top_p=top_p, top_k=top_k, seed=seed
                ):
                    if kind == "tok":
                        if payload in (EOS_ID, EOT_ID):
                            continue
                        ch = dec.push(payload)
                        if ch:
                            self._send_sse(
                                {
                                    "id": cid,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": model_out,
                                    "choices": [{"index": 0, "text": ch, "finish_reason": None}],
                                }
                            )
                    else:
                        stats = payload
                ch = dec.flush()
                if ch:
                    self._send_sse(
                        {
                            "id": cid,
                            "object": "text_completion",
                            "created": created,
                            "model": model_out,
                            "choices": [{"index": 0, "text": ch, "finish_reason": None}],
                        }
                    )
                self._send_sse(
                    {
                        "id": cid,
                        "object": "text_completion",
                        "created": created,
                        "model": model_out,
                        "choices": [{"index": 0, "text": "", "finish_reason": str(stats.get("reason", "stop"))}],
                    }
                )
                done_b = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n" % len(done_b) + done_b + b"\r\n0\r\n\r\n")
                self.wfile.flush()
                self._log_stats("cmpl-stream", stats)
            except (BrokenPipeError, ConnectionResetError):
                sys.stderr.write("[muse-http] client disconnected mid-stream\n")
                sys.stderr.flush()
            return

        gen_ids = []
        stats = {}
        try:
            for kind, payload in ENGINE.generate_stream(
                prompt_ids, max_tokens=max_tokens, temp=temp, top_p=top_p, top_k=top_k, seed=seed
            ):
                if kind == "tok":
                    if payload not in (EOS_ID, EOT_ID):
                        gen_ids.append(payload)
                else:
                    stats = payload
        except Exception as e:
            return self._send_json({"error": {"message": str(e)}}, 500)
        p_n = int(stats.get("prompt", len(prompt_ids)))
        g_n = int(stats.get("gen", len(gen_ids)))
        self._log_stats("cmpl", stats)
        return self._send_json(
            {
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model_out,
                "choices": [
                    {
                        "index": 0,
                        "text": RENDERER.decode(gen_ids, skip_special=True),
                        "finish_reason": str(stats.get("reason", "stop")),
                    }
                ],
                "usage": {"prompt_tokens": p_n, "completion_tokens": g_n, "total_tokens": p_n + g_n},
            }
        )

    def _log_stats(self, tag, stats):
        p_n = int(stats.get("prompt", 0))
        reused = int(stats.get("reused", 0))
        g_n = int(stats.get("gen", 0))
        rnd = int(stats.get("rounds", 0))
        acc = int(stats.get("acc", 0))
        pp_s = float(stats.get("pp_s", 0.0))
        dec_s = float(stats.get("dec_s", 0.0))
        rate = (g_n - 1) / dec_s if dec_s > 0.01 and g_n > 1 else 0.0
        acc_len = acc / rnd if rnd > 0 else 0.0
        sys.stderr.write(
            f"[muse-stat] {tag} prompt={p_n}(reused={reused},slot={stats.get('slot',0)},host={stats.get('host',0)}) gen={g_n} rounds={rnd} "
            f"avg_acc={acc_len:.2f} pp={pp_s:.2f}s dec={dec_s:.2f}s rate={rate:.1f} tok/s "
            f"(d={stats.get('draft_ms', 0)} v={stats.get('verify_ms', 0)} t={stats.get('tap_ms', 0)}ms)\n"
        )
        sys.stderr.flush()


def main():
    global RENDERER, ENGINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-gguf", required=True)
    ap.add_argument("--draft-gguf", required=True)
    ap.add_argument("--tokenizer-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ)
    ap.add_argument("--draft-k", type=int, default=DEFAULT_DK)
    args = ap.parse_args()

    RENDERER = MuseTemplateRenderer(args.tokenizer_dir)
    ENGINE = EngineClient(args.binary, args.model_gguf, args.draft_gguf, args.max_seq, args.draft_k)

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = Server((args.host, args.port), Handler)
    sys.stderr.write(f"[muse-srv] listening on http://{args.host}:{args.port} model={MODEL_NAME} max_seq={args.max_seq}\n")
    sys.stderr.flush()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if ENGINE.proc and ENGINE.proc.poll() is None:
            ENGINE.proc.terminate()


if __name__ == "__main__":
    main()
