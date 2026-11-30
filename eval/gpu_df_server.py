"""Minimal OpenAI-compatible server for GPU (MLX) Qwen3.5-9B with z-lab DFlash (or plain mlx-lm), so the GPU side runs
through the same harness as the ANE server (speed_bench_any.py, m6_compare_bench.py, quality gen.py). Serial, no
prompt cache (every request prefills cold). /health returns the last request's prefill / decode stats.
    python gpu_df_server.py [--plain] [--block 5] [--draft-bits 4] [--port 8766]"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import argparse, json, os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, os.path.expanduser(os.environ.get("DFLASH_SRC", "~/dflash")))
import mlx.core as mx
from mlx import nn
import dflash.model_mlx as DM
DM.snapshot_download = lambda p, **k: p
from mlx_lm import load, stream_generate as lm_stream
from mlx_lm.sample_utils import make_sampler
ap = argparse.ArgumentParser()
ap.add_argument("--model", default=f"{MODELS}/qwen3.5-9b-mlx-4bit"); ap.add_argument("--draft", default=f"{MODELS}/qwen35-9b-dflash")
ap.add_argument("--plain", action="store_true"); ap.add_argument("--block", type=int, default=5)
ap.add_argument("--draft-bits", type=int, default=4); ap.add_argument("--port", type=int, default=8766)
a = ap.parse_args()
model, tok = load(os.path.expanduser(a.model))
draft = None
if not a.plain:
    draft = DM.load_draft(os.path.expanduser(a.draft))
    if a.draft_bits:
        nn.quantize(draft, group_size=64, bits=a.draft_bits); mx.eval(draft.parameters())
STATS = {}
EOS_STR = [s for s in ("<|im_end|>", "<|endoftext|>") if s]   # z-lab stream_generate emits the EOS token's text

def generate(messages, max_tokens, ctk):
    p = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **(ctk or {}))
    ids = tok.encode(p, add_special_tokens=False)
    t0 = time.perf_counter(); tfirst = None; n = 0; cyc = 0; fin = "length"
    if a.plain:
        it = lm_stream(model, tok, ids, max_tokens=max_tokens, sampler=make_sampler(0.0))
    else:
        it = DM.stream_generate(model, draft, tok, mx.array(ids), block_size=a.block, max_tokens=max_tokens, temperature=0.0)
    for r in it:
        if tfirst is None:
            tfirst = time.perf_counter()
        if a.plain:
            n += 1; text = r.text; fin = r.finish_reason or fin
            if r.finish_reason == "stop":
                fin = "stop"
        else:
            n += len(r.tokens); cyc += r.accepted is not None; text = r.text
            if r.finish_reason:
                fin = r.finish_reason
        for e in EOS_STR:
            text = text.replace(e, "")
        yield text, None
    t1 = time.perf_counter()
    STATS.clear()
    STATS.update(prefill={"tokens": len(ids), "seconds": tfirst - t0, "tokens_per_second": len(ids) / (tfirst - t0)},
                 decode={"tokens": n, "seconds": t1 - tfirst, "tokens_per_second": (n - 1) / max(t1 - tfirst, 1e-9),
                         "tokens_per_call": (n - 1) / cyc if cyc else None, "cycles": cyc})
    yield None, {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n, "finish_reason": fin}

class H(BaseHTTPRequestHandler):
    def log_message(self, *x):
        pass
    def _json(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith("/health"):
            return self._json({"status": "ok", **STATS})
        if self.path.startswith("/v1/models"):
            return self._json({"object": "list", "data": [{"id": "q9-gpu", "object": "model"}]})
        self._json({"error": "not found"}, 404)
    def do_POST(self):
        if not self.path.startswith("/v1/chat/completions"):
            return self._json({"error": "not found"}, 404)
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        g = generate(req["messages"], int(req.get("max_tokens") or 512), req.get("chat_template_kwargs"))
        cid = f"chatcmpl-{time.time_ns()}"
        if req.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for text, usage in g:
                if usage is None:
                    ch = {"id": cid, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
                else:
                    fin = usage.pop("finish_reason")
                    ch = {"id": cid, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": fin}], "usage": usage}
                self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode()); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        else:
            parts, usage = [], None
            for text, u in g:
                if u is None: parts.append(text)
                else: usage = u
            fin = usage.pop("finish_reason")
            self._json({"id": cid, "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)}, "finish_reason": fin}], "usage": usage})

print(f"serving OpenAI API on 127.0.0.1:{a.port} ({'plain' if a.plain else f'dflash block {a.block} draft bits {a.draft_bits}'})", flush=True)
HTTPServer(("127.0.0.1", a.port), H).serve_forever()
