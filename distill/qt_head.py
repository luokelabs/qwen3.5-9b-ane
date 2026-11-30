"""Effective dense weights of the ANE build head (final norm 1+w, LUT4 lm_head) -> $Q9_WORK/kd/qt_src/head.safetensors.
    run from $FORGE/coreai with the q9_build env (as gh_extract.py)"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import os, sys, time
import numpy as np, torch
sys.argv = [sys.argv[0]]; sys.path.insert(0, os.getcwd())
import qwen38_coreai_build as B
from safetensors.numpy import save_file
torch.set_grad_enabled(False)
ck = B.M.Checkpoint()
t0 = time.time()
h = B.Head(ck, T=8, parts=8)
H = B.hid
I = torch.eye(H, dtype=torch.float32).reshape(1, H, H, 1).permute(0, 1, 3, 2)
W = []
for p in h.parts:
    p = p.float()
    W.append(p(I)[0, :, 0, :].numpy().astype(np.float16))
W = np.concatenate(W)
print("head", W.shape, f"{time.time()-t0:.0f}s", flush=True)
save_file({"lm_head.weight": np.ascontiguousarray(W), "norm.weight": h.normw.reshape(-1).numpy().astype(np.float16)},
          os.path.expanduser(f"{WORK}/kd/qt_src/head.safetensors"))
print("HEAD_DONE")
