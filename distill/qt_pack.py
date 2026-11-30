"""Pack the ANE build effective weights (gpu_half layers + head) for transfer: large 2-D matrices as int8 per row
(scale = absmax / 127, fp16), everything else as is.   python qt_pack.py <out dir>"""
import os as _os, pathlib as _pl  # paths: env.sh (Q9_MODELS, Q9_WORK, FORGE); defaults below
MODELS, WORK, FORGE = (_pl.Path(_os.environ.get(k, d)).expanduser() for k, d in (("Q9_MODELS", "~/Models"), ("Q9_WORK", "~/q9-work"), ("FORGE", "~/forge-9b")))
REPO = _pl.Path(__file__).resolve().parents[1]
import os, sys
import numpy as np
from safetensors.numpy import load_file, save_file
H = os.path.expanduser("~"); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
srcs = [(f"{MODELS}/qwen35-9b-ane/gpu_half/layer_{i:02d}.safetensors", f"layer_{i:02d}") for i in range(32)]
srcs.append((f"{WORK}/kd/qt_src/head.safetensors", "head"))
for f, name in srcs:
    w, o = load_file(f), {}
    for k, v in w.items():
        if v.ndim == 2 and v.size >= 1_000_000:
            a = v.astype(np.float32)
            s = np.maximum(np.abs(a).max(1, keepdims=True), 1e-8) / 127.0
            o[k + ".q"] = np.clip(np.rint(a / s), -127, 127).astype(np.int8)
            o[k + ".s"] = s.astype(np.float16)
        else:
            o[k] = v
    save_file(o, f"{out}/{name}.safetensors"); print(name, flush=True)
print("PACK_DONE")
