"""Pack the GPU half (layers S..31) of the pipelined prefill in its quantized form for distribution.

gpu_half/ holds the build's exact effective fp16 weights (6.7 GB for layers 16-31, see gh_extract.py). Its source is
much smaller: per matrix a 16-entry LUT, 4-bit indices, a per-row scale and the seed of the online block-Hadamard input
rotation (attention k / v: INT8 per-channel). This writes that form (indices two per byte) plus the small tensors as
stored in gpu_half/, one file per layer. runtime/gh_unpack.py rebuilds gpu_half/ from it.
    usage: gh_pack.py <gptq export dir> <gpu_half dir> <out dir>      (S=16)"""
import json, os, sys
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

EXP, GH, OUT = sys.argv[1:4]
S = int(os.environ.get("S", "16"))
os.makedirs(OUT, exist_ok=True)


def load(path):
    with safe_open(path, "np") as f:
        return {k: f.get_tensor(k) for k in f.keys()}, (f.metadata() or {})


def pack4(idx):
    assert idx.dtype == np.uint8 and idx.max() < 16 and idx.shape[-1] % 2 == 0
    return (idx[..., 0::2] | (idx[..., 1::2] << 4)).astype(np.uint8)


for i in range(S, 32):
    mlp, mm = load(f"{EXP}/layer_{i:02d}.safetensors")
    mix, xm = load(f"{EXP}/layer_{i:02d}_mixer.safetensors")
    gh, _ = load(f"{GH}/layer_{i:02d}.safetensors")
    assert mm.get("basis") == "online" and int(mm["block"]) == 1024, mm
    assert not any(k in xm for k in ("seed_in", "seed_out")), xm  # mixers of this build carry no rotation
    out, rot = {}, {}
    for src, pre in ((mlp, True), (mix, False)):
        for n in sorted({k.rsplit(".", 1)[0] for k in src}):
            key = (f"mlp.{n}_proj" if pre else n) + ".weight"
            if f"{n}.idx" in src:
                assert src[f"{n}.lut"].shape == (16, 1)
                out[key + ".idx4"] = pack4(src[f"{n}.idx"])
                out[key + ".lut"] = src[f"{n}.lut"].reshape(16)
            else:
                out[key + ".int8"] = src[f"{n}.int8"]
            out[key + ".scale"] = src[f"{n}.scale"]
            if pre:
                rot[key] = int(mm["seed_mid"] if n == "down" else mm["seed_in"])
    for k, v in gh.items():  # norms, conv1d, A_log, dt_bias, in_proj_a / b: already in their final form
        if k + ".scale" not in out:
            out[k] = v
    meta = {"layer": str(i), "rotation_seeds": json.dumps(rot), "block": "1024"}
    save_file({k: np.ascontiguousarray(v) for k, v in out.items()}, f"{OUT}/layer_{i:02d}.safetensors", metadata=meta)
    print(f"layer {i}: {len(out)} tensors, {os.path.getsize(f'{OUT}/layer_{i:02d}.safetensors') / 2**20:.0f} MB",
          flush=True)
print("PACK_DONE")
