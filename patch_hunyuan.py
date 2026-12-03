"""Fixes common setup problems for a local Hunyuan3D-2.1 install on Windows.

1. trust_remote_code=True in hy3dpaint/utils/multiview_utils.py
2. DINOv2 key remap & weights_only=False in hy3dshape/hy3dshape/pipelines.py
3. Low-RAM streaming conversion of cached model.fp16.ckpt -> model.fp16.safetensors
4. Comments out deepspeed and bpy in requirements*.txt (no Windows wheels)
5. Downloads a valid RealESRGAN_x4plus.pth via huggingface_hub

Run from the repo root: python patch_hunyuan.py   (safe to re-run)
"""
import glob
import os
import pickle
import re
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
MARK = "HY_PATCH_DINOV2"
MIN_BYTES = 50 * 1024 * 1024


def read(p):
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def write(p, s):
    shutil.copyfile(p, p + ".bak")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def patch_trust_remote_code():
    p = os.path.join(ROOT, "hy3dpaint", "utils", "multiview_utils.py")
    if not os.path.isfile(p):
        return print("[skip] multiview_utils.py not found")
    src = read(p)
    key = "DiffusionPipeline.from_pretrained("
    start = src.find(key)
    if start == -1:
        return print("[skip] from_pretrained call not found")
    i, depth = start + len(key), 1
    while i < len(src) and depth:
        depth += (src[i] == "(") - (src[i] == ")")
        i += 1
    close = i - 1
    call = src[start:close]
    if "trust_remote_code" in call:
        return print("[ok] trust_remote_code already set")
    body = call.rstrip()
    if not body.endswith(","):
        body += ","
    write(p, src[:start] + body + "\n        trust_remote_code=True,\n    " + src[close:])
    print("[done] patched multiview_utils.py")


def patch_pipelines():
    p = os.path.join(ROOT, "hy3dshape", "hy3dshape", "pipelines.py")
    if not os.path.isfile(p):
        return print("[skip] pipelines.py not found")
    src = read(p)
    changed = False
    new_src = re.sub(
        r"torch\.load\(ckpt_path,[^\)]+\)",
        "torch.load(ckpt_path, map_location='cpu', weights_only=False)",
        src,
    )
    if new_src != src:
        src = new_src
        changed = True
        print("[done] set weights_only=False in pipelines.py")
    if MARK not in src:
        pat = re.compile(r"^([ \t]*)conditioner\.load_state_dict\(ckpt\[['\"]conditioner['\"]\]\)", re.M)
        m = pat.search(src)
        if m:
            ind = m.group(1)
            lines = [
                "# " + MARK + ": map old HF DINOv2 attention names to the new layout",
                "_hy_sd = ckpt['conditioner']",
                "if any('attention.q_proj' in _k for _k in conditioner.state_dict()):",
                "    for _o, _n in (('.attention.attention.query.', '.attention.q_proj.'),",
                "                   ('.attention.attention.key.', '.attention.k_proj.'),",
                "                   ('.attention.attention.value.', '.attention.v_proj.'),",
                "                   ('.attention.output.dense.', '.attention.o_proj.')):",
                "        _hy_sd = {_k.replace(_o, _n): _v for _k, _v in _hy_sd.items()}",
                "    ckpt['conditioner'] = _hy_sd",
                m.group(0).strip(),
            ]
            new = "\n".join(ind + l for l in lines)
            src = src[:m.start()] + new + src[m.end():]
            changed = True
            print("[done] added DINOv2 key remap to pipelines.py")
    if changed:
        write(p, src)
    else:
        print("[ok] pipelines.py already patched")


def convert_ckpt_to_safetensors():
    d = os.path.expanduser(r"~/.cache/hy3dgen/tencent/Hunyuan3D-2.1/hunyuan3d-dit-v2-1")
    ckpt_p = os.path.join(d, "model.fp16.ckpt")
    st_p = os.path.join(d, "model.fp16.safetensors")
    if os.path.isfile(st_p) and os.path.getsize(st_p) >= MIN_BYTES:
        print("[ok] model.fp16.safetensors ready (zero-RAM fast load)")
    elif os.path.isfile(ckpt_p):
        try:
            import numpy as np
            import torch
            from safetensors.numpy import save_file

            print("[..] Converting model.fp16.ckpt -> model.fp16.safetensors (prevents Windows RAM/0xC0000005 crashes)...")
            np_map = {
                "HalfStorage": np.float16,
                "FloatStorage": np.float32,
                "BFloat16Storage": np.uint16,
                "LongStorage": np.int64,
                "IntStorage": np.int32,
                "ByteStorage": np.uint8,
                "BoolStorage": np.bool_,
            }

            class LazyStorage:
                def __init__(self, stype_name, key):
                    self.stype_name = stype_name
                    self.key = key

            def rebuild_tensor(storage, offset, size, stride, requires_grad=False, backward_hooks=None):
                return (storage.key, storage.stype_name, offset, size, stride)

            orig_rebuild = torch._utils._rebuild_tensor_v2
            torch._utils._rebuild_tensor_v2 = rebuild_tensor
            try:
                with zipfile.ZipFile(ckpt_p, "r") as zf:
                    prefix = zf.namelist()[0].split("/")[0]

                    class MetaUnpickler(pickle.Unpickler):
                        def persistent_load(self, pid):
                            _, stype, key, _, _ = pid
                            return LazyStorage(stype.__name__, key)

                    with zf.open(f"{prefix}/data.pkl") as f:
                        meta = MetaUnpickler(f).load()

                    flat = {}
                    for mod_name, sd in meta.items():
                        if isinstance(sd, dict):
                            for k, (key, stype_name, offset, size, stride) in sd.items():
                                raw = zf.read(f"{prefix}/data/{key}")
                                arr = np.frombuffer(raw, dtype=np_map[stype_name])
                                if stride:
                                    byte_strides = tuple(s * arr.itemsize for s in stride)
                                    view = np.lib.stride_tricks.as_strided(arr[offset:], shape=size, strides=byte_strides)
                                else:
                                    view = arr[offset:offset + 1].reshape(size)
                                flat[f"{mod_name}.{k}"] = np.ascontiguousarray(view)
                    save_file(flat, st_p)
                    print("[done] Saved model.fp16.safetensors")
            finally:
                torch._utils._rebuild_tensor_v2 = orig_rebuild
        except Exception as e:
            print("[warn] Safetensors conversion skipped: " + str(e))

    g_path = os.path.join(ROOT, "gradio_app.py")
    if os.path.isfile(g_path) and os.path.isfile(st_p) and os.path.getsize(st_p) >= MIN_BYTES:
        g_src = read(g_path)
        if "use_safetensors=False" in g_src:
            write(g_path, g_src.replace("use_safetensors=False", "use_safetensors=True"))
            print("[done] Enabled use_safetensors=True in gradio_app.py")


def patch_requirements():
    for p in glob.glob(os.path.join(ROOT, "requirements*.txt")):
        lines = read(p).splitlines()
        changed = False
        for n, line in enumerate(lines):
            if re.match(r"\s*(deepspeed|bpy)\b", line, re.I):
                lines[n] = "# " + line.strip() + "  # disabled: no Windows wheel"
                changed = True
        if changed:
            write(p, "\n".join(lines) + "\n")
            print("[done] commented deepspeed/bpy in " + os.path.basename(p))
        else:
            print("[ok] " + os.path.basename(p) + " needs no change")


def fix_realesrgan():
    d = os.path.join(ROOT, "hy3dpaint", "ckpt")
    dest = os.path.join(d, "RealESRGAN_x4plus.pth")
    os.makedirs(d, exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) >= MIN_BYTES:
        return print("[ok] RealESRGAN_x4plus.pth looks valid")
    got = None
    try:
        from huggingface_hub import hf_hub_download
        got = hf_hub_download("lllyasviel/Annotators", "RealESRGAN_x4plus.pth")
    except Exception as e:
        print("[warn] Hugging Face download failed: " + str(e))
    if got is None:
        import urllib.request
        url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
        got = dest + ".part"
        urllib.request.urlretrieve(url, got)
    if os.path.getsize(got) < MIN_BYTES:
        sys.exit("[fail] downloaded file is too small to be the model")
    shutil.copyfile(got, dest)
    if got.endswith(".part"):
        os.remove(got)
    print("[done] RealESRGAN_x4plus.pth installed")


if __name__ == "__main__":
    patch_trust_remote_code()
    patch_pipelines()
    convert_ckpt_to_safetensors()
    patch_requirements()
    fix_realesrgan()
    print("[info] Python " + sys.version.split()[0] + " (3.10 or 3.11 recommended)")
