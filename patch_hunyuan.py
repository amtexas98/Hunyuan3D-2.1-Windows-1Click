"""Fixes common setup problems for a local Hunyuan3D-2.1 install.

1. trust_remote_code=True in hy3dpaint/utils/multiview_utils.py
2. DINOv2 key remap in hy3dshape/hy3dshape/pipelines.py (new transformers)
3. Comments out deepspeed and bpy in requirements*.txt (no Windows wheels)
4. Downloads a valid RealESRGAN_x4plus.pth via huggingface_hub

Run from the repo root: python patch_hunyuan.py   (safe to re-run)
"""
import glob
import os
import re
import shutil
import sys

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
    if "weights_only=True" in src:
        src = src.replace("torch.load(ckpt_path, map_location='cpu', weights_only=True)", "torch.load(ckpt_path, map_location='cpu', weights_only=False)")
        write(p, src)
        print("[done] set weights_only=False in pipelines.py")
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


def patch_dinov2_keys():
    p = os.path.join(ROOT, "hy3dshape", "hy3dshape", "pipelines.py")
    if not os.path.isfile(p):
        return print("[skip] pipelines.py not found")
    src = read(p)
    if "weights_only=True" in src:
        src = src.replace("torch.load(ckpt_path, map_location='cpu', weights_only=True)", "torch.load(ckpt_path, map_location='cpu', weights_only=False)")
        write(p, src)
        print("[done] set weights_only=False in pipelines.py")
    if MARK in src:
        return print("[ok] DINOv2 remap already present")
    pat = re.compile(r"^([ \t]*)conditioner\.load_state_dict\(ckpt\[['\"]conditioner['\"]\]\)", re.M)
    m = pat.search(src)
    if not m:
        return print("[skip] conditioner.load_state_dict line not found")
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
    write(p, src[:m.start()] + new + src[m.end():])
    print("[done] added DINOv2 key remap to pipelines.py")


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
        url = ("https://github.com/xinntao/Real-ESRGAN/releases/download/"
               "v0.1.0/RealESRGAN_x4plus.pth")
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
    patch_dinov2_keys()
    patch_requirements()
    fix_realesrgan()
    print("[info] Python " + sys.version.split()[0] + " (3.10 or 3.11 recommended)")