# Hunyuan3D-2.1 Windows 1-Click Helper

Unofficial helper scripts for running the Hunyuan3D-2.1 Gradio app on Windows.
Not affiliated with Tencent.

## What patch_hunyuan.py does
- Adds `trust_remote_code=True` to the texture pipeline loader.
- Remaps old DINOv2 attention key names when your `transformers` expects the
  new layout (fixes the shape checkpoint "Missing/Unexpected key(s)" error).
- Comments out `deepspeed` and `bpy` in `requirements*.txt` (no Windows wheels).
- Downloads a valid `RealESRGAN_x4plus.pth` if missing or corrupt.
- Backs up every file it edits as `*.bak`. Safe to re-run.

## Install
1. Set up the official repo in a Python 3.10 or 3.11 venv named `venv`.
2. Copy `patch_hunyuan.py` and `Hunyuan3D_1Click.bat` into the repo root.
3. Double-click `Hunyuan3D_1Click.bat` and pick your VRAM tier.

## VRAM guide
| VRAM | Mode |
|------|------|
| 12 GB or less | Shape only; shape and texture models do not fit together |
| 16 GB | Shape + texture with --low_vram_mode (may be tight) |
| 24 GB+ | Full pipeline |

## Notes
- `expandable_segments` is not supported on Windows.
- `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` disables PyTorch safe loading; use it
  only with checkpoints you trust.
- Upstream code and weights follow Tencent's license; these scripts are MIT.

## Support
If this 1-click helper saved you hours of troubleshooting, consider supporting my open-source projects on Ko-fi:

- **[Support this project on Ko-fi](https://ko-fi.com/97gsrteg)**
