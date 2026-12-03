# Hunyuan3D-2.1 Windows 1-Click Helper

**Run Tencent's Hunyuan3D-2.1 locally on Windows without dependency traps, PyTorch 2.6+ unpickling crashes, Windows `0xC0000005` memory violations, or 12 GB VRAM Out-Of-Memory errors.**

An open-source, portable 1-click launcher and idempotent compatibility patcher (`Hunyuan3D_1Click.bat` + `patch_hunyuan.py`) built for indie game developers, 3D artists, and mid-range GPU owners (8 GB–16 GB VRAM) who want unlimited local 3D mesh generation on Windows.

*(Unofficial community helper scripts for running the Hunyuan3D-2.1 Gradio app on Windows. Not affiliated with Tencent.)*

---

## Why Use This?
* **Eliminates Windows `0xC0000005` & RAM Crashes:** Automatically stream-converts Tencent's 7.37 GB `model.fp16.ckpt` checkpoint into a memory-mapped `model.fp16.safetensors` file using **<300 MB of system RAM**, cutting startup time to under 1 second and preventing Windows C++ heap crashes.
* **Fixes Modern PyTorch & Transformers Breakages:** Automatically patches `weights_only=False` checkpoint loads, injects `trust_remote_code=True` for custom PBR texture pipelines, and translates legacy DINOv2 attention keys at runtime.
* **Zero-Config Windows Environment:** Strips Linux-only wheels (`deepspeed`, `bpy`) from `requirements*.txt`, auto-activates your local `venv`, and contains zero hardcoded user paths.
* **Hardware-Aware VRAM Protection:** Launches with an interactive 4-tier GPU memory menu (`8 GB` to `24 GB+`) so consumer GPUs don't crash on startup.
* **Non-Destructive & Safe to Re-Run:** Backs up every modified file as `*.bak` and tracks applied patches so running the launcher repeatedly is 100% safe.

---

## What `patch_hunyuan.py` Does Automatically
Every time you launch `Hunyuan3D_1Click.bat`, `patch_hunyuan.py` verifies and applies five automated fixes:

1. **Zero-RAM `.ckpt` → `.safetensors` Stream Converter:** Inspects `~/.cache/hy3dgen/tencent/Hunyuan3D-2.1/hunyuan3d-dit-v2-1/model.fp16.ckpt`. If `model.fp16.safetensors` doesn't exist yet, it reads the zip metadata first and streams tensors one-by-one into `.safetensors` format, then switches `gradio_app.py` to `use_safetensors=True`.
2. **Fixes PyTorch 2.6+ Load Crashes (`pipelines.py`):** Updates `torch.load(ckpt_path, ...)` in `hy3dshape/hy3dshape/pipelines.py` to pass `weights_only=False`, preventing PyTorch 2.6+ from blocking legacy checkpoint unpickling.
3. **Remaps DINOv2 Attention Keys (`pipelines.py`):** Injects a runtime key-remapper (`HY_PATCH_DINOV2`) before `conditioner.load_state_dict()` to translate legacy DINOv2 names (`.attention.attention.query`, `key`, `value`, `output.dense`) into modern `transformers` names (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
4. **Unblocks Custom Texture Pipelines (`multiview_utils.py`):** Uses parenthesis-depth tracking to inject `trust_remote_code=True` into `DiffusionPipeline.from_pretrained(...)` inside `hy3dpaint/utils/multiview_utils.py`.
5. **Sanitizes Windows Requirements & Repairs Upscaler Weights:** Comments out `deepspeed` and `bpy` in `requirements*.txt` (no pre-compiled Windows wheels) and verifies `hy3dpaint/ckpt/RealESRGAN_x4plus.pth` against a 50 MB minimum threshold—downloading the real ~64 MB weights via `huggingface_hub` (with a direct GitHub Releases fallback) if missing or corrupt.

---

## Installation & Quick Start
1. **Set up the official repository:** Clone Tencent's `Hunyuan3D-2.1` repository and install its dependencies inside a local virtual environment named `venv` (Python 3.10 or 3.11 recommended).
2. **Copy the helper files:** Place `patch_hunyuan.py` and `Hunyuan3D_1Click.bat` into the root folder of your Hunyuan3D installation.
3. **Launch:** Double-click **`Hunyuan3D_1Click.bat`**.
   * *Note: On your very first launch with a cached `.ckpt` file, `patch_hunyuan.py` will spend ~10 seconds converting `model.fp16.ckpt` into `model.fp16.safetensors`. Every launch after that takes ~1 second.*
4. **Select your GPU VRAM tier** when prompted and open **`http://localhost:8080`** in your browser once `Uvicorn running` appears.

---

## GPU VRAM Guide

| GPU VRAM | Menu Option | CLI Flags Applied | Behavior |
| :--- | :---: | :--- | :--- |
| **12 GB or less** *(Standard)* | **`[1]`** | `--disable_tex` | Runs the shape generator (~5.5 GB VRAM); skips the texture model so it fits cleanly on 12 GB cards (RTX 3060, 4070, 4070 Ti, 5070 Ti). |
| **12 GB or less** *(Tight RAM/VRAM)* | **`[2]`** | `--disable_tex --low_vram_mode` | Shape-only mode with aggressive CUDA cache clearing (best for 8 GB–10 GB GPUs or when running alongside Unreal Engine / Blender). |
| **16 GB** | **`[3]`** | `--low_vram_mode` | Enables both shape and PBR texture generation with sequential memory offloading. |
| **24 GB or more** | **`[4]`** | *(None — Full Pipeline)* | Loads both shape and texture models simultaneously at maximum speed. |

### Recommended Generation Settings (12 GB GPUs)

| Goal | Inference Steps | Octree Resolution | Speed / Detail |
| :--- | :---: | :---: | :--- |
| **Quick Preview** | `5` | `128` | Fastest silhouette check (~10s) |
| **Standard Asset** | `5–10` | `256` | Balanced default for game props |
| **High Detail** | `15–20` | `384` | Sharp surface relief, safe on 12 GB |
| **Max Detail** | `20–30` | `512` | Highest mesh density (watch VRAM) |

---

## Technical Notes
* **`expandable_segments` on Windows:** PyTorch prints a harmless warning that `expandable_segments` is not supported on Windows; `Hunyuan3D_1Click.bat` sets `PYTORCH_ALLOC_CONF` safely without impacting stability.
* **`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`:** Disables PyTorch's strict weights-only unpickler for the active session so legacy checkpoints load; use only with official/trusted model checkpoints.
* **Licensing:** Upstream Hunyuan3D code and model weights are governed by Tencent's [Hunyuan3D-2.1 Community License](https://github.com). These helper scripts (`patch_hunyuan.py` and `Hunyuan3D_1Click.bat`) are released under the [MIT License](LICENSE).

---

## Support
If this 1-click helper saved you hours of troubleshooting, consider supporting my open-source projects on Ko-fi:

- **[Support this project on Ko-fi](https://ko-fi.com)**
