# Hunyuan3D-2.1 Windows 1-Click Helper

**Run Tencent's Hunyuan3D-2.1 locally on Windows without dependency traps, PyTorch 2.6+ unpickling crashes, Windows `0xC0000005` memory violations, or 12 GB VRAM Out-Of-Memory errors.**

An open-source, portable 1-click launcher and idempotent compatibility patcher (`Hunyuan3D_1Click.bat` + `patch_hunyuan.py`) built for indie game developers, 3D artists, mid-range GPU owners (8 GB–16 GB VRAM), and autonomous AI coding agents (**Cline**, **Cursor**, CLI runners).

*(Unofficial community helper scripts for running the Hunyuan3D-2.1 Gradio app on Windows. Not affiliated with Tencent.)*

---

## 1. Project Architecture & Core Components

| Component | Role in the Pipeline | Technical Implementation |
| :--- | :--- | :--- |
| **`Hunyuan3D_1Click.bat`** | Entrypoint, environment orchestrator, and VRAM router | Anchors to `%~dp0`, sets session-level PyTorch flags (`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, `PYTORCH_ALLOC_CONF=expandable_segments:True`), activates `venv\Scripts\activate.bat`, runs `patch_hunyuan.py`, and routes CLI flags to `gradio_app.py`. |
| **`patch_hunyuan.py`** | Idempotent, non-destructive source and weight repair engine | Scans target files before editing, creates `.bak` backups on first modification, skips already-applied fixes, and repairs model checkpoints and Python dependencies automatically. |

---

## 2. Deep-Dive: Every Automated Fix Inside `patch_hunyuan.py`

1. **Zero-RAM `.ckpt` → `.safetensors` Stream Converter (`convert_ckpt_to_safetensors`)**
   * **The Problem:** Loading Tencent's 7.37 GB `model.fp16.ckpt` via standard `torch.load` on Windows + Python 3.14 unpacks the entire archive onto the C++ heap at once, triggering `MemoryError` or `0xC0000005` access violations on systems with tight free RAM.
   * **The Fix:** Overrides `torch._utils._rebuild_tensor_v2` with a `MetaUnpickler` that reads only `data.pkl` (<1 MB metadata) first, then streams individual tensor slices out of the zip archive via `numpy.frombuffer` and writes `model.fp16.safetensors` using `<300 MB` of RAM. Once saved, it rewrites `use_safetensors=False` to `use_safetensors=True` in `gradio_app.py` so subsequent launches memory-map from SSD in under 1 second.

2. **PyTorch 2.6+ Safe-Load Bypass (`patch_pipelines`)**
   * **The Problem:** PyTorch 2.6+ defaults `torch.load` to `weights_only=True`, which blocks legacy `.ckpt` structures or forces them through an unstable Python unpickler.
   * **The Fix:** Rewrites `torch.load(ckpt_path, ...)` in `hy3dshape/hy3dshape/pipelines.py` to explicitly pass `weights_only=False`.

3. **Runtime DINOv2 Attention Key Translation (`HY_PATCH_DINOV2`)**
   * **The Problem:** Modern `transformers` 5.x renames DINOv2 attention projections, causing `conditioner.load_state_dict()` to crash with `Missing key(s) / Unexpected key(s)`.
   * **The Fix:** Injects a runtime dictionary remapper right before `conditioner.load_state_dict()` that detects `attention.q_proj` in the target model and dynamically translates `.attention.attention.query/key/value` and `.attention.output.dense` to `.q_proj`, `.k_proj`, `.v_proj`, and `.o_proj`.

4. **Custom PBR Pipeline Unlock (`patch_trust_remote_code`)**
   * **The Problem:** Newer `diffusers` releases block custom remote pipeline code (`hunyuanpaintpbr`) unless explicitly trusted.
   * **The Fix:** Uses parenthesis-depth parsing on `DiffusionPipeline.from_pretrained(...)` in `hy3dpaint/utils/multiview_utils.py` to cleanly inject `trust_remote_code=True`.

5. **Windows Dependency & Upscaler Sanitation (`patch_requirements`, `fix_realesrgan`)**
   * **The Fix:** Comments out `deepspeed` and `bpy` (which lack pre-compiled Windows wheels) across `requirements*.txt`, and verifies `hy3dpaint/ckpt/RealESRGAN_x4plus.pth` against a 50 MB size threshold—auto-downloading the valid ~64 MB binary via `huggingface_hub` (or GitHub Releases fallback) if missing or truncated.

---

## 3. Installation & Usage

### Interactive Desktop Mode
1. **Set up the official repository:** Clone Tencent's `Hunyuan3D-2.1` repository and install its dependencies inside a local virtual environment named `venv` (Python 3.10 or 3.11 recommended).
2. **Copy the helper files:** Place `patch_hunyuan.py` and `Hunyuan3D_1Click.bat` into the root folder of your Hunyuan3D installation.
3. **Double-click `Hunyuan3D_1Click.bat`**, pick your GPU VRAM tier (1–4), and open **`http://localhost:8080`** once `Uvicorn running` appears.

### Headless CLI Mode (Cline, Cursor & Automation)
Pass your VRAM tier (`1`–`4`) as a CLI argument to skip the interactive `choice` prompt and exit `pause`, allowing AI coding agents like **Cline** to launch the server non-interactively:

```bat
Hunyuan3D_1Click.bat 1
```

| CLI Argument | Flags Applied | Target Hardware |
| :---: | :--- | :--- |
| **`1`** | `--disable_tex` | **12 GB or less** (Shape only — RTX 3060, 4070, 4070 Ti, 5070 Ti) |
| **`2`** | `--disable_tex --low_vram_mode` | **8–12 GB** (Shape only + aggressive VRAM clearing) |
| **`3`** | `--low_vram_mode` | **16 GB** (Shape + PBR texture with offloading) |
| **`4`** | *(None)* | **24 GB+** (Full pipeline) |

---

## Technical Notes & License
* **`expandable_segments` on Windows:** PyTorch prints a harmless warning that `expandable_segments` is not supported on Windows; `Hunyuan3D_1Click.bat` sets `PYTORCH_ALLOC_CONF` safely without impacting stability.
* **`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`:** Disables PyTorch's strict weights-only unpickler for the active session so legacy checkpoints load; use only with official/trusted model checkpoints.
* **License:** Upstream Hunyuan3D code and model weights are governed by Tencent's [Hunyuan3D-2.1 Community License](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1). These helper scripts (`patch_hunyuan.py` and `Hunyuan3D_1Click.bat`) are released under the [MIT License](LICENSE).

---

## Support
If this 1-click helper saved you hours of troubleshooting, consider supporting my open-source projects on Ko-fi! A portion of every tip goes directly toward treats and vet care to keep my senior GSD/Husky mix, **Narco**, happy and healthy:

- **[Support this project on Ko-fi](https://ko-fi.com/97gsrteg)**