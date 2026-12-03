"*Green*" Means Go!
## Quick Start
1. Clone Tencent's official `Hunyuan3D-2.1` repo and install its dependencies into a `venv`.
2. Drop `Hunyuan3D_1Click.bat` and `patch_hunyuan.py` into the repo root folder.
3. Double-click `Hunyuan3D_1Click.bat` (or run `Hunyuan3D_1Click.bat 1` in Cline/CLI) and open `http://localhost:8080`.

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

## 3. How `v1.0.2` Implements Headless CLI Mode for Cline & Automation

Prior to `v1.0.2`, `Hunyuan3D_1Click.bat` relied strictly on `choice /c 1234Q` and a trailing `pause`. When an autonomous AI coding agent like **Cline** (in VS Code) or a background script executed the batch file, the process would hang indefinitely waiting for interactive keyboard input.

### Execution Flow in `v1.0.2`
* **Argument Inspection (`if not "%~1"==""`):** The launcher checks the first positional parameter (`%~1`) immediately after `patch_hunyuan.py` finishes.
* **Direct Flag Mapping:**
  * `Hunyuan3D_1Click.bat 1` → `--disable_tex` *(12 GB VRAM: shape only)*
  * `Hunyuan3D_1Click.bat 2` → `--disable_tex --low_vram_mode` *(8–12 GB VRAM + tight RAM/VRAM)*
  * `Hunyuan3D_1Click.bat 3` → `--low_vram_mode` *(16 GB VRAM: shape + texture)*
  * `Hunyuan3D_1Click.bat 4` → *(No flags: 24 GB+ full pipeline)*
* **Non-Blocking Error & Exit Handling:** Both `if errorlevel 1 pause` and the final `pause` are guarded by `if "%~1"==""`. If an invalid argument is passed (e.g., `Hunyuan3D_1Click.bat 9`), it prints an explicit usage error and exits immediately with `exit /b 1` so the calling agent receives a clean non-zero exit code instead of hanging.

### How Cline Uses It in Practice
1. **Autonomous Setup:** Cline clones or downloads the helper files into a user's `Hunyuan3D-2.1` folder and runs `Hunyuan3D_1Click.bat 1` in its integrated terminal.
2. **Zero-Prompt Boot:** `patch_hunyuan.py` repairs the codebase, converts `.ckpt` → `.safetensors`, bypasses the interactive menu, and binds the Gradio/FastAPI server to `http://localhost:8080`.
3. **Programmatic Asset Generation:** Once `Uvicorn running` appears in Cline's terminal output, Cline can call the local Gradio/FastAPI endpoints via Python `requests` or `gradio_client` to batch-generate `.glb` 3D assets directly into a game project (such as Unreal Engine or Blender) without human intervention.

---

## Support
It took me almost 24 hours straight to track down and squash all these Windows/PyTorch/VRAM bugs so you can get up and running in one click. If this saved your sanity, consider leaving a donation/tip on Ko-fi, a portion always goes toward treats and vet care to keep my senior GSD/Husky mix, Narco, happy and healthy!


- **[Support this project on Ko-fi](https://ko-fi.com)**
