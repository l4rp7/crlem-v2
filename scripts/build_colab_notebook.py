#!/usr/bin/env python3
"""
Single-Source Colab T4 Notebook Generator for CRLEM-v2.
Builds `CRLEM_v2_T4_Benchmark.ipynb` directly from the live repository files so
Cell 2 is guaranteed byte-for-byte synchronized with `crlem_v2/`, `t4_crlem_v2_bench.py`,
`plot_hero.py`, and `test_e8_math.py`.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EMBEDDED_FILES = [
    "crlem_v2/__init__.py",
    "crlem_v2/encoder.py",
    "crlem_v2/slab_index.py",
    "crlem_v2/qwen_hook.py",
    "t4_crlem_v2_bench.py",
    "plot_hero.py",
    "test_e8_math.py",
]


def _lines(text: str):
    out = text.splitlines(keepends=True)
    return out if out else [""]


def build_notebook() -> dict:
    # Build Cell 2 verbatim from repo source files
    file_entries = []
    for rel in EMBEDDED_FILES:
        content = (ROOT / rel).read_text(encoding="utf-8")
        file_entries.append(f"    {rel!r}: {content!r},")
    cell2_code = (
        "# Cell 2: Materialize Single-Source crlem_v2/ Package, Harness, Tests & Plotter (v0.4.0-rc1)\n"
        "import os\n"
        "os.makedirs('crlem_v2', exist_ok=True)\n"
        "files = {\n"
        + "\n".join(file_entries)
        + "\n}\n"
        "for path, content in files.items():\n"
        "    with open(path, 'w', encoding='utf-8') as f:\n"
        "        f.write(content)\n"
        "print(f'Materialized {len(files)} verified single-source files.')\n"
        "!python3 test_e8_math.py\n"
    )

    cell0_md = """# CRLEM-v2 (`v0.4.0-rc1`) — 1-Click Single-T4 Zero-Cheat Benchmark (128K / 1M / 10M Tokens)

**Author:** Shlok Bendkule (ORCID `0009-0004-8376-4387`)  
**Repository:** https://github.com/l4rp7/crlem-v2  
**Hardware Target:** Single Free NVIDIA Tesla T4 (`16 GiB`, FP16 `sm_75`, never BF16)

### 1-Click Execution Protocol
1. Confirm GPU runtime: **Runtime -> Change runtime type -> T4 GPU**.
2. Click **Runtime -> Run all**.
3. Approve the Google Drive mount prompt in Cell 1 (within ~10s) so the notebook runs unattended and auto-exports `crlem_t4_results.json`, `crlem_v2_hero.png`, and `crlem_v2_suite_breakdown.png` directly to `MyDrive/Publish_Pack_CRLEM_v0.4/`.

### Audit-Hardened Architecture & Fair Baselines (`v0.4.0-rc1`)
- **CRLEM-v2 Core (`crlem_v2/`):** Frozen layer `2L/3` (`layers[15]`), overlapping `W=32, S=16` windows, warmup-frozen `SoftWhiten512`, **Double-SRHT** (`H D_2 H D_1`), shell `alpha=2.45` (plus live `alpha=2.0` ablation), **provably exact global 3-probe $E_8$**, unsigned-parity SplitMix64, GPU CSR slabs (`108 B/ep + 8.00 MiB`), and append-only `supersede()` versioning.
- **Two-Phase Hardware KV-Cache Cliff Fix:** Uses `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, incremental `past_key_values` reuse with a 120s quadratic-prefill wall-clock cap (preventing 40+ min Turing `sm_75` stalls), and a <5s real-GPU 1-token FP16 `DynamicCache` OOM probe.
- **7 Zero-Cheat Evaluation Suites:** `niah`, true zero-lexical-overlap `paraphrase_niah` (48 verified disjoint pairs), `ruler_mk`, `ruler_mv`, `ruler_vt` (4-hop), `near_collision`, and dual-protocol `key_overwrite` (`autonomous` + matched-API `tombstoned`).
- **Auto-Export to Drive:** Saves `crlem_t4_results.json` + publication plots directly to `MyDrive/Publish_Pack_CRLEM_v0.4/` (and timestamped archive subfolder) with live checkpoint mirroring after each engine.
"""

    cell1_code = """#@title 1. Mount Google Drive, Configure CUDA Allocator & Verify T4 GPU
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

DRIVE_EXPORT_DIR = ''
try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    DRIVE_EXPORT_DIR = '/content/drive/MyDrive/Publish_Pack_CRLEM_v0.4'
    os.makedirs(DRIVE_EXPORT_DIR, exist_ok=True)
    print(f'[OK] Google Drive mounted -> {DRIVE_EXPORT_DIR}')
except Exception as exc:
    DRIVE_EXPORT_DIR = '/content/crlem_outputs'
    os.makedirs(DRIVE_EXPORT_DIR, exist_ok=True)
    print(f'[INFO] Running without Colab Drive mount ({exc}); exporting locally to {DRIVE_EXPORT_DIR}')

!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!PIP_DISABLE_PIP_VERSION_CHECK=1 pip install -q "transformers>=4.46.0,<5.0.0" "datasets>=2.20.0" "accelerate>=0.34.0" faiss-cpu psutil matplotlib

import torch, transformers, faiss
assert torch.cuda.is_available(), 'No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.'
print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Transformers: {transformers.__version__}')
print('GPU:', torch.cuda.get_device_name(0), f'({torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GiB)')
"""

    cell3_code = """#@title 3. Configure & Run Single-T4 Benchmark (quick_demo ~7 min | full_10m ~22 min)
RUN_MODE = 'quick_demo' #@param ['quick_demo', 'full_10m']
RUN_ABLATIONS = True #@param {type:'boolean'}
ENABLE_DENSE_RAG = True #@param {type:'boolean'}
WHITEN_MODE = 'soft' #@param ['soft', 'hard', 'none']
OOM_SWEEP_TIMEOUT = 120 #@param {type:'integer'}
OUTPUT_JSON = 'crlem_t4_results.json' #@param {type:'string'}

cmd = (
    f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '
    f'TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=3 '
    f'python3 t4_crlem_v2_bench.py --mode {RUN_MODE} '
    f'--whiten-mode {WHITEN_MODE} '
    f'--oom-sweep-timeout {OOM_SWEEP_TIMEOUT} '
    f'--out {OUTPUT_JSON}'
)
if DRIVE_EXPORT_DIR:
    cmd += f' --drive-out-dir "{DRIVE_EXPORT_DIR}"'
if RUN_ABLATIONS:
    cmd += ' --run-ablations'
if not ENABLE_DENSE_RAG:
    cmd += ' --skip-dense-rag'
print('Running:', cmd)
!{cmd}
"""

    cell4_code = """#@title 4. Render Publication Charts (3-Panel Hero + Per-Suite Breakdown)
!python3 plot_hero.py --receipt {OUTPUT_JSON} --out crlem_v2_hero.png --suite-out crlem_v2_suite_breakdown.png
from IPython.display import Image, display
display(Image('crlem_v2_hero.png'))
display(Image('crlem_v2_suite_breakdown.png'))
"""

    cell5_code = """#@title 5. Auto-Export crlem_t4_results.json + Plots to Google Drive & Print Verified Receipt
import hashlib, json, os, shutil
from datetime import datetime, timezone

export_files = [OUTPUT_JSON, 'crlem_v2_hero.png', 'crlem_v2_suite_breakdown.png']
ts = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%SZ')
if DRIVE_EXPORT_DIR:
    run_archive_dir = os.path.join(DRIVE_EXPORT_DIR, 't4_runs', ts)
    os.makedirs(run_archive_dir, exist_ok=True)
    for fn in export_files:
        if os.path.exists(fn):
            shutil.copy2(fn, os.path.join(DRIVE_EXPORT_DIR, fn))
            shutil.copy2(fn, os.path.join(run_archive_dir, fn))
    print(f'[EXPORTED TO DRIVE] Latest copies -> {DRIVE_EXPORT_DIR}')
    print(f'[EXPORTED ARCHIVE]  Timestamped   -> {run_archive_dir}')

with open(OUTPUT_JSON, 'rb') as fb:
    raw_bytes = fb.read()
sha = hashlib.sha256(raw_bytes).hexdigest()
rec = json.loads(raw_bytes.decode('utf-8'))

print(f'\\n=== VERIFIED T4 RECEIPT ({OUTPUT_JSON} | sha256={sha[:16]}) ===')
print('Meta:', json.dumps(rec.get('meta', {}), indent=2))
print('OOM Sweep:', json.dumps(rec.get('base_kv_oom_sweep'), indent=2))
print('\\n--- Engine Summary ---')
for r in rec.get('results', []):
    print(
        f"{r['engine']:24s} @ {r['scale']//1000:>5d}K | "
        f"R@8={r['overall_recall']:5.1f}% | EM={r['overall_em']:5.1f}% | "
        f"Idx={r['index_mb']:6.2f}MB ({r['index_device']}) | "
        f"VRAM={r['peak_vram_gib']:.2f}GiB | p50={r['p50_ms']:.2f}ms"
    )
"""

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10.12"},
        },
        "cells": [
            {"cell_type": "markdown", "id": "crlem-cell-0", "metadata": {}, "source": _lines(cell0_md)},
            {"cell_type": "code", "id": "crlem-cell-1", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell1_code)},
            {"cell_type": "code", "id": "crlem-cell-2", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell2_code)},
            {"cell_type": "code", "id": "crlem-cell-3", "execution_count": None, "metadata": {"cellView": "form"}, "outputs": [], "source": _lines(cell3_code)},
            {"cell_type": "code", "id": "crlem-cell-4", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell4_code)},
            {"cell_type": "code", "id": "crlem-cell-5", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell5_code)},
        ],
    }


if __name__ == "__main__":
    nb = build_notebook()
    out_path = ROOT / "CRLEM_v2_T4_Benchmark.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
        f.write("\n")
    print(f"[OK] Built single-source {out_path} ({out_path.stat().st_size:,} bytes, {len(nb['cells'])} cells)")
