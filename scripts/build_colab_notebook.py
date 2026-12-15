#!/usr/bin/env python3
"""
Single-Source Colab & Kaggle T4 Notebook Generator for CRLEM-v2 v0.4.0.
Builds `CRLEM_v2_T4_Benchmark.ipynb` (Colab) and optionally a Kaggle T4 runner notebook
directly from live repository files so every embedded module is byte-for-byte synced.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EMBEDDED_FILES = [
    "crlem_v2/__init__.py",
    "crlem_v2/encoder.py",
    "crlem_v2/slab_index.py",
    "crlem_v2/qwen_hook.py",
    "crlem_v2/semantic_backbone.py",
    "crlem_v2/hybrid_index.py",
    "t4_crlem_v2_bench.py",
    "plot_hero.py",
    "test_e8_math.py",
]


def _lines(text: str):
    out = text.splitlines(keepends=True)
    return out if out else [""]


def build_notebook(kaggle_mode: bool = False) -> dict:
    file_entries = []
    for rel in EMBEDDED_FILES:
        content = (ROOT / rel).read_text(encoding="utf-8")
        file_entries.append(f"    {rel!r}: {content!r},")
    cell2_code = (
        "# Cell 2: Materialize Single-Source crlem_v2/ Package, Harness, Tests & Plotter (v0.4.0)\n"
        "import os\n"
        "os.makedirs('crlem_v2', exist_ok=True)\n"
        "files = {\n"
        + "\n".join(file_entries)
        + "\n}\n"
        "for path, content in files.items():\n"
        "    with open(path, 'w', encoding='utf-8') as f:\n"
        "        f.write(content)\n"
        "print(f'Materialized {len(files)} verified single-source v0.4.0 files.')\n"
        "!python3 test_e8_math.py\n"
    )

    cell0_md = """# CRLEM-v2 (`v0.4.0`) — 1-Click Single-T4 Zero-Cheat Benchmark (128K / 1M / 10M Tokens)

**Author:** Shlok Bendkule (ORCID `0009-0004-8376-4387`)  
**Repository:** https://github.com/l4rp7/crlem-v2  
**Hardware Target:** Single Free NVIDIA Tesla T4 (`16 GiB`, FP16 `sm_75`, never BF16)

### v0.4.0 Architecture & Fair Baselines
- **CRLEM-v2-Hybrid (`crlem_v2/`):** Dual-channel unified 10M-token memory combining (1) Retrieval-Aligned `BAAI/bge-small-en-v1.5` (33M params, 384D) $\\rightarrow$ Double-SRHT $\\rightarrow$ $B=16, K=128$ **Exact 3-Probe $E_8$ Gosset Lattice GPU CSR Slabs** (`137.6 MiB` at 10M tokens) + (2) Vectorized Append-Only Sparse Channel fused via parameter-free **Reciprocal Rank Fusion (RRF, $k=60$)** with shared monotonic `supersede()` versioning.
- **Fair Un-Sabotaged Baselines:** Native FP16 KV-Cache OOM Sweep (`Qwen2.5-0.5B-Instruct`), `Hybrid-RAG (BM25 + Full 384D FAISS BGE-small)`, `Dense-RAG (bge-small 384D)`, vectorized `BM25 Okapi Lexical` (zero digit drop), matched 128D `FAISS FlatIP / IVF-SQ8 / IVF-PQ`, and full lattice ablations (`3P-E8 alpha=2.0`, `Exact 3P-Z8`, `1P-E8`, `SimHash`) across 131K, 1M, and 10M tokens.
"""

    if kaggle_mode:
        cell1_code = """# Cell 1: Kaggle Single-T4 Environment Setup & GPU Verification
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
!PIP_DISABLE_PIP_VERSION_CHECK=1 pip install -q faiss-cpu psutil matplotlib

import torch, transformers, faiss
assert torch.cuda.is_available(), 'No GPU detected!'
print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Transformers: {transformers.__version__}')
print('GPU:', torch.cuda.get_device_name(0), f'({torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GiB)')
"""
        cell3_code = """# Cell 3: Run Full 10M-Token v0.4.0 Benchmark + All Ablations Under 52-Minute Soft Guard
import os, subprocess, sys, time

OUTPUT_JSON = 'crlem_t4_results.json'
SOFT_BUDGET_SEC = 3100  # 51.6 min soft guard (strictly < 1h GPU quota)

cmd = [
    sys.executable, 't4_crlem_v2_bench.py',
    '--mode', 'full_10m',
    '--run-ablations',
    '--whiten-mode', 'none',
    '--num-bands', '24',
    '--probe-cap', '256',
    '--shell-alpha', '1.80',
    '--oom-sweep-timeout', '120',
    '--out', OUTPUT_JSON,
]
env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '0'
env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
env['TOKENIZERS_PARALLELISM'] = 'false'
env['TF_CPP_MIN_LOG_LEVEL'] = '3'

print('Launching:', ' '.join(cmd))
t0 = time.time()
proc = subprocess.Popen(cmd, env=env)
while proc.poll() is None:
    if time.time() - t0 > SOFT_BUDGET_SEC:
        print(f'[GUARD] Reached soft budget ({SOFT_BUDGET_SEC}s); stopping cleanly to preserve receipt.')
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        break
    time.sleep(15)
print(f'[Bench] Exit code={proc.returncode} | Elapsed={time.time() - t0:.1f}s')
assert os.path.exists(OUTPUT_JSON), 'Benchmark did not produce crlem_t4_results.json!'
"""
        cell4_code = """# Cell 4: Render Publication Charts & Compute SHA-256 Receipt
import hashlib, json
from pathlib import Path

!python3 plot_hero.py --receipt crlem_t4_results.json --out crlem_v2_hero.png --suite-out crlem_v2_suite_breakdown.png

raw_bytes = Path('crlem_t4_results.json').read_bytes()
sha = hashlib.sha256(raw_bytes).hexdigest()
Path('crlem_t4_results.sha256').write_text(f'{sha}  crlem_t4_results.json\\n', encoding='utf-8')
rec = json.loads(raw_bytes.decode('utf-8'))

print(f'\\n=== VERIFIED v0.4.0 T4 RECEIPT (sha256={sha}) ===')
print('OOM Sweep:', json.dumps(rec.get('base_kv_oom_sweep'), indent=2))
print('\\n--- Engine Summary ---')
for r in rec.get('results', []):
    print(
        f"{r['engine']:28s} @ {r['scale']//1000:>5d}K | "
        f"R@8={r['overall_recall']:5.1f}% | EM={r['overall_em']:5.1f}% | "
        f"Idx={r['index_mb']:6.2f}MB ({r['index_device']}) | "
        f"VRAM={r['peak_vram_gib']:.3f}GiB | p50={r['p50_ms']:.2f}ms"
    )
"""
        cells = [
            {"cell_type": "markdown", "id": "crlem-cell-0", "metadata": {}, "source": _lines(cell0_md)},
            {"cell_type": "code", "id": "crlem-cell-1", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell1_code)},
            {"cell_type": "code", "id": "crlem-cell-2", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell2_code)},
            {"cell_type": "code", "id": "crlem-cell-3", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell3_code)},
            {"cell_type": "code", "id": "crlem-cell-4", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell4_code)},
        ]
    else:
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
!PIP_DISABLE_PIP_VERSION_CHECK=1 pip install -q "transformers>=4.46.0" "datasets>=2.20.0" "accelerate>=0.34.0" faiss-cpu psutil matplotlib

import torch, transformers, faiss
assert torch.cuda.is_available(), 'No GPU detected! Go to Runtime -> Change runtime type -> T4 GPU.'
print(f'PyTorch: {torch.__version__} | CUDA: {torch.version.cuda} | Transformers: {transformers.__version__}')
print('GPU:', torch.cuda.get_device_name(0), f'({torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GiB)')
"""
        cell3_code = """#@title 3. Configure & Run Single-T4 Benchmark (quick_demo ~7 min | full_10m ~28 min)
RUN_MODE = 'full_10m' #@param ['quick_demo', 'full_10m']
RUN_ABLATIONS = True #@param {type:'boolean'}
WHITEN_MODE = 'none' #@param ['none', 'soft', 'hard']
OOM_SWEEP_TIMEOUT = 120 #@param {type:'integer'}
OUTPUT_JSON = 'crlem_t4_results.json' #@param {type:'string'}

cmd = (
    f'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True '
    f'TOKENIZERS_PARALLELISM=false TF_CPP_MIN_LOG_LEVEL=3 '
    f'python3 t4_crlem_v2_bench.py --mode {RUN_MODE} '
    f'--whiten-mode {WHITEN_MODE} --num-bands 24 --probe-cap 256 --shell-alpha 1.80 '
    f'--oom-sweep-timeout {OOM_SWEEP_TIMEOUT} '
    f'--out {OUTPUT_JSON}'
)
if DRIVE_EXPORT_DIR:
    cmd += f' --drive-out-dir "{DRIVE_EXPORT_DIR}"'
if RUN_ABLATIONS:
    cmd += ' --run-ablations'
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

with open(OUTPUT_JSON, 'rb') as fb:
    raw_bytes = fb.read()
sha = hashlib.sha256(raw_bytes).hexdigest()
rec = json.loads(raw_bytes.decode('utf-8'))

print(f'\\n=== VERIFIED v0.4.0 T4 RECEIPT ({OUTPUT_JSON} | sha256={sha[:16]}) ===')
for r in rec.get('results', []):
    print(
        f"{r['engine']:28s} @ {r['scale']//1000:>5d}K | "
        f"R@8={r['overall_recall']:5.1f}% | EM={r['overall_em']:5.1f}% | "
        f"Idx={r['index_mb']:6.2f}MB ({r['index_device']}) | "
        f"VRAM={r['peak_vram_gib']:.3f}GiB | p50={r['p50_ms']:.2f}ms"
    )
"""
        cells = [
            {"cell_type": "markdown", "id": "crlem-cell-0", "metadata": {}, "source": _lines(cell0_md)},
            {"cell_type": "code", "id": "crlem-cell-1", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell1_code)},
            {"cell_type": "code", "id": "crlem-cell-2", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell2_code)},
            {"cell_type": "code", "id": "crlem-cell-3", "execution_count": None, "metadata": {"cellView": "form"}, "outputs": [], "source": _lines(cell3_code)},
            {"cell_type": "code", "id": "crlem-cell-4", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell4_code)},
            {"cell_type": "code", "id": "crlem-cell-5", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(cell5_code)},
        ]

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
        "cells": cells,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kaggle-out", type=Path, default=None)
    args = ap.parse_args()

    nb = build_notebook(kaggle_mode=False)
    out_path = ROOT / "CRLEM_v2_T4_Benchmark.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
        f.write("\n")
    print(f"[OK] Built Colab {out_path} ({out_path.stat().st_size:,} bytes)")

    if args.kaggle_out is not None:
        knb = build_notebook(kaggle_mode=True)
        args.kaggle_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.kaggle_out, "w", encoding="utf-8") as f:
            json.dump(knb, f, indent=1)
            f.write("\n")
        print(f"[OK] Built Kaggle {args.kaggle_out} ({args.kaggle_out.stat().st_size:,} bytes)")
