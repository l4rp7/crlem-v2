"""Pure-CPU deterministic pytest suite for CRLEM-v2 pre-release verification."""
import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import plot_hero
import run_cpu_ablations
import test_e8_math


def test_exact_e8_top6_matches_brute_force():
    rng = np.random.default_rng(20261208)
    raw = rng.standard_normal((120, 8))
    v = (raw / np.linalg.norm(raw, axis=1, keepdims=True)) * 2.45
    _, d2_fast = test_e8_math.exact_e8_topP_np(v, P=6)
    max_err = 0.0
    for i in range(120):
        _, d2_bf = test_e8_math.brute_force_e8_topP(v[i], P=6)
        max_err = max(max_err, float(np.max(np.abs(d2_fast[i] - d2_bf))))
    assert max_err < 1e-13


def test_hadamard_root_resonance_threshold():
    diag = np.full((1, 8), 1.0 / math.sqrt(8.0))
    p212, _ = test_e8_math.exact_e8_topP_np(diag * 2.12, P=1)
    p213, _ = test_e8_math.exact_e8_topP_np(diag * 2.13, P=1)
    assert round(float(np.sum(p212[0, 0] ** 2))) == 2
    assert round(float(np.sum(p213[0, 0] ** 2))) == 8

    rng = np.random.default_rng(20261208)
    u = rng.standard_normal((4000, 8))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    p245, _ = test_e8_math.exact_e8_topP_np(u * 2.45, P=1)
    n2 = np.rint(np.sum(p245[:, 0, :] ** 2, axis=1)).astype(int)
    assert float(np.mean(n2 == 2)) == 0.0


def test_fwht_involution_and_splitmix64_parity():
    rng = np.random.default_rng(20261208)
    x = rng.standard_normal((8, 1024))
    inv_err = float(np.max(np.abs(test_e8_math.fwht_np(test_e8_math.fwht_np(x)) - x)))
    assert inv_err < 1e-13

    u = rng.standard_normal((2000, 8))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    p, _ = test_e8_math.exact_e8_topP_np(u * 2.45, P=1)
    h_u64 = test_e8_math.hash_u64_numpy(p[:, 0, :])
    h_i64 = test_e8_math.hash_i64_emulated_torch(p[:, 0, :])
    assert int(np.sum(h_u64 != h_i64)) == 0


def test_csr_append_only_versioning_zero_stale_leak():
    rng = np.random.default_rng(20261208)
    n_ops, snap_ok, snap_tot = test_e8_math.verify_csr_versioning(rng)
    assert n_ops == 2000
    assert snap_ok == snap_tot and snap_tot > 0


def test_run_cpu_ablations_quantizer_fixed():
    rng = np.random.default_rng(42)
    ub = rng.standard_normal((16, 8, 8)).astype(np.float32)
    ub /= np.linalg.norm(ub, axis=-1, keepdims=True) + 1e-6
    for method, expected_p in [("e8_3probe", 3), ("e8_1probe", 1), ("z8_3probe", 3), ("simhash", 3)]:
        b = run_cpu_ablations.quantize_bands(ub, method)
        assert b.shape == (16, 8, expected_p)


def test_paraphrase_niah_strict_zero_lexical_overlap():
    word_re = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")

    def tok(text: str):
        out = set()
        for t in word_re.findall(text.lower()):
            out.add(t)
            if "-" in t or "_" in t:
                for sub in re.split(r"[-_]+", t):
                    if sub:
                        out.add(sub)
        return out

    src = (ROOT / "t4_crlem_v2_bench.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    ns = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id in ("_PARAPHRASE_REGIONS", "_PARAPHRASE_TEMPLATES"):
                    ns[tgt.id] = ast.literal_eval(node.value)
    assert len(ns["_PARAPHRASE_REGIONS"]) == 6
    assert len(ns["_PARAPHRASE_TEMPLATES"]) == 8
    for dt, qt in ns["_PARAPHRASE_TEMPLATES"]:
        for dr, qr in ns["_PARAPHRASE_REGIONS"]:
            d_toks = tok(dt.format(doc_reg=dr, val="42193"))
            q_toks = tok(qt.format(q_reg=qr))
            assert (d_toks & q_toks) == set()


def test_plot_hero_smoke_rendering(tmp_path: Path):
    # Synthetic schema-only smoke test in tmp_path (never real GPU claims)
    smoke = {
        "meta": {"version": "smoke-test"},
        "base_kv_oom_sweep": {
            "oom_first_hit": 1048576,
            "sweep": [
                {"tokens": 32768, "status": "OK", "peak_vram_gib": 1.46, "method": "incremental_prefill"},
                {"tokens": 131072, "status": "OK", "peak_vram_gib": 3.06, "method": "incremental_prefill"},
                {"tokens": 1048576, "status": "OOM", "peak_vram_gib": 14.50, "method": "decode_kv_probe"},
            ],
        },
        "results": [
            {
                "engine": "CRLEM-v2 (Exact 3P-E8)",
                "scale": 131072,
                "overall_recall": 90.0,
                "overall_em": 85.0,
                "peak_vram_gib": 1.45,
                "suites": {"niah": {"recall": 95.0, "em": 90.0}, "paraphrase_niah": {"recall": 85.0, "em": 80.0}},
            },
            {
                "engine": "BM25 Okapi Lexical",
                "scale": 131072,
                "overall_recall": 70.0,
                "overall_em": 65.0,
                "peak_vram_gib": 1.42,
                "suites": {"niah": {"recall": 95.0, "em": 90.0}, "paraphrase_niah": {"recall": 0.0, "em": 0.0}},
            },
        ],
    }
    rec_path = tmp_path / "smoke_receipt.json"
    hero_path = tmp_path / "hero.png"
    suite_path = tmp_path / "suite.png"
    rec_path.write_text(json.dumps(smoke), encoding="utf-8")
    plot_hero.plot_hero(rec_path, hero_path, suite_path)
    assert hero_path.exists() and hero_path.stat().st_size > 10_000
    assert suite_path.exists() and suite_path.stat().st_size > 10_000


def test_colab_notebook_single_source_parity():
    nb = json.loads((ROOT / "CRLEM_v2_T4_Benchmark.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) == 6
    src2 = "".join(nb["cells"][2]["source"])
    # Parse the embedded `files = {...}` dict cleanly via AST
    tree = ast.parse("\n".join(line for line in src2.splitlines() if not line.startswith("!")))
    embedded = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "files":
                    embedded = ast.literal_eval(node.value)
    assert embedded is not None and len(embedded) == 7
    for rel, content in embedded.items():
        assert (ROOT / rel).read_text(encoding="utf-8") == content, f"Notebook drift detected in {rel}"
