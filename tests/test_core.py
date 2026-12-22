"""Metrics, GMP and stored results.  Run:  python -m pytest -q"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from ndpd import ofdm  # noqa: E402
from ndpd.metrics import aclr_db, nmse_db  # noqa: E402
from ndpd.models import GMP  # noqa: E402


def test_nmse_of_known_error():
    x = np.exp(1j * np.linspace(0, 50, 5000))
    assert abs(nmse_db(1.01 * x, x) + 40) < 1e-6


def test_clean_probe_has_no_evm_and_clean_spectrum():
    x, ref = ofdm.make_probe(n_sym=6)
    assert ofdm.evm(x, ref)[0] < 0.1
    assert aclr_db(x, ofdm.FS, 200e6, 40e6) < -60


def test_compression_raises_evm_and_aclr():
    x, ref = ofdm.make_probe(n_sym=6)
    y = x * (1 - 0.3 * np.abs(x) ** 2)
    assert ofdm.evm(y, ref)[0] > 1
    assert aclr_db(y, ofdm.FS, 200e6, 40e6) > -45


def test_gmp_recovers_a_memory_polynomial():
    x = ofdm.make_probe(n_sym=4)[0]
    d = np.concatenate([[0], x[:-1]])
    y = x * (1 - 0.2 * np.abs(x) ** 2) + 0.05 * d
    g = GMP(Ka=4, La=2, Kb=0, Lb=0, Mb=0, reg=1e-12).fit(x, y)
    assert nmse_db(g(x), y) < -80


def test_long_memory_gmp_reaches_what_plain_gmp_cannot():
    from e04b_long_memory_gmp import LongGMP
    rng = np.random.default_rng(0)
    x = (rng.normal(size=20000) + 1j * rng.normal(size=20000)) / 3
    env = np.concatenate([np.zeros(30), np.abs(x[:-30]) ** 2])
    y = x * (1 - 0.2 * env)
    base = dict(Ka=3, La=2, Kb=0, Lb=0, Mb=0, reg=1e-12)
    assert nmse_db(LongGMP(range(2, 33), (2,), **base).fit(x, y)(x), y) < -80
    assert nmse_db(GMP(**base).fit(x, y)(x), y) > -40


def test_readme_table_matches_results():
    pts = json.loads((ROOT / "results/e04b_long_memory_gmp.json").read_text())["PHY-GaN-Trap"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for p in pts:
        assert f"| {p['model']} | {p['params']} | {p['flops_per_sample']} | {p['aclr_dbc']:.1f} |" in readme
