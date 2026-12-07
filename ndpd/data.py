"""Dataset loading for measured PA I/Q data (OpenDPD format).

Each dataset folder holds train/val/test input/output CSVs with I,Q columns.
Outputs are normalised by the PA's least-squares linear gain so that every PA
has unity average gain; the DPD target is therefore simply the input x.
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


def _load_csv(path):
    a = pd.read_csv(path).values
    return (a[:, 0] + 1j * a[:, 1]).astype(np.complex128)


def load_dataset(name, noise_dbc=-50.0):
    """Return dict with x/y for train/val/test (y normalised by LS gain) and spec.

    Names starting with 'PHY-' are synthetic captures: the APA_200MHz input
    waveform driven through a physics-based PA, plus white measurement noise.
    """
    if name.startswith("PHY-"):
        return _load_physics(name, noise_dbc)
    d = os.path.join(DATA_DIR, name)
    with open(os.path.join(d, "spec.json")) as f:
        spec = json.load(f)
    out = {"name": name, "spec": spec}
    for s in ("train", "val", "test"):
        out[f"x_{s}"] = _load_csv(os.path.join(d, f"{s}_input.csv"))
        out[f"y_{s}_raw"] = _load_csv(os.path.join(d, f"{s}_output.csv"))
    x, y = out["x_train"], out["y_train_raw"]
    gain = np.vdot(x, y) / np.vdot(x, x)
    out["gain"] = gain
    for s in ("train", "val", "test"):
        out[f"y_{s}"] = out[f"y_{s}_raw"] / gain
    out["fs"] = float(spec["input_signal_fs"])
    return out


def _load_physics(name, noise_dbc):
    from .physics_pa import PHYSICS_PAS
    pa = PHYSICS_PAS[name]
    base = load_dataset("APA_200MHz")
    out = {"name": name, "spec": dict(base["spec"]), "fs": base["fs"], "pa": pa}
    rng = np.random.default_rng(sum(map(ord, name)))
    y_tr = pa(base["x_train"])
    gain = np.vdot(base["x_train"], y_tr) / np.vdot(base["x_train"], base["x_train"])
    out["gain"] = gain
    out["true_pa"] = lambda u: pa(u) / gain                      # noiseless ground truth
    out["true_pa_torch"] = lambda z: _scale_torch(pa.torch_forward(z), gain)
    for s in ("train", "val", "test"):
        x = base[f"x_{s}"]
        y = pa(x) / gain
        p = np.mean(np.abs(y) ** 2) * 10 ** (noise_dbc / 10)
        y = y + np.sqrt(p / 2) * (rng.standard_normal(len(y)) + 1j * rng.standard_normal(len(y)))
        out[f"x_{s}"], out[f"y_{s}"] = x, y
    return out


def _scale_torch(z, gain):
    """Divide a (...,2) real I/Q tensor by a complex gain."""
    import torch
    c = 1.0 / complex(gain)
    return torch.stack([c.real * z[..., 0] - c.imag * z[..., 1],
                        c.real * z[..., 1] + c.imag * z[..., 0]], -1)


def subset(x, y, n, seed=0):
    """Take one contiguous block of n samples (a realistic short capture)."""
    if n >= len(x):
        return x, y
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, len(x) - n))
    return x[start:start + n], y[start:start + n]
