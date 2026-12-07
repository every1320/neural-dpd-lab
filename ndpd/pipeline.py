"""Measurement-budget-limited DPD pipeline (used by data-efficiency and PA-adaptation runs).

Given N measured PA samples (one short capture), build:
  1. a PA twin from those N samples (from scratch, or fine-tuned from another PA's twin)
  2. a neural DPD trained through that twin (from scratch, or fine-tuned from another PA's DPD)
  3. a GMP DPD by indirect learning on the same N samples (+ ILA iterations through the twin)
Driving signals for DPD training are free baseband waveforms, so only PA captures count
against the budget.
"""
import copy

import numpy as np
import torch

from .context import build_twin
from .data import subset
from .models import GRUNet, run_seq
from .train import FRAME, STRIDE, gmp_ila, train_dpd, train_twin

GMP_CFG = dict(Ka=7, La=4, Kb=3, Lb=2, Mb=2)


def epochs_for(n, target_steps=2500, bs=32, lo=60, hi=800):
    n_frames = max(1, (n - FRAME) // STRIDE + 1)
    b = max(4, min(bs, n_frames // 4 or 1))
    steps = max(1, int(np.ceil(n_frames / b)))
    return int(np.clip(target_steps / steps, lo, hi))


def run(d, n, seed=0, init_twin=None, init_dpd=None, limit=1.0, dpd_hidden=16, ft_epochs=(150, 120),
        equal_budget=False):
    """equal_budget=True: fine-tuning gets the same epochs/patience as training from scratch
    (only the initialisation differs), with a slightly lower learning rate."""
    xs, ys = subset(d["x_train"], d["y_train"], n, seed)
    xv, yv = subset(d["x_val"], d["y_val"], max(n // 4, 400), seed + 100)
    twin = build_twin("train")
    if init_twin is not None:
        twin.load_state_dict(copy.deepcopy(init_twin.state_dict()))
        for p in twin.parameters():
            p.requires_grad_(True)
        if equal_budget:
            ti = train_twin(twin, xs, ys, xv, yv, epochs=epochs_for(n), lr=2e-3, patience=10)
        else:
            ti = train_twin(twin, xs, ys, xv, yv, epochs=ft_epochs[0], lr=1e-3, patience=6)
    else:
        ti = train_twin(twin, xs, ys, xv, yv, epochs=epochs_for(n), patience=10)
    twin.eval()
    for p in twin.parameters():
        p.requires_grad_(False)
    twin_np = lambda u: run_seq(twin, u)

    torch.manual_seed(seed)
    dpd = GRUNet(dpd_hidden)
    if init_dpd is not None:
        dpd.load_state_dict(copy.deepcopy(init_dpd.state_dict()))
        if equal_budget:
            di = train_dpd(dpd, twin, d["x_train"], d["x_val"], twin_np, limit, epochs=300, lr=2e-3, patience=10)
        else:
            di = train_dpd(dpd, twin, d["x_train"], d["x_val"], twin_np, limit, epochs=ft_epochs[1], lr=1e-3, patience=6)
    else:
        di = train_dpd(dpd, twin, d["x_train"], d["x_val"], twin_np, limit, epochs=300, patience=10)

    g, _ = gmp_ila(xs, ys, twin_np, d["x_val"], limit, iters=3, **GMP_CFG)
    return {"twin": twin, "dpd": dpd, "gmp": g, "twin_val_nmse_db": ti["val_nmse_db"],
            "train_s": ti["train_s"] + di["train_s"]}


def save(out, folder, tag):
    import os
    os.makedirs(folder, exist_ok=True)
    torch.save(out["twin"].state_dict(), os.path.join(folder, f"{tag}_twin.pt"))
    torch.save(out["dpd"].state_dict(), os.path.join(folder, f"{tag}_dpd.pt"))
    np.save(os.path.join(folder, f"{tag}_gmp.npy"), out["gmp"].coef)
