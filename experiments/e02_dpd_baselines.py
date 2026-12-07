"""E02: No DPD vs classical GMP vs neural DPDs (GRU, DGRU) at nominal drive.

DPDs are trained through the *train-twin* and scored on a *different* PA
(eval-twin for measured data, exact model for physics PAs).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd import ofdm
from ndpd.context import MOD, RES, Ctx
from ndpd.metrics import aclr_db, all_metrics
from ndpd.models import GRUNet, flops_per_sample, n_params
from ndpd.train import gmp_ila, train_dpd

GMP_CFG = dict(Ka=7, La=4, Kb=3, Lb=2, Mb=2)
NN_CFG = {"GRU-16": dict(hidden=16, dense=False), "DGRU-16": dict(hidden=16, dense=True)}
PROBE_X, PROBE_REF = ofdm.make_probe()


def score(ctx, dpd, pa=None, probe=True):
    d = ctx.d
    _, _, y = ctx.apply(dpd, d["x_test"], pa=pa)
    m = all_metrics(y, d["x_test"], ctx.fs, ctx.spec)
    if probe and abs(ctx.fs - ofdm.FS) < 1:
        _, u, yp = ctx.apply(dpd, PROBE_X, pa=pa)
        m["evm_256qam_pct"] = ofdm.evm(yp, PROBE_REF)[0]
        m["aclr_probe_dbc"] = float(aclr_db(yp, ctx.fs, ctx.spec["bw_main_ch"], ctx.spec["bw_sub_ch"]))
        m["dac_clip_pct"] = float(100 * np.mean(np.abs(u) >= ctx.limit - 1e-9)) if dpd is not None else 0.0
    return m


def train_nn(ctx, cfg, seed=0, init=None, x_tr=None, x_val=None, epochs=300):
    torch.manual_seed(seed)
    dpd = GRUNet(**cfg)
    if init is not None:
        dpd.load_state_dict(init.state_dict())
    info = train_dpd(dpd, ctx.train_pa_torch, ctx.d["x_train"] if x_tr is None else x_tr,
                     ctx.d["x_val"] if x_val is None else x_val, ctx.train_pa_np, ctx.limit,
                     epochs=epochs, patience=10)
    return dpd, info


if __name__ == "__main__":
    names = sys.argv[1:] or ["APA_200MHz", "PHY-GaN", "PHY-GaN-Trap"]
    path = os.path.join(RES, "e02_baselines.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for ds in names:
        ctx = Ctx(ds)
        r = {"eval_pa": ctx.eval_kind, "methods": {}}
        r["methods"]["No DPD"] = {"score": score(ctx, None), "params": 0, "flops_per_sample": 0}
        g, _ = gmp_ila(ctx.d["x_train"], ctx.d["y_train"], ctx.train_pa_np, ctx.d["x_val"], ctx.limit, iters=3, **GMP_CFG)
        np.save(os.path.join(MOD, f"dpd_GMP_{ds}.npy"), g.coef)
        r["methods"]["GMP"] = {"arch": g.name, "score": score(ctx, g), "score_on_train_twin": score(ctx, g, ctx.train_pa_np, False),
                               "params": g.n_params, "flops_per_sample": g.flops_per_sample}
        print(ds, "GMP", r["methods"]["GMP"]["score"], flush=True)
        only = os.environ.get("NDPD_NN")  # e.g. "GRU-16" to train just one neural DPD
        for name, cfg in NN_CFG.items():
            if only and name not in only.split(","):
                continue
            dpd, info = train_nn(ctx, cfg)
            torch.save(dpd.state_dict(), os.path.join(MOD, f"dpd_{name}_{ds}.pt"))
            r["methods"][name] = {"score": score(ctx, dpd), "score_on_train_twin": score(ctx, dpd, ctx.train_pa_np, False),
                                  "params": n_params(dpd), "flops_per_sample": flops_per_sample(dpd),
                                  "train_s": info["train_s"]}
            print(ds, name, r["methods"][name]["score"], flush=True)
        res = json.load(open(path)) if os.path.exists(path) else {}   # merge: other runs may have written
        res[ds] = r
        json.dump(res, open(path, "w"), indent=2)
