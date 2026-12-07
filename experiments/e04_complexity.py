"""E04: Complexity vs performance (Pareto) on the measured APA_200MHz PA.

Neural DPDs of growing size vs GMP of growing order. Complexity is reported as
real parameters and approximate FLOPs per output sample (what a DFE/FPGA pays).
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd.context import MOD, RES, Ctx
from ndpd.models import GRUNet, flops_per_sample, n_params
from ndpd.train import gmp_ila, train_dpd
from e02_dpd_baselines import score

GRU_H = [4, 8, 16, 32]
DGRU_H = [8, 16]
GMP_CFGS = [dict(Ka=3, La=1, Kb=0, Lb=0, Mb=0), dict(Ka=5, La=2, Kb=0, Lb=0, Mb=0),
            dict(Ka=5, La=3, Kb=2, Lb=1, Mb=1), dict(Ka=7, La=4, Kb=3, Lb=2, Mb=2),
            dict(Ka=9, La=6, Kb=3, Lb=3, Mb=3), dict(Ka=11, La=8, Kb=4, Lb=4, Mb=4)]

if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "APA_200MHz"
    path = os.path.join(RES, f"e04_complexity_{ds}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"points": []}
    done = {p["model"] for p in res["points"]}
    ctx = Ctx(ds)
    d = ctx.d
    for cfg in GMP_CFGS:
        g, _ = gmp_ila(d["x_train"], d["y_train"], ctx.train_pa_np, d["x_val"], ctx.limit, iters=3, **cfg)
        if g.name in done:
            continue
        res["points"].append({"family": "GMP", "model": g.name, "params": g.n_params,
                              "flops_per_sample": g.flops_per_sample, **score(ctx, g)})
        print(res["points"][-1], flush=True)
        json.dump(res, open(path, "w"), indent=2)
    for fam, hs in (("GRU", GRU_H), ("DGRU", DGRU_H)):
        for h in hs:
            name = f"{fam}-{h}"
            if name in done:
                continue
            torch.manual_seed(0)
            m = GRUNet(h, dense=(fam == "DGRU"))
            saved = os.path.join(MOD, f"dpd_{name}_{ds}.pt")
            if os.path.exists(saved):          # reuse the E02 model of the same size
                m.load_state_dict(torch.load(saved))
            else:
                train_dpd(m, ctx.train_pa_torch, d["x_train"], d["x_val"], ctx.train_pa_np, ctx.limit,
                          epochs=250, patience=8)
                torch.save(m.state_dict(), saved)
            res["points"].append({"family": fam, "model": name, "params": n_params(m),
                                  "flops_per_sample": flops_per_sample(m), **score(ctx, m)})
            print(res["points"][-1], flush=True)
            json.dump(res, open(path, "w"), indent=2)
