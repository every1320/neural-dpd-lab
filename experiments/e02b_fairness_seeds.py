"""E02b: two robustness checks on the E02 comparison.

1. Fairness of the learning method. GMP in E02 is fitted by indirect learning (ILA), the neural DPDs
   end-to-end through the twin. Here the same GMP is also trained end-to-end through the twin
   (GMP-E2E, initialised from the ILA solution), so model class and learning method are separated.
2. Seed spread. GRU-16 is retrained with 3 seeds; mean and spread are reported.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd.context import MOD, RES, Ctx
from ndpd.models import GMP, GMPTorch, GRUNet
from ndpd.train import train_dpd
from e02_dpd_baselines import GMP_CFG, score

SEEDS = [0, 1, 2]

if __name__ == "__main__":
    names = sys.argv[1:] or ["APA_200MHz", "PHY-GaN-Trap"]
    path = os.path.join(RES, "e02b_fairness_seeds.json")
    for ds in names:
        ctx = Ctx(ds)
        d = ctx.d
        r = {"eval_pa": ctx.eval_kind}
        g = GMP(**GMP_CFG)
        g.coef = np.load(os.path.join(MOD, f"dpd_GMP_{ds}.npy"))
        r["GMP-ILA"] = score(ctx, g)
        gt = GMPTorch(g)
        info = train_dpd(gt, ctx.train_pa_torch, d["x_train"], d["x_val"], ctx.train_pa_np, ctx.limit,
                         epochs=300, lr=1e-3, patience=10)
        np.save(os.path.join(MOD, f"dpd_GMP-E2E_{ds}.npy"), gt.to_gmp().coef)
        r["GMP-E2E"] = score(ctx, gt)
        print(ds, "GMP-ILA", round(r["GMP-ILA"]["aclr_dbc"], 2), "GMP-E2E", round(r["GMP-E2E"]["aclr_dbc"], 2), flush=True)
        runs = []
        for sd in SEEDS:
            p = os.path.join(MOD, f"dpd_GRU-16_{ds}.pt" if sd == 0 else f"dpd_GRU-16_s{sd}_{ds}.pt")
            torch.manual_seed(sd)
            m = GRUNet(16)
            if os.path.exists(p):
                m.load_state_dict(torch.load(p))
            else:
                train_dpd(m, ctx.train_pa_torch, d["x_train"], d["x_val"], ctx.train_pa_np, ctx.limit,
                          epochs=300, patience=10)
                torch.save(m.state_dict(), p)
            runs.append(score(ctx, m))
            print(ds, "GRU-16 seed", sd, round(runs[-1]["aclr_dbc"], 2), round(runs[-1].get("evm_256qam_pct", 0), 3), flush=True)
        r["GRU-16_seeds"] = runs
        for k in ("aclr_dbc", "evm_256qam_pct", "nmse_db"):
            v = np.array([x[k] for x in runs])
            r[f"GRU-16_{k}_mean"], r[f"GRU-16_{k}_std"] = float(v.mean()), float(v.std(ddof=1))
        res = json.load(open(path)) if os.path.exists(path) else {}
        res[ds] = r
        json.dump(res, open(path, "w"), indent=2)
