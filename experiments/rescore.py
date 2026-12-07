"""Re-score saved E02 DPD models with the current metric definitions (no retraining)."""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd.context import MOD, RES, Ctx
from ndpd.models import GMP, GRUNet
from e02_dpd_baselines import GMP_CFG, NN_CFG, score

if __name__ == "__main__":
    path = os.path.join(RES, "e02_baselines.json")
    names = sys.argv[1:] or list(json.load(open(path)))
    for ds in names:
        ctx = Ctx(ds)
        upd = {"No DPD": (None, None)}
        g = GMP(**GMP_CFG); g.coef = np.load(os.path.join(MOD, f"dpd_GMP_{ds}.npy")); upd["GMP"] = (g, None)
        for name, cfg in NN_CFG.items():
            p = os.path.join(MOD, f"dpd_{name}_{ds}.pt")
            if os.path.exists(p):
                m = GRUNet(**cfg); m.load_state_dict(torch.load(p)); upd[name] = (m, None)
        res = json.load(open(path))
        for name, (dpd, _) in upd.items():
            if name in res[ds]["methods"]:
                res[ds]["methods"][name]["score"] = score(ctx, dpd)
                if dpd is not None:
                    res[ds]["methods"][name]["score_on_train_twin"] = score(ctx, dpd, ctx.train_pa_np, False)
                print(ds, name, {k: round(v, 2) for k, v in res[ds]["methods"][name]["score"].items()}, flush=True)
        json.dump(res, open(path, "w"), indent=2)
