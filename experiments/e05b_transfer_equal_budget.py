"""E05b: re-run the transfer arm of E05 with the *same training budget* as from-scratch.

In E05 the transfer arm used a short fine-tune (fewer epochs, lower LR) - a cheaper but
unequal comparison. Here only the initialisation differs from the scratch arm.
The short-fine-tune numbers are kept in the JSON as 'NN_transfer_short'.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd import pipeline
from ndpd.context import MOD, RES, Ctx, load_twin
from ndpd.models import GRUNet
from e02_dpd_baselines import score

if __name__ == "__main__":
    path = os.path.join(RES, "e05_adaptation.json")
    src_twin = load_twin("APA_200MHz", "train")
    src_dpd = GRUNet(16)
    src_dpd.load_state_dict(torch.load(os.path.join(MOD, "dpd_GRU-16_APA_200MHz.pt")))
    targets = sys.argv[1:] or list(json.load(open(path)))
    for t in targets:
        ctx = Ctx(t)
        for key in list(json.load(open(path))[t]["runs"]):
            res = json.load(open(path))
            row = res[t]["runs"][key]
            if "NN_transfer" not in row or row.get("transfer_protocol") == "equal_budget":
                continue
            tr = pipeline.run(ctx.d, int(key), seed=0, init_twin=src_twin, init_dpd=src_dpd,
                              limit=ctx.limit, equal_budget=True)
            pipeline.save(tr, os.path.join(MOD, "e05"), f"{t}_N{key}_transfer_eq")
            res = json.load(open(path))
            row = res[t]["runs"][key]
            row["NN_transfer_short"] = row["NN_transfer"]
            row["NN_transfer"] = score(ctx, tr["dpd"])
            row["transfer_protocol"] = "equal_budget"
            json.dump(res, open(path, "w"), indent=2)
            print(t, key, "transfer(equal budget) ACLR %.1f (short ft %.1f, scratch %.1f, GMP %.1f)" % (
                row["NN_transfer"]["aclr_dbc"], row["NN_transfer_short"]["aclr_dbc"],
                row["NN_scratch"]["aclr_dbc"], row["GMP"]["aclr_dbc"]), flush=True)
