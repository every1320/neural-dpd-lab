"""E05: Adapting a trained neural DPD to a different PA with few measurements.

Source: APA_200MHz twin + GRU-16 DPD (from E01/E02).
Targets:
  APA_200MHz_b : same PA type, second measurement (drift / unit-to-unit)
  DPA_200MHz   : different device (digital PA), different signal and sample rate
  PHY-GaN-Trap : physics model, strong AM/PM + GaN charge-trapping long-term memory
Per target and budget N: zero-shot source DPD, GMP(N), NN from scratch(N),
NN transfer (fine-tune source twin + DPD with N).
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

TARGETS = ["APA_200MHz_b", "PHY-GaN-Trap", "DPA_200MHz"]
NS = [1000, 5000]

if __name__ == "__main__":
    targets = sys.argv[1:] or TARGETS
    path = os.path.join(RES, "e05_adaptation.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    src_twin = load_twin("APA_200MHz", "train")
    src_dpd = GRUNet(16)
    src_dpd.load_state_dict(torch.load(os.path.join(MOD, "dpd_GRU-16_APA_200MHz.pt")))
    for t in targets:
        ctx = Ctx(t)
        r = res.get(t, {"eval_pa": ctx.eval_kind, "runs": {}})
        r["no_dpd"] = score(ctx, None)
        r["zero_shot"] = score(ctx, src_dpd)
        print(t, "no dpd", r["no_dpd"]["aclr_dbc"], "zero-shot", r["zero_shot"]["aclr_dbc"], flush=True)
        full_n = len(ctx.d["x_train"])
        for n in NS + [full_n]:
            key = str(n)
            if key in r["runs"]:
                continue
            row = {}
            if n == full_n and os.path.exists(os.path.join(MOD, f"dpd_GRU-16_{t}.pt")):
                # full-data reference already trained in E02 (twin from E01 + GRU-16 DPD + GMP)
                b = json.load(open(os.path.join(RES, "e02_baselines.json")))[t]["methods"]
                row["NN_scratch"], row["GMP"] = b["GRU-16"]["score"], b["GMP"]["score"]
                r["runs"][key] = row
                res[t] = r
                json.dump(res, open(path, "w"), indent=2)
                continue
            sc = pipeline.run(ctx.d, n, seed=0, limit=ctx.limit)
            pipeline.save(sc, os.path.join(MOD, "e05"), f"{t}_N{n}_scratch")
            row["NN_scratch"], row["GMP"] = score(ctx, sc["dpd"]), score(ctx, sc["gmp"])
            if n < len(ctx.d["x_train"]):
                tr = pipeline.run(ctx.d, n, seed=0, init_twin=src_twin, init_dpd=src_dpd, limit=ctx.limit)
                pipeline.save(tr, os.path.join(MOD, "e05"), f"{t}_N{n}_transfer")
                row["NN_transfer"] = score(ctx, tr["dpd"])
                row["transfer_train_s"] = tr["train_s"]
            row["scratch_train_s"] = sc["train_s"]
            r["runs"][key] = row
            print(t, n, {k: round(v["aclr_dbc"], 1) for k, v in row.items() if isinstance(v, dict)}, flush=True)
            res[t] = r
            json.dump(res, open(path, "w"), indent=2)
        res[t] = r
        json.dump(res, open(path, "w"), indent=2)
