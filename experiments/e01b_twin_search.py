"""E01b: search for a more accurate APA_200MHz twin (closer to the -47.9 dBc measurement noise floor).

Candidates differ in size, context length (frame), warm-up and an out-of-band-weighted loss.
Selection uses the *validation* split; the adjacent-channel and in-band residual levels are
reported relative to the strongest carrier, as in E06.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd.context import MOD, RES
from ndpd.data import load_dataset
from ndpd.metrics import nmse_db
from ndpd.models import GRUNet, n_params, run_seq
from ndpd.train import train_twin
from e06_noise_floor import levels

CANDIDATES = {
    "DGRU48_T240": dict(hidden=48, dense=True, frame=240, warmup=30, oob=0.0),
    "DGRU48_T240_oob": dict(hidden=48, dense=True, frame=240, warmup=30, oob=9.0),
    "DGRU32_T240_oob": dict(hidden=32, dense=True, frame=240, warmup=30, oob=9.0),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CANDIDATES)
    seed = int(os.environ.get("NDPD_SEED", "0"))
    d = load_dataset("APA_200MHz")
    path = os.path.join(RES, "e01b_twin_search.json")
    for name in names:
        c = CANDIDATES[name]
        torch.manual_seed(seed)
        m = GRUNet(c["hidden"], dense=c["dense"])
        info = train_twin(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"], epochs=300, patience=10,
                          frame=c["frame"], warmup=c["warmup"], oob_weight=c["oob"], fs=d["fs"],
                          bw=d["spec"]["bw_main_ch"])
        tag = f"{name}_s{seed}"
        torch.save(m.state_dict(), os.path.join(MOD, f"twinsearch_{tag}.pt"))
        pv = run_seq(m, d["x_val"])
        r = {"cfg": c, "seed": seed, "params": n_params(m), "train_s": info["train_s"],
             "val_nmse_db": float(nmse_db(pv, d["y_val"])), "val_levels": levels(d["y_val"] - pv, d["y_val"], d["fs"])}
        res = json.load(open(path)) if os.path.exists(path) else {}
        res[tag] = r
        json.dump(res, open(path, "w"), indent=2)
        print(tag, r["val_nmse_db"], r["val_levels"], int(r["train_s"]), flush=True)
