"""E01: Train PA digital twins on measured data.

Two independent twins per PA:
  * train-twin (DGRU-24, seed 0): the differentiable PA that DPDs are trained through
  * eval-twin  (GRU-40,  seed 1): a different architecture used only for scoring,
    so a DPD cannot 'overfit' the model it is graded on.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd.data import load_dataset
from ndpd.metrics import nmse_db
from ndpd.models import GMP, GRUNet, n_params, run_seq
from ndpd.train import train_twin

from ndpd.context import MOD, RES as OUT, build_twin as build


if __name__ == "__main__":
    names = sys.argv[1:] or ["APA_200MHz", "APA_200MHz_b", "DPA_200MHz"]
    path = os.path.join(OUT, "e01_twins.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for ds in names:
        d = load_dataset(ds)
        r = {"gain_db": float(20 * np.log10(abs(d["gain"]))),
             "linear_model_nmse_db": float(nmse_db(d["x_test"], d["y_test"]))}
        g = GMP(Ka=7, La=4).fit(d["x_train"], d["y_train"])
        r["gmp_forward_nmse_db"] = float(nmse_db(g(d["x_test"]), d["y_test"]))
        preds = {}
        kinds = ("train",) if ds.startswith("PHY-") else ("train", "eval")  # PHY: exact model grades
        for kind in kinds:
            m = build(kind)
            info = train_twin(m, d["x_train"], d["y_train"], d["x_val"], d["y_val"],
                              epochs=400, verbose=False, patience=10)
            torch.save(m.state_dict(), os.path.join(MOD, f"twin_{kind}_{ds}.pt"))
            preds[kind] = run_seq(m, d["x_test"])
            r[f"{kind}_twin"] = {"arch": m.name, "params": n_params(m),
                                 "test_nmse_db": float(nmse_db(preds[kind], d["y_test"])),
                                 "train_s": info["train_s"]}
            print(ds, kind, r[f"{kind}_twin"], flush=True)
        if "eval" in preds:
            r["twin_agreement_nmse_db"] = float(nmse_db(preds["train"], preds["eval"]))
        else:
            r["train_twin_vs_true_pa_nmse_db"] = float(nmse_db(preds["train"], d["true_pa"](d["x_test"])))
        res = json.load(open(path)) if os.path.exists(path) else {}   # merge: other runs may have written
        res[ds] = r
        json.dump(res, open(path, "w"), indent=2)
        print(ds, json.dumps(r, indent=1), flush=True)
