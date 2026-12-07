"""Precompute every dashboard scenario (PA x DPD x drive) so the app needs no torch."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd import ofdm
from ndpd.context import ROOT, Ctx
from ndpd.metrics import aclr_db, psd
from e03_power_sweep import load_dpds

OUT = os.path.join(ROOT, "dashboard", "cache")
os.makedirs(OUT, exist_ok=True)
PAS = {"APA_200MHz": (np.arange(-12, 0.01, 1.0), 1.0),
       "PHY-GaN": (np.arange(-12, 4.01, 1.0), 2.0),
       
       
       "PHY-GaN-Trap": (np.arange(-12, 4.01, 1.0), 2.0)}
X, REF = ofdm.make_probe()
rng = np.random.default_rng(0)
IDX_T = np.sort(rng.choice(len(X), 2500, replace=False))

if __name__ == "__main__":
    index = {}
    for ds, (drives, limit) in PAS.items():
        try:
            ctx = Ctx(ds)
            dpds = load_dpds(ds)
        except FileNotFoundError as e:
            print("skip", ds, e)
            continue
        _, _, y0 = ctx.apply(None, X, 0.0, limit=limit)
        p_ref = 10 * np.log10(np.mean(np.abs(y0) ** 2))
        arr, meta = {}, []
        for name, dpd in dpds.items():
            for dr in drives:
                xs, u, y = ctx.apply(dpd, X, dr, limit=limit)
                ev, sym = ofdm.evm(y, REF)
                f, p = psd(y, ctx.fs, 1024)
                key = f"{name}|{dr:+.0f}"
                g = y[IDX_T] / xs[IDX_T]
                arr[key + "|psd"] = (10 * np.log10(p / p.max() + 1e-12)).astype(np.float16)
                s = sym.ravel()[::12][:2500]
                arr[key + "|const"] = np.stack([s.real, s.imag]).astype(np.float16)
                arr[key + "|am"] = np.stack([np.abs(xs[IDX_T]), 20 * np.log10(np.abs(g) + 1e-12),
                                             np.degrees(np.angle(g))]).astype(np.float16)
                meta.append({"dpd": name, "drive_db": float(dr), "evm_pct": ev,
                             "aclr_dbc": float(aclr_db(y, ctx.fs, ctx.spec["bw_main_ch"], ctx.spec["bw_sub_ch"])),
                             "pout_db": float(10 * np.log10(np.mean(np.abs(y) ** 2)) - p_ref),
                             "dac_clip_pct": float(100 * np.mean(np.abs(u) >= limit - 1e-9)) if dpd is not None else 0.0})
        arr["freq_mhz"] = (f / 1e6).astype(np.float32)
        np.savez_compressed(os.path.join(OUT, f"{ds}.npz"), **arr)
        index[ds] = {"eval_pa": ctx.eval_kind, "dac_limit": limit, "drives": list(map(float, drives)), "points": meta}
        print("cached", ds, len(meta), flush=True)
    json.dump(index, open(os.path.join(OUT, "index.json"), "w"), indent=1)
