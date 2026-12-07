"""E03: Drive-level sweep (Pout vs EVM / ACLR), with and without DPD.

DPDs were trained once at nominal drive (E02) and are re-used unchanged at
every drive level, as a fixed DPD would be in the field.

* APA_200MHz (measured): drive -12 .. 0 dB only. The twin was trained on data
  whose peak input amplitude is the nominal peak, so higher drive would be
  extrapolation. DAC full scale = nominal peak.
* PHY-GaN-Trap (physics model, exact everywhere): drive -12 .. +4 dB, DAC headroom 2.0.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd import ofdm
from ndpd.context import MOD, RES, Ctx
from ndpd.metrics import aclr_db
from ndpd.models import GMP, GRUNet

EVM_SPEC, ACLR_SPEC = 3.5, -45.0   # 3GPP BS: 256QAM EVM 3.5 %, ACLR 45 dB
PROBE_X, PROBE_REF = ofdm.make_probe()


def load_dpds(ds):
    out = {"No DPD": None}
    g = GMP(Ka=7, La=4, Kb=3, Lb=2, Mb=2)
    g.coef = np.load(os.path.join(MOD, f"dpd_GMP_{ds}.npy"))
    out["GMP"] = g
    for name, cfg in {"GRU-16": dict(hidden=16), "DGRU-16": dict(hidden=16, dense=True)}.items():
        m = GRUNet(**cfg)
        m.load_state_dict(torch.load(os.path.join(MOD, f"dpd_{name}_{ds}.pt")))
        out[name] = m
    return out


def crossing(p, v, spec):
    """Highest Pout at which v <= spec (linear interpolation, v rising with p)."""
    p, v = np.asarray(p), np.asarray(v)
    ok = v <= spec
    if not ok.any():
        return None
    i = np.max(np.where(ok)[0])
    if i == len(p) - 1:
        return float(p[i])
    return float(p[i] + (spec - v[i]) * (p[i + 1] - p[i]) / (v[i + 1] - v[i]))


def sweep(ds, drives, limit):
    ctx = Ctx(ds)
    dpds = load_dpds(ds)
    p_ref = None
    out = {"drives_db": list(map(float, drives)), "methods": {}}
    for name, dpd in dpds.items():
        rows = {"pout_db": [], "evm_pct": [], "aclr_dbc": []}
        for dr in drives:
            _, _, y = ctx.apply(dpd, PROBE_X, drive_db=dr, limit=limit)
            pw = 10 * np.log10(np.mean(np.abs(y) ** 2))
            if p_ref is None:
                _, _, y0 = ctx.apply(None, PROBE_X, drive_db=0.0, limit=limit)
                p_ref = 10 * np.log10(np.mean(np.abs(y0) ** 2))
            rows["pout_db"].append(float(pw - p_ref))
            rows["evm_pct"].append(ofdm.evm(y, PROBE_REF)[0])
            rows["aclr_dbc"].append(float(aclr_db(y, ctx.fs, ctx.spec["bw_main_ch"], ctx.spec["bw_sub_ch"])))
        rows["max_pout_evm_spec_db"] = crossing(rows["pout_db"], rows["evm_pct"], EVM_SPEC)
        rows["max_pout_aclr_spec_db"] = crossing(rows["pout_db"], rows["aclr_dbc"], ACLR_SPEC)
        out["methods"][name] = rows
        print(ds, name, "EVM-limited Pout", rows["max_pout_evm_spec_db"], "ACLR-limited", rows["max_pout_aclr_spec_db"], flush=True)
    out["note"] = "Pout in dB relative to No-DPD output power at nominal drive"
    return out


if __name__ == "__main__":
    res = {"evm_spec_pct": EVM_SPEC, "aclr_spec_dbc": ACLR_SPEC}
    res["APA_200MHz"] = sweep("APA_200MHz", np.arange(-12, 0.01, 1.0), limit=1.0)
    res["PHY-GaN-Trap"] = sweep("PHY-GaN-Trap", np.arange(-12, 4.01, 1.0), limit=2.0)
    json.dump(res, open(os.path.join(RES, "e03_power_sweep.json"), "w"), indent=2)
