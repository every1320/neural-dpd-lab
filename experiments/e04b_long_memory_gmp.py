"""E04b: Give the classical DPD the memory it needs.

E04 grows GMP mainly in order and in short lags (up to about 8 samples), but the trapping state of PHY-GaN-Trap releases
over about 33 samples. Here a small GMP gets extra lagging-envelope terms x(n)|x(n-m)|^k with m up to 96 samples, still
linear in the coefficients and still fitted by the same indirect learning. The best models then run the E03 drive sweep.

Usage:  python3 experiments/e04b_long_memory_gmp.py      (about 5 min)
Output: results/e04b_long_memory_gmp.json
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import e03_power_sweep as E3
from e02_dpd_baselines import score
from ndpd.context import RES, Ctx
from ndpd.metrics import aclr_db, nmse_db
from ndpd.models import GMP, dac_limit
from ndpd import ofdm

BASE = dict(Ka=5, La=3, Kb=2, Lb=1, Mb=1)
SPARSE = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
CFGS = {"lags to 8": (range(2, 9), (2,)), "lags to 32": (range(2, 33), (2,)), "lags to 64": (range(2, 65), (2,)),
        "lags to 64, orders 1-2": (range(2, 65), (1, 2)), "lags to 96, orders 1, 2, 4": (range(2, 97), (1, 2, 4)),
        "12 sparse lags to 96, orders 1-2": (SPARSE, (1, 2))}


class LongGMP(GMP):
    """GMP plus x(n)|x(n-m)|^k for every m in lags and k in orders."""

    def __init__(self, lags, orders, **k):
        super().__init__(**k)
        self.lags, self.orders = list(lags), tuple(orders)

    def basis(self, x):
        env = [np.abs(self._delay(x, m)) for m in self.lags]
        return np.concatenate([super().basis(x), np.stack([x * a ** k for a in env for k in self.orders], 1)], 1)


def ila(ctx, make, iters=3):
    """Same indirect learning as ndpd.train.gmp_ila: keep the iteration with the best validation NMSE."""
    d = ctx.d
    g = make().fit(d["y_train"], d["x_train"])
    val = lambda g: nmse_db(ctx.train_pa_np(dac_limit(g(d["x_val"]), ctx.limit)), d["x_val"])  # noqa: E731
    best, best_g = val(g), g
    for _ in range(iters - 1):
        u = dac_limit(g(d["x_train"]), ctx.limit)
        g = make().fit(ctx.train_pa_np(u), u)
        v = val(g)
        if v < best:
            best, best_g = v, g
    return best_g


def drive_sweep(ctx, dpd, drives, limit):
    _, _, y0 = ctx.apply(None, E3.PROBE_X, drive_db=0.0, limit=limit)
    p_ref = 10 * np.log10(np.mean(np.abs(y0) ** 2))
    r = {"pout_db": [], "evm_pct": [], "aclr_dbc": []}
    for dr in drives:
        _, _, y = ctx.apply(dpd, E3.PROBE_X, drive_db=dr, limit=limit)
        r["pout_db"].append(float(10 * np.log10(np.mean(np.abs(y) ** 2)) - p_ref))
        r["evm_pct"].append(ofdm.evm(y, E3.PROBE_REF)[0])
        r["aclr_dbc"].append(float(aclr_db(y, ctx.fs, ctx.spec["bw_main_ch"], ctx.spec["bw_sub_ch"])))
    r["max_pout_evm_spec_db"] = E3.crossing(r["pout_db"], r["evm_pct"], E3.EVM_SPEC)
    return r


if __name__ == "__main__":
    res = {"base": BASE, "note": "params = real numbers (2 per complex coefficient), FLOPs = 7 per real parameter, as in E04"}
    for ds in ("PHY-GaN-Trap", "APA_200MHz"):
        ctx, pts = Ctx(ds), []
        for name, (lags, orders) in CFGS.items():
            g = ila(ctx, lambda: LongGMP(lags, orders, **BASE))
            n = 2 * len(g.coef)
            p = {"family": "GMP-long", "model": f"GMP, {name}", "params": n, "flops_per_sample": 7 * n, **score(ctx, g)}
            if ds == "PHY-GaN-Trap":
                p["sweep"] = drive_sweep(ctx, g, np.arange(-12, 4.01, 1.0), 2.0)
            pts.append(p)
            print(ds, p["model"], n, 7 * n, round(p["aclr_dbc"], 2), round(p["evm_256qam_pct"], 2),
                  p.get("sweep", {}).get("max_pout_evm_spec_db"), flush=True)
        res[ds] = pts
    json.dump(res, open(os.path.join(RES, "e04b_long_memory_gmp.json"), "w"), indent=2)
