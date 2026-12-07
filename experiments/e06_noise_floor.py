"""E06: Where is the measurement noise floor of APA_200MHz, and how close is the twin to it?

The twin cannot predict random measurement noise, so the part of its residual that equals the
measured output's own far-out-of-band level is noise. Comparing the residual spectrum with that
level shows how much room is left for a better twin.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd.context import FIG, RES, Ctx
from ndpd.metrics import psd


def band(f, p, lo, hi):
    return p[(f >= lo) & (f < hi)].sum()


def levels(e, ref, fs):
    f, pe = psd(e, fs, 4096)
    f, pr = psd(ref, fs, 4096)
    car = max(band(f, pr, -100e6 + 40e6 * k, -60e6 + 40e6 * k) for k in range(5))
    adj = max(band(f, pe, -140e6, -100e6), band(f, pe, 100e6, 140e6))
    far = max(band(f, pe, -480e6, -440e6), band(f, pe, 440e6, 480e6))
    inb = band(f, pe, -100e6, 100e6) / 5
    return {k: float(10 * np.log10(v / car)) for k, v in (("adjacent_dbc", adj), ("inband_per_carrier_dbc", inb),
                                                         ("far_440_480MHz_dbc", far))}


if __name__ == "__main__" and "--learnability" not in sys.argv:
    ctx = Ctx("APA_200MHz")
    x, y, fs = ctx.d["x_test"], ctx.d["y_test"], ctx.fs
    yt, ye = ctx.train_pa_np(x), ctx.eval_pa_np(x)
    res = {"measured_output": levels(y, y, fs), "train_twin_residual": levels(y - yt, y, fs),
           "eval_twin_residual": levels(y - ye, y, fs), "twin_disagreement": levels(yt - ye, y, fs)}
    floor = res["measured_output"]["far_440_480MHz_dbc"]
    res["noise_floor_per_40MHz_dbc"] = floor
    res["note"] = ("Noise floor = measured output power 440-480 MHz from carrier (no learnable PA content left there), "
                   "per 40 MHz, relative to the strongest 40 MHz carrier; assumed white across the band.")
    json.dump(res, open(os.path.join(RES, "e06_noise_floor.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))

    # figure: residual spectra vs noise floor (power per 40 MHz, relative to carrier)
    f, pr = psd(y, fs, 4096)
    car = max(band(f, pr, -100e6 + 40e6 * k, -60e6 + 40e6 * k) for k in range(5))
    nb = int(round(40e6 / (f[1] - f[0])))
    k = np.ones(nb)
    sm = lambda p: 10 * np.log10(np.convolve(p, k, "same") / car)
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=130)
    for sig, lab, c, lw in ((y, "Measured PA output", "#9a9a9a", 1.6), (y - yt, "Twin residual (train-twin)", "#257de0", 1.6),
                            (yt - ye, "Train-twin vs eval-twin", "#00b894", 1.2)):
        ff, pp = psd(sig, fs, 4096)
        ax.plot(ff / 1e6, sm(pp), color=c, lw=lw, label=lab)
    ax.axhline(floor, color="#191919", ls="--", lw=1, label=f"Measurement noise floor ({floor:.1f} dBc / 40 MHz)")
    ax.axvspan(100, 140, color="#f47230", alpha=0.08, lw=0)
    ax.axvspan(-140, -100, color="#f47230", alpha=0.08, lw=0, label="Adjacent channels")
    ax.set(xlabel="Frequency offset from carrier (MHz)", ylabel="Power per 40 MHz (dBc)", xlim=(-500, 500), ylim=(-80, 5),
           title="APA_200MHz: twin error vs measurement noise floor")
    ax.grid(color="#e6e6e6", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8, loc="lower center", frameon=False)
    fig.savefig(os.path.join(FIG, "noise_floor.png"), bbox_inches="tight")


def learnability():
    """How much of the twin residual can *any* extra model still learn?

    1. Ensemble the two independent twins.
    2. Fit a large GMP to the remaining residual on the train split and test on validation
       (a hybrid neural + polynomial twin).
    3. Larger / longer-context / out-of-band-weighted twins (E01b search).
    What does not improve on held-out data is treated as unlearnable measurement noise.
    """
    from ndpd.metrics import nmse_db
    from ndpd.models import GMP
    ctx = Ctx("APA_200MHz")
    d, fs = ctx.d, ctx.fs
    tw = lambda x: (ctx.train_pa_np(x) + ctx.eval_pa_np(x)) / 2
    xv, yv = d["x_val"], d["y_val"]
    out = {"train_twin": levels(yv - ctx.train_pa_np(xv), yv, fs), "eval_twin": levels(yv - ctx.eval_pa_np(xv), yv, fs),
           "ensemble_of_2": levels(yv - tw(xv), yv, fs)}
    etr = d["y_train"] - tw(d["x_train"])
    g = GMP(Ka=5, La=8, Kb=2, Lb=4, Mb=3).fit(d["x_train"], etr)
    out["ensemble_plus_gmp_residual_model"] = levels(yv - tw(xv) - g(xv), yv, fs)
    p = os.path.join(RES, "e01b_twin_search.json")
    if os.path.exists(p):
        out["twin_search"] = {k: v["val_levels"] for k, v in json.load(open(p)).items()}
    out["measured_far_floor_val"] = levels(yv, yv, fs)["far_440_480MHz_dbc"]
    out["note"] = "Validation split. Levels in dBc per 40 MHz relative to the strongest carrier."
    r = json.load(open(os.path.join(RES, "e06_noise_floor.json")))
    r["learnability"] = out
    json.dump(r, open(os.path.join(RES, "e06_noise_floor.json"), "w"), indent=2)
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and "--learnability" in sys.argv:
    learnability()
