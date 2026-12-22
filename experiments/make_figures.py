"""Build README figures (PNG) and the dashboard cache from saved models/results."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ndpd import ofdm
from ndpd.context import FIG, RES, Ctx
from ndpd.metrics import psd
from ndpd.power import ACLR_SPEC_DBC, EVM_SPEC_DB, NOMINAL_POUT_DBM, evm_db, is_assumed_scale, pout_dbm
from e03_power_sweep import load_dpds

# Shared axis ranges so every figure of the same kind is directly comparable
POUT_LIM = (28, 44)          # dBm, all power-sweep plots
EVM_DB_LIM = (-50, -10)      # dB, all EVM plots
ACLR_LIM = (-60, -15)        # dBc, all ACLR plots
TWIN_FLOOR_DBC = -45.0       # measured-PA twin modelling error in the adjacent channel (see README)
TWIN_FLOOR_EVM_DB = -42.5    # measured-PA twin in-band modelling error, as EVM (see README)

# Fixed identity colours (validated categorical slots; baseline = neutral gray)
COL = {"No DPD": "#9a9a9a", "GMP": "#f47230", "GRU-16": "#257de0", "DGRU-16": "#00b894",
       "NN_scratch": "#257de0", "NN_transfer": "#6a4ce2", "zero_shot": "#9a9a9a", "NN": "#257de0"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888888", "lines.linewidth": 2, "legend.frameon": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})
PROBE_X, PROBE_REF = ofdm.make_probe()


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fig_spectrum_constellation(ds="APA_200MHz"):
    ctx = Ctx(ds)
    dpds = load_dpds(ds)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for name in ["No DPD", "GMP", "DGRU-16"]:
        _, _, y = ctx.apply(dpds[name], ctx.d["x_test"])
        f, p = psd(y, ctx.fs, 2048)
        ax.plot(f / 1e6, 10 * np.log10(p / p.max()), color=COL[name], label=name, lw=1.4)
    f, p = psd(ctx.d["x_test"], ctx.fs, 2048)
    ax.plot(f / 1e6, 10 * np.log10(p / p.max()), color="#191919", lw=1, ls=":", label="Ideal (input)")
    ax.set(xlabel="Frequency offset from carrier (MHz)", ylabel="PSD (dB, normalised to peak)", ylim=(-80, 3), xlim=(-500, 500),
           title=f"Output spectrum, {ds} (scored on {ctx.eval_kind})")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(os.path.join(FIG, f"spectrum_{ds}.png"))
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(11, 4))
    for ax, name in zip(axs, ["No DPD", "GMP", "DGRU-16"]):
        _, _, y = ctx.apply(dpds[name], PROBE_X)
        ev, s = ofdm.evm(y, PROBE_REF)
        s = s.ravel()[::7]
        ax.scatter(s.real, s.imag, s=1, color=COL[name], alpha=0.5, linewidths=0)
        ax.set(title=f"{name}: EVM {evm_db(ev):.1f} dB ({ev:.2f} %)", xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal",
               xlabel="In-phase I (normalised)", ylabel="Quadrature Q (normalised)")
        ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    fig.suptitle(f"256QAM constellation through {ds} PA (nominal drive, {NOMINAL_POUT_DBM:.1f} dBm avg"
                 + (", assumed scale)" if is_assumed_scale(ds) else ")"))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"constellation_{ds}.png"))
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    x = ctx.d["x_test"]
    for name in ["No DPD", "DGRU-16"]:
        _, _, y = ctx.apply(dpds[name], x)
        k = slice(None, None, 4)
        g = y[k] / x[k]
        axs[0].scatter(np.abs(x[k]), 20 * np.log10(np.abs(g)), s=1, color=COL[name], alpha=0.35, label=name)
        axs[1].scatter(np.abs(x[k]), np.degrees(np.angle(g)), s=1, color=COL[name], alpha=0.35, label=name)
    axs[0].set(xlabel="|x| (input amplitude)", ylabel="Gain (dB)", title="AM/AM", ylim=(-4, 3))
    axs[1].set(xlabel="|x| (input amplitude)", ylabel="Phase (deg)", title="AM/PM", ylim=(-30, 30))
    for a in axs:
        a.legend(markerscale=8, fontsize=8)
    fig.savefig(os.path.join(FIG, f"amam_ampm_{ds}.png"))
    plt.close(fig)


def fig_sweep():
    r = load("e03_power_sweep.json")
    if not r:
        return
    pas = ["APA_200MHz", "PHY-GaN-Trap"]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey="row")
    for col, ds in enumerate(pas):
        for name, m in r[ds]["methods"].items():
            x = pout_dbm(m["pout_db"], ds)
            axs[0, col].plot(x, evm_db(m["evm_pct"]), color=COL[name], marker="o", ms=3, label=name)
            axs[1, col].plot(x, m["aclr_dbc"], color=COL[name], marker="o", ms=3, label=name)
        axs[0, col].axhline(EVM_SPEC_DB, color="#191919", ls="--", lw=1, label=f"256QAM limit 3.5 % ({EVM_SPEC_DB:.1f} dB)")
        axs[1, col].axhline(ACLR_SPEC_DBC, color="#191919", ls="--", lw=1, label="ACLR limit (-45 dBc)")
        title = ds + (" (measured GaN Doherty, twin-graded)" if not is_assumed_scale(ds) else " (physics model, assumed dBm scale)")
        axs[0, col].set(title=title, ylabel="EVM (dB)", xlabel="Average output power (dBm)", ylim=EVM_DB_LIM, xlim=POUT_LIM)
        axs[1, col].set(ylabel="ACLR (dBc)", xlabel="Average output power (dBm)", ylim=ACLR_LIM, xlim=POUT_LIM)
        for row in range(2):
            axs[row, col].tick_params(labelbottom=True, labelleft=True)
            axs[row, col].axvline(NOMINAL_POUT_DBM, color="#bbbbbb", lw=0.8, ls=":")
        axs[0, col].legend(fontsize=8, loc="upper left")
        axs[1, col].legend(fontsize=8, loc="upper left")
        if not is_assumed_scale(ds):   # measured PA: shade what the twin cannot resolve
            axs[1, col].axhspan(ACLR_LIM[0], TWIN_FLOOR_DBC, color="#000000", alpha=0.05, lw=0)
            axs[1, col].text(POUT_LIM[0] + 0.3, ACLR_LIM[0] + 1.5, "below twin resolution (about -45 dBc)", fontsize=8, color="#555")
            axs[0, col].axhspan(EVM_DB_LIM[0], TWIN_FLOOR_EVM_DB, color="#000000", alpha=0.05, lw=0)
            axs[0, col].text(POUT_LIM[0] + 0.3, EVM_DB_LIM[0] + 1.2, "below twin resolution (about -42.5 dB)", fontsize=8, color="#555")
    fig.text(0.5, -0.01, f"Dotted vertical line: nominal drive ({NOMINAL_POUT_DBM} dBm average, the measured operating point of APA_200MHz). "
             "APA_200MHz is swept only up to nominal (twin validity).", ha="center", fontsize=8, color="#555")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "power_sweep.png"))
    plt.close(fig)


def fig_complexity(ds="APA_200MHz"):
    r = load(f"e04_complexity_{ds}.json")
    if not r:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for fam, c, mk in (("GMP", COL["GMP"], "s"), ("GRU", COL["GRU-16"], "o"), ("DGRU", COL["DGRU-16"], "^")):
        pts = sorted([p for p in r["points"] if p["family"] == fam], key=lambda p: p["flops_per_sample"])
        if not pts:
            continue
        ax.plot([p["flops_per_sample"] for p in pts], [p["aclr_dbc"] for p in pts], color=c, marker=mk, ms=6, label=fam)
        for p in pts:
            ax.annotate(p["model"] if fam != "GMP" else "K{}L{}".format(*[p["model"].split(k)[1].split(",")[0] for k in ("Ka", "La")]),
                        (p["flops_per_sample"], p["aclr_dbc"]), fontsize=7, xytext=(3, 3), textcoords="offset points", color="#444")
    long = load("e04b_long_memory_gmp.json")
    if long:
        pts = sorted(long[ds], key=lambda p: p["flops_per_sample"])
        ax.plot([p["flops_per_sample"] for p in pts], [p["aclr_dbc"] for p in pts], color=COL["GMP"], marker="D", ms=5, ls=":", mfc="white",
                label="GMP with long lags (E04b)")
    ax.set(xscale="log", xlabel="Compute per output sample (FLOPs, log scale)", ylabel="ACLR (dBc, lower is better)",
           title=f"Complexity vs linearisation, {ds}", xlim=(30, 1e4), ylim=(-52, -26))
    if not ds.startswith("PHY-"):
        ax.axhspan(-52, TWIN_FLOOR_DBC, color="#000000", alpha=0.05, lw=0)
        ax.text(35, -51.3, "below twin resolution (about -45 dBc)", fontsize=8, color="#555")
    ax.legend()
    fig.savefig(os.path.join(FIG, f"complexity_{ds}.png"))
    plt.close(fig)


def fig_adaptation():
    r = load("e05_adaptation.json")
    if not r:
        return
    targets = list(r.keys())
    fig, axs = plt.subplots(1, len(targets), figsize=(4.4 * len(targets), 4.4), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, t in zip(axs, targets):
        runs = r[t]["runs"]
        ns = sorted(int(n) for n in runs)
        for key, lab in (("GMP", "GMP"), ("NN_scratch", "Neural, scratch"), ("NN_transfer", "Neural, transfer")):
            xs = [n for n in ns if key in runs[str(n)]]
            ax.plot(xs, [runs[str(n)][key]["aclr_dbc"] for n in xs], color=COL[key], marker="o", label=lab)
        ax.axhline(r[t]["zero_shot"]["aclr_dbc"], color=COL["zero_shot"], ls="--", lw=1.2, label="Zero-shot (source DPD)")
        ax.axhline(r[t]["no_dpd"]["aclr_dbc"], color="#191919", ls=":", lw=1, label="No DPD")
        ax.set(xscale="log", title=t, xlabel="Measured target-PA samples", ylabel="ACLR (dBc)",
               ylim=(-50, -20), xlim=(700, 9e4))
        ax.tick_params(labelleft=True)
    axs[-1].legend(fontsize=7, loc="lower right")
    fig.suptitle("Adapting the APA_200MHz DPD to other PAs (rightmost point of each curve = full training set)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "adaptation.png"))
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_spectrum_constellation, lambda: fig_spectrum_constellation("PHY-GaN-Trap"), fig_sweep, lambda: fig_complexity("APA_200MHz"), lambda: fig_complexity("PHY-GaN-Trap"), fig_adaptation):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # keep going so partial results still render
            print("skip", f.__name__, repr(e))
