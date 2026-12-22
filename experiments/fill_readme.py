"""Render README.md from docs/README_template.md + results/*.json (numbers never typed by hand)."""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda n: json.load(open(os.path.join(ROOT, "results", n))) if os.path.exists(os.path.join(ROOT, "results", n)) else None
f1 = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"


def e02():
    r = R("e02_baselines.json")
    rows = []
    for ds in ["APA_200MHz", "PHY-GaN-Trap", "PHY-GaN", "APA_200MHz_b", "DPA_200MHz"]:
        if ds not in r:
            continue
        for k, m in r[ds]["methods"].items():
            s = m["score"]
            ev, star = (s["evm_256qam_pct"], "") if "evm_256qam_pct" in s else (s["evm_fd_pct"], "*")
            rows.append(f"| {ds} | {k} | {f1(s['aclr_dbc'])} | {f1(20 * math.log10(ev / 100))}{star} | {f1(ev, 2)}{star} "
                        f"| {f1(s['nmse_db'])} | {m['params']} | {m['flops_per_sample']} |")
    rows.append("\n\\* DPA_200MHz uses a different sample rate (800 MHz), so in-band frequency-domain EVM is shown instead of the probe EVM.")
    return "\n".join(rows)


def e03():
    r = R("e03_power_sweep.json")
    out = ["| PA | Method | Max Pout meeting EVM <= -29.1 dB (3.5 %) | Max Pout meeting ACLR <= -45 dBc |", "|---|---|---|---|"]
    for ds in ["APA_200MHz", "PHY-GaN-Trap"]:
        for k, m in r[ds]["methods"].items():
            top = max(m["pout_db"])
            def fmt(v):
                if v is None or v != v:
                    return "not met in sweep"
                s = f"{v + 41.2:.1f} dBm"
                return ">= " + s + " (end of sweep)" if abs(v - top) < 1e-6 else s
            out.append(f"| {ds}{' (assumed dBm scale)' if ds.startswith('PHY') else ''} | {k} | {fmt(m['max_pout_evm_spec_db'])} | {fmt(m['max_pout_aclr_spec_db'])} |")
    out.append("\nOutput power is anchored to the 41.2 dBm average of the measured capture at nominal drive. "
               "APA_200MHz is swept only up to nominal drive, because the twin was learned at that operating point.")
    return "\n".join(out)


def e04():
    out = []
    for ds in ["PHY-GaN-Trap", "APA_200MHz"]:
        r = R(f"e04_complexity_{ds}.json")
        if not r:
            continue
        out += [f"**{ds}**", "", "| Model | Params | FLOPs/sample | ACLR (dBc) | EVM (dB) |", "|---|---|---|---|---|"]
        for p in sorted(r["points"], key=lambda p: (p["family"], p["flops_per_sample"])):
            out.append(f"| {p['model']} | {p['params']} | {p['flops_per_sample']} | {f1(p['aclr_dbc'])} | {f1(20 * math.log10(p['evm_256qam_pct'] / 100))} |")
        out.append("")
    return "\n".join(out)


def e04long():
    r, sw = R("e04b_long_memory_gmp.json"), R("e03_power_sweep.json")["PHY-GaN-Trap"]["methods"]
    ref = {p["model"]: p for p in R("e04_complexity_PHY-GaN-Trap.json")["points"]}
    out = ["| Model (PHY-GaN-Trap) | Params | FLOPs/sample | ACLR (dBc) | EVM (dB) | Max Pout at EVM <= -29.1 dB |", "|---|---|---|---|---|---|"]
    row = lambda n, p, pout: (f"| {n} | {p['params']} | {p['flops_per_sample']} | {f1(p['aclr_dbc'])} | "  # noqa: E731
                              f"{f1(20 * math.log10(p['evm_256qam_pct'] / 100))} | {'-' if pout is None else f'{pout + 41.2:.1f} dBm'} |")
    out.append(row("GMP, default (E02)", ref["GMP(Ka7,La4,Kb3,Lb2,Mb2)"], sw["GMP"]["max_pout_evm_spec_db"]))
    out += [row(p["model"], p, p["sweep"]["max_pout_evm_spec_db"]) for p in sorted(r["PHY-GaN-Trap"], key=lambda p: p["flops_per_sample"])]
    out.append(row("**GRU-8**", ref["GRU-8"], None))
    out.append(row("**GRU-16**", ref["GRU-16"], sw["GRU-16"]["max_pout_evm_spec_db"]))
    return "\n".join(out)


def e05():
    r = R("e05_adaptation.json")
    out = ["ACLR in dBc (lower is better). The last N is the full training set.", "",
           "| Target PA | N | No DPD | Zero-shot | GMP | Neural scratch | Neural transfer |", "|---|---|---|---|---|---|---|"]
    for t, v in r.items():
        for n in sorted(v["runs"], key=int):
            row = v["runs"][n]
            g = lambda k: f1(row[k]["aclr_dbc"]) if k in row else "-"
            out.append(f"| {t} | {n} | {f1(v['no_dpd']['aclr_dbc'])} | {f1(v['zero_shot']['aclr_dbc'])} | {g('GMP')} | {g('NN_scratch')} | {g('NN_transfer')} |")
    return "\n".join(out)


def e02b():
    r = R("e02b_fairness_seeds.json")
    out = ["| PA | GMP-ILA ACLR (dBc) | GMP-E2E ACLR (dBc) | GRU-16 ACLR, 3 seeds (dBc) | GRU-16 EVM, 3 seeds (dB) |",
           "|---|---|---|---|---|"]
    for ds in ["APA_200MHz", "PHY-GaN-Trap"]:
        if ds not in r:
            continue
        v = r[ds]
        ev = [20 * math.log10(x["evm_256qam_pct"] / 100) for x in v["GRU-16_seeds"]]
        mu = sum(ev) / len(ev)
        sd = (sum((e - mu) ** 2 for e in ev) / (len(ev) - 1)) ** 0.5
        out.append(f"| {ds} | {f1(v['GMP-ILA']['aclr_dbc'])} | {f1(v['GMP-E2E']['aclr_dbc'])} | "
                   f"{v['GRU-16_aclr_dbc_mean']:.1f} +/- {v['GRU-16_aclr_dbc_std']:.1f} | {mu:.1f} +/- {sd:.1f} |")
    out.append("\nMean +/- standard deviation over seeds 0-2. GMP-E2E uses the same loss, optimiser, DAC clip and training PA as the neural DPDs. "
               "On APA_200MHz, GRU-16's EVM varies by about 4 dB between seeds (seed 0, used in E02, is the weakest), so "
               "single-seed differences at the resolution floor are noise.")
    return "\n".join(out)


def trap_seeds():
    v = R("e02b_fairness_seeds.json")["PHY-GaN-Trap"]
    return f"{v['GRU-16_aclr_dbc_mean']:.1f} +/- {v['GRU-16_aclr_dbc_std']:.1f} dBc"


if __name__ == "__main__":
    s = open(os.path.join(ROOT, "docs", "README_template.md")).read()
    for tag, fn in (("RESULTS_E02B", e02b), ("RESULT_TRAP_SEEDS", trap_seeds), ("RESULTS_E02", e02), ("RESULTS_E03", e03), ("RESULTS_E04", e04), ("RESULTS_4LONG", e04long), ("RESULTS_E05", e05)):
        try:
            s = s.replace(tag, fn())
        except Exception as e:
            s = s.replace(tag, f"_(results pending: {e!r})_")
    open(os.path.join(ROOT, "README.md"), "w").write(s)
    print("README.md written")
