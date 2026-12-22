"""Neural DPD Lab - interactive results dashboard.

Run:  streamlit run dashboard/app.py
Every scenario is precomputed (experiments/build_dashboard_cache.py), so the
app needs only numpy, pandas, plotly and streamlit.
"""
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "cache")
RES = os.path.join(ROOT, "results")

NOMINAL_POUT_DBM = 41.2           # APA_200MHz measured avg Pout at nominal drive (OpenDPDv2 paper)
EVM_SPEC_DB = 20 * np.log10(0.035)  # 256QAM 3.5 %
POUT_LIM, EVM_DB_LIM, ACLR_LIM = [28, 44], [-50, -10], [-60, -15]   # shared ranges for every sweep plot


def evm_db(p):
    return 20 * np.log10(np.asarray(p, dtype=float) / 100)


def dbm(rel):
    return np.asarray(rel, dtype=float) + NOMINAL_POUT_DBM


COL = {"No DPD": "#9a9a9a", "GMP": "#f47230", "GRU-16": "#257de0", "DGRU-16": "#00b894",
       "NN_scratch": "#257de0", "NN_transfer": "#6a4ce2"}
LABEL = {"NN_scratch": "Neural, from scratch", "NN_transfer": "Neural, transfer (fine-tuned)", "GMP": "GMP (classical)"}
PA_DESC = {
    "APA_200MHz": "Measured 3.5 GHz GaN Doherty PA (OpenDPD APA_200MHz, 41.2 dBm avg at nominal drive, P1dB 46.5 dBm), "
                  "200 MHz 256QAM signal. Scored on an independent neural twin.",
    "PHY-GaN": "Physics model: soft compression, strong AM/PM (~18 deg), moderate memory. Exact ground truth.",
    "PHY-GaN-Trap": "PHY-GaN plus GaN charge-trapping (long-term memory, ~33-sample release). Exact ground truth.",
}

st.set_page_config(page_title="Neural DPD Lab", layout="wide")


@st.cache_data
def load_index():
    return json.load(open(os.path.join(CACHE, "index.json")))


@st.cache_resource
def load_npz(ds):
    return dict(np.load(os.path.join(CACHE, f"{ds}.npz")))


def load_res(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def style(fig, h=360, **kw):
    kw.setdefault("hovermode", "closest")
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=48, b=10), template="plotly_white",
                      title_font_size=15, title_x=0, title_xanchor="left",
                      legend=dict(orientation="h", yanchor="top", y=-0.28, x=0, title_text=""), **kw)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


PCFG = {"displayModeBar": False, "responsive": True}   # no floating toolbar over titles on phones


def show(where, fig):
    where.plotly_chart(fig, width="stretch", config=PCFG)


index = load_index()
st.title("Neural DPD Lab")
st.caption("Neural-network digital predistortion for wideband PAs - measured data, physics-model ground truth, "
           "and the experiments that show where AI beats classical DPD (and where it doesn't).")

tab_live, tab_sweep, tab_adapt, tab_cplx, tab_about = st.tabs(
    ["Live linearisation", "Power sweep", "PA adaptation & data efficiency", "Complexity", "Method & caveats"])

# ---------------------------------------------------------------- live
with tab_live:
    c1, c2, c3 = st.columns([1.2, 1.6, 1.2])
    ds = c1.selectbox("Power amplifier", list(index.keys()))
    info = index[ds]
    drives = info["drives"]
    dr = c2.select_slider("Drive level (dB relative to nominal drive)", options=drives, value=0.0,
                          format_func=lambda v: f"{v:+.0f} dB")
    dpds = sorted({p["dpd"] for p in info["points"]}, key=list(COL).index)
    sel = c3.selectbox("DPD to compare against 'No DPD'", [d for d in dpds if d != "No DPD"], index=len(dpds) - 2)
    st.caption(PA_DESC.get(ds, "") + f" DAC full scale = {info['dac_limit']}."
               + (" dBm values for physics PAs use an assumed scale (nominal = 41.2 dBm)." if ds.startswith("PHY-") else ""))
    arr = load_npz(ds)
    pts = {(p["dpd"], p["drive_db"]): p for p in info["points"]}
    a, b = pts[("No DPD", dr)], pts[(sel, dr)]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("EVM (256QAM)", f"{evm_db(b['evm_pct']):.1f} dB ({b['evm_pct']:.2f} %)",
              f"{evm_db(b['evm_pct']) - evm_db(a['evm_pct']):+.1f} dB vs No DPD", delta_color="inverse")
    m2.metric("ACLR", f"{b['aclr_dbc']:.1f} dBc", f"{b['aclr_dbc'] - a['aclr_dbc']:+.1f} dB vs No DPD", delta_color="inverse")
    m3.metric("Avg output power", f"{dbm(b['pout_db']):.1f} dBm", f"{b['pout_db'] - a['pout_db']:+.2f} dB vs No DPD")
    m4.metric("Samples hitting DAC limit", f"{b['dac_clip_pct']:.3f} %")
    if ds == "APA_200MHz" and dr == 0.0:
        st.info("At nominal drive the measured PA's peaks need more input than the DAC (= largest measured input) "
                "can give, so the DPD saturates on a few peaks. Back off 1-2 dB to see full correction.")

    k = lambda name, part: arr[f"{name}|{dr:+.0f}|{part}"].astype(float)
    g1, g2 = st.columns([1.5, 1])
    fig = go.Figure()
    for name in ["No DPD", sel]:
        fig.add_trace(go.Scatter(x=arr["freq_mhz"], y=k(name, "psd"), name=name, line=dict(color=COL[name], width=1.6)))
    style(fig, title="Output spectrum", xaxis_title="Frequency offset from carrier (MHz)", yaxis_title="PSD (dB, normalised to peak)",
          yaxis_range=[-80, 3], hovermode="x unified")
    show(g1, fig)
    fig = go.Figure()
    for name in ["No DPD", sel]:
        c = k(name, "const")
        fig.add_trace(go.Scattergl(x=c[0], y=c[1], mode="markers", name=name,
                                   marker=dict(size=3, color=COL[name], opacity=0.55)))
    style(fig, title="256QAM constellation", xaxis_range=[-1.45, 1.45], yaxis_range=[-1.45, 1.45],
          xaxis_title="In-phase I (normalised)", yaxis_title="Quadrature Q (normalised)")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    show(g2, fig)
    g3, g4 = st.columns(2)
    for col, row, title, yt, yr in ((g3, 1, "AM/AM", "Gain (dB)", None), (g4, 2, "AM/PM", "Phase (deg)", None)):
        fig = go.Figure()
        for name in ["No DPD", sel]:
            am = k(name, "am")
            fig.add_trace(go.Scattergl(x=am[0], y=am[row], mode="markers", name=name,
                                       marker=dict(size=3, color=COL[name], opacity=0.45)))
        style(fig, h=300, title=title, xaxis_title="|x| input amplitude (normalised)", yaxis_title=yt,
              xaxis_range=[0, 1.05], yaxis_range=[-4, 3] if row == 1 else [-30, 30])
        show(col, fig)

# ---------------------------------------------------------------- sweep
with tab_sweep:
    r = load_res("e03_power_sweep.json")
    if r:
        st.markdown("DPDs are trained **once at nominal drive** and reused unchanged at every drive level. "
                    "Dashed lines: 3GPP base-station limits (256QAM EVM 3.5 %, ACLR 45 dB).")
        rows = []
        for ds in [k for k in r if isinstance(r[k], dict) and "methods" in r[k]]:
            c1, c2 = st.columns(2)
            for col, met, yt, spec, yr in ((c1, "evm_pct", "EVM (dB)", EVM_SPEC_DB, EVM_DB_LIM),
                                           (c2, "aclr_dbc", "ACLR (dBc)", r["aclr_spec_dbc"], ACLR_LIM)):
                fig = go.Figure()
                for name, m in r[ds]["methods"].items():
                    yv = evm_db(m[met]) if met == "evm_pct" else m[met]
                    fig.add_trace(go.Scatter(x=dbm(m["pout_db"]), y=yv, name=name, mode="lines+markers",
                                             line=dict(color=COL[name], width=2), marker=dict(size=7),
                                             hovertemplate="%{x:.1f} dBm<br>%{y:.1f}<extra>" + name + "</extra>"))
                fig.add_hline(y=spec, line_dash="dash", line_color="#191919")
                fig.add_vline(x=NOMINAL_POUT_DBM, line_dash="dot", line_color="#bbbbbb")
                if not ds.startswith("PHY-"):   # measured PA: region the learned twin cannot resolve
                    fl = -42.5 if met == "evm_pct" else -45.0
                    fig.add_hrect(y0=yr[0], y1=fl, fillcolor="black", opacity=0.05, line_width=0,
                                  annotation_text="below twin resolution", annotation_position="bottom left")
                scale = " (assumed dBm scale)" if ds.startswith("PHY-") else ""
                style(fig, title=f"{ds}: {yt.split(' ')[0]} vs output power{scale}", xaxis_title="Average output power (dBm)",
                      yaxis_title=yt, xaxis_range=POUT_LIM, yaxis_range=yr)
                show(col, fig)
            for name, m in r[ds]["methods"].items():
                cv = lambda v: None if v is None or v != v else round(v + NOMINAL_POUT_DBM, 1)
                rows.append({"PA": ds, "DPD": name, "Max Pout meeting EVM <= -29.1 dB (dBm)": cv(m["max_pout_evm_spec_db"]),
                             "Max Pout meeting ACLR <= -45 dBc (dBm)": cv(m["max_pout_aclr_spec_db"])})
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.warning("Power-sweep results not found.")

# ---------------------------------------------------------------- adaptation
with tab_adapt:
    r = load_res("e05_adaptation.json")
    if r:
        st.markdown("A DPD trained on **APA_200MHz** is moved to a new PA. *Zero-shot*: used as-is. "
                    "*Transfer*: its twin and DPD are fine-tuned with only N target samples. "
                    "*Scratch*: same N samples, no prior knowledge.")
        t = st.selectbox("Target PA", list(r.keys()))
        runs = r[t]["runs"]
        ns = sorted(int(n) for n in runs)
        full = max(ns)
        met = st.radio("Metric", ["aclr_dbc", "evm_fd_pct"], horizontal=True,
                       format_func=lambda m: {"aclr_dbc": "ACLR (dBc)", "evm_fd_pct": "In-band EVM (dB)"}[m])
        tr = (lambda v: float(evm_db(v))) if met == "evm_fd_pct" else (lambda v: v)
        fig = go.Figure()
        for key in ("GMP", "NN_scratch", "NN_transfer"):
            xs = [n for n in ns if key in runs[str(n)]]
            fig.add_trace(go.Scatter(x=xs, y=[tr(runs[str(n)][key][met]) for n in xs], name=LABEL[key],
                                     mode="lines+markers", line=dict(color=COL[key], width=2), marker=dict(size=9)))
        for y, name, dash, c in ((tr(r[t]["zero_shot"][met]), "Zero-shot (source DPD)", "dash", "#9a9a9a"),
                                 (tr(r[t]["no_dpd"][met]), "No DPD", "dot", "#191919")):
            fig.add_hline(y=y, line_dash=dash, line_color=c, annotation_text=name, annotation_position="top left")
        style(fig, h=420, title=f"{t} ({r[t]['eval_pa']})", xaxis_title=f"Measured target-PA samples (rightmost = full set, {full})",
              xaxis_type="log", yaxis_title={"aclr_dbc": "ACLR (dBc)", "evm_fd_pct": "In-band EVM (dB)"}[met],
              yaxis_range=[-50, -20] if met == "aclr_dbc" else EVM_DB_LIM, xaxis_range=[np.log10(700), np.log10(9e4)])
        show(st, fig)
        tbl = []
        for n in ns:
            for key, v in runs[str(n)].items():
                if isinstance(v, dict):
                    tbl.append({"N": n, "Method": LABEL.get(key, key), "ACLR (dBc)": round(v["aclr_dbc"], 1),
                                "EVM in-band (dB)": round(float(evm_db(v["evm_fd_pct"])), 1),
                                "EVM in-band (%)": round(v["evm_fd_pct"], 2)})
        st.dataframe(pd.DataFrame(tbl), width="stretch", hide_index=True)
    else:
        st.warning("Adaptation results not found.")

# ---------------------------------------------------------------- complexity
with tab_cplx:
    opts = [d for d in ("APA_200MHz", "PHY-GaN-Trap") if load_res(f"e04_complexity_{d}.json")]
    r_ds = st.selectbox("PA ", opts) if opts else None
    r = load_res(f"e04_complexity_{r_ds}.json") if opts else None
    if r:
        long = load_res("e04b_long_memory_gmp.json") or {}
        df = pd.DataFrame(r["points"] + long.get(r_ds, []))
        met = st.radio("Metric ", ["aclr_dbc", "evm_256qam_pct"], horizontal=True,
                       format_func=lambda m: {"aclr_dbc": "ACLR (dBc)", "evm_256qam_pct": "EVM (dB)"}[m])
        df["evm_db"] = evm_db(df["evm_256qam_pct"])
        col_y = "evm_db" if met == "evm_256qam_pct" else met
        fig = go.Figure()
        for fam, c, sym in (("GMP", COL["GMP"], "square"), ("GMP-long", "#8a8a8a", "diamond"), ("GRU", COL["GRU-16"], "circle"), ("DGRU", COL["DGRU-16"], "triangle-up")):
            s = df[df.family == fam].sort_values("flops_per_sample")
            fig.add_trace(go.Scatter(x=s.flops_per_sample, y=s[col_y], name=fam, mode="lines+markers",
                                     text=s.model, hovertemplate="%{text}<br>%{x} FLOPs/sample<br>%{y:.2f}<extra></extra>",
                                     line=dict(color=c, width=2), marker=dict(size=9, symbol=sym)))
        style(fig, h=440, title="Linearisation vs compute", xaxis_title="Compute per output sample (FLOPs, log scale)",
              yaxis_title={"aclr_dbc": "ACLR (dBc)", "evm_256qam_pct": "EVM (dB)"}[met],
              xaxis_type="log", xaxis_range=[np.log10(30), 4], yaxis_range=[-52, -26] if met == "aclr_dbc" else EVM_DB_LIM)
        show(st, fig)
        st.dataframe(df[["model", "params", "flops_per_sample", "aclr_dbc", "evm_db", "evm_256qam_pct", "nmse_db"]].round(2),
                     width="stretch", hide_index=True)
    else:
        st.warning("Complexity results not found.")

# ---------------------------------------------------------------- about
with tab_about:
    p = os.path.join(HERE, "ABOUT.md")
    st.markdown(open(p).read() if os.path.exists(p) else "See README.md")
