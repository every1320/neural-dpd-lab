"""Build docs/Neural_DPD_Lab_Report.pdf from results/*.json and figures/*.png.

Layout rules: every numbered section and every results subsection starts on a new page;
a figure is always kept with its caption; tables never split from their heading.
"""
import json
import math
import os

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "docs", "Neural_DPD_Lab_Report.pdf")
R = lambda n: json.load(open(os.path.join(ROOT, "results", n)))
NOM = 41.2
edb = lambda p: 20 * math.log10(p / 100)

# ---------------------------------------------------------------- styles
INK, MUTED, ACCENT = colors.HexColor("#191919"), colors.HexColor("#5c5c5c"), colors.HexColor("#1b64be")
RULE, TINT, CODEBG = colors.HexColor("#d9d9d9"), colors.HexColor("#f5f8fc"), colors.HexColor("#f4f4f4")
ss = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=ss["BodyText"], fontName="Helvetica", fontSize=10.5, leading=15,
                      spaceAfter=7, textColor=INK)
H1 = ParagraphStyle("H1", parent=BODY, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=4,
                    textColor=INK, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=BODY, fontName="Helvetica-Bold", fontSize=13, leading=17, spaceBefore=12,
                    spaceAfter=6, textColor=ACCENT, keepWithNext=1)
LEAD = ParagraphStyle("Lead", parent=BODY, fontSize=11.5, leading=16.5, textColor=MUTED, spaceAfter=10)
CAP = ParagraphStyle("Cap", parent=BODY, fontSize=9, leading=12, textColor=MUTED, spaceBefore=3, spaceAfter=12)
NOTE = ParagraphStyle("Note", parent=CAP, spaceBefore=4)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=9.2, leading=12, spaceAfter=0)
CELLB = ParagraphStyle("CellB", parent=CELL, fontName="Helvetica-Bold")
BUL = ParagraphStyle("Bul", parent=BODY, leftIndent=14, bulletIndent=3, spaceAfter=4)
CODE = ParagraphStyle("Code", parent=BODY, fontName="Courier", fontSize=9.5, leading=13, leftIndent=6,
                      backColor=CODEBG, borderPadding=6, spaceBefore=4, spaceAfter=12)
BOX = ParagraphStyle("Box", parent=BODY, fontSize=10.5, leading=15, backColor=TINT, borderPadding=8,
                     borderColor=colors.HexColor("#c9dbf2"), borderWidth=0.6, spaceBefore=4, spaceAfter=14)
TITLE = ParagraphStyle("Title", parent=H1, fontSize=30, leading=36, spaceAfter=10)
SUBT = ParagraphStyle("SubT", parent=BODY, fontSize=14, leading=20, textColor=MUTED)

M = 20 * mm
W = A4[0] - 2 * M


def P(t, st=BODY):
    return Paragraph(t, st)


def bullets(items):
    return [Paragraph(t, BUL, bulletText="\u2022") for t in items]


def table(rows, widths, align_right=()):
    data = [[Paragraph(c, CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
          ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK),
          ("LINEBELOW", (0, 1), (-1, -2), 0.25, RULE), ("TOPPADDING", (0, 0), (-1, -1), 4),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 5)]
    for i in range(2, len(rows), 2):
        st.append(("BACKGROUND", (0, i), (-1, i), TINT))
    t.setStyle(TableStyle(st))
    return t


def figure(name, caption, width=W, max_h=None):
    p = os.path.join(FIG, name)
    iw, ih = ImageReader(p).getSize()
    w, h = width, width * ih / iw
    if max_h and h > max_h:
        w, h = max_h * iw / ih, max_h
    img = Image(p, width=w, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([img, P(caption, CAP)])


class Doc(BaseDocTemplate):
    """Registers H1/H2 headings in the table of contents."""

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("H1", "H2"):
            lvl = 0 if f.style.name == "H1" else 1
            key = f"h{id(f)}"
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (lvl, f.getPlainText(), self.page, key))


def section(title, lead=None):
    """New page + numbered H1 with a thin accent rule and optional lead paragraph."""
    out = [PageBreak(), P(title, H1)]
    rule = Table([[""]], colWidths=[W], rowHeights=[2])
    rule.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1.4, ACCENT)]))
    out += [rule, Spacer(1, 8)]
    if lead:
        out.append(P(lead, LEAD))
    return out


def subsection(title, new_page=False):
    return ([PageBreak()] if new_page else []) + [P(title, H2)]


def decorate(c, doc):
    c.saveState()
    if doc.page > 1:
        c.setStrokeColor(RULE)
        c.setLineWidth(0.5)
        c.line(M, 15 * mm, A4[0] - M, 15 * mm)
        c.setFont("Helvetica", 8)
        c.setFillColor(MUTED)
        c.drawString(M, 10.5 * mm, "Neural DPD Lab  |  AI-based PA linearisation")
        c.drawRightString(A4[0] - M, 10.5 * mm, str(doc.page))
    c.restoreState()


def cover(c, doc):
    c.saveState()
    c.setFillColor(ACCENT)
    c.rect(0, A4[1] - 12 * mm, A4[0], 12 * mm, stroke=0, fill=1)
    c.restoreState()


# ---------------------------------------------------------------- content
def build():
    e01, e02, e03 = R("e01_twins.json"), R("e02_baselines.json"), R("e03_power_sweep.json")
    e04a, e04t, e05 = R("e04_complexity_APA_200MHz.json"), R("e04_complexity_PHY-GaN-Trap.json"), R("e05_adaptation.json")
    e02b, e06 = R("e02b_fairness_seeds.json"), R("e06_noise_floor.json")
    sc = lambda ds, k: e02[ds]["methods"][k]["score"]
    xmax = lambda ds, k: e03[ds]["methods"][k]["max_pout_evm_spec_db"] + NOM
    apa_no, apa_gmp, apa_dg = sc("APA_200MHz", "No DPD"), sc("APA_200MHz", "GMP"), sc("APA_200MHz", "DGRU-16")
    e04l = R("e04b_long_memory_gmp.json")
    lg = min(e04l["PHY-GaN-Trap"], key=lambda p: p["aclr_dbc"])
    tr_no, tr_gmp, tr_gru = sc("PHY-GaN-Trap", "No DPD"), sc("PHY-GaN-Trap", "GMP"), sc("PHY-GaN-Trap", "GRU-16")
    s = []

    # ============ cover
    s += [Spacer(1, 45 * mm), P("Neural DPD Lab", TITLE),
          P("AI-based digital predistortion for a 200 MHz GaN Doherty power amplifier, "
            "benchmarked against the industry-standard GMP", SUBT), Spacer(1, 16 * mm)]
    s.append(table([
        ["Item", "Summary"],
        ["Goal", "Find out where a neural-network DPD actually beats classical DPD, by how much, and at what compute cost"],
        ["Data", "Measured I/Q from a 3.5 GHz GaN Doherty PA at 41.2 dBm average output (OpenDPD APA_200MHz), "
                 "plus physics-based PAs with exact ground truth"],
        ["Methods", "PA digital twin (GRU), neural DPD trained end-to-end through the twin, GMP least-squares baseline, "
                    "demodulated 256QAM EVM, ACLR, drive sweeps, few-shot transfer learning"],
        ["Deliverables", "Python library, 5 experiments, interactive Streamlit dashboard, figures, README"],
        ["Compute", "CPU only (2 cores), no GPU or paid resources"],
        ["Live demo", "https://neural-dpd-lab.streamlit.app"],
        ["Code", "https://github.com/every1320/neural-dpd-lab"],
    ], [34 * mm, W - 34 * mm]))
    s += [Spacer(1, 20 * mm), P("Jaeyoung Kim  |  December 2026", NOTE)]
    s.append(NextPageTemplate("body"))

    # ============ contents
    s += [PageBreak(), P("Contents", ParagraphStyle("ContentsTitle", parent=H1)), Spacer(1, 6)]
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("T0", fontName="Helvetica-Bold", fontSize=11, leading=20, leftIndent=0),
                       ParagraphStyle("T1", fontName="Helvetica", fontSize=10, leading=16, leftIndent=14, textColor=MUTED)]
    toc.dotsMinLevel = 0
    s.append(toc)

    # ============ 1 summary
    s += section("1. Executive summary")
    s.append(P("<b>Bottom line.</b> A neural DPD is not automatically better than a classical one. It wins clearly in two "
               "situations: when the PA has <b>long-term memory</b> that a polynomial represents poorly, and when a trained model is "
               "<b>reused on a similar PA</b> with few new measurements. On the measured GaN Doherty PA, neural and GMP DPD both "
               "reach the resolution limit of this software-only evaluation. There, the measured-data advantage of AI shows "
               "up in <b>PA modelling accuracy</b>.", BOX))
    s.append(P("Key results", H2))
    s.append(table([
        ["Question", "Result"],
        ["Can AI model a real PA better than GMP?",
         f"<b>Yes.</b> Neural twin {e01['APA_200MHz']['train_twin']['test_nmse_db']:.1f} dB NMSE vs GMP "
         f"{e01['APA_200MHz']['gmp_forward_nmse_db']:.1f} dB on held-out measured data, about 7 dB more accurate."],
        ["Neural vs GMP DPD on the measured PA (41.2 dBm)",
         f"<b>Not separable here.</b> ACLR {apa_no['aclr_dbc']:.1f} dBc becomes {apa_gmp['aclr_dbc']:.1f} dBc (GMP) and "
         f"{apa_dg['aclr_dbc']:.1f} dBc (DGRU-16). EVM {edb(apa_no['evm_256qam_pct']):.1f} dB becomes "
         f"{edb(apa_gmp['evm_256qam_pct']):.1f} dB for both. Both are at the resolution floor set by this dataset's measurement noise (section 5)."],
        ["PA with GaN charge-trapping memory",
         f"<b>AI wins.</b> EVM {edb(tr_no['evm_256qam_pct']):.1f} dB (no DPD), {edb(tr_gmp['evm_256qam_pct']):.1f} dB (GMP), "
         f"<b>{edb(tr_gru['evm_256qam_pct']):.1f} dB</b> (GRU-16). ACLR {tr_no['aclr_dbc']:.1f}, {tr_gmp['aclr_dbc']:.1f} and "
         f"<b>{tr_gru['aclr_dbc']:.1f} dBc</b>. A GMP with envelope terms as long as the trap release narrows this to "
         f"{lg['aclr_dbc']:.1f} dBc and {edb(lg['evm_256qam_pct']):.1f} dB EVM (section 4.6)."],
        ["Output power at the 256QAM EVM limit (-29.1 dB)",
         f"GaN-trap PA: {xmax('PHY-GaN-Trap', 'No DPD'):.1f} dBm (no DPD), {xmax('PHY-GaN-Trap', 'GMP'):.1f} dBm (GMP), "
         f"<b>{xmax('PHY-GaN-Trap', 'GRU-16'):.1f} dBm</b> (neural). That is <b>+"
         f"{xmax('PHY-GaN-Trap', 'GRU-16') - xmax('PHY-GaN-Trap', 'No DPD'):.1f} dB</b> over no DPD and <b>+"
         f"{xmax('PHY-GaN-Trap', 'GRU-16') - xmax('PHY-GaN-Trap', 'GMP'):.1f} dB</b> over the default GMP; "
         f"the best long-memory GMP reaches {max(p['sweep']['max_pout_evm_spec_db'] for p in e04l['PHY-GaN-Trap']) + NOM:.1f} dBm."],
        ["Is it fair and stable?",
         f"Yes. GMP trained end-to-end with the same method as the neural DPD reaches {e02b['PHY-GaN-Trap']['GMP-E2E']['aclr_dbc']:.1f} dBc "
         f"(GMP-ILA {e02b['PHY-GaN-Trap']['GMP-ILA']['aclr_dbc']:.1f} dBc). GRU-16 over 3 seeds: "
         f"{e02b['PHY-GaN-Trap']['GRU-16_aclr_dbc_mean']:.1f} +/- {e02b['PHY-GaN-Trap']['GRU-16_aclr_dbc_std']:.1f} dBc."],
        ["Same compute budget",
         "GaN-trap PA: GRU-8 (716 FLOPs/sample) reaches -35.5 dBc, the default GMP (728 FLOPs/sample) -30.7 dBc. "
         "More order does not help GMP (432 parameters: -30.1 dBc); long lags do (-32.7 dBc at 700 FLOPs/sample), but not enough."],
        ["Reuse on a similar PA",
         "With 1,000 new samples (2 % of the data): transfer -43.3 dBc, scratch -38.3 dBc, GMP -42.8 dBc."],
    ], [50 * mm, W - 50 * mm]))
    s.append(Spacer(1, 10))
    s.append(P("The headline figure, output power vs EVM and ACLR, is in section 4.4.", NOTE))

    # ============ 2 strengths / limits
    s += section("2. Strengths and limits of AI",
                 "Classical DPD (memory polynomial / GMP) is linear in its coefficients, so it is fitted in one "
                 "least-squares step. That makes it cheap and data-efficient, and the right tool whenever the PA behaves "
                 "like a short-memory polynomial. A neural DPD is a learned nonlinear dynamical system. Its advantages are "
                 "real but conditional.")
    s.append(P("2.1 Where AI adds value", H2))
    s.append(table([
        ["Strength", "Evidence in this project", "Why GMP cannot match it"],
        ["More accurate PA model (digital twin)", "Measured PA: -37.7 vs -30.9 dB NMSE. GaN-trap PA: -42.8 vs -28.3 dB.",
         "Fixed polynomial basis; deeper memory makes the coefficient count explode"],
        ["Handles long-term memory (GaN trapping, thermal)", "EVM -33.1 dB vs -22.9 dB; +2.7 dB usable output power over GMP",
         "A recurrent state carries the history; GMP needs explicit long-lag terms and still stops at -33.8 dBc"],
        ["Better accuracy per FLOP when memory matters", "GRU-8: -35.5 dBc at 716 FLOPs/sample vs GMP -30.7 dBc at 728",
         "Long-lag GMP reaches -32.7 dBc at 700 FLOPs/sample"],
        ["Knowledge transfer between similar PAs", "1,000 samples: transfer -43.3 dBc vs scratch -38.3 dBc",
         "GMP has no prior and is always re-fitted from zero"],
        ["Digital twin as a virtual test bench", "Drive sweeps, DAC limits and what-if runs without hardware", "-"],
    ], [44 * mm, 62 * mm, W - 106 * mm]))
    s.append(P("2.2 Where AI does not help (reported on purpose)", H2))
    s.append(table([
        ["Limit", "Evidence"],
        ["Polynomial-like PAs", "On the PHY-GaN model, GMP beats the neural DPD: -57.2 vs -53.2 dBc"],
        ["Compute efficiency on the measured PA", "GMP reaches the resolution floor at 140 FLOPs/sample; the smallest neural model "
                                                  "that gets there needs 924"],
        ["Small data, training from scratch", "With 1,000 samples, a neural pipeline trained from zero is 4.5 dB worse than GMP"],
        ["Very different PAs", "Transfer from the APA model gives no head start on the GaN-trap or digital PA; zero-shot "
                               "use is worse than no DPD"],
    ], [52 * mm, W - 52 * mm]))
    s.append(Spacer(1, 6))
    s.append(P("This balance is deliberate. It shows judgement about <i>when</i> AI is the right tool, which matters more in an "
               "RF team than claiming that it always wins.", BOX))

    # ============ 3 method
    s += section("3. Method")
    s.append(figure("pipeline.png", "Figure 1. Pipeline. A DPD is always scored on a different PA model from the one it was "
                                    "trained through.", W * 0.9))
    s.append(P("3.1 Test setup and power levels", H2))
    s.append(table([
        ["Item", "Value"],
        ["Measured PA", "3.5 GHz GaN Doherty, Ampleon AR211132 evaluation board (OpenDPD APA_200MHz)"],
        ["Operating point", "41.2 dBm average output (about 13 W); P1dB 46.5 dBm; P3dB 50 dBm"],
        ["Signal", "LTE TM3.1a, 5 x 40 MHz = 200 MHz, 256QAM, PAPR 10 dB, 983.04 MS/s, 98,304 samples (60/20/20 split)"],
        ["Absolute power", "The I/Q files are normalised. dBm is anchored to the published 41.2 dBm at nominal drive. "
                           "Physics PAs use the same anchor as an assumed scale."],
        ["Other PAs", "APA_200MHz_b (second capture, same PA), DPA_200MHz (digital PA, 800 MS/s), PHY-GaN and "
                      "PHY-GaN-Trap (physics models)"],
    ], [34 * mm, W - 34 * mm]))

    s += subsection("3.2 Models", new_page=True)
    s.append(table([
        ["Component", "Implementation"],
        ["PA twin", "GRU on [I, Q, |x|, |x|<super>3</super>] with a linear residual path. Train-twin: DGRU-24 (2,906 params). "
                    "Independent eval-twin: GRU-40 (5,602 params, different seed)."],
        ["Neural DPD", "GRU-16 / DGRU-16 (1.1-1.4 k params), trained end-to-end to minimise "
                       "|PA(clip(DPD(x))) - x|<super>2</super> through the frozen twin. The clip models the DAC full scale."],
        ["GMP baseline", "Generalised memory polynomial (Ka=7, La=4, Kb=3, Lb=2, Mb=2; 104 real params), least squares, "
                         "indirect learning with up to 3 ILA iterations. Six model sizes in the complexity study."],
        ["Physics PAs", "Wiener-Hammerstein: FIR, then Rapp AM/AM + Saleh AM/PM, then FIR. PHY-GaN-Trap adds a "
                        "charge-trapping state (fast capture, about 33-sample release) that lowers gain after high-power bursts."],
    ], [34 * mm, W - 34 * mm]))
    s.append(P("3.3 Metrics", H2))
    s.append(table([
        ["Metric", "Definition"],
        ["ACLR (dBc)", "Worst side: power in one 40 MHz channel next to the 200 MHz block, relative to the strongest carrier "
                       "(OpenDPD definition)"],
        ["EVM (dB)", "20 log10(EVM<sub>rms</sub>) of a demodulated 256QAM probe (5 x 40 MHz OFDM, same carrier plan), after "
                     "per-subcarrier equalisation. Limit 3.5 % = -29.1 dB."],
        ["Output power (dBm)", "Average output relative to nominal drive, anchored at 41.2 dBm"],
        ["Complexity", "Real parameters and approximate FLOPs per output sample"],
    ], [34 * mm, W - 34 * mm]))

    # ============ 4 results
    s += section("4. Results", "Experiments E01-E05 (E06, the noise-floor study, is in section 5). Each one starts on its own page.")
    s.append(P("4.1 E01 - PA modelling (digital twin)", H2))
    rows = [["PA", "Linear model NMSE (dB)", "GMP model NMSE (dB)", "Neural twin NMSE (dB)", "AI gain (dB)"]]
    for ds in ["APA_200MHz", "APA_200MHz_b", "DPA_200MHz", "PHY-GaN", "PHY-GaN-Trap"]:
        v = e01[ds]
        nn = v["train_twin"]["test_nmse_db"]
        rows.append([ds, f"{v['linear_model_nmse_db']:.1f}", f"{v['gmp_forward_nmse_db']:.1f}", f"{nn:.1f}",
                     f"{v['gmp_forward_nmse_db'] - nn:+.1f}"])
    s.append(table(rows, [38 * mm, 34 * mm, 34 * mm, 36 * mm, W - 142 * mm]))
    s.append(P("Held-out test data. Measured PAs are compared with measurements; physics PAs with the noisy capture "
               "(-50 dBc measurement noise). Lower NMSE is better.", NOTE))
    s.append(P("<b>Reading.</b> On every real PA and on the trapping model, the neural twin is 5-15 dB more accurate than GMP. "
               "On the polynomial-like PHY-GaN model, both are equally good. This twin is the foundation the neural DPD is "
               "trained through."))

    s += subsection("4.2 E02 - DPD at nominal drive", new_page=True)
    rows = [["PA", "Method", "ACLR (dBc)", "EVM (dB)", "NMSE (dB)", "Params", "FLOPs/sample"]]
    for ds in ["APA_200MHz", "PHY-GaN-Trap", "PHY-GaN"]:
        for k, v in e02[ds]["methods"].items():
            x = v["score"]
            rows.append([ds, k, f"{x['aclr_dbc']:.1f}", f"{edb(x['evm_256qam_pct']):.1f}", f"{x['nmse_db']:.1f}",
                         str(v["params"]), str(v["flops_per_sample"])])
    s.append(table(rows, [32 * mm, 22 * mm, 22 * mm, 20 * mm, 22 * mm, 18 * mm, W - 136 * mm]))
    s.append(P("ACLR and NMSE on the LTE test split; EVM on the 256QAM probe. APA_200MHz values below about -45 dBc / "
               "-44 dB are at the resolution floor set by the dataset's measurement noise (section 5).", NOTE))
    s.append(P("<b>Reading.</b> On the measured PA, all DPDs reach the floor. On the GaN-trap PA, GMP barely improves on no DPD, "
               "while the neural DPDs gain about 11 dB in EVM. On PHY-GaN, GMP is best."))
    s.append(PageBreak())
    s.append(figure("constellation_PHY-GaN-Trap.png", "Figure 2. 256QAM constellation through the GaN-trap PA at nominal drive."))
    s.append(figure("constellation_APA_200MHz.png", "Figure 3. 256QAM constellation through the measured APA_200MHz PA (41.2 dBm)."))
    s.append(PageBreak())
    s.append(figure("spectrum_PHY-GaN-Trap.png", "Figure 4. Output spectrum, GaN-trap PA.", W * 0.78))
    s.append(figure("spectrum_APA_200MHz.png", "Figure 5. Output spectrum, measured APA_200MHz PA.", W * 0.78))
    s.append(PageBreak())
    s.append(figure("amam_ampm_APA_200MHz.png", "Figure 6. AM/AM and AM/PM of the measured PA, without and with neural DPD.", W * 0.9))
    s.append(figure("amam_ampm_PHY-GaN-Trap.png", "Figure 7. AM/AM and AM/PM of the GaN-trap PA, without and with neural DPD.", W * 0.9))

    s += subsection("4.3 E02b - Fairness and seed spread", new_page=True)
    s.append(P("In E02, GMP is fitted by indirect learning while the neural DPDs are trained end-to-end through the twin. "
               "To separate the <i>model class</i> from the <i>learning method</i>, the same GMP is also trained end-to-end "
               "(GMP-E2E: same loss, optimiser, DAC clip and training PA, initialised from the ILA solution). GRU-16 is "
               "retrained with three seeds."))
    rows = [["PA", "GMP-ILA ACLR (dBc)", "GMP-E2E ACLR (dBc)", "GRU-16 ACLR, 3 seeds (dBc)", "GRU-16 EVM, 3 seeds (dB)"]]
    for ds in ["APA_200MHz", "PHY-GaN-Trap"]:
        v = e02b[ds]
        ev = [edb(x["evm_256qam_pct"]) for x in v["GRU-16_seeds"]]
        mu = sum(ev) / 3
        sd = (sum((e - mu) ** 2 for e in ev) / 2) ** 0.5
        rows.append([ds, f"{v['GMP-ILA']['aclr_dbc']:.1f}", f"{v['GMP-E2E']['aclr_dbc']:.1f}",
                     f"{v['GRU-16_aclr_dbc_mean']:.1f} +/- {v['GRU-16_aclr_dbc_std']:.1f}", f"{mu:.1f} +/- {sd:.1f}"])
    s.append(table(rows, [34 * mm, 30 * mm, 32 * mm, 38 * mm, W - 134 * mm]))
    s.append(P("Mean +/- standard deviation over seeds 0-2.", NOTE))
    s.append(P("<b>Reading.</b> On the GaN-trap PA, end-to-end training improves GMP by only about 1 dB, and the seed spread "
               "of the neural DPD is about 0.2 dB. The roughly 5 dB gap therefore comes from the model structure, not the "
               "learning method. About half of it is missing long memory in the GMP (section 4.6). On the measured PA, all variants land at the resolution floor. There, GRU-16's "
               "EVM varies by about 4 dB between seeds (seed 0, used in 4.2, is the weakest), which confirms that single-seed "
               "differences at the floor are noise."))

    s += subsection("4.4 E03 - Drive sweep: output power vs EVM and ACLR", new_page=True)
    s.append(figure("power_sweep.png", "Figure 8. Left: measured PA, graded on an independent twin (shaded = below twin "
                                       "resolution). Right: GaN-trap physics PA, exact ground truth, assumed dBm scale. DPDs are "
                                       "trained once at nominal drive.", W, max_h=150 * mm))
    rows = [["PA", "Method", "Max Pout at EVM <= -29.1 dB", "Max Pout at ACLR <= -45 dBc"]]
    for ds in ["APA_200MHz", "PHY-GaN-Trap"]:
        for k, v in e03[ds]["methods"].items():
            top = max(v["pout_db"])

            def fmt(x):
                if x is None or x != x:
                    return "not met"
                t = f"{x + NOM:.1f} dBm"
                return ">= " + t + " (end of sweep)" if abs(x - top) < 1e-6 else t
            rows.append([ds + (" *" if ds.startswith("PHY") else ""), k, fmt(v["max_pout_evm_spec_db"]),
                         fmt(v["max_pout_aclr_spec_db"])])
    s.append(KeepTogether([table(rows, [36 * mm, 24 * mm, 52 * mm, W - 112 * mm]),
                           P("* Assumed dBm scale. The measured PA is swept only up to nominal drive. Without DPD it meets "
                             "the EVM limit only up to 38.0 dBm; every DPD meets it over the whole measured range.", NOTE)]))

    s += subsection("4.5 E04 - Complexity vs performance", new_page=True)

    def cplx_rows(r, ds):
        out = [["Model", "Params", "FLOPs/sample", "ACLR (dBc)", "EVM (dB)"]]
        for p in sorted(r["points"], key=lambda p: (p["family"], p["flops_per_sample"])):
            nm = p["model"]
            if nm.startswith("GMP("):
                kv = dict((t[:2], t[2:]) for t in nm[4:-1].split(","))
                nm = f"GMP Ka{kv['Ka']} La{kv['La']} Kb{kv['Kb']} Lb{kv['Lb']} Mb{kv['Mb']}"
            out.append([nm, str(p["params"]), str(p["flops_per_sample"]), f"{p['aclr_dbc']:.1f}",
                        f"{edb(p['evm_256qam_pct']):.1f}"])
        return out
    s.append(figure("complexity_PHY-GaN-Trap.png", "Figure 9. GaN-trap PA: GMP saturates at about -31 dBc when only order and short lags "
                                                   "grow; long lags (dotted) help; "
                                                   "a GRU-8 at the same cost reaches -35.5 dBc.", W * 0.8))
    s.append(table(cplx_rows(e04t, "PHY-GaN-Trap"), [58 * mm, 24 * mm, 30 * mm, 28 * mm, W - 140 * mm]))
    s.append(PageBreak())
    s.append(figure("complexity_APA_200MHz.png", "Figure 10. Measured PA: GMP reaches the resolution floor with fewer FLOPs "
                                                 "(shaded = below twin resolution).", W * 0.8))
    s.append(table(cplx_rows(e04a, "APA_200MHz"), [58 * mm, 24 * mm, 30 * mm, 28 * mm, W - 140 * mm]))

    s += subsection("4.6 E04b - GMP with long-memory terms", new_page=True)
    s.append(P("The GMP sizes above look back at most about 8 samples, but the trapping state releases over about 33 samples. That "
               "handicaps the classical side. Here a small GMP gets extra terms x(n)|x(n-m)|<super>k</super> with long lags m. It stays "
               "linear in its coefficients and is fitted by the same indirect learning."))
    ref = {p["model"]: p for p in e04t["points"]}
    rows = [["Model (GaN-trap PA)", "Params", "FLOPs/sample", "ACLR (dBc)", "EVM (dB)", "Max Pout at EVM limit"]]
    items = [("GMP, default", ref["GMP(Ka7,La4,Kb3,Lb2,Mb2)"], xmax("PHY-GaN-Trap", "GMP"))]
    items += [(p["model"], p, p["sweep"]["max_pout_evm_spec_db"] + NOM) for p in sorted(e04l["PHY-GaN-Trap"], key=lambda p: p["flops_per_sample"])]
    items += [("GRU-8", ref["GRU-8"], None), ("GRU-16", ref["GRU-16"], xmax("PHY-GaN-Trap", "GRU-16"))]
    for n, p, x in items:
        rows.append([n, str(p["params"]), str(p["flops_per_sample"]), f"{p['aclr_dbc']:.1f}", f"{edb(p['evm_256qam_pct']):.1f}",
                     "-" if x is None else f"{x:.1f} dBm *"])
    s.append(table(rows, [50 * mm, 17 * mm, 29 * mm, 24 * mm, 20 * mm, W - 140 * mm]))
    s.append(P("* Assumed dBm scale.", NOTE))
    s.append(P("<b>Reading.</b> GMP was missing long memory, not order. The ACLR gap to GRU-16 shrinks from 6 dB to 3 dB and the "
               "output-power gap from 2.7 dB to 0.9 dB. The neural DPD still wins at lower cost: no GMP here reaches the ACLR of "
               "GRU-8. On the measured PA long lags do not help, so there is no sign of this kind of memory in that capture."))

    s += subsection("4.7 E05 - PA adaptation and data efficiency", new_page=True)
    s.append(P("A DPD trained on APA_200MHz is moved to a new PA. <i>Zero-shot</i>: used as-is. <i>Scratch</i>: twin and DPD "
               "learned from N new samples only. <i>Transfer</i>: the source twin and DPD fine-tuned on the same N samples with "
               "the same training budget. <i>GMP</i>: least squares on the same N samples."))
    s.append(figure("adaptation.png", "Figure 11. ACLR vs number of measured target-PA samples (rightmost point = full set)."))
    rows = [["Target PA", "N", "No DPD", "Zero-shot", "GMP", "Neural scratch", "Neural transfer"]]
    for t, v in e05.items():
        for n in sorted(v["runs"], key=int):
            row = v["runs"][n]
            g = lambda k: f"{row[k]['aclr_dbc']:.1f}" if k in row else "-"
            rows.append([t, n, f"{v['no_dpd']['aclr_dbc']:.1f}", f"{v['zero_shot']['aclr_dbc']:.1f}", g("GMP"),
                         g("NN_scratch"), g("NN_transfer")])
    s.append(table(rows, [32 * mm, 16 * mm, 20 * mm, 22 * mm, 20 * mm, 30 * mm, W - 140 * mm]))
    s.append(P("ACLR in dBc.", NOTE))
    s.append(KeepTogether([P("<b>Reading.</b>")] + bullets([
        "Similar PA (APA_200MHz_b): transfer wins, and beats scratch by 5 dB at 1,000 samples.",
        "GaN-trap PA: transfer gives no head start, but neural models overtake GMP from 5,000 samples.",
        "Digital PA (DPA_200MHz): no method gets past about -31 dBc."])))

    # ============ 5 validity
    s += section("5. Evaluation validity and limitations",
                 "A learned twin can only grade a DPD as finely as it models the PA, and it can only model what is "
                 "predictable in the measurement. E06 measures both limits on APA_200MHz.")
    lv = e06["learnability"]
    ts = lv.get("twin_search", {})
    s.append(figure("noise_floor.png", "Figure 12. Twin error vs the measurement noise floor. The residual (blue) "
                                       "sits a few dB above the white floor only inside and next to the signal band.", W * 0.85))
    s.append(table([
        ["Check (held-out data)", "Adjacent channel", "In-band, per carrier"],
        ["Measured output 440-480 MHz from carrier (pure noise)", f"{e06['noise_floor_per_40MHz_dbc']:.1f} dBc", "-"],
        ["Twin residual: train-twin / eval-twin", f"{lv['train_twin']['adjacent_dbc']:.1f} / {lv['eval_twin']['adjacent_dbc']:.1f} dBc",
         f"{lv['train_twin']['inband_per_carrier_dbc']:.1f} / {lv['eval_twin']['inband_per_carrier_dbc']:.1f} dBc"],
        ["Best twin found: 2-twin ensemble + polynomial model of the residual",
         f"{lv['ensemble_plus_gmp_residual_model']['adjacent_dbc']:.1f} dBc",
         f"{lv['ensemble_plus_gmp_residual_model']['inband_per_carrier_dbc']:.1f} dBc"],
        ["Larger twins (48 units, 240-sample context, out-of-band-weighted loss)",
         f"{min(v['adjacent_dbc'] for v in ts.values()):.1f} to {max(v['adjacent_dbc'] for v in ts.values()):.1f} dBc",
         f"{min(v['inband_per_carrier_dbc'] for v in ts.values()):.1f} to {max(v['inband_per_carrier_dbc'] for v in ts.values()):.1f} dBc (worse)"],
    ], [86 * mm, 40 * mm, W - 126 * mm]))
    s.append(P("<b>Reading.</b> The residual behaves like noise. It is almost white in time, uncorrelated with the input, and "
               "splits equally into amplitude and phase error. Larger models, longer context and spectrally weighted training "
               "do not reduce it on held-out data. The two independent twins agree with each other about 6 dB better than "
               "either agrees with the data, so most of the residual is measurement-chain noise that cannot be predicted from "
               "the digital input. The twin used here is within about 1 dB of what this dataset allows."))
    s.append(P("Cross-checks against hardware", H2))
    s.append(table([
        ["Check", "Value"],
        ["No-DPD ACLR: this work vs hardware (OpenDPDv2 paper)", "-27.4 vs -28.3 dBc: the setup agrees within 0.9 dB"],
        ["Best neural DPD on real hardware (OpenDPDv2)", "-59.9 dBc ACPR, -42.1 dB EVM"],
    ], [86 * mm, W - 86 * mm]))
    s += subsection("Limitations", new_page=True)
    s += bullets([
        "On the measured PA, ACLR better than about -45 to -46 dBc and EVM better than about -43 to -44 dB cannot be resolved "
        "by any twin trained on this capture. The -48 dBc results therefore mean \"at least as good as the floor\". "
        "Cleaner data or hardware-in-the-loop testing is needed to go further.",
        "The physics PAs have exact ground truth and therefore no floor. The GaN-trap model is a representative stand-in for "
        "long-term memory that I built; it is not a measured device. Its 33-sample release is about 34 ns at 983 MS/s. Real GaN traps release over microseconds to milliseconds, far beyond the training window of any model here.",
        "The twins were learned at one drive level, so the measured-PA sweep stops at nominal drive.",
        "The key comparisons (section 4.3) were repeated over 3 seeds. The other experiments use one seed, so differences "
        "below about 1 dB there should not be over-read.",
        "DPDs raise the spectrum far from the carrier (beyond about 300 MHz) above the no-DPD level, because predistortion "
        "widens the drive signal. ACLR is unaffected, but a real transmitter needs DAC and observation bandwidth for it "
        "(here 983 MS/s, about 5x the signal bandwidth).",
        "dBm values for the physics PAs use an assumed scale (nominal = 41.2 dBm).",
        "The 3.5 % (-29.1 dB) EVM and -45 dBc ACLR lines are 3GPP base-station limits used as references, not a compliance test.",
    ])

    # ============ 6 usage
    s += section("6. How to use")
    s.append(P("6.1 Open the live dashboard", H2))
    s.append(P("No installation needed: open <b>https://neural-dpd-lab.streamlit.app</b> in any browser, including a phone. "
               "If the app has been idle, it takes about 30 s to wake up."))
    s.append(P("6.2 Run the dashboard locally", H2))
    s.append(P("Get the code from GitHub, then run:"))
    s.append(P("git clone https://github.com/every1320/neural-dpd-lab.git<br/>cd neural-dpd-lab<br/>"
               "pip install -r dashboard/requirements.txt<br/>streamlit run dashboard/app.py", CODE))
    s.append(P("The browser opens at http://localhost:8501. All scenarios are precomputed, so no training is needed and the "
               "dashboard uses only numpy, pandas, plotly and streamlit."))
    s.append(P("6.3 Dashboard tabs", H2))
    s.append(table([
        ["Tab", "What you can do"],
        ["Live linearisation", "Choose a PA, a DPD and a drive level. Compare EVM (dB), ACLR (dBc), output power (dBm), spectrum, "
                               "256QAM constellation and AM/AM / AM/PM against no DPD."],
        ["Power sweep", "EVM and ACLR vs output power (dBm) for every DPD, with 3GPP limit lines and the max-Pout table"],
        ["PA adaptation & data efficiency", "Pick a target PA and compare zero-shot, GMP, neural scratch and transfer vs number of samples"],
        ["Complexity", "ACLR or EVM vs FLOPs/sample for GMP, GRU and DGRU models of different sizes"],
        ["Method & caveats", "Pipeline, metric definitions and limitations"],
    ], [48 * mm, W - 48 * mm]))
    s.append(P("6.4 Reproduce every experiment", H2))
    s.append(P("bash run_all.sh", CODE))
    s.append(P("CPU only; several hours on a 2-core laptop. Each experiment (E01-E05 in experiments/) can also be run on its own. "
               "Results go to results/*.json and figures to figures/. README.md and this report are regenerated from the JSON, "
               "so no number is typed by hand."))

    s += subsection("6.5 Publish your own copy for free", new_page=True)
    s += bullets(["Push the project to a public GitHub repository.",
                  "In Streamlit Community Cloud, choose <b>New app</b>, select the repository, and set the main file to "
                  "dashboard/app.py.",
                  "The light dashboard/requirements.txt (no torch) is used, so the app starts quickly."])
    s.append(P("6.6 Project layout", H2))
    s.append(table([
        ["Folder", "Content"],
        ["ndpd/", "Library: data loading, metrics, OFDM probe, GRU/DGRU/GMP models, physics PAs, training, power calibration"],
        ["experiments/", "E01-E05 scripts, figure and dashboard-cache builders, README generator"],
        ["results/, figures/, models/", "JSON results, PNG figures, trained twins and DPDs (a few hundred kB)"],
        ["dashboard/", "Streamlit app and precomputed cache"],
        ["data/", "OpenDPD measured datasets (Apache-2.0 licence text and source commit included)"],
        ["docs/", "This report, its build scripts and the README template"],
    ], [46 * mm, W - 46 * mm]))

    # ============ 7 next steps
    s.append(P("7. Next steps", H2))
    s += bullets([
        "Hardware-in-the-loop validation (signal generator, PA and analyser), or a lower-noise capture, to get past the "
        "dataset's resolution floor",
        "Multi-seed statistics for every experiment, not only the key comparisons",
        "A twin trained across several drive levels, to extend the measured sweep past nominal drive",
        "Fixed-point quantisation of the GRU-8 DPD for an FPGA/DFE cost estimate",
    ])
    s.append(Spacer(1, 14))
    s.append(P("Credits: measured PA data from OpenDPD (Wu, Gao et al., TU Delft; Apache-2.0); PA specifications from the "
               "OpenDPDv2 paper (arXiv:2507.06849). All code is an independent implementation. Code licence: MIT.", NOTE))

    doc = Doc(OUT, pagesize=A4, leftMargin=M, rightMargin=M, topMargin=20 * mm, bottomMargin=22 * mm,
              title="Neural DPD Lab - Report", author="Jaeyoung Kim")
    frame = Frame(M, 22 * mm, W, A4[1] - 42 * mm, id="f")
    doc.addPageTemplates([PageTemplate("cover", [frame], onPage=cover), PageTemplate("body", [frame], onPage=decorate)])
    doc.multiBuild(s)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
