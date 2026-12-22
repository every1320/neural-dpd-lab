# Neural DPD Lab

[![Open the live dashboard](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://neural-dpd-lab.streamlit.app) [![tests](https://github.com/every1320/neural-dpd-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/every1320/neural-dpd-lab/actions/workflows/tests.yml)

**Live demo:** <https://neural-dpd-lab.streamlit.app>. Pick a PA, a DPD and a drive level, and watch the spectrum, constellation, EVM and ACLR change. No install needed. A sleeping app takes about 30 s to wake up.

**Full write-up:** [Neural DPD Lab report (PDF, 21 pages)](docs/Neural_DPD_Lab_Report.pdf).

**Neural-network digital predistortion (DPD) for 200 MHz wideband power amplifiers, benchmarked against the industry-standard GMP on measured PA data and on physics-based PAs with known ground truth.**

The goal is not to show that a neural network can do DPD. The goal is to find out **where AI actually beats classical DPD, by how much, and at what compute cost**. The answers come from experiments, not claims, and the results include cases where the classical method wins.

![Power sweep](figures/power_sweep.png)

---

## Key results

| Question | Result |
|---|---|
| **Can a neural net model a real PA better than GMP?** | Yes. On held-out **measured** APA_200MHz data, the neural twin (DGRU-24, 2.9 k params) reaches **-37.7 dB NMSE** vs **-30.9 dB** for GMP, about 7 dB more accurate. |
| **Does neural DPD beat GMP on the measured GaN Doherty PA?** | **This setup cannot tell.** At 41.2 dBm average output, ACLR goes from -27.4 dBc to **-48.2 (GMP) / -48.9 dBc (DGRU-16)** and EVM from -24.8 dB to **-44.4 dB for both**. Both sit at the resolution limit of this dataset. Its measurement noise caps any twin at about -46 dBc in the adjacent channel and -44 dB in-band; the twin used here is within 1 dB of that ([details](#evaluation-resolution-on-measured-data)). On real hardware, the dataset authors report -59.9 dBc with a neural DPD. |
| **What about a PA with long-term memory (GaN charge trapping)?** | **Neural DPD wins** (physics model, exact ground truth). EVM: -21.9 dB (no DPD), **-22.9 dB (GMP)**, **-33.1 dB (GRU-16)**. ACLR: -25.7, **-30.7**, **-36.8 dBc**. A GMP extended with envelope terms as long as the trap release narrows the gap to -33.8 dBc and -28.5 dB EVM ([E04b](#e04b-gmp-with-long-memory-terms)). |
| **What does that mean for output power?** | The 256QAM limit is 3.5 % (-29.1 dB) EVM. On the GaN-trap PA, it is met up to **36.1 dBm without DPD, 38.4 dBm with GMP and 41.0 dBm with the neural DPD** (assumed dBm scale). That is **+4.9 dB over no DPD, +2.7 dB over the default GMP** and +0.9 dB over the best long-memory GMP (40.1 dBm, at twice the FLOPs). On the measured PA, every DPD meets the limit over the whole measured range, up to 41.1 dBm, while without DPD it is met only up to 38.0 dBm. |
| **Is that a fair and stable result?** | Yes. Training GMP end-to-end with the same method as the neural DPD improves it by only 1.1 dB, to -31.8 dBc. Over 3 seeds GRU-16 gives RESULT_TRAP_SEEDS, so the gap stays at about 5 dB. |
| **Can GMP close the gap with more coefficients?** | **Partly, if the coefficients are spent on memory.** On the GaN-trap PA, more order and short lags do not help: GMP stays between -30 and -31.5 dBc from 20 to 432 parameters. Lagging envelope terms up to 32 samples reach -32.7 dBc at 700 FLOPs/sample, and up to 64 samples -33.8 dBc at 2,030. A **GRU-8 with 716 FLOPs/sample** still does better, at **-35.5 dBc**. On the measured APA, the opposite holds: GMP reaches the -45 dBc resolution floor at 140 FLOPs/sample (-45.6 dBc), while the smallest neural model to get there (DGRU-8) needs 924. |
| **Can a trained DPD be reused on another PA with few measurements?** | **Yes, for a similar PA.** On a second capture of the same PA under different operating conditions (APA_200MHz_b), fine-tuning with **1,000 samples (2 % of the data)** reaches **-43.3 dBc**. Neural-from-scratch gets -38.3 dBc and GMP -42.8 dBc with the same samples. With 5,000 samples, transfer reaches -44.8 dBc, which is at the resolution floor. For a very different PA (GaN-trap, digital PA) the source model gives no head start, and transfer only matches training from scratch. |

All neural results are scored on a **different** PA model from the one they were trained through: an independent eval-twin for measured data, and the exact model for physics PAs. See [How it is evaluated](#how-it-is-evaluated).

---

## Why this project

PAs are most efficient near saturation, which is also where they are most nonlinear. DPD is what lets a 5G/6G transmitter run there. Classical DPD (memory polynomial / GMP) is fitted by least squares and works well when the PA behaves like a short-memory polynomial. Modern GaN and Doherty PAs, 200 MHz+ bandwidths and multi-band operation break that assumption. Neural DPD is the main research direction for this problem, but published comparisons often hide where it does *not* help.

## Test setup and power levels

| Item | Value |
|---|---|
| Measured PA (APA_200MHz) | 3.5 GHz GaN Doherty, Ampleon AR211132 evaluation board |
| Operating point of the capture | **41.2 dBm average output power** (about 13 W); P1dB 46.5 dBm, P3dB 50 dBm |
| Signal | LTE TM3.1a, 5 x 40 MHz = 200 MHz, 256QAM, PAPR 10 dB, 983.04 MS/s |
| Source | OpenDPDv2 paper (Wu et al., arXiv:2507.06849), which published this dataset |

The I/Q files are normalised (peak amplitude = 1), so they carry no absolute power. Output power in dBm is therefore anchored to the published 41.2 dBm at nominal drive. A drive change of *n* dB moves the output by about *n* dB, minus compression.

This is a base-station-class PA, not a 10-20 dBm handset or mmWave front-end PA. The **physics PAs have no physical scale**. They are mapped to the same 41.2 dBm nominal point only so that all plots share one x-axis, and every such plot says so.

## What is in here

| Piece | What it does |
|---|---|
| **PA digital twin** | Small GRU networks learn each PA from measured I/Q. They are used to train DPDs end-to-end and to run virtual drive sweeps. |
| **Neural DPD** | GRU / DGRU predistorters trained through the frozen twin (minimise \|PA(DPD(x)) - x\|^2), with a hard DAC full-scale clip in the loop. |
| **Classical baseline** | Generalised memory polynomial (Morgan et al.), least squares, indirect learning with up to 3 ILA iterations, 6 model sizes. |
| **Physics PAs** | Wiener-Hammerstein models (Rapp AM/AM, Saleh-type AM/PM, FIR memory), with an optional GaN charge-trapping state. They give exact ground truth at any drive level. |
| **256QAM probe** | A 5 x 40 MHz OFDM waveform (983.04 MS/s, PAPR 10 dB) with the same carrier plan as the measured signal, so EVM is *demodulated* with a receiver-style equaliser. |
| **Dashboard** | A Streamlit app: pick a PA, a DPD and a drive level, and see the spectrum, constellation, AM/AM, AM/PM, EVM and ACLR. It also shows every experiment. |

## Experiments

| ID | Experiment | Script |
|---|---|---|
| E01 | PA twins: neural vs GMP behavioural modelling | `experiments/e01_pa_twins.py` |
| E02 | DPD baselines at nominal drive: none / GMP / GRU-16 / DGRU-16 | `experiments/e02_dpd_baselines.py` |
| E03 | Drive sweep: Pout vs EVM and ACLR, DPD trained once at nominal | `experiments/e03_power_sweep.py` |
| E04 | Complexity vs performance (Pareto) | `experiments/e04_complexity.py` |
| E04b | GMP with long-memory terms: is the gap on the GaN-trap PA only missing memory? | `experiments/e04b_long_memory_gmp.py` |
| E02b | Fairness and seed spread: GMP trained end-to-end like the neural DPD; GRU-16 over 3 seeds | `experiments/e02b_fairness_seeds.py` |
| E05 | PA adaptation and data efficiency: zero-shot, GMP(N), neural scratch(N), neural transfer(N) | `experiments/e05_pa_adaptation.py`, `e05b_transfer_equal_budget.py` |
| E06 | Measurement noise floor and how much of the twin residual is still learnable | `experiments/e06_noise_floor.py`, `e01b_twin_search.py` |

### E02: Nominal drive

ACLR and NMSE are measured on the held-out LTE TM3.1a test split. EVM is measured on the 256QAM probe (see *What is in here*).

| PA | Method | ACLR (dBc) | EVM (dB) | EVM (%) | NMSE (dB) | Params | FLOPs/sample |
|---|---|---|---|---|---|---|---|
RESULTS_E02

### E02b: Is the comparison fair, and is it stable?

In E02, GMP is fitted by indirect learning while the neural DPDs are trained end-to-end through the twin. To separate *model class* from *learning method*, the same GMP is also trained end-to-end (GMP-E2E, initialised from the ILA solution). GRU-16 is retrained with three seeds.

RESULTS_E02B

### E03: Drive sweep

DPDs are trained once at nominal drive and reused unchanged at every level, as a fixed DPD would be in the field.

RESULTS_E03

![Spectrum](figures/spectrum_PHY-GaN-Trap.png)
![Constellation](figures/constellation_PHY-GaN-Trap.png)
![Constellation APA](figures/constellation_APA_200MHz.png)

### E04: Complexity vs performance

![Complexity trap](figures/complexity_PHY-GaN-Trap.png)
![Complexity APA](figures/complexity_APA_200MHz.png)

RESULTS_E04

### E04b: GMP with long-memory terms

The GMP sizes in E04 look back at most about 8 samples, but the trapping state of PHY-GaN-Trap releases over about 33 samples. That handicaps the classical side, so E04b gives a small GMP extra terms `x(n)·|x(n-m)|^k` with long lags m. It stays linear in its coefficients and is fitted by the same indirect learning.

RESULTS_4LONG

What this shows:

- Long memory is what GMP was missing, not order. The ACLR gap to GRU-16 shrinks from 6 dB to 3 dB, and the gap in EVM-limited output power from 2.7 dB to 0.9 dB.
- The neural DPD still wins, and at much lower cost: GRU-8 needs 716 FLOPs/sample for a result that no GMP here reaches at 4,256.
- On the measured PA the long lags do not help (no better than -46.3 dBc, against -48.2 dBc for the default GMP), so there is no sign of this kind of memory in that capture.

### PA adaptation and data efficiency

A DPD trained on APA_200MHz is moved to a new PA. The arms are:

- *Zero-shot*: the source DPD is used as-is.
- *Scratch*: twin and DPD are learned from N new measurements only.
- *Transfer*: the source twin and DPD are fine-tuned on the same N measurements, with the same training budget as scratch.
- *GMP*: least squares on the same N measurements.

![Adaptation](figures/adaptation.png)

RESULTS_E05

What this shows:

- **Similar PA (APA_200MHz_b):** prior knowledge pays off. Transfer beats scratch by 5 dB at 1,000 samples, well above the about -45 dBc resolution floor. Its lead over GMP (0.5 to 2.8 dB) is small, and close to the floor, so it is suggestive rather than proven. Scratch is the most data-hungry, which is the usual price of a neural model.
- **Different PA (PHY-GaN-Trap):** zero-shot is *worse* than no DPD (-22.1 vs -25.7 dBc), and transfer only matches scratch. With 5,000 samples, the neural models already beat GMP, because this GMP has no terms long enough for the trapping memory.
- **Digital PA (DPA_200MHz):** no method gets past about -31 dBc. This PA, at this sample rate, is limited by something none of these models captures. The twins themselves only reach -34 dB NMSE.
- An earlier version of this experiment gave the transfer arm a shorter, cheaper fine-tune. That made transfer look worse than scratch. Those numbers are kept in `results/e05_adaptation.json` as `NN_transfer_short`; the table above uses an equal training budget.

---

## Evaluation resolution on measured data

A learned twin can only grade a DPD as finely as it models the PA, and it can only model what is predictable in the measurement. E06 (`experiments/e06_noise_floor.py`) measures both limits.

![Noise floor](figures/noise_floor.png)

| Check (APA_200MHz, held-out data) | Adjacent channel | In-band, per carrier |
|---|---|---|
| Measured output, 440-480 MHz from carrier (no PA content left; pure measurement noise) | -47.9 dBc | - |
| Twin residual, train-twin / eval-twin | -44.7 / -45.4 dBc | -42.4 / -42.7 dBc |
| Best twin found: 2-twin ensemble + polynomial model of the residual (validation) | -46.0 dBc | -44.1 dBc |
| Larger twins (48 hidden units, 240-sample context, out-of-band-weighted loss) | -44.5 to -45.8 dBc | -36.9 to -40.0 dBc (worse) |
| Train-twin vs eval-twin disagreement | -51.6 dBc | -48.3 dBc |

What this shows:

- The residual is noise-like. It is almost white in time (autocorrelation 0.07 at a 2-sample lag), uncorrelated with the input (below 0.05), and splits equally into amplitude and phase parts.
- Larger models, longer context and spectrally weighted training do not reduce it on held-out data. The best combination gains only 0.6 dB in the adjacent channel and 1.3 dB in-band.
- The two independent twins agree with each other 6 dB better than either agrees with the data, so most of the residual is common to both: noise in the measurement chain (signal source and receiver), shaped by the signal band. It cannot be predicted from the digital input.

**Conclusion:** the twin is within about 1 dB of what this dataset allows. On the measured PA, ACLR better than about **-45 to -46 dBc** and EVM better than about **-43 to -44 dB** cannot be resolved by any twin trained on this capture. Both limits are shaded in the figures. The -48 dBc DPD results therefore mean "at least as good as the floor". Resolving more needs cleaner data or hardware-in-the-loop measurement. On real hardware, the dataset authors report -59.9 dBc with a neural DPD.

Cross-checks against hardware:

| Check | Value |
|---|---|
| No-DPD ACLR: this work vs hardware measurement in OpenDPDv2 | -27.4 vs -28.3 dBc (0.9 dB apart, which validates the setup) |
| Best neural DPD on real hardware (OpenDPDv2, TRes-DeltaGRU) | -59.9 dBc ACPR, -42.1 dB EVM |

## How it is evaluated

- **No self-grading.** DPDs are trained through a *train-twin* (DGRU-24, seed 0) and scored on a different model:
  - measured PAs are scored on an *eval-twin* (GRU-40, seed 1). The two twins agree to -45.6 dB NMSE, and each matches held-out measurements to about -38 dB;
  - physics PAs are scored on the exact equations.
- **Physics PAs validate the method.** On PHY-GaN, the twin-trained neural DPD scores -52.5 dBc on the *true* PA, so training through a learned twin transfers to the real device.
- **Metrics.**
  - ACLR is the worst side, measured on one 40 MHz channel next to the 200 MHz block, relative to the strongest carrier (OpenDPD definition).
  - EVM is demodulated 256QAM after per-subcarrier equalisation (channel estimate smoothed over 6 MHz), so the PA's linear frequency response is not counted as distortion.
  - NMSE is in the time domain.
- **Realistic constraints.** The DAC full scale equals the largest measured input amplitude, so the DPD cannot request more drive than the hardware has.

## Honest caveats

- Measured-PA numbers are graded on a learned eval-twin, not on hardware. Below about -45 dBc ACLR the twin cannot resolve differences (see [Evaluation resolution](#evaluation-resolution-on-measured-data)).
- dBm values for the physics PAs use an assumed scale (nominal = 41.2 dBm), chosen to match the measured PA.
- The key comparisons (E02b) were repeated over 3 seeds. The other experiments use a single seed, so differences below about 1 dB there should not be over-read.
- DPDs raise the spectrum far from the carrier (beyond about 300 MHz) above the no-DPD level, because predistortion widens the drive signal. ACLR is not affected, but a real transmitter needs the DAC and observation bandwidth for it (here 983 MS/s, about 5x the signal bandwidth).
- The twins were learned at one drive level. The measured-PA sweep therefore stops at nominal drive, because higher drive would be extrapolation. Overdrive is studied on the physics PA.
- The GaN-trap PA is a model I built to represent long-term memory (fast capture, about 33-sample release). It is a stand-in for a class of real effects, not a measured device. At 983 MS/s, 33 samples are only about 34 ns. Real GaN traps release over microseconds to milliseconds, far beyond the training window of any model here, so this result should not be read as "a GRU fixes real trapping". On the plain PHY-GaN model, which is polynomial-like with short memory, **GMP beats the neural DPD** (-57.2 vs -53.2 dBc).
- The 3.5 % (-29.1 dB) EVM and -45 dBc ACLR lines are 3GPP base-station limits used as references, not a compliance test.

## Run it

```bash
git clone https://github.com/every1320/neural-dpd-lab.git
cd neural-dpd-lab
pip install -r requirements.txt
bash run_all.sh                       # all experiments, CPU only (a few hours on 2 cores)
streamlit run dashboard/app.py        # dashboard (uses precomputed cache, no torch needed)
```

The dashboard is deployed at <https://neural-dpd-lab.streamlit.app>. To publish your own copy for free, push the repository to GitHub, open Streamlit Community Cloud, choose **New app**, and select `dashboard/app.py`. Its light `dashboard/requirements.txt` (numpy, pandas, plotly, streamlit) is used, so torch is not installed on the server.

## Repository layout

```
ndpd/            library: data loading, metrics, OFDM probe, models (GRU/DGRU/GMP), physics PAs, training
experiments/     E01-E06 scripts, figure and dashboard-cache builders
results/         JSON results of every experiment
figures/         README figures
models/          trained twins and DPDs (a few hundred kB)
dashboard/       Streamlit app + precomputed cache
docs/            PDF report and the scripts that build it
tests/           metrics, GMP, stored results and dashboard (python -m pytest -q)
data/            measured PA datasets from OpenDPD (Apache-2.0)
```

## How AI was used

The code and most of the text were written with an AI coding assistant (Claude). My part was:

- choosing the topic and setting the requirements and specifications
- setting the PA test and evaluation conditions from my hands-on RF experience
- reviewing the results and deciding what to change
- running and testing the experiments and the dashboard

## Credits and licence

- **Code and documentation:** MIT License (see `LICENSE`), Copyright (c) 2026 Jaeyoung Kim.
- **Measured PA datasets** (`data/`): from [OpenDPD](https://github.com/lab-emi/OpenDPD) (TU Delft), Apache License 2.0. The licence text is in `data/LICENSE_OpenDPD_Apache-2.0.txt` and the source commit in `data/SOURCE_COMMIT.txt`. The files are unmodified.
- **PA specifications** (41.2 dBm, P1dB, P3dB, hardware ACPR): OpenDPDv2 paper.
- All code here is an independent implementation; no OpenDPD code is used.

If you use the data, please cite the OpenDPD authors:

```bibtex
@INPROCEEDINGS{Wu2024ISCAS,
  author={Wu, Yizhuo and Singh, Gagan Deep and Beikmirza, Mohammadreza and de Vreede, Leo C. N. and Alavi, Morteza and Gao, Chang},
  booktitle={2024 IEEE International Symposium on Circuits and Systems (ISCAS)},
  title={OpenDPD: An Open-Source End-to-End Learning \& Benchmarking Framework for Wideband Power Amplifier Modeling and Digital Pre-Distortion},
  year={2024},
  pages={1-5},
  doi={10.1109/ISCAS58744.2024.10558162}}

@misc{Wu2025OpenDPDv2,
  author={Wu, Yizhuo and Li, Ang and Gao, Chang},
  title={OpenDPDv2: A Unified Learning and Optimization Framework for Neural Network Digital Predistortion},
  year={2025},
  eprint={2507.06849},
  archivePrefix={arXiv}}
```
