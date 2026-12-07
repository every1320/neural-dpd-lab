"""256QAM multi-carrier OFDM probe signal with true demodulated EVM.

The measured datasets do not ship the QAM symbols in a form that is easy to
demodulate on short test splits, so a probe waveform with the same sampling
rate, bandwidth and carrier plan as APA_200MHz (5 x 40 MHz carriers, 200 MHz,
PAPR ~10 dB) is generated here. Because we know the transmitted symbols, we
can demodulate the PA output and compute a real constellation EVM.
"""
import numpy as np

FS = 983.04e6
NFFT = 4096           # SCS = 240 kHz
CP = 288
CARRIER_OFFSETS_HZ = [-80e6, -40e6, 0.0, 40e6, 80e6]
HALF_SC = 75          # 150 subcarriers (36 MHz) per 40 MHz carrier


def _active_bins():
    scs = FS / NFFT
    bins = []
    for fc in CARRIER_OFFSETS_HZ:
        c = int(round(fc / scs))
        for k in range(-HALF_SC, HALF_SC + 1):
            if c + k == 0:
                continue  # skip DC
            bins.append((c + k) % NFFT)
    return np.array(sorted(set(bins)))


ACTIVE = _active_bins()


def qam256(n, rng):
    lv = np.arange(-15, 16, 2)
    s = rng.choice(lv, n) + 1j * rng.choice(lv, n)
    return s / np.sqrt(170.0)


def make_probe(n_sym=20, papr_db=10.0, seed=7):
    """Return (x, symbols) with peak |x| = 1."""
    rng = np.random.default_rng(seed)
    syms = qam256(n_sym * len(ACTIVE), rng).reshape(n_sym, len(ACTIVE))
    blocks = []
    for s in syms:
        F = np.zeros(NFFT, complex)
        F[ACTIVE] = s
        t = np.fft.ifft(F)
        blocks.append(t)
    # iterative clip-and-filter in the frequency domain to reach target PAPR
    for _ in range(4):
        for i, t in enumerate(blocks):
            rms = np.sqrt(np.mean(np.abs(np.concatenate(blocks)) ** 2))
            a = rms * 10 ** (papr_db / 20)
            mag = np.abs(t)
            t = np.where(mag > a, t * a / np.maximum(mag, 1e-30), t)
            F = np.fft.fft(t)
            G = np.zeros(NFFT, complex)
            G[ACTIVE] = F[ACTIVE]
            blocks[i] = np.fft.ifft(G)
    x = np.concatenate([np.concatenate([t[-CP:], t]) for t in blocks])
    # remove CP-boundary spectral splatter so the clean probe has a clean spectrum
    F = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / FS)
    F[np.abs(f) > 99e6] = 0
    x = np.fft.ifft(F)
    x = x / np.max(np.abs(x))
    ref_syms = demod_raw(x)  # reference = what the clean input carries
    return x, ref_syms


def demod_raw(y):
    L = NFFT + CP
    n_sym = len(y) // L
    out = []
    for i in range(n_sym):
        blk = y[i * L + CP:(i + 1) * L]
        out.append(np.fft.fft(blk)[ACTIVE])
    return np.array(out)


def _smooth(v, w):
    k = np.ones(w) / w
    pad = np.pad(v, (w // 2, w - 1 - w // 2), mode="edge")
    return np.convolve(pad, k, mode="valid")


def evm(y, ref_syms, eq_window=25):
    """Demodulated EVM (%) after per-subcarrier equalisation, as a real receiver would do.

    The channel H[k] = mean_symbols(R/X) is smoothed over `eq_window` subcarriers (~6 MHz),
    so the PA's *linear* frequency response is removed but nonlinear distortion is not.
    Returns (evm, equalised symbols normalised to unit RMS).
    """
    r = demod_raw(y)
    H = np.mean(r / ref_syms, axis=0)
    H = _smooth(H.real, eq_window) + 1j * _smooth(H.imag, eq_window)
    req = r / H
    e = req - ref_syms
    ev = 100 * np.sqrt(np.sum(np.abs(e) ** 2) / np.sum(np.abs(ref_syms) ** 2))
    norm = np.sqrt(np.mean(np.abs(ref_syms) ** 2))
    return float(ev), req / norm
