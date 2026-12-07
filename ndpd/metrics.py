"""Linearity metrics: NMSE, ACLR, frequency-domain EVM, PSD."""
import numpy as np
from scipy.signal import welch


def nmse_db(pred, ref):
    return 10 * np.log10(np.mean(np.abs(pred - ref) ** 2) / np.mean(np.abs(ref) ** 2))


def psd(x, fs, nperseg=4096):
    f, p = welch(x, fs=fs, nperseg=min(nperseg, len(x)), return_onesided=False,
                 scaling="spectrum", window="hann")
    i = np.argsort(f)
    return f[i], p[i]


def aclr_db(y, fs, bw_main, bw_sub, nperseg=4096):
    """Worst-side ACLR (dBc), OpenDPD-style definition.

    Adjacent channel = one sub-channel bandwidth immediately outside the main
    channel; reference = strongest in-band sub-channel.
    """
    f, p = psd(y, fs, nperseg)
    n_sub = int(round(bw_main / bw_sub))
    edges = -bw_main / 2 + bw_sub * np.arange(n_sub + 1)
    sub_pw = [p[(f >= edges[k]) & (f < edges[k + 1])].sum() for k in range(n_sub)]
    ref = max(sub_pw)
    left = p[(f >= -bw_main / 2 - bw_sub) & (f < -bw_main / 2)].sum()
    right = p[(f > bw_main / 2) & (f <= bw_main / 2 + bw_sub)].sum()
    return 10 * np.log10(max(left, right) / ref)


def evm_fd_pct(y, x, fs, bw_main, nfft=4096, eq_window=25):
    """In-band frequency-domain EVM (%) of y against reference x.

    The signal is cut into nfft blocks; only in-band FFT bins count. A per-bin
    channel estimate (averaged over blocks, smoothed over `eq_window` bins) is
    removed first, so linear frequency response is not counted as distortion -
    the same thing a receiver equaliser does.
    """
    n = (len(x) // nfft) * nfft
    X = np.fft.fft(x[:n].reshape(-1, nfft), axis=1)
    Y = np.fft.fft(y[:n].reshape(-1, nfft), axis=1)
    f = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))
    X, Y = np.fft.fftshift(X, axes=1), np.fft.fftshift(Y, axes=1)
    m = np.abs(f) < bw_main / 2
    Xm, Ym = X[:, m], Y[:, m]
    w = np.abs(Xm) ** 2
    H = np.sum(Ym * np.conj(Xm), 0) / np.maximum(np.sum(w, 0), 1e-30)
    k = np.ones(eq_window) / eq_window
    sm = lambda v: np.convolve(np.pad(v, (eq_window // 2, eq_window - 1 - eq_window // 2), mode="edge"), k, "valid")
    H = sm(H.real) + 1j * sm(H.imag)
    return 100 * np.sqrt(np.sum(np.abs(Ym / H - Xm) ** 2) / np.sum(np.abs(Xm) ** 2))


def all_metrics(y, x, fs, spec):
    bw_main, bw_sub = spec["bw_main_ch"], spec["bw_sub_ch"]
    return {
        "nmse_db": float(nmse_db(y, x)),
        "aclr_dbc": float(aclr_db(y, fs, bw_main, bw_sub)),
        "evm_fd_pct": float(evm_fd_pct(y, x, fs, bw_main)),
    }
