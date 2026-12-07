"""Training routines: PA twin, end-to-end neural DPD, GMP indirect learning."""
import copy
import time

import numpy as np
import torch

from .models import GMP, c2t, dac_limit, run_seq
from .metrics import nmse_db

torch.set_num_threads(int(__import__("os").environ.get("NDPD_THREADS", "2")))

FRAME, STRIDE, WARMUP = 120, 60, 10


def frames(x, T=FRAME, stride=STRIDE):
    t = c2t(x)
    idx = list(range(0, len(x) - T + 1, stride)) or [0]
    if len(x) < T:
        return t[None]
    return torch.stack([t[i:i + T] for i in idx])


def _fit(model, loss_fn, Xtr, epochs, lr, bs, val_fn=None, patience=None, verbose=False):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr * 0.05)
    best, best_state, bad = np.inf, copy.deepcopy(model.state_dict()), 0
    g = torch.Generator().manual_seed(0)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr[0]), generator=g)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(*[t[b] for t in Xtr])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if val_fn is not None and (ep % 5 == 4 or ep == epochs - 1):
            v = val_fn()
            if verbose:
                print(f"  ep {ep+1:4d} val {v:.2f} dB", flush=True)
            if v < best - 0.01:
                best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if patience and bad >= patience:
                    break
    model.load_state_dict(best_state)
    return best


def _oob_mask(T, fs, bw):
    f = np.fft.fftfreq(T, 1 / fs)
    return torch.tensor((np.abs(f) > bw / 2).astype(np.float32))


def train_twin(model, x_tr, y_tr, x_val=None, y_val=None, epochs=200, lr=3e-3, bs=32,
               verbose=False, patience=8, frame=FRAME, warmup=WARMUP, oob_weight=0.0, fs=None, bw=None):
    """Behavioural PA model: x -> y (y already gain-normalised).

    oob_weight > 0 adds a frequency-domain term that up-weights the residual outside the
    signal band (|f| > bw/2): the adjacent-channel error is what ACLR grading depends on.
    """
    X, Y = frames(x_tr, frame, frame // 2), frames(y_tr, frame, frame // 2)
    bs = max(4, min(bs, len(X) // 4 or 1))
    mask = _oob_mask(frame - warmup, fs, bw) if oob_weight > 0 else None

    def loss_fn(xb, yb):
        r = model(xb)[:, warmup:] - yb[:, warmup:]
        loss = torch.mean(r ** 2)
        if mask is not None:
            R = torch.fft.fft(torch.complex(r[..., 0], r[..., 1]), dim=-1) / r.shape[1] ** 0.5
            loss = loss + oob_weight * torch.mean(R.abs() ** 2 * mask)
        return loss

    val_fn = None
    if x_val is not None:
        val_fn = lambda: nmse_db(run_seq(model, x_val), y_val)
    t0 = time.time()
    best = _fit(model, loss_fn, (X, Y), epochs, lr, bs, val_fn, patience, verbose)
    return {"val_nmse_db": float(best), "train_s": time.time() - t0}


def train_dpd(dpd, pa_torch, x_tr, x_val=None, pa_val=None, limit=1.0, epochs=150, lr=3e-3,
              bs=32, verbose=False, patience=8):
    """End-to-end DPD learning through a frozen differentiable PA: min |PA(clip(DPD(x))) - x|^2."""
    X = frames(x_tr)
    bs = max(4, min(bs, len(X) // 4 or 1))

    def loss_fn(xb):
        u = dac_limit(dpd(xb), limit)
        return torch.mean((pa_torch(u)[:, WARMUP:] - xb[:, WARMUP:]) ** 2)

    val_fn = None
    if x_val is not None:
        pa_eval = pa_val
        val_fn = lambda: nmse_db(pa_eval(dac_limit(run_seq(dpd, x_val), limit)), x_val)
    t0 = time.time()
    best = _fit(dpd, loss_fn, (X,), epochs, lr, bs, val_fn, patience, verbose)
    return {"val_nmse_db": float(best), "train_s": time.time() - t0}


def gmp_ila(x_meas, y_meas, pa_numpy=None, x_val=None, limit=1.0, iters=3, **gmp_kw):
    """Indirect learning: fit post-inverse y->x; optionally iterate through a PA model.

    Iteration 1 uses only the measured pair (x_meas, y_meas). Further iterations
    re-capture through `pa_numpy` (the same model the neural DPD uses), keeping the
    best iteration on validation.
    """
    g = GMP(**gmp_kw).fit(y_meas, x_meas)
    if pa_numpy is None or iters <= 1:
        return g, None
    best, best_g = np.inf, g
    if x_val is not None:
        best = nmse_db(pa_numpy(dac_limit(g(x_val), limit)), x_val)
    for it in range(1, iters):
        u = dac_limit(g(x_meas), limit)
        y = pa_numpy(u)
        g = GMP(**gmp_kw).fit(y, u)
        if x_val is not None:
            v = nmse_db(pa_numpy(dac_limit(g(x_val), limit)), x_val)
            if v < best:
                best, best_g = v, g
    return best_g, best
