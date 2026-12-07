"""Neural PA/DPD models (PyTorch) and the classical GMP model (NumPy, least squares)."""
import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# Neural models
# --------------------------------------------------------------------------
def features(z):
    """z: (B, T, 2) real I/Q -> (B, T, 4) [I, Q, |x|, |x|^3]."""
    a = torch.sqrt(z[..., 0:1] ** 2 + z[..., 1:2] ** 2 + 1e-12)
    return torch.cat([z, a, a ** 3], dim=-1)


class GRUNet(nn.Module):
    """GRU on amplitude-augmented I/Q with a linear residual path.

    out = x + FC(GRU(features(x)))       (dense=False)
    out = x + FC2(tanh(FC1([h, feat])))  (dense=True, 'DGRU-style')
    """

    def __init__(self, hidden=16, dense=False, fc_hidden=None):
        super().__init__()
        self.hidden, self.dense = hidden, dense
        self.gru = nn.GRU(4, hidden, batch_first=True)
        if dense:
            fh = fc_hidden or hidden
            self.fc1 = nn.Linear(hidden + 4, fh)
            self.fc2 = nn.Linear(fh, 2)
        else:
            self.fc = nn.Linear(hidden, 2)

    def forward(self, z, h0=None):
        f = features(z)
        h, hn = self.gru(f, h0)
        if self.dense:
            r = self.fc2(torch.tanh(self.fc1(torch.cat([h, f], dim=-1))))
        else:
            r = self.fc(h)
        return z + r

    @property
    def name(self):
        return f"{'DGRU' if self.dense else 'GRU'}-{self.hidden}"


class Ensemble(nn.Module):
    """Average of several twins: reduces the variance part of the model error."""

    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, z, h0=None):
        return torch.stack([m(z) for m in self.members]).mean(0)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def flops_per_sample(m):
    """Approximate real multiply-accumulate count per output sample (x2 = FLOPs)."""
    H, I = m.hidden, 4
    gru = 3 * (I * H + H * H) + 6 * H          # gate matmuls + elementwise
    feat = 6
    if m.dense:
        fh = m.fc1.out_features
        head = (H + 4) * fh + fh * 2 + fh
    else:
        head = H * 2
    return int(2 * (gru + feat + head))


# --------------------------------------------------------------------------
# GMP (generalised memory polynomial), least-squares
# --------------------------------------------------------------------------
class GMP:
    """Morgan et al. GMP: aligned terms (Ka, La) + lagging/leading cross terms (Kb, Lb, Mb)."""

    def __init__(self, Ka=7, La=4, Kb=3, Lb=2, Mb=2, reg=1e-6):
        self.Ka, self.La, self.Kb, self.Lb, self.Mb, self.reg = Ka, La, Kb, Lb, Mb, reg
        self.coef = None

    @staticmethod
    def _delay(x, d):
        if d == 0:
            return x
        out = np.zeros_like(x)
        if d > 0:
            out[d:] = x[:-d]
        else:
            out[:d] = x[-d:]
        return out

    def basis(self, x):
        cols = []
        a = np.abs(x)
        for l in range(self.La):
            xl = self._delay(x, l)
            al = np.abs(xl)
            for k in range(self.Ka):
                cols.append(xl * al ** k)
        for l in range(self.Lb):
            xl = self._delay(x, l)
            for m in range(1, self.Mb + 1):
                for sgn in (+1, -1):
                    am = np.abs(self._delay(x, l + sgn * m))
                    for k in range(1, self.Kb + 1):
                        cols.append(xl * am ** k)
        return np.stack(cols, axis=1)

    def fit(self, x_in, y_target):
        P = self.basis(x_in)
        A = P.conj().T @ P
        A += self.reg * np.trace(A).real / A.shape[0] * np.eye(A.shape[0])
        self.coef = np.linalg.solve(A, P.conj().T @ y_target)
        return self

    def __call__(self, x):
        return self.basis(x) @ self.coef

    @property
    def n_coef(self):
        return self.Ka * self.La + self.Lb * self.Mb * 2 * self.Kb

    @property
    def n_params(self):
        return 2 * self.n_coef  # real parameters

    @property
    def flops_per_sample(self):
        # basis generation (~3 FLOP per |x|^k term reuse) + complex MAC (8 FLOPs) per coefficient
        return int(8 * self.n_coef + 6 * self.n_coef)

    @property
    def name(self):
        return f"GMP(Ka{self.Ka},La{self.La},Kb{self.Kb},Lb{self.Lb},Mb{self.Mb})"


class GMPTorch(nn.Module):
    """GMP DPD as a torch module, so it can be trained end-to-end through the twin exactly like
    the neural DPDs (same loss, same optimiser, same DAC clip). This separates the effect of the
    *model class* from the effect of the *learning method* (ILA vs end-to-end)."""

    def __init__(self, gmp: GMP):
        super().__init__()
        self.cfg = dict(Ka=gmp.Ka, La=gmp.La, Kb=gmp.Kb, Lb=gmp.Lb, Mb=gmp.Mb)
        c = np.asarray(gmp.coef if gmp.coef is not None else np.eye(1, gmp.n_coef)[0], complex)
        self.cr = nn.Parameter(torch.tensor(c.real, dtype=torch.float32))
        self.ci = nn.Parameter(torch.tensor(c.imag, dtype=torch.float32))

    @staticmethod
    def _delay(v, d):
        if d == 0:
            return v
        if d > 0:
            return torch.nn.functional.pad(v, (d, 0))[..., :-d]
        return torch.nn.functional.pad(v, (0, -d))[..., -d:]

    def forward(self, z):
        xr, xi = z[..., 0], z[..., 1]
        a = torch.sqrt(xr ** 2 + xi ** 2 + 1e-12)
        cols_r, cols_i = [], []
        c = self.cfg
        for l in range(c["La"]):
            dr, di, da = self._delay(xr, l), self._delay(xi, l), self._delay(a, l)
            for k in range(c["Ka"]):
                cols_r.append(dr * da ** k)
                cols_i.append(di * da ** k)
        for l in range(c["Lb"]):
            dr, di = self._delay(xr, l), self._delay(xi, l)
            for m in range(1, c["Mb"] + 1):
                for sgn in (+1, -1):
                    am = self._delay(a, l + sgn * m)
                    for k in range(1, c["Kb"] + 1):
                        cols_r.append(dr * am ** k)
                        cols_i.append(di * am ** k)
        Br, Bi = torch.stack(cols_r, -1), torch.stack(cols_i, -1)
        ur = Br @ self.cr - Bi @ self.ci
        ui = Br @ self.ci + Bi @ self.cr
        return torch.stack([ur, ui], -1)

    def to_gmp(self):
        g = GMP(**self.cfg)
        g.coef = self.cr.detach().numpy().astype(float) + 1j * self.ci.detach().numpy().astype(float)
        return g


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def c2t(x):
    return torch.tensor(np.stack([x.real, x.imag], -1), dtype=torch.float32)


def t2c(t):
    a = t.detach().cpu().numpy()
    return a[..., 0] + 1j * a[..., 1]


@torch.no_grad()
def run_seq(model, x, chunk=None):
    """Run a recurrent model over a full complex sequence (stateful)."""
    model.eval()
    return t2c(model(c2t(x)[None])[0])


def dac_limit(u, limit):
    """Hard magnitude clip modelling DAC full scale (torch or numpy)."""
    if isinstance(u, torch.Tensor):
        a = torch.sqrt(u[..., 0:1] ** 2 + u[..., 1:2] ** 2 + 1e-12)
        return u * torch.clamp(limit / a, max=1.0)
    a = np.abs(u)
    return np.where(a > limit, u * limit / np.maximum(a, 1e-30), u)
